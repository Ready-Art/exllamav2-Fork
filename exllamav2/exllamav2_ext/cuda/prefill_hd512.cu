#include "prefill_hd512.cuh"
#include <mma.h>
#include <cstdio>
#include <cuda_pipeline.h>

using namespace nvcuda;

#define HD5 512
#define BM5 16
// 32-key tile (was 64): halves the KV staging buffer, dropping SMEM ~82.5KB -> ~49KB
// so 2 blocks fit per SM instead of 1. That 1-block/SM occupancy was the dominant
// limiter (measured 4x behind fa2 at q2048/kv32768, same session).
#define BN5 32
#define NW5 4
#define QKW5 (BN5/16)          // warps owning a 16-key QK tile (2 at BN5=32)

// Q tile (16x512), one KV tile (32x512, K then V reusing it), QKW5 P tiles,
// cross-warp row-max/row-sum scratch.
#define SMEM_BYTES5 ((BM5*HD5 + BN5*HD5 + QKW5*BM5*BM5)*2 + QKW5*BM5*2*4)

// wmma 16x16x16 fp32 accumulator element map (sm80/sm86, matches mma.m16n8k16):
//   e0,e1 -> row g,   cols 2t, 2t+1      e2,e3 -> row g+8, cols 2t, 2t+1
//   e4,e5 -> row g,   cols 2t+8, 2t+9    e6,e7 -> row g+8, cols 2t+8, 2t+9
// with g = lane/4, t = lane%4.

// Async global->shared tile copy (sm80+ cp.async): skips the LDG->register->STS
// round trip, cutting instructions and register pressure vs the old float4 loop.
__device__ __forceinline__ void load_tile_async
(
    half* dst, const half* __restrict__ src, long stride,
    int rows_valid, int row_base, int tid
)
{
    for (int i = tid; i < BN5*HD5/8; i += NW5*32)
    {
        int r = i / (HD5/8);
        int c = (i % (HD5/8)) * 8;
        half* d = dst + r*HD5 + c;
        if (r < rows_valid)
            __pipeline_memcpy_async(d, src + (long)(row_base + r)*stride + c, 16);
        else
            *(float4*)d = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __pipeline_commit();
}

// nsplit == 1: write final fp16 O. nsplit > 1: write fp32 partial O + (m, l) for the
// combine pass (flash-decoding split-KV). Without it, small q launches only
// ceil(q/16)*H blocks -- 8 blocks at q4/H8 -- leaving ~90% of the GPU idle.
__global__ void __launch_bounds__(128, 2)
prefill_hd512_kernel
(
    const half* __restrict__ q,
    const half* __restrict__ k,
    const half* __restrict__ v,
    half* __restrict__ o,
    float* __restrict__ po,
    float* __restrict__ pml,
    int q_len,
    int kv_len,
    int num_qo_heads,
    int num_kv_heads,
    float scale_log2e,
    int nsplit,
    int split_len
)
{
    extern __shared__ char smem_raw[];
    half* sQ = (half*)smem_raw;
    half* sKV = sQ + BM5*HD5;
    half* sP = sKV + BN5*HD5;
    float* sRed = (float*)(sP + QKW5*BM5*BM5);

    // grid.x = head so adjacent blocks share a KV head (L2 reuse across the GQA
    // group instead of re-reading K/V from HBM per q head), grid.y = q tile,
    // grid.z = KV split.
    const int h = blockIdx.x;
    const int q0 = blockIdx.y * BM5;
    const int sp = blockIdx.z;
    const int kvh = h / (num_qo_heads / num_kv_heads);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const long stride_q = (long)num_qo_heads * HD5;
    const long stride_kv = (long)num_kv_heads * HD5;

    // Q tile, pre-scaled by sm_scale * log2(e) so softmax can use exp2f.
    for (int i = tid; i < BM5*HD5/8; i += NW5*32)
    {
        int r = i / (HD5/8);
        int c = (i % (HD5/8)) * 8;
        float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (q0 + r < q_len)
        {
            val = *(const float4*)(q + (long)(q0 + r)*stride_q + (long)h*HD5 + c);
            half* hv = (half*)&val;
            #pragma unroll
            for (int j = 0; j < 8; j++)
                hv[j] = __float2half(__half2float(hv[j]) * scale_log2e);
        }
        *(float4*)(sQ + r*HD5 + c) = val;
    }
    __syncthreads();

    // Warp w owns output dims [w*128, w*128+128) -> 8 accumulator tiles.
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) wmma::fill_fragment(acc[j], 0.0f);
    float m_i[2] = {-1e30f, -1e30f};
    float l_i[2] = {0.0f, 0.0f};

    // Lower-right causal: row (q0+r) attends keys <= kv_len - q_len + q0 + r.
    int hi = kv_len - q_len + q0 + BM5;
    if (hi > kv_len) hi = kv_len;
    if (hi < 0) hi = 0;
    int lo = 0;
    if (nsplit > 1)
    {
        lo = sp * split_len;
        int shi = lo + split_len;
        if (shi < hi) hi = shi;
        if (lo > hi) lo = hi;
    }

    for (int n0 = lo; n0 < hi; n0 += BN5)
    {
        const int rows_valid = hi - n0;   // keys >= hi are attended by no row here
        load_tile_async(sKV, k + (long)kvh*HD5, stride_kv, rows_valid, n0, tid);
        __pipeline_wait_prior(0);
        __syncthreads();

        // ---- QK^T: warp w (< QKW5) owns key cols [w*16, w*16+16) ----
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> sc;
        wmma::fill_fragment(sc, 0.0f);
        if (warp < QKW5)
        {
            #pragma unroll
            for (int kc = 0; kc < HD5/16; kc++)
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
                wmma::load_matrix_sync(qa, sQ + kc*16, HD5);
                // col_major B = K^T: element (dim, key) at sKV[key*512 + dim]
                wmma::load_matrix_sync(kb, sKV + (warp*16)*HD5 + kc*16, HD5);
                wmma::mma_sync(sc, qa, kb, sc);
            }
        }

        float mx[2] = {-1e30f, -1e30f};
        if (warp < QKW5)
        {
            #pragma unroll
            for (int e = 0; e < 8; e++)
            {
                int row = g + ((e & 2) ? 8 : 0);
                int col = 2*t + ((e & 4) ? 8 : 0) + (e & 1);
                int key = n0 + warp*16 + col;
                bool ok = (q0 + row < q_len) && (key < hi) &&
                          (key <= kv_len - q_len + q0 + row);
                if (!ok) sc.x[e] = -1e30f;
                int ri = (e & 2) ? 1 : 0;
                mx[ri] = fmaxf(mx[ri], sc.x[e]);
            }
            mx[0] = fmaxf(mx[0], __shfl_xor_sync(0xffffffffu, mx[0], 1));
            mx[0] = fmaxf(mx[0], __shfl_xor_sync(0xffffffffu, mx[0], 2));
            mx[1] = fmaxf(mx[1], __shfl_xor_sync(0xffffffffu, mx[1], 1));
            mx[1] = fmaxf(mx[1], __shfl_xor_sync(0xffffffffu, mx[1], 2));
            if (t == 0) { sRed[warp*16 + g] = mx[0]; sRed[warp*16 + g + 8] = mx[1]; }
        }
        __syncthreads();
        float mnew[2];
        mnew[0] = m_i[0]; mnew[1] = m_i[1];
        #pragma unroll
        for (int w = 0; w < QKW5; w++)
        {
            mnew[0] = fmaxf(mnew[0], sRed[w*16 + g]);
            mnew[1] = fmaxf(mnew[1], sRed[w*16 + g + 8]);
        }
        __syncthreads();   // sRed reused for row sums below

        float alpha[2] = { exp2f(m_i[0] - mnew[0]), exp2f(m_i[1] - mnew[1]) };
        if (warp < QKW5)
        {
            float ps[2] = {0.0f, 0.0f};
            #pragma unroll
            for (int e = 0; e < 8; e++)
            {
                int ri = (e & 2) ? 1 : 0;
                sc.x[e] = exp2f(sc.x[e] - mnew[ri]);
                ps[ri] += sc.x[e];
            }
            ps[0] += __shfl_xor_sync(0xffffffffu, ps[0], 1);
            ps[0] += __shfl_xor_sync(0xffffffffu, ps[0], 2);
            ps[1] += __shfl_xor_sync(0xffffffffu, ps[1], 1);
            ps[1] += __shfl_xor_sync(0xffffffffu, ps[1], 2);
            if (t == 0) { sRed[warp*16 + g] = ps[0]; sRed[warp*16 + g + 8] = ps[1]; }
        }
        __syncthreads();
        float lnew[2];
        lnew[0] = l_i[0]*alpha[0]; lnew[1] = l_i[1]*alpha[1];
        #pragma unroll
        for (int w = 0; w < QKW5; w++)
        {
            lnew[0] += sRed[w*16 + g];
            lnew[1] += sRed[w*16 + g + 8];
        }

        #pragma unroll
        for (int j = 0; j < 8; j++)
        {
            #pragma unroll
            for (int e = 0; e < 8; e++)
                acc[j].x[e] *= alpha[(e & 2) ? 1 : 0];
        }

        if (warp < QKW5)
        {
            #pragma unroll
            for (int e = 0; e < 8; e++)
            {
                int row = g + ((e & 2) ? 8 : 0);
                int col = 2*t + ((e & 4) ? 8 : 0) + (e & 1);
                sP[warp*256 + row*16 + col] = __float2half(sc.x[e]);
            }
        }
        __syncthreads();

        // ---- V tile reuses the KV buffer ----
        load_tile_async(sKV, v + (long)kvh*HD5, stride_kv, rows_valid, n0, tid);
        __pipeline_wait_prior(0);
        __syncthreads();

        // ---- PV: acc[j] += sum_t P_t * V[keys t*16.., dims w*128+j*16..] ----
        #pragma unroll
        for (int j = 0; j < 8; j++)
        {
            #pragma unroll
            for (int tt = 0; tt < QKW5; tt++)
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
                wmma::load_matrix_sync(pa, sP + tt*256, 16);
                wmma::load_matrix_sync(vb, sKV + (tt*16)*HD5 + warp*128 + j*16, HD5);
                wmma::mma_sync(acc[j], pa, vb, acc[j]);
            }
        }

        m_i[0] = mnew[0]; m_i[1] = mnew[1];
        l_i[0] = lnew[0]; l_i[1] = lnew[1];
        __syncthreads();   // before the next K tile overwrites sKV
    }

    if (nsplit == 1)
    {
        float inv[2] = { (l_i[0] > 0.0f) ? 1.0f/l_i[0] : 0.0f,
                         (l_i[1] > 0.0f) ? 1.0f/l_i[1] : 0.0f };
        #pragma unroll
        for (int j = 0; j < 8; j++)
        {
            #pragma unroll
            for (int e = 0; e < 8; e++)
            {
                int row = g + ((e & 2) ? 8 : 0);
                int col = 2*t + ((e & 4) ? 8 : 0) + (e & 1);
                if (q0 + row < q_len)
                    o[(long)(q0 + row)*stride_q + (long)h*HD5 + warp*128 + j*16 + col] =
                        __float2half(acc[j].x[e] * inv[(e & 2) ? 1 : 0]);
            }
        }
    }
    else
    {
        // Partial O stays UNNORMALIZED so the combine can reweight by the global
        // max; pml carries (m, l) per row. m_i/l_i are uniform across t after the
        // shfl reductions, so one lane per row writes them.
        const long base = ((long)sp * num_qo_heads + h) * q_len;
        #pragma unroll
        for (int j = 0; j < 8; j++)
        {
            #pragma unroll
            for (int e = 0; e < 8; e++)
            {
                int row = g + ((e & 2) ? 8 : 0);
                int col = 2*t + ((e & 4) ? 8 : 0) + (e & 1);
                if (q0 + row < q_len)
                    po[(base + q0 + row)*HD5 + warp*128 + j*16 + col] = acc[j].x[e];
            }
        }
        if (warp == 0 && t == 0)
        {
            #pragma unroll
            for (int r = 0; r < BM5; r++)
            {
                if (q0 + r < q_len && (r & 7) == g)
                {
                    int ri = (r >= 8) ? 1 : 0;
                    pml[(base + q0 + r)*2 + 0] = m_i[ri];
                    pml[(base + q0 + r)*2 + 1] = l_i[ri];
                }
            }
        }
    }
}

// Combine split-KV partials:
//   O = sum_s exp2(m_s - M) * po_s / sum_s exp2(m_s - M) * l_s
__global__ void prefill_hd512_combine_kernel
(
    const float* __restrict__ po,
    const float* __restrict__ pml,
    half* __restrict__ o,
    int q_len,
    int num_qo_heads,
    int nsplit
)
{
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;      // 512 threads, one per output dim
    if (row >= q_len) return;
    const long stride_q = (long)num_qo_heads * HD5;

    float M = -1e30f;
    for (int s = 0; s < nsplit; s++)
    {
        const long base = ((long)s * num_qo_heads + h) * q_len + row;
        M = fmaxf(M, pml[base*2 + 0]);
    }
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < nsplit; s++)
    {
        const long base = ((long)s * num_qo_heads + h) * q_len + row;
        float m = pml[base*2 + 0];
        float l = pml[base*2 + 1];
        float w = (l > 0.0f) ? exp2f(m - M) : 0.0f;
        num += w * po[base*HD5 + d];
        den += w * l;
    }
    o[(long)row*stride_q + (long)h*HD5 + d] =
        __float2half((den > 0.0f) ? num/den : 0.0f);
}

void prefill_hd512_cuda
(
    const half* q,
    const half* k,
    const half* v,
    half* o,
    int q_len,
    int kv_len,
    int num_qo_heads,
    int num_kv_heads,
    float sm_scale,
    cudaStream_t stream,
    float* po,
    float* pml,
    int nsplit
)
{
    // Per-call: the attribute is per-device, and single-process TP spans devices.
    cudaFuncSetAttribute(prefill_hd512_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES5);
    float scale_log2e = sm_scale * 1.4426950408889634f;
    int qtiles = (q_len + BM5 - 1) / BM5;
    if (nsplit < 1) nsplit = 1;
    if (nsplit > 1 && (po == nullptr || pml == nullptr)) nsplit = 1;
    int split_len = ((kv_len + nsplit - 1) / nsplit + BN5 - 1) / BN5 * BN5;
    dim3 grid(num_qo_heads, qtiles, nsplit);
    prefill_hd512_kernel<<<grid, 128, SMEM_BYTES5, stream>>>
        (q, k, v, o, po, pml, q_len, kv_len, num_qo_heads, num_kv_heads,
         scale_log2e, nsplit, split_len);
    if (nsplit > 1)
        prefill_hd512_combine_kernel<<<dim3(q_len, num_qo_heads), HD5, 0, stream>>>
            (po, pml, o, q_len, num_qo_heads, nsplit);
}
