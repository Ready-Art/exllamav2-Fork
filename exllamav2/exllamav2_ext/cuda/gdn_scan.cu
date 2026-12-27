#include "gdn_scan.cuh"
#include <cstdio>

// One block per (batch, value-head). blockDim.x = DV; thread j owns column j
// of the dk x dv state, held in registers across the whole T loop. q/k/v are
// staged through shared memory per token; q/k l2-normalized in-kernel (the
// torch reference normalizes before the scan). State global traffic is one
// coalesced load + one coalesced store per (b, h), independent of T.
//
// Math per token (matches gdn.py _recurrent_scan, fp32):
//   S *= exp(g);  kv = S^T k;  delta = (v - kv) * beta;
//   S += k delta^T;  out = S^T q          (q pre-scaled by dk^-0.5)

template <int DK>
__global__ void gdn_recurrent_kernel
(
    const half* __restrict__ q,
    const half* __restrict__ k,
    const half* __restrict__ v,
    const float* __restrict__ g,
    const half* __restrict__ beta,
    float* __restrict__ state,
    float* __restrict__ out,
    const int64_t* __restrict__ row_map,
    int T, int H, int DV
)
{
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int h = bh % H;
    // Batched verify: batch row b lives in cache row row_map[b] (q/k/v/out stay
    // batch-indexed; only the persistent state is slot-scattered).
    const int srow = row_map ? row_map[b] : b;
    const int j = threadIdx.x;
    const int warp = j >> 5;
    const int lane = j & 31;
    const int nwarps = (DV + 31) >> 5;

    extern __shared__ float smem[];
    float* sq = smem;                 // DK
    float* sk = sq + DK;              // DK
    float* sv = sk + DK;              // DV
    float* red = sv + DV;             // 2 * nwarps

    float s[DK];
    float* sp = state + ((size_t) srow * H + h) * DK * DV + j;
    #pragma unroll
    for (int i = 0; i < DK; ++i) s[i] = sp[(size_t) i * DV];

    const float qscale = rsqrtf((float) DK);
    const size_t qkv_base = ((size_t) b * T * H + h) * DK;
    const size_t v_base = ((size_t) b * T * H + h) * DV;
    const size_t gb_base = (size_t) b * T * H + h;
    const size_t t_stride_qk = (size_t) H * DK;
    const size_t t_stride_v = (size_t) H * DV;
    const size_t t_stride_gb = (size_t) H;

    for (int t = 0; t < T; ++t)
    {
        // Stage raw q/k/v; accumulate sum-of-squares for the l2 norms.
        // Strided over DK so DV < DK (NemoChonk GDP dv64 / dk128) stages EVERY
        // q/k component: thread j owns components j, j+DV, ... < DK. The old
        // if (j < DK) staging left sk/sq[DV..DK) uninitialized when blockDim=DV
        // was smaller than DK, which is why the python gate required dv >= 128.
        // At DV == DK each thread owns exactly one component (unchanged math).
        float q2 = 0.f, k2 = 0.f;
        for (int i = j; i < DK; i += DV)
        {
            const float qraw = __half2float(q[qkv_base + (size_t) t * t_stride_qk + i]);
            const float kraw = __half2float(k[qkv_base + (size_t) t * t_stride_qk + i]);
            q2 += qraw * qraw;
            k2 += kraw * kraw;
            sq[i] = qraw;
            sk[i] = kraw;
        }
        sv[j] = __half2float(v[v_base + (size_t) t * t_stride_v + j]);

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            q2 += __shfl_xor_sync(0xffffffffu, q2, off);
            k2 += __shfl_xor_sync(0xffffffffu, k2, off);
        }
        if (lane == 0) { red[warp] = q2; red[nwarps + warp] = k2; }
        __syncthreads();

        float qss = 0.f, kss = 0.f;
        for (int w = 0; w < nwarps; ++w) { qss += red[w]; kss += red[nwarps + w]; }
        const float qinv = rsqrtf(qss + 1e-6f) * qscale;
        const float kinv = rsqrtf(kss + 1e-6f);
        for (int i = j; i < DK; i += DV)
        {
            sq[i] *= qinv;
            sk[i] *= kinv;
        }
        __syncthreads();

        const float decay = expf(g[gb_base + (size_t) t * t_stride_gb]);
        const float beta_t = __half2float(beta[gb_base + (size_t) t * t_stride_gb]);

        // Decay the state FIRST: the reference computes kv_mem = (S*decay)^T k,
        // so the decay must precede the k projection (not fold into the update).
        #pragma unroll
        for (int i = 0; i < DK; ++i) s[i] *= decay;

        float kv = 0.f;
        #pragma unroll
        for (int i = 0; i < DK; ++i) kv += s[i] * sk[i];
        const float delta = (sv[j] - kv) * beta_t;

        float oj = 0.f;
        #pragma unroll
        for (int i = 0; i < DK; ++i)
        {
            s[i] += sk[i] * delta;
            oj += s[i] * sq[i];
        }
        out[v_base + (size_t) t * t_stride_v + j] = oj;
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < DK; ++i) sp[(size_t) i * DV] = s[i];
}

void gdn_recurrent_scan_cuda
(
    cudaStream_t stream,
    const half* q,
    const half* k,
    const half* v,
    const float* g,
    const half* beta,
    float* state,
    float* out,
    const int64_t* row_map,
    int B, int T, int H, int DK, int DV
)
{
    if (B == 0 || T == 0 || H == 0) return;
    // Only DK == 128 is instantiated; the python wrapper falls back to the
    // torch reference for other geometries.
    if (DK != 128) { printf("gdn_recurrent_scan_cuda: unsupported DK %d\n", DK); return; }
    if (DV > 1024) { printf("gdn_recurrent_scan_cuda: unsupported DV %d\n", DV); return; }

    const int nwarps = (DV + 31) / 32;
    const size_t smem = (2 * DK + DV + 2 * nwarps) * sizeof(float);
    dim3 grid(B * H);
    dim3 block(DV);
    gdn_recurrent_kernel<128><<<grid, block, smem, stream>>>(q, k, v, g, beta, state, out, row_map, T, H, DV);
}
