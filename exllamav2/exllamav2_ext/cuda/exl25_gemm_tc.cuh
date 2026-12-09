#ifndef _exl25_gemm_tc_cuh
#define _exl25_gemm_tc_cuh

// EXL2.5 tensor-core dot (EXL2_EXL25_TC, default ON, =0 kill switch; m >= 16 only --
// measured 1.2-1.6x over hfma2 at m=16 on sm86, but 0.3-0.7x at m=4: the MMA's fixed
// 16-row M-tile + B-tile stores cannot beat an exact-m hfma2 dot below 16 rows).
//
// Same format, same math, same contract as the hfma2 fast lane (exl25_gemm.cuh):
// packed + shuffled uniform-bit lanes, qdq_* dequant reused verbatim, in-kernel
// AWQ + Hadamard activation transform, K split over blockIdx.z with half2
// atomicAdd output, clear-at-z0, MoE r_weights early-exit / mul_r_weights.
//
// The difference is the dot: instead of __hfma2 partials on CUDA cores, dequantized
// weights (group scale folded in) land in a swizzled fp16 shared-memory B tile and
// the matmul runs on mma.sync.m16n8k16 with fp32 accumulators (the primitive proven
// on sm86 in int8_fa2.cu). fp32 accumulation removes the need for the hfma2 lane's
// 2^+-12 overflow guard -- activations enter unscaled, scales carry no 4096 factor.
//
// Geometry: blockDim.x = block_kn (128/256) = 4/8 warps; each block owns 16 rows
// (m_count padded to the MMA M=16 tile) x block_kn*4 cols x block_kn k. Every warp
// owns 16 n-tiles (8 cols each) for the whole block, accumulating in registers
// (64 fp32) across all 32-k chunks; one atomicAdd pass at the end.
//
// Shared memory (dynamic):
//   region 1: block_af[m_count][block_kn] fp32 (preload/butterfly staging), THEN
//             tile_b[block_kn*4][40] fp16 (one 32-k chunk of scaled weights).
//             tile_b ALIASES block_af: block_af is fully consumed (narrowed into
//             block_a) + __syncthreads before the first B write -- no live
//             cross-member reads (the historical nvcc union miscompile was a
//             same-loop float->half narrowing alias; this is phase-separated).
//   region 2: block_a[16][block_kn+8] fp16 -- post-transform activations, +8 pad
//             so MMA A-fragment loads are bank-conflict-free (stride/2 % 32 == 4).
//
// B tile swizzle: row r (local col), k-pair p (0..15) lives at word
//   r*20 + (p ^ ((r>>2)&15))
// (40 halves/row = 16 payload words + 4 pad). Dequant stores hit 16 distinct banks
// (2-way conflict); MMA B-fragment loads are conflict-free (base gid*20 % 32 is a
// multiple of 4, swizzled pair offset < 16, groups share bits 2-3).
//
// Threads with n >= size_n do NOT early-return (per-chunk __syncthreads needs every
// thread): they skip weight loads / B writes / output; their B rows stay stale and
// any garbage/NaN MMA output is column-local and discarded at the guarded store.
//
// Graph-safe: fixed buffers, no host sync, no allocation; the >48KB dynamic-smem
// attribute (kn=256) is set once at first eager dispatch (warmup precedes capture).

#include "exl25_gemm.cuh"

__device__ __forceinline__ void exl25_mma(float& d0, float& d1, float& d2, float& d3,
                                          unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                          unsigned b0, unsigned b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int m_count, int block_kn>
constexpr int exl25_tc_smem_bytes()
{
    constexpr int af_bytes = m_count * block_kn * 4;
    constexpr int b_bytes  = block_kn * 4 * 40 * 2;
    constexpr int region1  = (af_bytes > b_bytes) ? af_bytes : b_bytes;
    return region1 + 16 * (block_kn + 8) * 2;
}

template <int bits, int m_count, int block_kn, bool use_r_weights, bool mul_r_weights>
__global__ void exl25_gemm_tc_kernel
(
    const half*      __restrict__ a,
    const uint32_t*  __restrict__ b_q_weight,
    const uint32_t*  __restrict__ b_q_scale,
    const half*      __restrict__ b_q_scale_max,
    half*            __restrict__ c,
    const int size_m,
    const int size_n,
    const int size_k,
    const int groupsize,
    const half*      __restrict__ awq_scale,
    const int had_k,
    const bool clear,
    const half* r_weights,
    const int r_weights_stride
)
{
    constexpr int jn       = (bits == 8 || bits == 4) ? 4 : (bits == 6 || bits == 2) ? 2 : 1;
    constexpr int wj       = (bits == 8 || bits == 4) ? 8 : (bits == 6 || bits == 2) ? 16 : 32;
    constexpr int rows_j   = wj * bits / 32;
    constexpr int nw       = block_kn / 32;
    constexpr int npt      = (block_kn * 4 / 8) / nw;   // 16 n-tiles per warp
    constexpr int a_stride = block_kn + 8;
    constexpr int b_stride = 40;
    constexpr int region1  = exl25_tc_smem_bytes<m_count, block_kn>() - 16 * a_stride * 2;

    extern __shared__ char smem_raw[];
    float* block_af = (float*) smem_raw;
    half*  tile_b   = (half*) smem_raw;
    half*  block_a  = (half*) (smem_raw + region1);

    MatrixView_half_rw c_(c, size_m, size_n);
    MatrixView_q4_row b_q_scale_(b_q_scale, size_k / groupsize, size_n);

    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int gid = lane >> 2;
    int tig = lane & 3;
    int offset_n = blockIdx.x * block_kn * 4;
    int offset_m = blockIdx.y * m_count;
    int offset_k = blockIdx.z * block_kn;
    int m_count_min = min(size_m - offset_m, m_count);
    int end_k = min(offset_k + block_kn, size_k);
    int n = offset_n + t * 4;
    bool n_valid = (n < size_n);

    // Routing weights (MoE): lane m holds row m's weight; broadcast via shfl at
    // output. Early exit if all valid rows are zero (does not zero output -- same
    // contract as the hfma2 lane). Uniform across the block, before any smem write.
    unsigned wu_lane = 0;
    if constexpr (use_r_weights)
    {
        half_uint16 wl;
        wl.as_half = __float2half_rn(0.0f);
        if (lane < m_count_min) wl.as_half = r_weights[lane * r_weights_stride];
        wu_lane = wl.as_uint16;
        unsigned any = __ballot_sync(0xffffffffu, (lane < m_count_min) && (wu_lane != 0));
        if (!any) return;
    }

    // Activation preload + AWQ/Hadamard transform -- identical to the hfma2 lane
    // (fp32 butterfly staging: real activations carry ~3000-magnitude outliers whose
    // butterfly PARTIAL sums overflow fp16; see exl25_gemm.cuh).
    if (had_k || awq_scale)
    {
        if (t < block_kn / 8)
        {
            int kk = offset_k + t * 8;
            if (kk < end_k)
            {
                #pragma unroll
                for (int m = 0; m < m_count; ++m)
                {
                    if (m >= m_count_min) continue;
                    int4 v = *((const int4*) (a + (offset_m + m) * size_k + kk));
                    const half* vh = (const half*) &v;
                    if (awq_scale)
                    {
                        int4 s = *((const int4*) (awq_scale + kk));
                        const half* sh = (const half*) &s;
                        #pragma unroll
                        for (int i = 0; i < 8; i++)
                            block_af[m * block_kn + t * 8 + i] = __half2float(vh[i]) * __half2float(sh[i]);
                    }
                    else
                    {
                        #pragma unroll
                        for (int i = 0; i < 8; i++)
                            block_af[m * block_kn + t * 8 + i] = __half2float(vh[i]);
                    }
                }
            }
        }
        __syncthreads();

        if (had_k)
        {
            const int hb = t >> 7;
            const int he = t & 127;
            #pragma unroll
            for (int h = 1; h < 128; h <<= 1)
            {
                const int pt = (hb << 7) | (he ^ h);
                #pragma unroll
                for (int mg = 0; mg < m_count; mg += 4)
                {
                    float v[4], p[4];
                    #pragma unroll
                    for (int r = 0; r < 4; r++)
                    {
                        if (mg + r < m_count_min)
                        {
                            v[r] = block_af[(mg + r) * block_kn + t];
                            p[r] = block_af[(mg + r) * block_kn + pt];
                        }
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int r = 0; r < 4; r++)
                    {
                        if (mg + r < m_count_min)
                            block_af[(mg + r) * block_kn + t] = (he & h) ? (p[r] - v[r]) : (v[r] + p[r]);
                    }
                    __syncthreads();
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < m_count; m++)
            if (m < m_count_min) block_a[m * a_stride + t] = __float2half_rn(block_af[m * block_kn + t]);
    }
    else
    {
        if (t < block_kn / 8)
        {
            int kk = offset_k + t * 8;
            if (kk < end_k)
            {
                #pragma unroll
                for (int m = 0; m < m_count; ++m)
                {
                    if (m >= m_count_min) continue;
                    int4 v = *((const int4*) (a + (offset_m + m) * size_k + kk));
                    *((int4*) &block_a[m * a_stride + t * 8]) = v;
                }
            }
        }
    }

    // Zero the MMA padding rows (m_count_min..15): stale smem halves could be NaN;
    // row-local in MMA but keep the tile deterministic.
    #pragma unroll
    for (int r = m_count_min; r < 16; r++)
        block_a[r * a_stride + t] = __float2half_rn(0.0f);
    __syncthreads();
    // block_af is dead from here -- tile_b may alias it.

    // Clear (legacy contract: z=0 clears, every z atomicAdds)
    if (clear && blockIdx.z == 0 && n_valid)
    {
        #pragma unroll
        for (int m = 0; m < m_count; m++)
            if (m < m_count_min) *((uint64_t*) c_.item_ptr(offset_m + m, n)) = 0;
    }

    // Group scales -- arithmetic indexing, NO 2^12 factor (fp32 MMA accumulation
    // cannot overflow fp16 partials; the guard is hfma2-lane-only).
    half scales[block_kn / 32][4];
    if (n_valid)
    {
        int gcount = (end_k - offset_k) / groupsize;
        int g0 = offset_k / groupsize;
        for (int g = 0; g < gcount; g++)
        {
            int qscales[4];
            b_q_scale_.item4(qscales, g0 + g, n);
            qscales[0]++; qscales[1]++; qscales[2]++; qscales[3]++;
            half maxscale = b_q_scale_max[g0 + g];
            scales[g][0] = __hmul(__int2half_rn(qscales[0] * qscales[0]), maxscale);
            scales[g][1] = __hmul(__int2half_rn(qscales[1] * qscales[1]), maxscale);
            scales[g][2] = __hmul(__int2half_rn(qscales[2] * qscales[2]), maxscale);
            scales[g][3] = __hmul(__int2half_rn(qscales[3] * qscales[3]), maxscale);
        }
    }

    float acc[npt][4];
    #pragma unroll
    for (int it = 0; it < npt; it++)
    {
        acc[it][0] = 0.0f; acc[it][1] = 0.0f; acc[it][2] = 0.0f; acc[it][3] = 0.0f;
    }

    for (int k0 = offset_k; k0 < end_k; k0 += 32)
    {
        // Dequant one 32-k chunk into the swizzled B tile, group scale folded in
        // (one fp16 rounding -- same numerics as the reconstruct+cuBLAS path).
        if (n_valid)
        {
            int g = (k0 - offset_k) / groupsize;
            half2 qs2[4];
            #pragma unroll
            for (int c = 0; c < 4; c++) qs2[c] = __half2half2(scales[g][c]);

            const uint32_t* b_ptr = b_q_weight + (k0 * bits / 32) * size_n + n;
            #pragma unroll
            for (int j = 0; j < jn; j++)
            {
                uint32_t q[rows_j][4];
                #pragma unroll
                for (int r = 0; r < rows_j; r++)
                {
                    int4 li = *((const int4*) b_ptr);
                    b_ptr += size_n;
                    q[r][0] = li.x; q[r][1] = li.y; q[r][2] = li.z; q[r][3] = li.w;
                }

                half2 dq[4][wj / 2];
                #pragma unroll
                for (int c = 0; c < 4; c++)
                {
                    if constexpr (bits == 8) exl25_dequant_8bit_8(q[0][c], q[1][c], dq[c]);
                    if constexpr (bits == 6) dequant_6bit_16(q[0][c], q[1][c], q[2][c], dq[c], size_n);
                    if constexpr (bits == 5) dequant_5bit_32(q[0][c], q[1][c], q[2][c], q[3][c], q[4][c], dq[c], size_n);
                    if constexpr (bits == 4) dequant_4bit_8(q[0][c], dq[c], size_n);
                    if constexpr (bits == 3) dequant_3bit_32(q[0][c], q[1][c], q[2][c], dq[c], size_n);
                    if constexpr (bits == 2) dequant_2bit_16(q[0][c], dq[c], size_n);
                }

                #pragma unroll
                for (int c = 0; c < 4; c++)
                {
                    int row = t * 4 + c;
                    int swz = (row >> 2) & 15;
                    #pragma unroll
                    for (int i = 0; i < wj / 2; i++)
                    {
                        int p = j * (wj / 2) + i;
                        half2 v = __hmul2(dq[c][i], qs2[c]);
                        *((half2*) &tile_b[row * b_stride + 2 * (p ^ swz)]) = v;
                    }
                }
            }
        }
        __syncthreads();

        // A fragments for both 16-k steps, cached in registers across the warp's
        // n-tiles (cuts A smem traffic 16x). Layout: a0 row gid cols tig*2, a1 row
        // gid+8, a2/a3 the same rows at cols +8 (mma.m16n8k16 row-major A map).
        unsigned af[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ks++)
        {
            int kc = (k0 - offset_k) + ks * 16 + tig * 2;
            af[ks][0] = *((const unsigned*) &block_a[gid * a_stride + kc]);
            af[ks][1] = *((const unsigned*) &block_a[(gid + 8) * a_stride + kc]);
            af[ks][2] = *((const unsigned*) &block_a[gid * a_stride + kc + 8]);
            af[ks][3] = *((const unsigned*) &block_a[(gid + 8) * a_stride + kc + 8]);
        }

        #pragma unroll
        for (int it = 0; it < npt; it++)
        {
            int col0 = (warp * npt + it) * 8;
            float d0 = acc[it][0], d1 = acc[it][1], d2 = acc[it][2], d3 = acc[it][3];
            #pragma unroll
            for (int ks = 0; ks < 2; ks++)
            {
                int r = col0 + gid;
                int swz = (r >> 2) & 15;
                int p0 = ks * 8 + tig;
                int p1 = ks * 8 + 4 + tig;
                unsigned b0 = *((const unsigned*) &tile_b[r * b_stride + 2 * (p0 ^ swz)]);
                unsigned b1 = *((const unsigned*) &tile_b[r * b_stride + 2 * (p1 ^ swz)]);
                exl25_mma(d0, d1, d2, d3, af[ks][0], af[ks][1], af[ks][2], af[ks][3], b0, b1);
            }
            acc[it][0] = d0; acc[it][1] = d1; acc[it][2] = d2; acc[it][3] = d3;
        }
        __syncthreads();
    }

    // Output: D map d0/d1 row gid cols tig*2/+1, d2/d3 row gid+8. half2 atomicAdd
    // per (row, col-pair) -- legacy K-split contract. shfl broadcasts are uniform
    // (outside the row guards) so every lane participates.
    unsigned w0 = __shfl_sync(0xffffffffu, wu_lane, gid);
    unsigned w8 = __shfl_sync(0xffffffffu, wu_lane, gid + 8);

    #pragma unroll
    for (int it = 0; it < npt; it++)
    {
        int nc = offset_n + (warp * npt + it) * 8 + tig * 2;
        if (nc >= size_n) continue;

        if (gid < m_count_min)
        {
            half_uint16 wh; wh.as_uint16 = (uint16_t) w0;
            bool do_add = true;
            if constexpr (use_r_weights) do_add = (wh.as_uint16 != 0);
            if (do_add)
            {
                half2 v = __floats2half2_rn(acc[it][0], acc[it][1]);
                if constexpr (mul_r_weights) v = __hmul2(v, __half2half2(wh.as_half));
                atomicAdd((half2*) c_.item_ptr(offset_m + gid, nc), v);
            }
        }
        if (gid + 8 < m_count_min)
        {
            half_uint16 wh; wh.as_uint16 = (uint16_t) w8;
            bool do_add = true;
            if constexpr (use_r_weights) do_add = (wh.as_uint16 != 0);
            if (do_add)
            {
                half2 v = __floats2half2_rn(acc[it][2], acc[it][3]);
                if constexpr (mul_r_weights) v = __hmul2(v, __half2half2(wh.as_half));
                atomicAdd((half2*) c_.item_ptr(offset_m + gid + 8, nc), v);
            }
        }
    }
}

// Pickers (instantiations split across exl25_gemm_tc_a.cu / exl25_gemm_tc_b.cu).
// m_count >= 16 only -- smaller m stays on the hfma2 lane (exact-m dot wins there).

fp_exl25_gemm_kernel pick_exl25_tc_kernel_a(int bits, int max_m, int kn, bool r_weights, bool mul_r_weights, int* smem);
fp_exl25_gemm_kernel pick_exl25_tc_kernel_b(int bits, int max_m, int kn, bool r_weights, bool mul_r_weights, int* smem);

inline fp_exl25_gemm_kernel pick_exl25_tc_kernel(int bits, int max_m, int kn, bool r_weights, bool mul_r_weights, int* smem)
{
    if (bits <= 4) return pick_exl25_tc_kernel_a(bits, max_m, kn, r_weights, mul_r_weights, smem);
    return pick_exl25_tc_kernel_b(bits, max_m, kn, r_weights, mul_r_weights, smem);
}

#endif
