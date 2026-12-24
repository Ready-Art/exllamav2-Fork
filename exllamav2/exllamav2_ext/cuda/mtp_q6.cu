#include "mtp_q6.cuh"
#include <cstdlib>
#include <cstring>
#include <cstdio>

// Clean branchless sign-extend of a 6-bit two's-complement value (0..63 ->
// -32..31). The v1 shift<<26>>26 form relies on implementation-defined
// arithmetic shift; the ternary is well-defined and branchless after unroll.
__device__ __forceinline__ int sign_extend6(int v)
{
    return v >= 32 ? v - 64 : v;
}

// Weight-only Q6 GEMV: out(m, N) = x(m, K) fp16 @ w6(N, K)^T * scale(N, K/gs).
// w6 packs four signed 6-bit weights (range -31..31) into 3 bytes:
//   b0 = v0[5:0] | v1[1:0]<<6 ; b1 = v1[5:2] | v2[3:0]<<4 ; b2 = v2[5:4] | v3[5:0]<<2
// Packed matrix (N, K*3/4) uint8. One WARP per output row (8 rows per 256-thread
// CTA); each lane owns a 4-weight stripe (3 bytes), 32 lanes x 4 = 128 weights per
// pass. group_size % 4 == 0 keeps a 4-wide stripe inside one group, so the scale
// applies LANE-LOCALLY and a single shfl reduction suffices. fp32 accumulate.
// Three byte loads (not a 4-byte load) avoid a 1-byte over-read past the row end.

template <int M, typename OUT>
__global__ void __launch_bounds__(256)
mtp_q6_gemm_kernel
(
    const half* __restrict__ x,
    const uint8_t* __restrict__ w6,
    const half* __restrict__ scale,
    OUT* __restrict__ out,
    int N,
    int K,
    int group_size
)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;

    const uint8_t* wrow = w6 + (long)n * (K * 3 / 4);
    const int ng = K / group_size;
    float total[M];
    #pragma unroll
    for (int m = 0; m < M; m++) total[m] = 0.0f;

    for (int k = lane * 4; k < K; k += 128)
    {
        const long off = (long)k * 3 / 4;
        const uint32_t b0 = wrow[off];
        const uint32_t b1 = wrow[off + 1];
        const uint32_t b2 = wrow[off + 2];
        const float gs = __half2float(scale[(long)n * ng + (k / group_size)]);
        float w[4];
        w[0] = (float)((int)((b0 & 63u) << 26) >> 26);
        w[1] = (float)((int)(((b0 >> 6) | ((b1 & 15u) << 2)) << 26) >> 26);
        w[2] = (float)((int)(((b1 >> 4) | ((b2 & 3u) << 4)) << 26) >> 26);
        w[3] = (float)((int)(((b2 >> 2) & 63u) << 26) >> 26);
        #pragma unroll
        for (int m = 0; m < M; m++)
        {
            const half2* xh = (const half2*)(x + (long)m * K + k);
            const float2 x01 = __half22float2(xh[0]);
            const float2 x23 = __half22float2(xh[1]);
            float acc = 0.0f;
            acc = fmaf(x01.x, w[0], acc);
            acc = fmaf(x01.y, w[1], acc);
            acc = fmaf(x23.x, w[2], acc);
            acc = fmaf(x23.y, w[3], acc);
            total[m] += acc * gs;
        }
    }

    #pragma unroll
    for (int m = 0; m < M; m++)
    {
        float s = total[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0)
        {
            if constexpr (sizeof(OUT) == 4) out[(long)m * N + n] = s;
            else out[(long)m * N + n] = __float2half(s);
        }
    }
}

// v2 (EXL2_MTP_Q6_V2, default ON): 8-weight stripes (6 byte loads) with two
// independent FMA accumulators per row. v1 keeps a single 4-FMA `acc` chain per
// row, so at the draft's m=3 the FMA latency (~4 cycles) gates issue; doubling
// the stripe width halves the loop iterations + per-stripe scale loads, and the
// even/odd chains give 2-way ILP. Accumulation stays per-stripe (a0+a1 then *gs
// exactly as v1), so only intra-stripe rounding differs. An 8-wide stripe never
// crosses a group boundary (group % 8 == 0, k 8-aligned). Restricted to m <= 4
// (FMA-chain bottleneck bites hardest at the fewest rows); m > 4 keeps v1.
// Dispatch guards (K % 8, group % 8, m) fall back to v1 when any is unmet.
template <int M, typename OUT>
__global__ void __launch_bounds__(256)
mtp_q6_gemm_kernel_v2
(
    const half* __restrict__ x,
    const uint8_t* __restrict__ w6,
    const half* __restrict__ scale,
    OUT* __restrict__ out,
    int N,
    int K,
    int group_size
)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    const uint8_t* wrow = w6 + (long)n * (K * 3 / 4);
    const int ng = K / group_size;
    float total[M];
    #pragma unroll
    for (int m = 0; m < M; m++) total[m] = 0.0f;

    const bool gs_divides_step = (256 % group_size == 0);
    const int gs_step = gs_divides_step ? (256 / group_size) : 0;
    int gi = (lane * 8) / group_size;
    int k;
    for (k = lane * 8; k + 8 <= K; k += 256)
    {
        const long off = (long)k * 3 / 4;
        const uint32_t b0 = wrow[off], b1 = wrow[off + 1], b2 = wrow[off + 2];
        const uint32_t b3 = wrow[off + 3], b4 = wrow[off + 4], b5 = wrow[off + 5];
        const float gs = __half2float(scale[(long)n * ng + gi]);
        if (gs_divides_step) gi += gs_step;
        else gi = (k + 256) / group_size;
        float w[8];
        w[0] = (float)sign_extend6((int)(b0 & 63u));
        w[1] = (float)sign_extend6((int)((b0 >> 6) | ((b1 & 15u) << 2)));
        w[2] = (float)sign_extend6((int)((b1 >> 4) | ((b2 & 3u) << 4)));
        w[3] = (float)sign_extend6((int)((b2 >> 2) & 63u));
        w[4] = (float)sign_extend6((int)(b3 & 63u));
        w[5] = (float)sign_extend6((int)((b3 >> 6) | ((b4 & 15u) << 2)));
        w[6] = (float)sign_extend6((int)((b4 >> 4) | ((b5 & 3u) << 4)));
        w[7] = (float)sign_extend6((int)((b5 >> 2) & 63u));
        #pragma unroll
        for (int m = 0; m < M; m++)
        {
            const half2* xh = (const half2*)(x + (long)m * K + k);
            const float2 x01 = __half22float2(xh[0]);
            const float2 x23 = __half22float2(xh[1]);
            const float2 x45 = __half22float2(xh[2]);
            const float2 x67 = __half22float2(xh[3]);
            float a0 = 0.0f, a1 = 0.0f;
            a0 = fmaf(x01.x, w[0], a0); a1 = fmaf(x01.y, w[1], a1);
            a0 = fmaf(x23.x, w[2], a0); a1 = fmaf(x23.y, w[3], a1);
            a0 = fmaf(x45.x, w[4], a0); a1 = fmaf(x45.y, w[5], a1);
            a0 = fmaf(x67.x, w[6], a0); a1 = fmaf(x67.y, w[7], a1);
            total[m] += (a0 + a1) * gs;
        }
    }
    if (k < K)
    {
        // K % 8 == 4: one 4-weight tail stripe (v1 style).
        const long off = (long)k * 3 / 4;
        const uint32_t b0 = wrow[off], b1 = wrow[off + 1], b2 = wrow[off + 2];
        const float gs = __half2float(scale[(long)n * ng + (k / group_size)]);
        float w[4];
        w[0] = (float)sign_extend6((int)(b0 & 63u));
        w[1] = (float)sign_extend6((int)((b0 >> 6) | ((b1 & 15u) << 2)));
        w[2] = (float)sign_extend6((int)((b1 >> 4) | ((b2 & 3u) << 4)));
        w[3] = (float)sign_extend6((int)((b2 >> 2) & 63u));
        #pragma unroll
        for (int m = 0; m < M; m++)
        {
            const half2* xh = (const half2*)(x + (long)m * K + k);
            const float2 x01 = __half22float2(xh[0]);
            const float2 x23 = __half22float2(xh[1]);
            float a0 = 0.0f, a1 = 0.0f;
            a0 = fmaf(x01.x, w[0], a0); a1 = fmaf(x01.y, w[1], a1);
            a0 = fmaf(x23.x, w[2], a0); a1 = fmaf(x23.y, w[3], a1);
            total[m] += (a0 + a1) * gs;
        }
    }

    #pragma unroll
    for (int m = 0; m < M; m++)
    {
        float s = total[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0)
        {
            if constexpr (sizeof(OUT) == 4) out[(long)m * N + n] = s;
            else out[(long)m * N + n] = __float2half(s);
        }
    }
}

// Default OFF (2026-12-24 same-session A/B): v2 is CORRECT (parity rel_l2 ~4e-4)
// but measurably SLOWER than v1 across m=1..16 and draft shard geometries
// (v2/v1 mostly ~0.55-0.97). The wider 8-weight stripes raise register pressure
// and cut occupancy; occupancy already hides the FMA-chain latency v2 targeted.
// v1 stays the default; opt IN to v2 with EXL2_MTP_Q6_V2=1 (eligible shapes
// m <= 4, K % 8 == 0, group % 8 == 0). Read once.
static bool mtp_q6_v2_enabled()
{
    static const bool on = []() {
        const char* v = std::getenv("EXL2_MTP_Q6_V2");
        bool on = false;
        if (v)
            on = (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
                  std::strcmp(v, "on") == 0 || std::strcmp(v, "yes") == 0);
        if (on)
            std::fprintf(stderr, "[mtp_q6] EXL2_MTP_Q6_V2=1: v2 kernel enabled for m<=4, K%%8==0, group%%8==0 (NOTE: A/B measured slower than v1)\n");
        return on;
    }();
    return on;
}

template <typename OUT>
void mtp_q6_gemm_cuda_t
(
    const half* x,
    const uint8_t* w6,
    const half* scale,
    OUT* out,
    int m,
    int N,
    int K,
    int group_size,
    cudaStream_t stream
)
{
    dim3 grid((N + 7) / 8);
    if (mtp_q6_v2_enabled() && m >= 1 && m <= 4 && K % 8 == 0 && group_size % 8 == 0)
    {
        switch (m)
        {
            case 1: mtp_q6_gemm_kernel_v2<1, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
            case 2: mtp_q6_gemm_kernel_v2<2, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
            case 3: mtp_q6_gemm_kernel_v2<3, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
            case 4: mtp_q6_gemm_kernel_v2<4, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        }
        return;
    }
    switch (m)
    {
        case 1: mtp_q6_gemm_kernel<1, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 2: mtp_q6_gemm_kernel<2, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 3: mtp_q6_gemm_kernel<3, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 4: mtp_q6_gemm_kernel<4, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 5: mtp_q6_gemm_kernel<5, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 6: mtp_q6_gemm_kernel<6, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 7: mtp_q6_gemm_kernel<7, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 8: mtp_q6_gemm_kernel<8, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 9: mtp_q6_gemm_kernel<9, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 10: mtp_q6_gemm_kernel<10, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 11: mtp_q6_gemm_kernel<11, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 12: mtp_q6_gemm_kernel<12, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 13: mtp_q6_gemm_kernel<13, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 14: mtp_q6_gemm_kernel<14, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 15: mtp_q6_gemm_kernel<15, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 16: mtp_q6_gemm_kernel<16, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        default: break;
    }
}

template void mtp_q6_gemm_cuda_t<half>(const half*, const uint8_t*, const half*, half*, int, int, int, int, cudaStream_t);
template void mtp_q6_gemm_cuda_t<float>(const half*, const uint8_t*, const half*, float*, int, int, int, int, cudaStream_t);

void mtp_q6_gemm_cuda
(
    const half* x, const uint8_t* w6, const half* scale, half* out,
    int m, int N, int K, int group_size, cudaStream_t stream
)
{
    mtp_q6_gemm_cuda_t<half>(x, w6, scale, out, m, N, K, group_size, stream);
}

// fp32-output variant for TP row-parallel partials (no fp16 rounding before allreduce).
void mtp_q6_gemm_cuda_f32
(
    const half* x, const uint8_t* w6, const half* scale, float* out,
    int m, int N, int K, int group_size, cudaStream_t stream
)
{
    mtp_q6_gemm_cuda_t<float>(x, w6, scale, out, m, N, K, group_size, stream);
}

// Benchmark-only forced dispatch (ignores the env gate): use_v2 selects v2 for
// any m=1..16 (eligible shapes), else v1. Same-process A/B across the m range.
template <typename OUT>
void mtp_q6_gemm_cuda_force_t
(
    const half* x, const uint8_t* w6, const half* scale, OUT* out,
    int m, int N, int K, int group_size, bool use_v2, cudaStream_t stream
)
{
    dim3 grid((N + 7) / 8);
    if (use_v2 && K % 8 == 0 && group_size % 8 == 0)
    {
        switch (m)
        {
            case 1: mtp_q6_gemm_kernel_v2<1, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
            case 2: mtp_q6_gemm_kernel_v2<2, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
            case 3: mtp_q6_gemm_kernel_v2<3, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
            case 4: mtp_q6_gemm_kernel_v2<4, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
            case 5: mtp_q6_gemm_kernel_v2<5, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
            case 6: mtp_q6_gemm_kernel_v2<6, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
            case 7: mtp_q6_gemm_kernel_v2<7, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
            case 8: mtp_q6_gemm_kernel_v2<8, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
            case 9: mtp_q6_gemm_kernel_v2<9, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
            case 10: mtp_q6_gemm_kernel_v2<10, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
            case 11: mtp_q6_gemm_kernel_v2<11, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
            case 12: mtp_q6_gemm_kernel_v2<12, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
            case 13: mtp_q6_gemm_kernel_v2<13, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
            case 14: mtp_q6_gemm_kernel_v2<14, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
            case 15: mtp_q6_gemm_kernel_v2<15, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
            case 16: mtp_q6_gemm_kernel_v2<16, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        }
        return;
    }
    switch (m)
    {
        case 1: mtp_q6_gemm_kernel<1, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 2: mtp_q6_gemm_kernel<2, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 3: mtp_q6_gemm_kernel<3, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 4: mtp_q6_gemm_kernel<4, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 5: mtp_q6_gemm_kernel<5, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 6: mtp_q6_gemm_kernel<6, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 7: mtp_q6_gemm_kernel<7, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 8: mtp_q6_gemm_kernel<8, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 9: mtp_q6_gemm_kernel<9, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 10: mtp_q6_gemm_kernel<10, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 11: mtp_q6_gemm_kernel<11, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 12: mtp_q6_gemm_kernel<12, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 13: mtp_q6_gemm_kernel<13, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 14: mtp_q6_gemm_kernel<14, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 15: mtp_q6_gemm_kernel<15, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
        case 16: mtp_q6_gemm_kernel<16, OUT><<<grid, 256, 0, stream>>>(x, w6, scale, out, N, K, group_size); break;
    }
}

void mtp_q6_gemm_cuda_force
(
    const half* x, const uint8_t* w6, const half* scale, half* out,
    int m, int N, int K, int group_size, bool use_v2, cudaStream_t stream
)
{
    mtp_q6_gemm_cuda_force_t<half>(x, w6, scale, out, m, N, K, group_size, use_v2, stream);
}
