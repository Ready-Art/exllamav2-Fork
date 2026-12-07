#include "mtp_q6.cuh"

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
