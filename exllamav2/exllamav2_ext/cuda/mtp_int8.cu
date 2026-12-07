#include "mtp_int8.cuh"

// Weight-only INT8 GEMV: out(m, N) = x(m, K) fp16 @ w8(N, K)^T * scale(N) fp16.
// One WARP per output row (8 rows per 256-thread CTA): lanes stripe K with char4
// loads, fp32 accumulate, shfl reduction (no shared memory / block syncs). The
// weight matrix streams exactly once; x (a few KB) stays L2-resident across rows
// and activation rows. Bandwidth-bound by design (drafter m=1..B GEMVs).

template <int M, typename OUT>
__global__ void __launch_bounds__(256)
mtp_int8_gemm_kernel
(
    const half* __restrict__ x,
    const int8_t* __restrict__ w8,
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

    // Per-group symmetric INT8: scale is (N, K/group_size). group_size==K reduces to
    // the original per-output-row scheme (scale (N,1)). Finer groups keep outlier-
    // dominated weight rows accurate (per-row INT8 was too coarse for the EAGLE
    // attention/FFN weights -> collapsed drafts on real activation magnitudes).
    // Requires group_size % 4 == 0 and K % group_size == 0 (char4 loads stay aligned).
    const int8_t* wrow = w8 + (long)n * K;
    const int ng = K / group_size;
    float total[M];
    #pragma unroll
    for (int m = 0; m < M; m++) total[m] = 0.0f;

    for (int g = 0; g < ng; g++)
    {
        float acc[M];
        #pragma unroll
        for (int m = 0; m < M; m++) acc[m] = 0.0f;
        const int k0 = g * group_size;
        const int k1 = k0 + group_size;
        for (int k = k0 + lane * 4; k < k1; k += 128)
        {
            const int wv = *(const int*)(wrow + k);
            const float w0 = (float)(int8_t)(wv & 0xff);
            const float w1 = (float)(int8_t)((wv >> 8) & 0xff);
            const float w2 = (float)(int8_t)((wv >> 16) & 0xff);
            const float w3 = (float)(int8_t)((wv >> 24) & 0xff);
            #pragma unroll
            for (int m = 0; m < M; m++)
            {
                const half* xr = x + (long)m * K + k;
                acc[m] = fmaf(__half2float(xr[0]), w0, acc[m]);
                acc[m] = fmaf(__half2float(xr[1]), w1, acc[m]);
                acc[m] = fmaf(__half2float(xr[2]), w2, acc[m]);
                acc[m] = fmaf(__half2float(xr[3]), w3, acc[m]);
            }
        }
        const float gs = __half2float(scale[(long)n * ng + g]);
        #pragma unroll
        for (int m = 0; m < M; m++)
        {
            float s = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                s += __shfl_xor_sync(0xffffffffu, s, off);
            total[m] += s * gs;
        }
    }

    #pragma unroll
    for (int m = 0; m < M; m++)
        if (lane == 0)
        {
            if constexpr (sizeof(OUT) == 4) out[(long)m * N + n] = total[m];
            else out[(long)m * N + n] = __float2half(total[m]);
        }
}

template <typename OUT>
void mtp_int8_gemm_cuda_t
(
    const half* x,
    const int8_t* w8,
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
        case 1: mtp_int8_gemm_kernel<1, OUT><<<grid, 256, 0, stream>>>(x, w8, scale, out, N, K, group_size); break;
        case 2: mtp_int8_gemm_kernel<2, OUT><<<grid, 256, 0, stream>>>(x, w8, scale, out, N, K, group_size); break;
        case 3: mtp_int8_gemm_kernel<3, OUT><<<grid, 256, 0, stream>>>(x, w8, scale, out, N, K, group_size); break;
        case 4: mtp_int8_gemm_kernel<4, OUT><<<grid, 256, 0, stream>>>(x, w8, scale, out, N, K, group_size); break;
        case 5: mtp_int8_gemm_kernel<5, OUT><<<grid, 256, 0, stream>>>(x, w8, scale, out, N, K, group_size); break;
        case 6: mtp_int8_gemm_kernel<6, OUT><<<grid, 256, 0, stream>>>(x, w8, scale, out, N, K, group_size); break;
        case 7: mtp_int8_gemm_kernel<7, OUT><<<grid, 256, 0, stream>>>(x, w8, scale, out, N, K, group_size); break;
        case 8: mtp_int8_gemm_kernel<8, OUT><<<grid, 256, 0, stream>>>(x, w8, scale, out, N, K, group_size); break;
        case 9: mtp_int8_gemm_kernel<9, OUT><<<grid, 256, 0, stream>>>(x, w8, scale, out, N, K, group_size); break;
        case 10: mtp_int8_gemm_kernel<10, OUT><<<grid, 256, 0, stream>>>(x, w8, scale, out, N, K, group_size); break;
        case 11: mtp_int8_gemm_kernel<11, OUT><<<grid, 256, 0, stream>>>(x, w8, scale, out, N, K, group_size); break;
        case 12: mtp_int8_gemm_kernel<12, OUT><<<grid, 256, 0, stream>>>(x, w8, scale, out, N, K, group_size); break;
        case 13: mtp_int8_gemm_kernel<13, OUT><<<grid, 256, 0, stream>>>(x, w8, scale, out, N, K, group_size); break;
        case 14: mtp_int8_gemm_kernel<14, OUT><<<grid, 256, 0, stream>>>(x, w8, scale, out, N, K, group_size); break;
        case 15: mtp_int8_gemm_kernel<15, OUT><<<grid, 256, 0, stream>>>(x, w8, scale, out, N, K, group_size); break;
        case 16: mtp_int8_gemm_kernel<16, OUT><<<grid, 256, 0, stream>>>(x, w8, scale, out, N, K, group_size); break;
        default: break;
    }
}

template void mtp_int8_gemm_cuda_t<half>(const half*, const int8_t*, const half*, half*, int, int, int, int, cudaStream_t);
template void mtp_int8_gemm_cuda_t<float>(const half*, const int8_t*, const half*, float*, int, int, int, int, cudaStream_t);

void mtp_int8_gemm_cuda
(
    const half* x, const int8_t* w8, const half* scale, half* out,
    int m, int N, int K, int group_size, cudaStream_t stream
)
{
    mtp_int8_gemm_cuda_t<half>(x, w8, scale, out, m, N, K, group_size, stream);
}

// fp32-output variant: TP row-parallel partials must NOT round to fp16 before the
// cross-rank allreduce (the full GEMM accumulates fp32 over the whole K and rounds
// once; per-partial fp16 rounding drifts the chaotic EAGLE free-run recurrence).
void mtp_int8_gemm_cuda_f32
(
    const half* x, const int8_t* w8, const half* scale, float* out,
    int m, int N, int K, int group_size, cudaStream_t stream
)
{
    mtp_int8_gemm_cuda_t<float>(x, w8, scale, out, m, N, K, group_size, stream);
}
