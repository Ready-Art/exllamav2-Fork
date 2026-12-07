#ifndef _MTP_INT4_CUH
#define _MTP_INT4_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// Weight-only INT4 GEMV for the MTP drafter and the INT4 lm_head (Ampere):
// out(m, N) = x(m, K) fp16 @ w4(N, K)^T * scale(N, K/group_size) fp16, m <= 16.
// w4 packs two signed 4-bit weights per byte (low nibble = even k), so the
// packed matrix is (N, K/2) uint8.
void mtp_int4_gemm_cuda
(
    const half* x,
    const uint8_t* w4,
    const half* scale,
    half* out,
    int m,
    int N,
    int K,
    int group_size,
    cudaStream_t stream
);

// fp32-output variant (TP row-parallel partials: no fp16 rounding before allreduce).
void mtp_int4_gemm_cuda_f32
(
    const half* x,
    const uint8_t* w4,
    const half* scale,
    float* out,
    int m,
    int N,
    int K,
    int group_size,
    cudaStream_t stream
);

#endif
