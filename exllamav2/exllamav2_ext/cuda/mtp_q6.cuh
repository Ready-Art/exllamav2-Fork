#ifndef _MTP_Q6_CUH
#define _MTP_Q6_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// Weight-only Q6 GEMV for the MTP drafter and the Q6 lm_head (Ampere):
// out(m, N) = x(m, K) fp16 @ w6(N, K)^T * scale(N, K/group_size) fp16, m <= 16.
// w6 packs four signed 6-bit weights into 3 bytes (range -31..31), so the
// packed matrix is (N, K*3/4) uint8. group_size % 4 == 0, K % group_size == 0.
void mtp_q6_gemm_cuda
(
    const half* x,
    const uint8_t* w6,
    const half* scale,
    half* out,
    int m,
    int N,
    int K,
    int group_size,
    cudaStream_t stream
);

// fp32-output variant (TP row-parallel partials: no fp16 rounding before allreduce).
void mtp_q6_gemm_cuda_f32
(
    const half* x,
    const uint8_t* w6,
    const half* scale,
    float* out,
    int m,
    int N,
    int K,
    int group_size,
    cudaStream_t stream
);

// Benchmark-only forced dispatch (ignores EXL2_MTP_Q6_V2): use_v2 selects v2 for
// any m=1..16 on eligible shapes, else v1. For same-process A/B benches.
void mtp_q6_gemm_cuda_force
(
    const half* x,
    const uint8_t* w6,
    const half* scale,
    half* out,
    int m,
    int N,
    int K,
    int group_size,
    bool use_v2,
    cudaStream_t stream
);

#endif
