#ifndef _gdn_scan_cuh
#define _gdn_scan_cuh

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// Fused recurrent gated-delta scan (Qwen3.5 / Qwen3.8 GDN). One block per
// (batch, value-head); the dk x dv fp32 state column lives in registers for
// the whole token loop, so state touches global memory only once in / once out.
// q/k are RAW fp16 (the kernel l2-normalizes, q pre-scaled by dk^-0.5).
// Replaces the per-token torch op chain (~10 launches/token/layer).

void gdn_recurrent_scan_cuda
(
    cudaStream_t stream,
    const half* q,          // (B, T, H, DK)
    const half* k,          // (B, T, H, DK)
    const half* v,          // (B, T, H, DV)
    const float* g,         // (B, T, H)
    const half* beta,       // (B, T, H)
    float* state,           // (rows, H, DK, DV) in/out
    float* out,             // (B, T, H, DV)
    const int64_t* row_map, // (B,) batch row -> state row, or NULL
    int B, int T, int H, int DK, int DV
);

#endif
