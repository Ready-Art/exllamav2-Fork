#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "config.h"
#include "ext_gdn.h"
#include "cuda/gdn_scan.cuh"
#include "cpp/util.h"

// Fused recurrent gated-delta scan. q/k raw fp16 (B,T,H,DK), v fp16 (B,T,H,DV),
// g fp32 / beta fp16 (B,T,H), state fp32 (B,H,DK,DV) advanced in place,
// out fp32 (B,T,H,DV). All tensors contiguous, same CUDA device.

void gdn_recurrent_scan
(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor g,
    torch::Tensor beta,
    torch::Tensor state,
    torch::Tensor out,
    torch::Tensor row_map
)
{
    TORCH_CHECK_DTYPE(q, kHalf);
    TORCH_CHECK_DTYPE(k, kHalf);
    TORCH_CHECK_DTYPE(v, kHalf);
    TORCH_CHECK_DTYPE(g, kFloat);
    TORCH_CHECK_DTYPE(beta, kHalf);
    TORCH_CHECK_DTYPE(state, kFloat);
    TORCH_CHECK_DTYPE(out, kFloat);

    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "q/k/v must be (B,T,H,D)");
    TORCH_CHECK(g.dim() == 3 && beta.dim() == 3, "g/beta must be (B,T,H)");
    TORCH_CHECK(state.dim() == 4 && out.dim() == 4, "state (B,H,DK,DV), out (B,T,H,DV)");

    int B = q.size(0), T = q.size(1), H = q.size(2), DK = q.size(3);
    int DV = v.size(3);
    TORCH_CHECK(k.sizes() == q.sizes(), "k shape mismatch");
    TORCH_CHECK(v.size(0) == B && v.size(1) == T && v.size(2) == H, "v shape mismatch");
    TORCH_CHECK(g.size(0) == B && g.size(1) == T && g.size(2) == H, "g shape mismatch");
    TORCH_CHECK(beta.sizes() == g.sizes(), "beta shape mismatch");
    TORCH_CHECK(state.size(1) == H && state.size(2) == DK && state.size(3) == DV,
                "state shape mismatch");
    TORCH_CHECK(state.size(0) >= B, "state rows < batch");
    bool has_rmap = !row_map.device().is_meta();
    if (has_rmap) {
        TORCH_CHECK_DTYPE(row_map, kLong);
        TORCH_CHECK(row_map.dim() == 1 && row_map.size(0) == B && row_map.is_contiguous(),
                    "row_map must be (B,) int64 contiguous");
    }
    TORCH_CHECK(out.sizes() == v.sizes(), "out shape mismatch");
    TORCH_CHECK(DK == 128, "gdn_recurrent_scan: only DK=128 instantiated (got ", DK, ")");
    TORCH_CHECK(DV >= DK && DV <= 1024 && DV % 32 == 0, "gdn_recurrent_scan: bad DV ", DV);
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
                g.is_contiguous() && beta.is_contiguous() && state.is_contiguous() && out.is_contiguous(),
                "gdn_recurrent_scan: tensors must be contiguous");

    const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    gdn_recurrent_scan_cuda
    (
        stream,
        (const half*) q.data_ptr(),
        (const half*) k.data_ptr(),
        (const half*) v.data_ptr(),
        (const float*) g.data_ptr(),
        (const half*) beta.data_ptr(),
        (float*) state.data_ptr(),
        (float*) out.data_ptr(),
        has_rmap ? (const int64_t*) row_map.data_ptr() : nullptr,
        B, T, H, DK, DV
    );
}
