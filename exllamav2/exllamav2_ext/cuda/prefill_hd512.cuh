#ifndef PREFILL_HD512_CUH
#define PREFILL_HD512_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>

// Fused causal GQA prefill attention for head_dim 512 on sm86 (RTX 3090).
// Tiles 16 query rows x 32 keys with wmma 16x16x16 and fp32 online softmax;
// KV tiles staged with cp.async, grid.x = head for GQA L2 reuse, 2 blocks/SM.
// Lower-right causal alignment (kv_len >= q_len), fp16 in/out, no window/softcap.
//
// nsplit > 1 enables flash-decoding split-KV: grid.z partitions the key range and
// a combine pass merges the partials. Required for small q, where one block per
// (q tile, head) would leave most SMs idle. po/pml are the fp32 workspaces:
//   po  (nsplit, num_qo_heads, q_len, 512)   unnormalized partial outputs
//   pml (nsplit, num_qo_heads, q_len, 2)     per-row (max, sum)
// Defaults keep the single-pass call sites unchanged.
void prefill_hd512_cuda
(
    const half* q,          // (q_len, num_qo_heads, 512)
    const half* k,          // (kv_len, num_kv_heads, 512)
    const half* v,          // (kv_len, num_kv_heads, 512)
    half* o,                // (q_len, num_qo_heads, 512)
    int q_len,
    int kv_len,
    int num_qo_heads,
    int num_kv_heads,
    float sm_scale,
    cudaStream_t stream,
    float* po = nullptr,
    float* pml = nullptr,
    int nsplit = 1
);

#endif