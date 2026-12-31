# CUDA extension kernels

## Contents
- [Layout and bindings](#layout-and-bindings)
- [Kernel inventory](#kernel-inventory)
- [Build / rebuild](#build--rebuild)
- [Rules](#rules)

## Layout and bindings

All kernels live in `exllamav2/exllamav2_ext/`:
- `cuda/*.cu` + `*.cuh` — device code.
- `ext_*.cpp` — pybind11 wrappers (one per area); `ext_bindings.cpp` registers
  the module `exllamav2_ext`.
- Python access: `from exllamav2.ext import exllamav2_ext as ext_c`; higher-level
  dispatch wrappers live in the Python modules (e.g. `cache.py` for kvq).

| Binding file | Area |
|--------------|------|
| `ext_cache.cpp` | KV write/quant/dequant/attn (`kvq_attn`, `kvq_quant_new`, `kv_write_paged`, legacy `kv_*`); `kvq_bits_of` derives bits from tensor dtype/width. |
| `ext_gemm.cpp` | EXL2/GPTQ/EXL2.5 GEMM dispatch (`q_gemm`, exl25 variants). |
| `ext_qmatrix.cpp` / `ext_qmlp.cpp` | Quantized matrix / fused MLP. |
| `ext_verify.cpp` | int8 FA2/HMMA verify, `verify_hd512` (dormant). |
| `ext_prefill.cpp` | Prefill attention helpers. |
| `ext_norm.cpp` / `ext_rope.cpp` / `ext_element.cpp` | RMS/head norms, RoPE, elementwise. |
| `ext_gdn.cpp` | GDN delta-scan. |
| `ext_tp.cpp` / `ext_p2p.cpp` | TP collectives / P2P kernels. |
| `ext_sampling.cpp` | Sampler fast paths (`sample_probs`, DRY pre-transforms). |
| `ext_hadamard.cpp` / `ext_quant.cpp` | Hadamard transform, quantization (conversion). |
| `ext_ngram.cpp` / `ext_stloader.cpp` | n-gram lookup, safetensors loading. |

## Kernel inventory

| Kernel file(s) | What it does |
|----------------|--------------|
| `kvq.cu` | Generic per-side-precision KV: `kvq_quant_new/chunk` (write, row-linear OR paged via `page_table`), `kvq_dequant`, `kvq_attn_kernel` (warp-per-(head-row,split), decode AND verify causal frontiers, bits 4/6/8/16 × hd 64/128/256/512, SWA `window` clamp), `kvq_attn_gqa_kernel` (smem-tiled GQA decode: KV tile loaded once per (kv-head,split), shared by G∈{2,4,8} query warps; BITS 4/6/8/16). Partials merged by `int8_merge_cuda` (exact LSE merge). fp16 = unit scale, no scale tensors. |
| `kv_write.cu`, `kv_paged.cuh` | fp16 KV write (row / paged arena), `kv_paged_key` logical→physical. |
| `int8_decode.cu`, `int8_attn_fast.cu` | Legacy symmetric-int8 decode/verify (byte-identical path kept for int8/int8). |
| `int8_fa2.cu`, `int8_hmma.cu` | Tensor-core int8 verify (FA2-style pipelined / HD-split HMMA), NQ=(nq/nkv)*q_len ∈ {16,32(,48 hd128)}; query-row padding reaches compiled NQ. |
| `verify_hd512.cu` | Experimental wmma split-KV hd512 verify — DORMANT (measured slower than live paged fa2; `EXL2_VERIFY_HD512_SPLIT`). |
| `exl25_gemm*.cu`, `exl25_transform.cuh` | EXL2.5 dequant-GEMM (row cap m8, tensor-core dot m≥16), HAD/AWQ transforms. |
| `q_gemm*`, `q_matrix.cu`, `q_mlp.cu` | EXL2/GPTQ GEMM (row cap 4), fused MLP activations. |
| `gdn_scan.cu` | Fused GatedDeltaNet delta scan (graph-capturable). |
| `rope.cu`, `rms_norm.cu`, `head_norm.cu`, `layer_norm.cu`, `softcap.cu`, `h_add.cu`, `h_gemm.cu` | RoPE (batched, device positions), norms, softcap, fp16 residual add / head GEMV. |
| `tp.cu`, `graph.cu`, `util.cu` | Collective kernels, graph helpers (barrier), misc (count_match etc.). |
| `quantize.cu`, `quant/` | Conversion-time quantization kernels. |

## Build / rebuild

```sh
# from the repo root, on the GPU rig (nvcc on PATH; ccache recommended)
export PATH=/usr/local/cuda/bin:$PATH
TORCH_CUDA_ARCH_LIST="8.6" MAX_JOBS=16 python setup.py build_ext --inplace
# or full editable reinstall:
TORCH_CUDA_ARCH_LIST="8.6" MAX_JOBS=16 pip install -e . --no-build-isolation
```

- Target **sm86** (`-gencode=arch=compute_86,code=sm_86`); a minor nvcc/torch
  CUDA version mismatch is a warning, not an error.
- Incremental builds recompile only changed `.cu` (ccache + ninja-style deps).
- **A running server keeps the OLD .so mapped.** Replacing the file on disk is
  safe via rename; an in-place truncate of a mapped .so can crash the process.
  Prefer building while no server runs, or build to `build/lib` and rename.
- Python-only changes need NO rebuild — but DO need a server restart to load.
- Verify a rebuild: import `exllamav2_ext`, check the new symbol exists, run the
  matching parity test (`tests/test_flashinfer_parity.py`, kvq tests in `mtp/`).

## Rules

- **No Triton / trellis** (hard maintainer rule). CUDA C++ or established libs.
- Graph-capturable kernels: device-side lengths/positions/page tables, fixed
  grid (static in cache depth), persistent output buffers. No `.item()`, no
  host indexing, no dynamic allocation inside a captured region.
- New bit-width/head-dim instantiations: extend the dispatch switch AND check
  smem/occupancy (`__launch_bounds__`, tile sizes) — the GQA tile budget is
  16 KB K+V per buffer pair.
- Keep the legacy symmetric-int8 path byte-identical; new precisions go through
  kvq. Numerics: fp32 accumulate, exp2 online softmax, exact LSE merge; causal
  masks must bound keys by the split's `kv_end` (double-count bug class).

## Tasks touching these files

| Task | Start at |
|------|----------|
| New KV precision / kernel | kvq.cu dispatch + ext_cache.cpp + cache.py wrappers |
| Attention bandwidth work | kvq_attn split heuristic (Python side) + kernel occupancy |
| GEMM perf | exl25_gemm / q_gemm row caps + autotune envelope |
| Rebuild failure | build log, nvcc PATH, arch list, torch/CUDA mismatch |
