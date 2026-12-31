# AGENTS.md — Codebase cheat sheet (hub)

This is the **entry point** for agents working on the ReadyArt ExLlamaV2 fork
(EXL2.5 inference engine). It stays short on purpose: universal rules + a map.
The per-area reference lives in small topic files under `docs/agents/` — open
only the one that matches your task.

## How to use this doc set

1. Read this file first.
2. Know the task but not the files? Open [`docs/agents/task-index.md`](docs/agents/task-index.md).
3. Open the ONE topic file that matches what you are editing.
4. Only open a second topic file when a change genuinely spans two areas.
5. End-user feature docs live in `README.md` (env-flag table, perf recipes) and
   `doc/` (upstream conversion/dynamic docs). This set is for CHANGING code.

## What this fork is

A serving-focused fork of ExLlamaV2, targeting **sm86 (RTX 3090) multi-GPU**:

- **EXL2.5** quant format (HAD/AWQ/RTN lanes) alongside EXL2/GPTQ.
- **Tensor parallel** two ways: single-process SP (`load_tp`) and multi-process
  **MP** (`TPProcessGroup`, one worker process per GPU) — MP is the serving path.
- **Speculative decoding**: built-in MTP heads, the Gemma-4 assistant
  cross-attention drafter, DFlash block-diffusion, EAGLE.
- **CUDA graphs** for decode/verify/draft windows, PCIe **P2P** collectives,
  FlashInfer/FA2 attention, custom CUDA attention/GEMM kernels.
- **KV cache**: fp16/int8/q6/int4 per side, SWA rings, unified **paged pool**,
  prompt-cache offload/restore.

```
tabbyAPI-Fork (serving)                      this repo (engine)
  ExLlamaV2ForkGeneratorAsync  ──────────>   TPProcessGroup (tp_mp.py)
   scheduler / prompt cache                    master + per-GPU workers
                                                 │
                              ExLlamaV2 (model.py) ── modules (attn/mlp/moe/…)
                                                 │
                              TPGraphManager (tp_graph.py) ── CUDA graphs
                                                 │
                              exllamav2_ext (CUDA C++ kernels)
```

## Universal rules (apply to every change)

- **No Triton, no trellis.** Custom kernels are CUDA C++ in
  `exllamav2/exllamav2_ext/` (built for sm86) or established libraries
  (FlashInfer, FA2, cuDNN, cuBLAS). This is a hard maintainer rule.
- **CUDA-graph buffer contract (BUG 110/121):** every tensor a captured graph
  touches is either process-lifetime-held (persistent dict on `tp_context` /
  `self`) or allocated *inside* capture (graph-private pool). A fresh
  `torch.empty` per call that is freed after capture gets its address recycled
  and the replayed graph sprays over live tensors → degeneration. Persistent
  **output** buffers too, not just inputs.
- **FlashInfer graph contract (BUG 103/125):** wrappers use
  `use_cuda_graph=True` + fixed metadata buffers, re-planned OUTSIDE the graph
  every replay. The decode wrapper pins `num_splits=1` (dynamic split-KV grids
  go stale on replay). fp16 long-context decode/verify therefore routes through
  the kvq split-KV kernels instead (`EXL2_KV_FP16_KVQ`, default on).
- **Don't change feature defaults or gates** beyond the requested fix. Kill
  switches are env vars (`EXL2_*`); the maintainer owns experiment state.
- **Root-cause before patching.** Read the dispatch ladder and the graph
  contract first; batch fixes, then one short verification. Perf judgments are
  same-session A/B, never vs historical numbers.
- **Quantized KV data carries its own precision** (dtype + packed width + scale
  rank). Clone/offload/IPC/gather paths need no mode flag — audit every consumer
  of a storage representation when you change it (master AND worker sides).
- **Python-only changes need a server restart to load; kernel changes need a
  rebuild** (`TORCH_CUDA_ARCH_LIST="8.6"`). See
  [`docs/agents/kernels.md`](docs/agents/kernels.md).

## Topic files

| Topic file | Read it when |
|------------|--------------|
| [`task-index.md`](docs/agents/task-index.md) | you know WHAT to change and need the files. |
| [`model-and-tp.md`](docs/agents/model-and-tp.md) | touching `model.py`, `tensor_p.py`, `tp_mp.py`, `tp_graph.py`, `p2p_comm.py` — TP load, MP worker protocol, CUDA graphs, collectives, FI plans. |
| [`attention-and-kv.md`](docs/agents/attention-and-kv.md) | touching `attn.py`, `cache.py`, `kv_pool.py`, `attn_backend.py` — attention dispatch, KV precision, SWA rings, paged pool, prompt-cache storage. |
| [`kernels.md`](docs/agents/kernels.md) | touching anything under `exllamav2_ext/` or rebuilding the extension. |
| [`drafters.md`](docs/agents/drafters.md) | touching `mtp_*.py`, `dflash_drafter.py`, `eagle_drafter.py`, `sparse_head.py` — speculative decoding, verify/accept, draft graphs. |
| [`models-and-loras.md`](docs/agents/models-and-loras.md) | touching `architecture.py`, `config.py`, per-arch modules (`nemochonk.py`, `qwen4_exp.py`, `gdn.py`, MoE), `linear.py`, `lora.py`, `vlm/`. |
| [`quant-and-convert.md`](docs/agents/quant-and-convert.md) | touching `convert.py`, `conversion/`, `hadamard/`, EXL2.5 format, measurement/compile. |
| [`generator-and-sampling.md`](docs/agents/generator-and-sampling.md) | touching `generator/` — streaming/dynamic generators, sampler, DRY/thought gates, ban/slop filters. |
| [`tests-and-harnesses.md`](docs/agents/tests-and-harnesses.md) | you need to verify a change — which test/harness covers what, CPU vs GPU. |

## Setup, build, test (quick reference)

```sh
# editable install + extension (sm86 rig; nvcc on PATH)
TORCH_CUDA_ARCH_LIST="8.6" MAX_JOBS=16 pip install -e . --no-build-isolation
# extension only (ccache makes incremental builds fast)
TORCH_CUDA_ARCH_LIST="8.6" MAX_JOBS=16 python setup.py build_ext --inplace
# CPU-only plumbing tests (no GPU needed)
python -B tests/test_kv_pool.py
# GPU harnesses live in mtp/ (see tests-and-harnesses.md)
```

Stack: Python 3.12, torch cu13x, FlashInfer ≥ 0.7.4, FA2, transformers 5.x.
The maintainer's rig is 4× RTX 3090; GPUs are serialized — check they are free
before launching anything, and never kill a server the maintainer is running.

## Boundaries

- The maintainer's `config.yml` (tabbyAPI side) is **never committed** and never
  modified by agents; tests use it exactly as-is.
- No secrets, keys, tokens, or internal hostnames in tracked files.
- Public repo: `Ready-Art/exllamav2-Fork`, branch **`ReadyArt`**. Push only on
  the maintainer's confirmation or an explicit push order.
- `mtp/` contains experimental harnesses and local-only probes; some files are
  intentionally untracked. Stage files by name, never `git add -A`.

## Maintaining this doc set

When a change touches a module, update the topic file that owns it (and only
that file). Add a row to `task-index.md` when a new kind of task becomes
possible. Keep this hub under ~10,000 characters and topic files under ~24,000;
split along module lines rather than appending prose. Do not re-merge into one
big document — this layout exists to avoid that.
