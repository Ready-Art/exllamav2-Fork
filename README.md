# ReadyArt ExLlamaV2

A performance-focused fork of [ExLlamaV2](https://github.com/turboderp/exllamav2) for
**multi-GPU consumer rigs** — tensor parallelism, speculative decoding, and the **EXL2.5**
quantization format, tuned for Ampere (RTX 3090 / sm86).

One model sharded across several GPUs instead of squeezed onto one: single-process TP for
simplicity, or a **multiprocess backend (MP)** with one worker per GPU, whole-step **CUDA
graphs**, and a custom in-graph **PCIe P2P collective kernel** that replaces NCCL for the small
decode/verify collectives on no-NVLink rigs. **Speculative decoding** ships three ways — MTP
(multi-token prediction) with the Gemma-4 assistant or a checkpoint's built-in draft head,
**DFlash/DFlash2** block-diffusion drafting, and **EAGLE** — all riding the same verify/accept
protocol, so every emitted token comes from the target's verified distribution. The **EXL2.5**
format adds a branchless fast-path GEMM plus Hadamard/AWQ quality upgrades at the same bpw;
plain EXL2 and GPTQ models run unchanged. Long context is served by sliding-window ring caches,
per-side **fp16/int8/q6/int4 KV**, a vLLM-style unified paged KV pool, and prompt-cache tiers
that offload idle conversations to host RAM and NVMe.

Run it as an OpenAI-compatible server with
**[ReadyArt/tabbyAPI-Fork](https://github.com/Ready-Art/tabbyAPI-Fork)** (branch `ReadyArt`) —
it adds the scheduler, prompt-cache serving, reasoning/tool-call handling, and the `/chat` web
frontend on top of this engine.

**Model support** (details and per-model setup: [Model support](docs/model-support.md)):

| Model | Status | Speculative decoding |
|---|---|---|
| **Gemma-4-31B-IT** | **Fully supported** | MTP assistant drafter |
| **Muse-Glimmer-1.5-30B** | **Fully supported** | DFlash2 assistant drafter |
| **Mistral-Medium-3.5-128B** | **Fully supported** | EAGLE |
| Qwen3.8-27B | Working and coherent — **not fast** | Built-in MTP (batch 1–4) |
| Everything else (Flash-Next, Gemma-4-26B-A4B, NemoChonk, …) | Experimental — not finished | varies |

Built and tested on **RTX 3090 (sm86)**; other GPUs may work but are untested. This is a
rolling-release project: expect rough edges and APIs that may change. Licensed under the same
**MIT** license as upstream — all original credit to
[turboderp](https://github.com/turboderp) and contributors.

---

## 🚀 Quick Start

1. **Install** — Python 3.12 + CUDA torch, then build the fork's CUDA extension for your GPU:
   ```sh
   uv venv venv --python 3.12 && source venv/bin/activate
   uv pip install torch==2.15.0+cu132 --index-url https://download.pytorch.org/whl/cu132
   git clone https://github.com/Ready-Art/exllamav2-Fork && cd exllamav2-Fork
   uv pip install -r requirements.txt
   TORCH_CUDA_ARCH_LIST="8.6" uv pip install . --no-build-isolation   # 8.6 = RTX 3090
   ```
2. **Kernels** — FlashInfer (hard requirement on Linux) + Flash-Attention 2:
   `uv pip install "flashinfer-python>=0.7.4" && flashinfer download-kernels`, then the matching
   flash-attn wheel. Full commands and Windows: [Installation](docs/installation.md).
3. **Get a model** — e.g.
   [ReadyArt/Gemma-4-31B-IT-EXL2-6.0BPW-HB16](https://huggingface.co/ReadyArt/Gemma-4-31B-IT-EXL2-6.0BPW-HB16)
   plus its [MTP drafter](https://huggingface.co/google/gemma-4-31B-it-assistant), or convert
   your own: [Conversion](docs/conversion.md).
4. **Run** — `python test_inference.py -m <model> -p "Once upon a time," --gpu_split auto`
   for a multi-GPU sanity check.
5. **Serve** — install [tabbyAPI-Fork](https://github.com/Ready-Art/tabbyAPI-Fork) and point any
   OpenAI-compatible client at it: [Server](docs/server.md).

---

## 📚 Documentation Map

The README is a master index: each topic lives in its own file under [`docs/`](docs/), so you
can read only the page you need.

### Getting started

| Page | What it covers |
|---|---|
| [Installation](docs/installation.md) | Linux + Windows install, tested stack, kernel wheels, first run |
| [Model support](docs/model-support.md) | Support matrix, per-model setup, drafter pairing, GPU-count limits |
| [Multi-GPU inference](docs/multi-gpu.md) | SP/MP APIs, HB16 head rule, GPU counts, VRAM notes |

### Quantization

| Page | What it covers |
|---|---|
| [EXL2.5 format](docs/exl25-format.md) | The one rule, Hadamard/AWQ, HB16, conversion flags |
| [Conversion](docs/conversion.md) | convert.py, multi-GPU quantization, two-pass for very large models |
| [KV & weight quantization](docs/kv-and-quantization.md) | Per-side KV precision, SWA rings, head/drafter weights, MoE offload, paged pool |

### Serving features

| Page | What it covers |
|---|---|
| [Drafting](docs/drafting.md) | MTP protocol, assistant/built-in drafters, DFlash, EAGLE, sparse head |
| [Prompt cache](docs/prompt-cache.md) | Multi-batch, reuse/cloning, RAM + disk + V2 split tiers |
| [Features](docs/features.md) | Priority scheduler, LoRA on TP, reasoning budget, ban filters, engram |
| [Server](docs/server.md) | tabbyAPI-Fork integration, recommended launch |

### Reference

| Page | What it covers |
|---|---|
| [Environment variables](docs/environment-variables.md) | Complete `EXL2_*` reference with defaults |
| [Architecture](docs/architecture.md) | Engine layers, CUDA-graph and FlashInfer contracts, P2P |
| [License & credits](docs/license-and-credits.md) | MIT, upstream attribution |

Upstream ExLlamaV2 docs are retained in [`doc/`](doc/) — [convert.md](doc/convert.md) (all
converter arguments) and [dynamic.md](doc/dynamic.md) (dynamic generator) — plus
[examples/](examples/).

---

## 🏗 At a Glance

```
tabbyAPI-Fork (serving)                    this repo (engine)
  scheduler / prompt cache  ───────────>   TPProcessGroup (MP: one worker per GPU)
                                             │
                                           ExLlamaV2 ── attention / MLP / MoE / GDN modules
                                             │
                                           TPGraphManager ── whole-step CUDA graphs
                                             │                ├─ FlashInfer / FA2 attention
                                           exllamav2_ext      ├─ kvq split-KV KV kernels
                                           (CUDA C++)         ├─ EXL2.5 fast-path GEMM
                                                              └─ PCIe P2P collectives
```

The primary, optimized path is **MP + CUDA graphs + MTP**. Single-process TP, the `native`
paged backend and non-MTP decoding are functional but secondary. Details:
[Architecture](docs/architecture.md).

---

## 🧑‍💻 Contributing

- **Developers / LLM agents:** read [`AGENTS.md`](AGENTS.md) and the topic files under
  [`docs/agents/`](docs/agents/) — the code map, dispatch ladders, and graph contracts.
- **Tests:** CPU plumbing tests in `tests/` (`python -B tests/test_kv_pool.py`); GPU harnesses
  in `mtp/` — see [docs/agents/tests-and-harnesses.md](docs/agents/tests-and-harnesses.md).
- **Issues / PRs:** [issues](https://github.com/Ready-Art/exllamav2-Fork/issues) and
  [PRs](https://github.com/Ready-Art/exllamav2-Fork/pulls) against the `ReadyArt` branch. For
  perf reports include your hardware/topology and the numbers you measured.

---

## 📜 License

MIT, as upstream ExLlamaV2 — see [LICENSE](LICENSE) and
[License & credits](docs/license-and-credits.md). This fork is not affiliated with the original
ExLlamaV2 authors; all original credit belongs to them.
