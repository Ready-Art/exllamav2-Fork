# OpenAI-compatible server (tabbyAPI)

**[ReadyArt/tabbyAPI-Fork](https://github.com/Ready-Art/tabbyAPI-Fork)** (branch `ReadyArt`)
integrates this engine into [TabbyAPI](https://github.com/theroyallab/tabbyAPI), so supported
models run behind an OpenAI-compatible API with:

- `tensor_parallel_backend: sp` (single-process TP) or `mp` (one worker per GPU),
- speculative decoding via `draft_model.draft_mode: mtp | dflash | eagle` (full sampler on
  both SP and MP),
- TP CUDA graphs (`tp_graphs`) and FlashInfer controls,
- **thinking** (thought-channel `reasoning_content`) and **tool calls** per model family
  (`gemma4`, `muse`, `mistral`, …), plus `reasoning_effort` on chat completions,
- **structured output** (grammar / JSON schema) on the MP + MTP speculative path,
- per-side / per-layer-class **KV precision**, weight-only head/drafter quantization, LoRA,
- the serving features in this doc set: [multi-batch & prompt cache](prompt-cache.md),
  [priority scheduler, reasoning budget, ban filters](features.md),
- a built-in public landing page with live stats and key registration, the `/chat` web
  frontend, and opt-in **BeaverNet** community-compute sharing (one outgoing WebSocket, no
  open port).

## Recommended launch

```bash
NCCL_P2P_LEVEL=PXB EXL2_MTP_DRAFT_GRAPH=1 python main.py   # in tabbyAPI-Fork
```

with this starting config (Gemma-4-31B + MTP assistant on 4× 24 GB GPUs):

```yaml
model:
  model_name: Gemma-4-31B-IT-EXL25-6U-HAD-AWQ-HB16
  backend: exllamav2
  tensor_parallel: true
  tensor_parallel_backend: mp
  gpu_split: [22, 22, 22, 22]
  cache_size: 32768
  chunk_size: 2048
  tp_graphs: true
  max_batch_size: 1
draft_model:
  draft_mode: mtp
  draft_model_name: gemma-4-31B-it-assistant
  draft_num_tokens: 3
  mtp_draft_graph: true
```

`NCCL_P2P_LEVEL=PXB` enables PCIe peer-to-peer across a PCI switch — **the right value depends
on your topology** (`PXB`/`PHB`/`SYS`/`NODE`; not needed on NVLink). The fork's P2P kernel
probes peer access and falls back to NCCL automatically; machines without P2P can force
`EXL2_TP_P2P=0` (pure NCCL) and everything still works, at lower throughput.

Then point any OpenAI-compatible client at `http://localhost:5000/v1`. Thinking is controlled
per request via `chat_template_kwargs: {"enable_thinking": true}` or `reasoning_effort`.

Full installation, configuration and usage:
[tabbyAPI-Fork docs](https://github.com/Ready-Art/tabbyAPI-Fork/blob/ReadyArt/docs/installation.md).

## Related

[Installation](installation.md) · [Model support](model-support.md) ·
[Drafting](drafting.md) · [Prompt cache](prompt-cache.md)
