# Architecture

A high-level map of the engine. For the file-level code map, dispatch ladders and invariants,
see [`AGENTS.md`](../AGENTS.md) and [`docs/agents/`](../docs/agents/).

## Layers

```
generator / serving glue (tabbyAPI-Fork or exllamav2.generator)
        │
TPProcessGroup (MP)  ── one worker process per GPU, pipe command protocol
        │               master = rank 0; NCCL/P2P collectives in lockstep
ExLlamaV2 (model.py) ── module list: attention / MLP / MoE / GDN / norms / head
        │
TPGraphManager ──────── whole-step CUDA graphs per (batch, q_len, state) family
        │
exllamav2_ext ───────── CUDA C++ kernels: attention (FlashInfer/FA2/kvq/int8),
                        EXL2.5/EXL2 GEMM, RoPE/norms, GDN scan, P2P collectives
```

- **SP vs MP.** Single-process TP (`load_tp`) is the simple path; MP (`TPProcessGroup`) gives
  each GPU its own process so dispatch overlaps across devices — the primary serving path.
- **Sharding.** Attention shards by KV-head groups (each rank owns its KV heads + Q shard);
  MLP/MoE projections are column/row-parallel with reduce-scatter/all-reduce; the lm_head and
  embedding are vocab-parallel. Sequence-parallel prefill shards the residual; decode keeps a
  full-width residual by default.
- **Collectives.** Small decode/verify all-gathers/all-reduces run on a custom **PCIe P2P
  kernel** (spin rendezvous, deferred acks for graphed ops); prefill stat collectives use NCCL.
  No P2P hardware → `EXL2_TP_P2P=0` pure NCCL, fully supported.

## CUDA-graph contracts

Whole-step graphs bake buffer addresses, so:

- every tensor a graph touches is process-lifetime-held or allocated inside capture
  (graph-private pool) — never a fresh per-call allocation freed afterwards;
- positions, KV lengths, row maps and page tables live in **device buffers** refreshed before
  every replay (host values would freeze into the graph);
- FlashInfer wrappers use fixed metadata buffers and are **re-planned outside the graph** each
  step; the decode wrapper pins `num_splits=1` for grid stability — fp16 long-context
  decode/verify therefore uses the kvq split-KV kernels instead (`EXL2_KV_FP16_KVQ`);
- graphs are invalidated/recaptured when the KV envelope is exceeded or the layout changes
  (LoRA, precision, batch size).

Data-dependent host work (MoE routing with offload, paged-hybrid page gathers, hyper-connection
mixes) cannot be captured — those configurations run eager by design.

## KV cache families

| Cache | Use |
|---|---|
| `ExLlamaV2Cache_SWA` | MP base for attention models: per-layer geometry, SWA rings + full buffers, fp16/int8/q6/int4 primary storage |
| `ExLlamaV2Cache_Hybrid` | GDN backbones (Qwen3.5/3.8): recurrent state + attention KV, verify staging + rewind |
| `ExLlamaV2Cache_Qwen4Exp` / `_Nemo` | hyper-connections/PLE and DSA/GDP variants |
| `ExLlamaV2Cache_TP` | single-process SP: one base cache per device |
| `ExLlamaV2Cache_Paged` / `_PagedHybrid` | unified page arena (vLLM-style), salt-isolated lineages; hybrids keep recurrent state per-slot |

Sliding-window layers use ring buffers (window-bounded VRAM); writes and masks are
ring-relative. Quantized sides are primary storage — fp16 exists only as transient prefill
staging. Details: [KV & weight quantization](kv-and-quantization.md).

## Speculative decoding

One verify/accept protocol serves all drafters (assistant MTP, built-in MTP, DFlash, EAGLE):
draft W → verify W+1 in one batched forward → accept → rewind rejected state. Hybrid backbones
stage recurrent state during verify and restore it exactly on rejection. Details:
[Drafting](drafting.md).

## Related

[Multi-GPU inference](multi-gpu.md) · [Prompt cache](prompt-cache.md) ·
[AGENTS.md](../AGENTS.md)
