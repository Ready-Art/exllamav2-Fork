# Attention dispatch and KV cache

## Contents
- [File map](#file-map)
- [The graph-mode attention ladder](#the-graph-mode-attention-ladder)
- [KV precision](#kv-precision)
- [Cache classes](#cache-classes)
- [Unified paged pool](#unified-paged-pool)
- [SWA rings](#swa-rings)
- [Prompt-cache storage](#prompt-cache-storage)
- [Invariants / classic bugs](#invariants)

## File map

| File | Responsibility |
|------|----------------|
| `exllamav2/attn.py` | `ExLlamaV2Attention`: QKV proj + norms + RoPE, ALL attention dispatch (paged/non-paged, TP eager/graph, prefill/decode/verify), `_attn_int8_decode` / `_attn_int8_verify` (kvq wrappers with fill-targeted splits), `_attn_tp_eager_paged`, `_attn_batch_prefill`, torch-mask fallback. |
| `exllamav2/attn_backend.py` | `FlashInferPaged` (supports/probe, workspace), varlen/smart/single prefill wrappers, `torch_paged_attention` reference. |
| `exllamav2/attn_params.py` | `PagedParams` / attention parameter plumbing. |
| `exllamav2/cache.py` | ALL cache classes (below), `tp_rank_cache` (per-rank cache factory + pool routing), kvq Python wrappers (`kvq_attn`, `kvq_decode`, `kvq_quant_new/chunk`, `kvq_dequant`, `kv_write_paged`, `gather_kv_fp16`, `gather_kv_positions_fp16`), precision helpers (`kv_resolve_modes`, `kv_side_bits`, `kv_pair_bits`, `kv_i8_group`). |
| `exllamav2/kv_pool.py` | `PageArena`, `Lineage`, `LineageRegistry`, `pool_enabled()` — the unified pool's page/lineage bookkeeping. |
| `exllamav2/exllamav2_ext/cuda/kvq.cu` | Quantized/fp16 KV kernels: write (`kvq_quant_new/chunk`), dequant, `kvq_attn_kernel` (warp-per-head-row, decode+verify, all bit combos incl 16/16), `kvq_attn_gqa_kernel` (smem-tiled GQA decode, BITS 4/6/8/16), exact LSE merge via `int8_merge`. |
| `exllamav2/exllamav2_ext/cuda/kv_write.cu`, `kv_paged.cuh` | fp16 row/paged KV write, `kv_paged_key` logical→physical addressing. |
| `exllamav2/exllamav2_ext/cuda/int8_*.cu` | Legacy symmetric-int8 decode/verify (`int8_decode`, `int8_attn_fast`, FA2-style + HMMA tensor-core verify, NQ 16/32/48). |

## The graph-mode attention ladder

In `attn.py` `forward_tp_old` graph branch (per layer, per device shard), AFTER
the KV write (`kvq_quant_new` quantized / `kv_write_paged` fp16 paged /
`ext_c.kv_write` fp16 row):

```
quantized primary (_i8pair)?
 ├─ q_len==1 → _attn_int8_decode  (kvq GQA tiled / legacy int8_decode)
 └─ q_len>1  → _attn_int8_verify  (int8 FA2/HMMA TC if symmetric-int8 + NQ fit,
                                   else kvq warp kernel)
fp16 primary:
 ├─ FULL layer + EXL2_KV_FP16_KVQ≠0 → _attn_int8_decode/_verify with (k,v,None,None)
 │     (kvq split-KV, fill-targeted splits — the fp16 long-ctx fix, exl2 84e587c)
 ├─ q_len==1 + fi_decode plan      → FI paged decode (num_splits=1 pin, BUG 125)
 ├─ q_len>1 + EXL2_VERIFY_HD512_SPLIT=1 → dormant experimental split kernel
 ├─ q_len>1 FULL + fi_prefill plan → single-pass paged-prefill verify
 ├─ q_len>1 B==1 + per-row plans   → BUG 109 fallback (q_len decode runs — SLOW)
 ├─ SWA q_len>1 + fi_decode_rows   → batched windowed decode
 └─ else                           → torch mask over full cache depth (VERY slow)
```

**Fill-targeted splits** (b762254): `max(8, min((2*SMs*8*4)//(query_rows*batch),
depth//64, 2048))` — sized to fill SMs, STATIC in cache depth (graph-safe;
runtime kv_len read device-side). The old depth-only heuristic underfilled SMs
at small q → the hd512 small-q bandwidth wall. kvq kernels read device
`kv_len_dev[b]`, `row_map`, `page_table` — no host sync, capturable.

Eager (non-graph) branches mirror this: `_attn_tp_eager_paged` for paged,
FA2/FI/kvq/torch for row mode. Prefill (large q_len) uses `smart_prefill`
(cuDNN/fa2 ragged; hd512 prefers cuDNN) — compute-bound, not the small-q wall.

## KV precision

- Per side: `EXL2_KV[_K|_V]` (full layers), `EXL2_KV_SWA[_K|_V]` (rings);
  tabby `model.kv_cache[_k|_v]` / `swa_kv_cache[_k|_v]`. Bits 16/8/6/4.
- `kv_resolve_modes` resolves env → (full bits, swa bits); legacy
  `kv_cache_int8` still honored when nothing explicit set.
- **Precision travels with the data**: `kv_side_bits(t, hd)` derives bits from
  dtype + packed width; scales carry group rank. No mode flags in
  clone/offload/IPC/gather.
- q6/int4 group size: `EXL2_KV_Q_GROUP` (default 32); int8 group
  `EXL2_KV_INT8_GROUP`. fp16 has no scales (`kv_scale_shape` → None).
- Quantized primary = no full-depth fp16 copy; prefill attention needs fp16 →
  **lazy per-layer staging** (`EXL2_KV_LAZY_STAGING`, default ON; one layer's
  prefix materialized on demand, freed after).

## Cache classes

| Class | Use |
|-------|-----|
| `ExLlamaV2Cache_SWA` | The MP base for ALL attention models (even non-sliding): per-layer geometry, SWA rings + full buffers, int8-primary storage, lazy allocation. |
| `ExLlamaV2Cache_Hybrid` | GDN linear-attention backbones (Qwen3.5/3.8): per-slot recurrent state + attention KV. |
| `ExLlamaV2Cache_Qwen4Exp` | Hybrid + hyper-connection stash + PLE conv state. |
| `ExLlamaV2Cache_Nemo` | NemoChonk: GDN/GDP state + indexer raw-key history + DSA KV. |
| `ExLlamaV2Cache_TP` | Single-process SP: one base cache per device, narrowed per-layer geometry. |
| `ExLlamaV2Cache_Paged` | Unified pool: shared page arenas (`pt_full`/`pt_swa` host+dev page tables, `_arena_depth`, `gather_kv`, pack/restore). |
| `ExLlamaV2Cache_PagedHybrid` | Pool + per-slot recurrent/indexer state (NemoChonk/Qwen4-Exp). FP16-only pooled hybrids; graphs disabled (host page gather). |
| `_RankCacheView` / `_PagedRowView` | Rank-local / per-row bindings. |

`tp_rank_cache(model, rank, ...)` is the factory: `EXL2_KV_POOL` (tabby
`unified_kv_cache`) → Paged/PagedHybrid; else SWA/Hybrid/Nemo base narrowed to
the rank. SWA hybrids (Muse/Gemma-4) pool via Paged with ring arenas.

## Unified paged pool

`kv_pool.py` arenas hold pages (128 tokens); a slot's lineage maps logical
positions → physical pages via its page table. `model._pool_prepare` re-stages
device page tables per replay (batch-row-indexed through `row_map`). Attention
kernels take `page_table` + `pt_stride` + `max_seq_len` (logical arena depth);
`kv_paged_key(pt, stride, b, pos, 0)` resolves inside the kernel. Grow-only
page allocation; idle lineages evicted per `EXL2_KV_POOL_IDLE`.

## SWA rings

- Ring depth `kv_state_size` (≥ window, page-aligned); `window_beg` = absolute
  position of ring slot 0; writes at `pos - window_beg` (BUG 99).
- FI `window_left = SW - 1` (INCLUSIVE — using SW attended one stale key →
  verify divergence → degeneration).
- Restore/reuse coverage gate: `max(0, pos - sw) >= window_beg` or FULL
  re-prefill (a ring that just shifted leaves a stale band otherwise →
  verbatim copy/paste, late onset).
- Quantized ring snapshot = 3-4 tensors (stripes+scales), NOT (k,v) — every
  consumer must handle both shapes.

## Prompt-cache storage

Pack/restore/clone live in cache.py + tp_mp.py workers (master AND worker
sides). Lineage bundles carry per-layer K/V (+ recurrent/indexer state for
hybrids), `window_beg`, prompt boundary, drafter state. Fingerprinting (which
cache layout a bundle belongs to) is on the tabby side (`_cache_fingerprint`).
Offload = pinned-host / disk tiers; restore re-stages rings + invalidates fp16
staging. See tabbyAPI `docs/agents/scheduler-and-prompt-cache.md`.

## Invariants

- Verify row r's causal frontier = `kv_len_dev[b] - q_len + r + 1` (kv_len is
  AFTER the window's write). NQ padding (int8 TC) advances kv_len by the pad
  to cancel.
- Persistent po/pl/o buffers keyed by (dev, B, nq, hd, splits[, q_len]) — a
  hd-blind key hands a full layer a half-sized SWA buffer → OOB (see
  `_attn_int8_decode` comment).
- kvq badlen guard prints `[kvq-badlen]` and clamps — if you see it, kv_len_dev
  was corrupted upstream; don't "fix" the clamp.
- `EXL2_KV_FP16_KVQ=0` / `EXL2_INT8_FA2=0` / `EXL2_VERIFY_PREFILL=0` are A/B
  kill switches, not fixes.

## Tasks touching these files

| Task | Start at |
|------|----------|
| Long-ctx t/s drop | ladder above; check which branch actually runs (plan failures!) |
| KV precision feature | kv_resolve_modes + storage shapes + EVERY consumer |
| Copy/paste after restore | ring coverage gates + snapshot shapes + staging invalidation |
| Pool isolation / lineage bugs | kv_pool.py + _pool_prepare + pack/restore both sides |
