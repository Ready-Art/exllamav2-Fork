# Model, tensor parallel, CUDA graphs, MP workers

## Contents
- [File map](#file-map)
- [TP load and sharding](#tp-load-and-sharding)
- [MP process group (the serving path)](#mp-process-group)
- [CUDA graphs](#cuda-graphs)
- [FlashInfer plans](#flashinfer-plans)
- [P2P collectives](#p2p-collectives)
- [Invariants / classic bugs](#invariants)

## File map

| File | Responsibility |
|------|----------------|
| `exllamav2/model.py` | `ExLlamaV2`: module list, `load_tp_rank` (per-rank TP load), TP-graph disable gates, `_tp_graph_step` / `forward_tp_batch`, `_fi_tp_graph_plan_batch`, `_pool_prepare` (paged-pool per-replay page-table staging), forward dispatch. |
| `exllamav2/model_init.py` | `init()` / `post_init_load()` — config + model construction helpers used by loaders. |
| `exllamav2/tensor_p.py` | `TPContext`: per-layer geometry splits (`BROADCAST_KV/VC/RS/GDN_V`), seqpar flags, device streams, FI wrapper dicts + `fi_decode_plan` / `fi_prefill_plan` / `fi_decode_rows_plan`, `row_map_tp`, `pos_tp`, `ring_pos_tp`, `past_len_tp`. |
| `exllamav2/tp_mp.py` | `TPProcessGroup`: master + one worker process per GPU. Pipe command protocol (`_worker_*` functions), batched forward fan-out, prompt-cache pack/restore workers, drafter cross-attn (`draft_cross_attn_dist*`, `_worker_draft_xattn_*`, `_kv_attn_slice`), LoRA MP load, MTP gather/shadow plumbing. |
| `exllamav2/tp_graph.py` | `TPGraphRunner` (capture/replay one step_fn, GDN snapshot/restore), `TPGraphManager` (per-(B,q_len,state) graph families, `can_capture`, `get`, `disable`, kv-envelope invalidation). |
| `exllamav2/p2p_comm.py` | `P2PComm`: PCIe P2P small-collective fast path (spin rendezvous, deferred-ack for graphed allgathers, `p2p_barrier_kernel`). Falls back to NCCL on probe failure. |
| `exllamav2/parallel_decoder.py` | Sequence-parallel residual helpers (shard/gather flows). |
| `exllamav2/device.py` | Device/stream management (`set_device_streams`). |
| `exllamav2/capture_gate.py` | Context gate around graph capture. |

## TP load and sharding

`load_tp_rank(rank)` (model.py) decides, IN ORDER:
1. **seqpar** (`EXL2_TP_SEQPAR`, default ON; arch flag `tp_seqpar_default_off`
   flips the default for Muse; `tp_no_seqpar` forces off for Qwen4-Exp).
   `decode_repl` (`EXL2_TP_DECODE_REPLICATED`, default ON) keeps decode/verify
   residual full-width even with seqpar on.
2. **P2P** comm creation (always; `EXL2_TP_P2P=0` → pure NCCL).
3. **Graph disable gates** — data-dependent host work cannot be captured:
   MoE offload/sharding, paged-hybrid DSA/QSA (host page gather), Qwen4-Exp
   hyper-connections/PLE, `gemma4_moe_block` torch routing. Dense Gemma-4 and
   row-path hybrids KEEP graphs.
4. Per-rank scratch sizing + module `tp_load_rank` (attention geometry shards,
   vocab-parallel head/embed, norm broadcast modes).

Geometry: `config.get_layer_attn_geometry(li)` → per-layer (nq, nkv, hd, window).
Gemma-4 has TWO geometries (SWA hd256/16kv vs full hd512/4kv); a single split
cannot serve both — `geometry_splits[geo]["kv"]` is per-geometry.
`EXL2_TP_KV_GROUP` (default ON): each rank owns one KV head + its Q shard
(head-group KV sharding) instead of replicated attention blocks.

## MP process group

`TPProcessGroup` (tp_mp.py) spawns workers; master sends `(command, args)` over
pipes, workers run the matching `_worker_<command>` and reply. Master runs the
same function locally for rank 0 (NCCL lockstep). Key commands:
forward/prefill/batch, `draft-xattn-dist` / `draft-xattn-graph`, KV pack/restore
(`_worker_kv_pack`, restore/offload), LoRA load, `mtp_set_seq_len`, census/stats.

- `_MPModelAdapter` / `_MPCacheProxy` (tabby fork_generator.py) present the
  group as a model/cache to the generator; `*Row` variants bind one batch row.
- Worker-side duplicates of master paths are the #1 source of "fixed it but
  still broken": pack/restore/clone/staging fixes must land on BOTH sides.

## CUDA graphs

`TPGraphManager.get(B, q_len, cache, state, ...)` → `TPGraphRunner` per family.
Capture runs `step_fn` (the whole decode/verify step incl. collectives) on a
side stream; replay is one `graph.replay()`.

- **kv envelope (BUG 117):** a graph captured at kv≈K is invalid far beyond it
  (FI launch metadata baked at capture). `capture_kv` + `TP_GRAPH_KV_ENVELOPE`
  trigger recapture on big jumps; per-row rewind envelope handles restore.
  Everything that selects WHICH context a row attends (kv_len, page tables, FI
  plans) is refreshed EVERY replay — the envelope only governs baked arena
  depth / split grids.
- **Buffer contract (BUG 110/121):** see hub. Per-module output caches in graph
  mode use a separate `_tp_out_cache_graph` (row-keyed, never evicted), cleared
  before capture so graph buffers are pool-owned.
- `EXL2_TP_GRAPHS=0` disables capture (must gate `forward_tp_batch` too).
  Eager fallback exists but some mixed eager+graphed-P2P combinations hang —
  prefer graphs-on for A/B.

## FlashInfer plans

`_fi_tp_graph_plan_batch(cache, seq_lens, window_begs, q_len, row_map)`
(model.py) plans wrappers OUTSIDE the graph before every replay:
- full layers q_len>1 → `fi_prefill_plan` (single-pass paged prefill verify);
- SWA q_len>1 → `fi_decode_rows_plan` (batched windowed decode);
- q_len==1 → `fi_decode_plan` (per-row kv_lens; `disable_split_kv=True` pin,
  BUG 125 — `EXL2_FI_DECODE_SPLITKV=1` restores dynamic splits for A/B only).
- Quantized-primary layers skip planning entirely (kvq kernels need no plans).
- fp16 FULL-layer decode/verify now routes through kvq instead of these
  wrappers (`EXL2_KV_FP16_KVQ`, attn.py ladder) — plans remain for the =0 A/B.
- Plan guards: depth % 128 == 0, GQA group in {1,2,3,4,6,8,16}; failures fall
  back silently (BUG 109 per-row decode, or torch mask) — a "mysteriously slow"
  path is often a failed plan.
- BUG 114: plan + metadata writes must run on the SAME stream (D2H readback
  race otherwise).

## P2P collectives

`P2PComm` slots double-buffer per key; graphed allgathers use deferred-ack
(flag waits + ack writes, no per-op spin; a captured barrier waits peers' acks
of the previous round). Eager ops + all allreduces keep full acks. Prefill stat
all-reduces use NCCL (BUG 118: P2P spin behind large NCCL ops stalled prefill).

## Invariants

- Device-side positions everywhere in graph mode (`pos_tp`, `ring_pos_tp`,
  `past_len_tp`, `row_map_tp`); a host slice bakes a position into the graph.
- SWA writes are RING-relative (BUG 99); `window_left = SW-1` (inclusive).
- `config.prepare()` overwrites `max_seq_len` from the checkpoint — apply the
  user's value AFTER prepare (see models-and-loras.md).
- Graph recapture clears wrappers BEFORE dropping runners (BUG 117 ordering).

## Tasks touching these files

| Task | Start at |
|------|----------|
| Decode slower than expected | graph gates (model.py), plan failures (tensor_p.py), attn ladder |
| Garbage after long growth / restore | kv envelope, buffer contract, FI plan refresh |
| New collective / TP layout | tensor_p.py splits + p2p_comm.py + both forward paths |
| Worker crash / pipe desync | tp_mp.py command handlers, `_drain_pending_replies` |
