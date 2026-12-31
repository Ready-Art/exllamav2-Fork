# Speculative decoding (drafters, verify/accept)

## Contents
- [Drafter families](#drafter-families)
- [File map](#file-map)
- [The MTP round (mode-B protocol)](#the-mtp-round)
- [Gemma-4 assistant drafter specifics](#gemma-4-assistant-drafter)
- [Draft CUDA graphs](#draft-cuda-graphs)
- [Invariants / classic bugs](#invariants)

## Drafter families

| Family | Module | Notes |
|--------|--------|-------|
| Built-in MTP heads | `mtp_builtin_mp.py` + per-arch `mtp_nemochonk.py`, `mtp_qwen35.py`, `mtp_qwen4exp.py` | Model ships its own MTP module; batch driver path. Reasoning budget supported (truncation rewinds target from verify staging; forced tokens solo-forward). |
| Gemma-4 assistant | `mtp_drafter.py` | 4-layer CROSS-attention drafter reading the target's last full + last SWA layer KV. Dist cross-attn (default) or IPC/shadow modes. |
| DFlash | `dflash_drafter.py` | Block-diffusion drafting (anchor + masks in one parallel pass), conditioned on target hidden states; `EXL2_DFLASH_TP` shards it. |
| EAGLE | `eagle_drafter.py` | Own-KV autoregressive drafter; TP head shard/gather primitives. |
| n-gram | `generator/ngram.py`, `ngram_embedding.py` | Prompt-lookup drafting (Qwen4-Exp engram tables). |

## File map

| File | Responsibility |
|------|----------------|
| `exllamav2/mtp_mp.py` | `MTPMPDriver` / `MTPMPBatchDriver`: the round loop — draft W, verify W+1, accept, emit; aux/state staging, rewinds, reasoning-budget force, XCHECK localizer (`EXL2_DFLASH_XCHECK`), per-row kv envelope interplay. |
| `exllamav2/mtp_drafter.py` | Gemma-4 assistant: layers, RoPE, cross-attn dispatch (`_cross_attn`, `_cross_attn_int8`), eager + graph paths (`_ensure_draft_graph[_batch]`, `_block_graph_fi[_batch]`), sparse head integration, GPU embed, on-device argmax/state chaining. |
| `exllamav2/mtp_builtin_mp.py` | Built-in MTP batch plumbing shared by arch-specific heads. |
| `exllamav2/dflash_drafter.py` | DFlash2 drafter: feed_context/trim/reset ring, TP setup, sparse draft head provider, temperature-matched sampling. |
| `exllamav2/eagle_drafter.py` | EAGLE states, own-KV precision (`EXL2_EAGLE_KV*`), TP head gather. |
| `exllamav2/sparse_head.py` | Drafter vocab-subset head (`sparse_draft_head` columns); rebuilt per request; invalidates draft graphs on rebuild. |
| `exllamav2/tp_mp.py` | Distributed cross-attn: `draft_cross_attn_dist` (eager fan-out), `draft_cross_attn_dist_graph` (master graph), `_worker_draft_xattn_dist` / `_worker_draft_xattn_graph` (workers), `_kv_attn_slice`, `build_dist_swa_wrap` / `plan_dist_swa_wrap` (fp16 SWA FI wrap), IPC variants. |
| `exllamav2/generator/sampler.py` | Acceptance sampling: `sample_probs` fast path, DRY/bias as logit pre-transforms, `greedy_clone`. |

## The MTP round

Mode-B unified protocol (batch driver, `mtp_mp.py`):
1. **Draft** W tokens (drafter graph or eager steps). Drafter writes NO target
   KV; it consumes target hidden states (aux) + last accepted token.
2. **Verify** W+1 rows in ONE batched target forward (bonus row included).
   Target KV written for the whole window; row r's causal frontier =
   `kv_len - q_len + r + 1`.
3. **Accept** via probabilistic speculative acceptance (temperature-matched
   for sampled requests; exact for greedy). Rewind target KV/state to the
   accepted frontier; feed accepted suffix aux to the drafter.
4. **Emit** accepted tokens; next round drafts from the last accepted token.
   No separate target decode step per round.

Reasoning budget: on truncation, rewind target (GDN: `gdn_rewind_to_rows` from
verify staging), commit forced tokens via solo `forward_state_row`, drafter
own-KV commit in `_force_round`. The thought guard/budget observer lives in the
sampler/streaming layer (see generator-and-sampling.md).

## Gemma-4 assistant drafter

- Layers: [sliding, sliding, sliding, full]; cross-attn sources = target's last
  full layer (hd512, O(kv_len)) and last SWA layer (ring, bounded).
- **Dist cross-attn** (`EXL2_MTP_DIST_XATTN`, default 1): master broadcasts q,
  every rank attends its LOCAL target-KV head shard, NCCL allreduce combines
  partials. KV never crosses the wire. fp16 FULL uses kvq split-KV (graph-safe
  device kv_len); int8 FULL uses int8_decode/kvq; fp16 SWA uses a graph-mode FI
  wrap over the local ring. Eager fan-out mirrors the graph math.
- IPC mode (`draft_cross_attn_ipc*`): int8-primary peer KV mapped on master;
  fp16 cannot use IPC (int8-only) — fp16 uses dist mode. Shadow mode: gathered
  4-D `_mtp_kv` shadows (assistant dist mode allocates NO shadow: `_mtp_kv=None`).
- The drafter is LoRA-free (target LoRA does not apply to draft weights).

## Draft CUDA graphs

`_ensure_draft_graph_batch(B)` captures the WHOLE W-step window: GPU embed
table, per-layer blocks, head (sparse subset baked at capture), on-device
argmax → next-step chaining, sampled-draft buffers (`s_mode/s_temp/s_u/...`).
Per replay: base token/state copied in, kv length buffers refreshed, FI SWA
plans re-planned outside the graph, workers receive a matching replay command
(NCCL rendezvous). Capture failure → eager fallback for that B (logged).

- The dist graph works for fp16 AND int8 KV (the old `int8_primary` gate is
  gone — fp16 FULL cross-attn is kvq, graph-safe). No gathered shadow needed.
- Sparse head rebuild/disable invalidates every draft graph explicitly.
- Graph buffer contract applies (hub): persistent entry-dict buffers or
  capture-pool allocations.

## Invariants

- Acceptance ≠ correctness: low acceptance at long context can be inherent;
  judge t/s by emit/round AND ms/round, same-session A/B.
- Filler prompts inflate acceptance vs diverse prose — relative gains carry
  over, absolute t/s does not.
- Drafter ring trim/reset at boundary restore must match the target rewind
  (stale draft context → verbatim repeats). `aux_p0` = true prefill start on
  every path.
- Batch draft `base_tok` is (B,) not (B,1) into `_step`; verify staging rows
  map through `row_map`.
- Eager XCHECK mixed with batched P2P draft can hang — use graphs-on for A/B.

## Tasks touching these files

| Task | Start at |
|------|----------|
| Acceptance / t/s regression | mtp_mp.py round stats, sampler accept path, drafter feed/trim |
| Draft graph capture failure | mtp_drafter.py `_ensure_draft_graph_batch` + worker rendezvous |
| Cross-attn precision / bandwidth | tp_mp.py dist functions + `_kv_attn_slice` |
| Reasoning budget in batch MTP | mtp_mp.py force path + arch rewind hooks |
| New drafter architecture | new mtp_*.py + mtp_mp.py driver hooks + tabby draft config |
