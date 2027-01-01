# Environment variables reference

All `EXL2_*` knobs across both forks, with code defaults. TabbyAPI config keys that set an env
var are noted; a launch-time env var survives when the corresponding config key is absent.
Feature flags default to the shipped behavior — change only for A/B or debugging.

## TP collectives / parallelism

| Variable | Default | Purpose |
|---|---|---|
| `EXL2_TP_P2P` | 1 | In-graph PCIe P2P kernels for small MP decode collectives; 0 = pure NCCL |
| `EXL2_TP_KV_GROUP` | 1 | Head-group KV sharding when nkv < world: each rank owns ONE KV head + its Q shard, o_proj stays full (one allgather/layer). 0 = legacy fully-replicated attention block |
| `EXL2_TP_SEQPAR` | 1 (**Muse-Glimmer: 0**) | Sequence-parallel prefill; 0 = replicated prefill (A/B). Default OFF on Muse-Glimmer; `=1` opts back in |
| `EXL2_TP_DECODE_REPLICATED` | 1 | Full-width residual decode (q_len ≤ 32); skips tiny post-norm stat allreduces |
| `EXL2_TP_VOCAB_HEAD` | 1 | Vocab-parallel lm_head + logits allgather |
| `EXL2_TP_VOCAB_EMBED` | 1 | Vocab-parallel embedding + SUM-reduce |
| `EXL2_TP_O_RS` | 1 | o_proj reduce-scatter variant (2 = all-layer host-resident shards, opt-in) |
| `EXL2_O_RS_CPU` | 1 | Pinned-host o-RS shards staged per layer into a shared GPU pool |
| `EXL2_TP_DOWN_RS` | 1 | down_proj row-parallel + reduce-scatter |
| `EXL2_TP_ROW_REPL` | 1 | ROW_REPL master switch |
| `EXL2_TP_ROW_REPL_O` | 1 | o_proj fp16 row-parallel fusion |
| `EXL2_TP_ROW_REPL_DOWN` | 0 | fp16 down row-path (off — VRAM-prohibitive; DOWN_RS covers down) |
| `EXL2_TP_FUSE_AGNR` | auto | Allgather+norm-stat fusion threshold mode |
| `EXL2_TP_FUSE_AGNR_KV` | 8192 | Row threshold for the KV allgather+norm fusion |
| `EXL2_TP_GRAPH_KV_ENVELOPE` | 512 | Graph-replay KV envelope; steps outside it trigger recapture |
| `EXL2_TP_GRAPHS` | via tabby `tp_graphs` | TP whole-step CUDA graphs |
| `EXL2_LORA_GRAPH` | 1 | Allow TP graph capture while a LoRA is loaded. 0 restores the old behaviour (any adapter forced the whole model eager, which was the LoRA slowdown) |
| `EXL2_X25_SHARE` | 1 | EXL2.5: shared AWQ+Hadamard input transform applied once per block instead of per GEMM |
| `EXL2_PREFILL_AGV` | 1 | Lossless uneven-width allgatherv for eager prefill; 0 = padded allgather |
| `EXL2_TP_INT8_COMM` | 1 | INT8 TP allgather wire compression (per-channel scales); 0 = fp16 |

## MTP drafting

| Variable | Default | Purpose |
|---|---|---|
| `EXL2_MTP_DIST_XATTN` | 1 | Distributed drafter cross-attn (local KV shard + NCCL partials); 0 = IPC peer-read |
| `EXL2_MTP_TP` | 0 (tabby `mtp_tp: true` sets 1) | TP-sharded drafter vocab head |
| `EXL2_MTP_DRAFT_GRAPH` | 1 (tabby `mtp_draft_graph`) | Whole-window drafter CUDA graph |
| `EXL2_MTP_BONUS_ELIM` | 1 | Eliminate the separate 1-token bonus forward; 0 = old protocol |
| `EXL2_MTP_TARGET_NORM` | 1 | Built-in drafter: apply the target's final norm to piped states |
| `EXL2_MTP_WARMUP` | 1 | Pre-compile FlashInfer kernels at load (dummy prefill + draft step) |
| `EXL2_MTP_WEIGHTS` | fp16 (tabby `mtp_weights`) | Drafter weight precision: fp16/int8/q6/int4 (overrides `EXL2_MTP_INT8_W`) |
| `EXL2_MTP_INT8_W` | 0 (tabby `mtp_int8_weights`) | Legacy INT8 drafter GEMV weights (= `EXL2_MTP_WEIGHTS=int8`) |
| `EXL2_MTP_INT8_KV` | 0 (tabby `mtp_int8_kv`) | INT8-primary gathered shadow / built-in own-KV / legacy EAGLE own-KV int8 |
| `EXL2_EAGLE_KV` | unset (tabby `mtp_kv_cache`) | EAGLE own-KV precision, both sides: fp16/int8/q6/int4 |
| `EXL2_EAGLE_KV_K` / `EXL2_EAGLE_KV_V` | unset (tabby `mtp_kv_cache_k` / `_v`) | One side of EAGLE's own KV, overrides `EXL2_EAGLE_KV` |
| `EXL2_EAGLE_KV_GROUP` | 32 | EAGLE int8 own-KV scale group along head_dim (0 = per-head) |
| `EXL2_EAGLE_KV_Q_GROUP` | 32 | EAGLE q6/int4 own-KV scale group |
| `EXL2_EAGLE_VERIFY` | 0 | Load-time EAGLE verify warmup (implementation-fault vs finetune-mismatch localizer) |
| `EXL2_EAGLE_DEBUG_TOKENS` | 0 | Per-round draft-vs-target token log + prefill state / own-KV RMS fingerprints |
| `EXL2_EAGLE_TORCH_ATTN` | 0 | A/B: torch-reference draft attention instead of the INT8 decode kernel |
| `EXL2_EAGLE_HEAD_CHECK` | 0 | Periodic draft/head top-5 + own-KV RMS dump |
| `EXL2_EAGLE_TP` | 0 | TP-shard the EAGLE drafter's weights + own-KV across the MP ranks (opt-in, eager; needs MP + INT8 weights + vocab-parallel head + heads divisible by world) |
| `EXL2_DFLASH_TP` | 1 | TP-shard the DFlash2 drafter across the MP ranks to cut master-GPU VRAM (col/row-parallel projections, head-local KV ring; draft logits reuse the target's vocab-parallel head shards). Falls back to master-only unless: DFlash2 + quantized weights + nq/nkv divisible by world + vocab-parallel head + no LoRA head + group-aligned row shards. `=0` forces master-only |
| `EXL2_VERIFY_PREFILL` | 1 | hd512 verify via single-pass paged prefill; 0 = per-row split-KV decode (slower at long ctx) |
| `EXL2_VERIFY_HD512_SPLIT` | 0 | Experimental custom hd512 split-KV verify kernel (A/B; dormant) |
| `EXL2_BATCH_DRAFT_PERROW` | 0 | A/B: per-row batch draft FI wrappers |
| `EXL2_BATCH_DRAFT_XCHECK` | 0 | Debug: batch vs scalar/target draft cross-check every 25 rounds |
| `EXL2_BATCH_THINK_DBG` | 0 | Debug: batch think-channel state dumps |

## Sparse draft head

| Variable | Default | Purpose |
|---|---|---|
| `EXL2_SPARSE_DRAFT_HEAD` | 0 (tabby `sparse_draft_head` sets it) | Sparse vocab-subset size for the draft head |
| `EXL2_SPARSE_WEIGHTS` | unset = follow `EXL2_MTP_WEIGHTS` (tabby `sparse_weights`) | Sparse-head subset precision: fp16/int8/q6/int4, independent of the drafter layers |
| `EXL2_SPARSE_MIN_OBSERVED` | 256 | Observed-token threshold before the head activates |
| `EXL2_SPARSE_REENABLE_TOKENS` | 8192 | New-token cooldown before a miss-gate-disabled head re-enables |
| `EXL2_SPARSE_REBUILD_MIN_CHANGE` | 0.02 | Min frequency-subset change to trigger a rebuild |

## Attention / FlashInfer / KV

| Variable | Default | Purpose |
|---|---|---|
| `EXL2_KV_INT8` | 0 (tabby `kv_cache_int8`) | Legacy INT8-primary target KV (= `EXL2_KV=int8` when nothing explicit is set) |
| `EXL2_KV` | unset (tabby `kv_cache`) | Full-attention KV precision, both sides: fp16/int8/q6/int4 |
| `EXL2_KV_K` / `EXL2_KV_V` | unset (tabby `kv_cache_k` / `_v`) | One side of the full-attention KV, overrides `EXL2_KV` |
| `EXL2_KV_SWA` | unset (tabby `swa_kv_cache`) | Sliding-window ring precision, both sides (default fp16) |
| `EXL2_KV_SWA_K` / `EXL2_KV_SWA_V` | unset (tabby `swa_kv_cache_k` / `_v`) | One side of the SWA rings, overrides `EXL2_KV_SWA` |
| `EXL2_KV_INT8_GROUP` | 0 | Target int8 KV scale group along head_dim (0 = per-(token,head)) |
| `EXL2_KV_Q_GROUP` | 32 | Target q6/int4 KV scale group (must divide hd and be a multiple of hd/32) |
| `EXL2_KV_LAZY_STAGING` | 1 | Lazy per-layer fp16 prefill staging for quantized KV (VRAM cap fix); 0 = eager full staging |
| `EXL2_HEAD_WEIGHTS` | fp16 (tabby `head_weights`) | lm_head weight precision: fp16/int8/q6/int4 (HB16; overrides `EXL2_HEAD_INT8`) |
| `EXL2_HEAD_INT8` | 0 (tabby `head_int8`) | Legacy INT8 weight-only lm_head (= `EXL2_HEAD_WEIGHTS=int8`) |
| `EXL2_INT8_FA2` | 1 | FA2-style INT8 verify kernel dispatch gate (shape-gated); 0 disables the stage |
| `EXL2_INT8_HMMA` | 1 | HMMA INT8 verify kernel dispatch gate; 0 disables the stage |
| `EXL2_FI_GUARD` | 0 | FlashInfer buffer-integrity guard (only active at kv > 20000 when enabled) |
| `EXL2_FI_SPLITKV` | 1 | Split-KV in FI verify; 0 restores the `disable_split_kv` stopgap |
| `EXL2_FI_DECODE_SPLITKV` | 0 | 1 restores dynamic split-KV in FI decode (A/B; graph-unsafe at growing kv) |
| `EXL2_KV_FP16_KVQ` | 1 | FP16 full-layer decode/verify via kvq split-KV flash-decoding (fill-targeted splits, graph-safe); 0 restores the FI wrappers (`num_splits=1` decode, slow at long context) |
| `EXL2_PREFILL_CUDNN` | 1 | cuDNN FI prefill backend; 0 disables |
| `EXL2_PREFILL_HD512_CUDA` | 1 | Experimental hd512 wmma prefill kernel; 0 = fa2 |
| `EXL2_GDN_CUDA` | 1 | Fused GDN delta-scan CUDA kernel (hybrid backbones) |
| `EXL2_GDN_KERNEL_MAX_T` | 64 | Max tokens per GDN kernel launch |
| `EXL2_MOE_TP_SHARD` | 0 | MoE expert TP sharding (experimental — opt-in) |
| `EXL2_MOE_OFFLOAD` | 0 (tabby `moe_offload_experts`) | Last-N-experts pinned-host offload (`none`/N/`all`) |
| `EXL2_KV_POOL` | 0 (tabby `unified_kv_cache`) | Unified paged KV pool (vLLM-style shared page arena, salt-isolated lineages); MP-only; hybrids FP16-only |
| `EXL2_KV_POOL_IDLE` | 2 | Idle lineages retained per rank in the paged pool |
| `EXL2_EXL25` | 1 | EXL2.5 fast-path GEMM; 0 serves plain uniform tensors with the legacy kernel (A/B; had/awq exempt) |
| `EXL2_EXL25_TC` | 1 | EXL2.5 tensor-core dot at m≥16; 0 = hfma2 dot at every m (A/B) |

## Prefill / prompt cache / scheduler (tabbyAPI side unless noted)

| Variable | Default | Purpose |
|---|---|---|
| `EXL2_PREFILL_TRACE` | 1 | Per-chunk `[prefill]` coll/attn/gemm trace + `[prefill-coll]` transfer-vs-stall discriminator (exllamav2) |
| `EXL2_PREFILL_DECODE_INTERLEAVE` | 512 | Batch prefill step cap so decode rounds interleave; 0 = full chunks |
| `EXL2_ADMIT_VRAM_HEADROOM_MB` | 1500 | Batch-admission VRAM headroom gate; 0 disables |
| `EXL2_OFFLOAD_RAM_MARGIN_MB` | 8192 | MemAvailable margin required before an offload |
| `EXL2_BATCH_CLONE_MIN` | 512 | Min shared prefix for clone / partial / cold match |
| `EXL2_BATCH_KV_CLONE` | 1 | Cross-slot KV cloning |
| `EXL2_PROMPT_REUSE` | 1 | 0 forces a full reset + re-prefill every turn (A/B isolation) |
| `EXL2_PROMPT_OFFLOAD` | 1 | 0 kills BOTH cold tiers (RAM + disk) |
| `EXL2_PROMPT_DISK` | 1 | 0 kills the disk tier only |
| `EXL2_PROMPT_DISK_PATH` | config `prompt_cache_disk_path` | Disk-tier directory override |
| `EXL2_PROMPT_DISK_LIMIT_MB` | config `prompt_cache_disk_limit_mb` | Disk-tier hard cap override |
| `EXL2_PROMPT_RAM_LIMIT_MB` | config `prompt_cache_ram_limit_mb` | RAM-tier cap override (0 ⇒ VRAM+DISK) |
| `EXL2_MAX_REPROCESS_TOKENS` | config `max_reprocess_tokens` | Hard full-prefill cap override |
| `EXL2_SCHED_DEBUG` | 0 | Effective scheduler state, priority reorders, preemption admissions |
| `EXL2_PROMPT_CACHE_DEBUG` | 0 | Every prompt-cache decision (`[pcache]` branch + bookkeeping) |
| `EXL2_OFFLOAD_DEBUG` | 0 | Cold-match decision detail (match/boundary/ring origins) |

## VRAM accounting / debug dumps (diagnostics only)

| Variable | Default | Purpose |
|---|---|---|
| `EXL2_VRAM_TRACE` | 1 | Load-time `[vram]` component accounting |
| `EXL2_VRAM_WATCH` | 0 | Periodic per-device VRAM + graph/wrapper/cold-store accounting |
| `EXL2_VRAM_CENSUS` | 0 | Live-tensor census with deltas (with VRAM_WATCH) |
| `EXL2_VRAM_REFS` | 0 | Reference chains for census deltas |
| `EXL2_MTP_COST_TRACE` | 0 | MTP round-cost decomposition |
| `EXL2_TP_DEBUG`, `EXL2_TP_DUMP`, `EXL2_TRACE_X`, `EXL2_ATTN_DBG`, `EXL2_MLP_DUMP`, `EXL2_L0_POST`, `EXL2_MOE_DBG`, `EXL2_P2P_DEBUG`, `EXL2_TP_GRAPH_DEBUG` | unset | Dev tensor/plan dumps + assertions (set to a path or `sd`) |

## Test / quantization harness

| Variable | Default | Purpose |
|---|---|---|
| `EXL2_CAL_DATASET` | "" | Calibration dataset override for quantization |
| `EXL2_RUN_M3_PROBES` | unset | 1 enables the m3 probe tests |
| `EXL2_GDN_HF_DIR` | unset | Flash-Next HF checkpoint path for conversion tests |

## Related

[KV & weight quantization](kv-and-quantization.md) · [Drafting](drafting.md) ·
[Prompt cache](prompt-cache.md) · [Features](features.md) ·
[tabbyAPI configuration](https://github.com/Ready-Art/tabbyAPI-Fork/blob/ReadyArt/docs/configuration.md)
