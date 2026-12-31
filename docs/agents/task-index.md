# Task index — what you want to change → where to go

Find the row, open the listed topic file, then the files. Line numbers drift;
symbol names are the stable anchors.

| Task | Files | Topic |
|------|-------|-------|
| Fix slow decode/verify at long context | `attn.py` (graph dispatch ladder, `_attn_int8_decode/_verify`), `kvq.cu`, `tensor_p.py` (FI plans) | [attention-and-kv](attention-and-kv.md), [kernels](kernels.md) |
| Fix KV corruption / degeneration after restore | `cache.py` (ring/pool pack/restore), `tp_mp.py` (worker pack/restore), `mtp_mp.py` (rewind), tabby `fork_generator.py` (reuse gates) | [attention-and-kv](attention-and-kv.md), [drafters](drafters.md) |
| Add/change a CUDA kernel | `exllamav2_ext/cuda/*`, matching `ext_*.cpp` binding, `ext_bindings.cpp` | [kernels](kernels.md) |
| Attention kernel selection (FI vs FA2 vs kvq vs torch) | `attn.py` `forward_tp_old` graph ladder + eager branches, `attn_backend.py` | [attention-and-kv](attention-and-kv.md) |
| KV precision (fp16/int8/q6/int4, per side, SWA) | `cache.py` (`kv_resolve_modes`, `kv_side_bits`, cache classes), `attn.py` write/read branches, `kvq.cu` | [attention-and-kv](attention-and-kv.md) |
| Unified paged KV pool / arenas / lineages | `kv_pool.py`, `cache.py` (`ExLlamaV2Cache_Paged*`, `tp_rank_cache`), `model.py` (`_pool_prepare`) | [attention-and-kv](attention-and-kv.md), [model-and-tp](model-and-tp.md) |
| CUDA graph capture/replay bugs | `tp_graph.py`, `model.py` (`_tp_graph_step`, gates), `tp_mp.py` (worker graphs), `capture_gate.py` | [model-and-tp](model-and-tp.md) |
| TP/MP load, sharding, seqpar, collectives | `model.py` (`load_tp_rank`), `tensor_p.py` (geometry splits), `tp_mp.py`, `p2p_comm.py`, `tensor_p.py` BROADCAST_* | [model-and-tp](model-and-tp.md) |
| FlashInfer plan/wrapper issues | `tensor_p.py` (`fi_decode_plan`, `fi_prefill_plan`, `fi_decode_rows_plan`), `model.py` (`_fi_tp_graph_plan_batch`) | [model-and-tp](model-and-tp.md), [attention-and-kv](attention-and-kv.md) |
| MTP verify/accept/reasoning-budget | `mtp_mp.py` (drivers), `mtp_builtin_mp.py`, `generator/sampler.py` (accept fast path) | [drafters](drafters.md) |
| Gemma-4 assistant drafter (cross-attn, draft graph, sparse head) | `mtp_drafter.py`, `tp_mp.py` (`draft_cross_attn_*`, `_worker_draft_xattn_*`), `sparse_head.py` | [drafters](drafters.md) |
| DFlash / EAGLE drafter | `dflash_drafter.py` / `eagle_drafter.py`, `mtp_mp.py` | [drafters](drafters.md) |
| New model architecture support | `architecture.py`, `config.py`, new module file, `model.py` load dispatch, `conversion/` block map | [models-and-loras](models-and-loras.md) |
| NemoChonk (DSA/GDP/MoE) specifics | `nemochonk.py`, `mtp_nemochonk.py`, `cache.py` (`Cache_Nemo`, `PagedHybrid`) | [models-and-loras](models-and-loras.md) |
| Qwen3.5/3.8 GDN / Qwen4-Exp hyper-connections + PLE | `gdn.py`, `qwen4_exp.py`, `ngram_embedding.py`, `mtp_qwen35.py`, `mtp_qwen4exp.py` | [models-and-loras](models-and-loras.md) |
| MoE routing / expert offload | `moe_mlp.py`, `gemma4_moe.py`, `weight_quant.py` (`resolve_moe_offload`), `linear.py` offload staging | [models-and-loras](models-and-loras.md) |
| LoRA (combine/fuse, TP shards, drafter interaction) | `lora.py`, `linear.py`, `model.py` LoRA load, `mtp_drafter.py` (LoRA-free drafter) | [models-and-loras](models-and-loras.md) |
| Vision (mmproj / vision tower) | `vlm/`, `config.py` vision keys | [models-and-loras](models-and-loras.md) |
| EXL2.5 quantization / conversion speed / RTN lane | `convert.py`, `conversion/adaptivegptq.py`, `measure.py`, `compile.py`, `hadamard/` | [quant-and-convert](quant-and-convert.md) |
| Sampler, DRY, thought-loop guard, reasoning budget | `generator/sampler.py`, `generator/streaming.py`, `generator/hooks.py` | [generator-and-sampling](generator-and-sampling.md) |
| Regex-ban / slop-list filters | `generator/filters/regex_ban.py`, `slop_list.py` | [generator-and-sampling](generator-and-sampling.md) |
| Streaming/dynamic generator behavior | `generator/streaming.py`, `dynamic.py`, `dynamic_async.py` | [generator-and-sampling](generator-and-sampling.md) |
| Verify a change (tests/harnesses) | `tests/`, `mtp/`, `eval/` | [tests-and-harnesses](tests-and-harnesses.md) |
| max_seq_len / cache sizing surprises | `config.py` (`prepare()` clobber), tabby `model.py` load order | [models-and-loras](models-and-loras.md) |

## Cross-cutting invariants (read before ANY perf/correctness change)

- Graph buffer contract + FI plan contract: hub "Universal rules" and
  [model-and-tp](model-and-tp.md).
- SWA ring-relative positions everywhere (BUG 99): writes, masks, FI
  `window_left = SW-1`, restore coverage gates.
- Master AND worker duplicate paths: a fix to one side of a pack/restore/clone/
  staging path almost always needs the same fix on the other side (`tp_mp.py`).
- Quantized storage representation changes: audit every consumer (clone,
  offload, IPC, gather, restore, drafter feed) — precision travels with the data.
