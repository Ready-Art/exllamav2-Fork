# Architectures, modules, LoRA, vision

## Contents
- [Architecture registry](#architecture-registry)
- [Module map](#module-map)
- [Per-architecture notes](#per-architecture-notes)
- [LoRA](#lora)
- [Vision](#vision)
- [Config gotchas](#config-gotchas)

## Architecture registry

`exllamav2/architecture.py` — `ExLlamaV2ArchParams(arch_string, read_config)`
maps HF `architectures[0]` to layer layout + `lm` flags. Dispatch is a chain of
`if arch_string == ...` blocks (Mistral, Mixtral, Llava, Mistral3, Yi, Orion,
Qwen2/3/3Moe, Qwen2VL/2.5VL, Gemma/2/3/4, …). Key `lm` flags:

| Flag | Meaning |
|------|---------|
| `tp_per_layer_geometry` | Gemma-4: SWA hd256/16kv + full hd512/4kv — per-layer splits. |
| `tp_kv_replicate` | Replicated attention (kv_group path, e.g. Muse). |
| `tp_seqpar_default_off` | Muse: seqpar default OFF (measured gen regression). |
| `tp_no_seqpar` | Qwen4-Exp: residual must stay full-width (hc mix). |
| `gemma4_moe_block` | Gemma-4 MoE variant: torch routing → graphs disabled. |
| `nemochonk` | NemoChonk DSA/GDP/MoE hybrid. |
| `hc_residual` | Qwen4-Exp hyper-connections. |
| `hybrid_linear_attn` (config) | GDN backbones (Qwen3.5/3.8, NemoChonk). |

`exllamav2/config.py` — `ExLlamaV2Config`: reads config.json (incl.
`text_config` nesting), `get_layer_attn_geometry`, rope params, vision keys.

## Module map

| File | Responsibility |
|------|----------------|
| `model.py` | Module list assembly + forward orchestration (see model-and-tp.md). |
| `attn.py` | Attention (see attention-and-kv.md). |
| `mlp.py` / `moe_mlp.py` / `gemma4_moe.py` | Dense MLP / Mixtral-style MoE / Gemma-4 MoE; expert offload via `weight_quant.resolve_moe_offload` (`EXL2_MOE_OFFLOAD` none/N/all; fused decode handle skipped when offloaded → graphs off). |
| `linear.py` | Quantized linear (EXL2/EXL2.5/GPTQ), LoRA hooks, offload staging (pinned-RAM weights, shared GPU staging slot), `tp_load_rank` shard modes. |
| `lora.py` | LoRA load/combine (rank-concat additive merge), gate-fused q_proj path. |
| `gdn.py` | GatedDeltaNet: fused delta scan (`gdn_scan.cu`), conv/ssm state, verify staging (`_stage_put`), rewind. |
| `nemochonk.py` | NemoChonk blocks: DSA indexer (per-head ReLU scoring, top-k), GDP gate/decay + Householder expansion, wide residual, MoE router reads the NORMED PRE-ATTENTION shortcut. |
| `qwen4_exp.py` | Hyper-connection stash + PLE n-gram layers (data-dependent → eager). |
| `ngram_embedding.py` | Engram hashed n-gram tables (Qwen4-Exp; disk/ram/hybrid storage `EXL2_NGRAM_MODE`). |
| `embedding.py` | Token embed (vocab-parallel TP option), embeddinggemma. |
| `rmsnorm.py` / `layernorm.py` / `headnorm.py` / `layer_scalar.py` | Norms (ext kernels), per-layer scalar. |
| `rope.py` / `pos_embedding.py` / `mrope.py` | RoPE params/tables (YaRN via transformers rope_parameters), learned pos, mRoPE (VL). |
| `weight_quant.py` | Weight precision resolution (head int8/q6/int4 HB16), MoE offload resolver. |
| `requant.py` / `qshuffle.py` / `stloader.py` | Requantization, HAD/AWQ permutation shuffles, safetensors loader. |
| `vlm/` | Vision: `vision_tower.py`, `mmprojector.py`, `processor/`, `util.py`. |
| `tokenizer/` | Tokenizer wrappers (HF, tekken). |
| `compat.py` / `util.py` / `version.py` | Compat shims, helpers. |

## Per-architecture notes

- **Gemma-4 (dense 31B)**: 60 layers, 5 SWA (window 1024, hd256, 16 kv) + 1
  full (hd512, 4 kv) repeating; `attention_k_eq_v`; final logit softcap 30.
  MTP via the assistant drafter. Graphs ON (dense).
- **Muse-Glimmer**: replicated attention (kv_group), seqpar default OFF,
  DFlash drafter, SWA hybrid (not yet pooled).
- **NemoChonk-Nano-95B**: DSA full layers (indexer top-k; ReLU before scoring —
  raw dots pick wrong tokens past the dense budget), GDP linear layers, MoE
  (router input = normed shortcut). Paged-hybrid pool forces EAGER (host page
  gather); row path keeps graphs + fused kernels. Reasoning: Muse-style
  to=self channels (tabby parses).
- **Qwen3.5/3.8 (GDN)**: fused scan graph-capturable; warmup cache class must
  match the hybrid geometry (cat-shape mismatch class).
- **Qwen4-Exp**: hyper-connections + PLE → eager; engram tables.
- **Behemoth/Mistral 128B**: hd128 GQA 12, EAGLE drafter, short-context
  serving; int8 FA2/HMMA verify NQ48.

## LoRA

- Combine mode default: rank-concat additive merge (A=[A1;A2], B=[B1|B2]),
  lossless; `lora-merge` style tooling verifies merged delta == sum.
- TP: LoRA shards follow the base linear's shard geometry; gate-fused q_proj
  path for Muse. Drafter is LoRA-free; acceptance drops with LoRA are expected
  (emission stays target-exact).
- Prompt cache keys include the LoRA id/salt (tabby fingerprint) — a LoRA
  change clears/invalidates cached lineages.

## Vision

`vlm/` tower + mmproj projector; config `vision_model_dir`/`vision_model_name`;
mmproj conversion via `convert_*_vision.py` / `conversion/`. Soft-token budget
(`vision_max_soft_tokens`). CPU vision device option for packed rigs.

## Config gotchas

- **`config.prepare()` OVERWRITES `max_seq_len`** from the checkpoint
  (`max_position_embeddings`, incl. `text_config`). Set the user's value AFTER
  prepare; load-time checks that read it before see the MODEL limit (the bogus
  "max_seq_len larger than cache" warning class).
- Cache sizing order: apply `adjust_max_seq_len` BEFORE comparing against
  cache_size in the paged load branch.
- Per-layer geometry models must narrow EACH layer's kv heads by that layer's
  own split (a single split gives zero-width buffers on some ranks).

## Tasks touching these files

| Task | Start at |
|------|----------|
| New architecture | architecture.py block + config.py + module + conversion block_map |
| MoE offload / routing | moe_mlp.py / gemma4_moe.py + weight_quant resolver + graph gates |
| LoRA merge/fuse bugs | lora.py + linear.py shard math (verify delta sums) |
| GDN state / rewind | gdn.py staging + mtp rewind hooks |
| Vision support | vlm/ + config vision keys + mmproj convert |
