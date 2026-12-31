# Model support

Built and tested on **RTX 3090 (sm86)**; other GPUs may work but are untested. The primary,
optimized path is **MP + CUDA graphs + speculative decoding**; single-process TP and non-draft
decoding are functional but secondary.

| Model | Status | Drafter | Notes |
|---|---|---|---|
| **Gemma-4-31B-IT** | **Fully supported** | MTP assistant (`gemma-4-31B-it-assistant`) | EXL2 / EXL2.5 |
| **Muse-Glimmer-1.5-30B** | **Fully supported** | DFlash2 assistant (auto-detected) | EXL2.5; Muse thinking/tool protocol |
| **Mistral-Medium-3.5-128B** | **Fully supported** | EAGLE (Mistral-native fp8) | EXL2.5; dense 128B, YaRN |
| **Llama-3.3-70B-Instruct** / `L3.3-70B-Animus-V18.0` | Supported | EAGLE-3 (`nvidia/Llama-3.3-70B-Instruct-Eagle3`) | EXL2.5; llama3 RoPE; Animus CoT thinking on by default |
| Qwen3.8-27B | Working and coherent — **not fast** | Built-in MTP (batch 1–4) | hybrid GDN backbone |
| Qwen3.8-Flash-Next | Experimental — not finished | Built-in MTP | hyper-connections + QSA + MoE + PLE |
| Gemma-4-26B-A4B-it | Experimental — not finished | — | Gemma-4 attention + parallel MoE block |
| NemoChonk-Nano-95B | Experimental — not finished | Built-in MTP | DSA/GDP hybrid + latent MoE |
| Other EXL2 models | Should work — untested | — | verify correctness yourself |

## Gemma-4-31B-IT — fully supported

`Gemma4ForConditionalGeneration`, **text only** (vision tensors are skipped; passing an image
raises a clear error). Pre-quantized weights:
[ReadyArt/Gemma-4-31B-IT-EXL2-6.0BPW-HB16](https://huggingface.co/ReadyArt/Gemma-4-31B-IT-EXL2-6.0BPW-HB16);
drafter: [google/gemma-4-31B-it-assistant](https://huggingface.co/google/gemma-4-31B-it-assistant)
(939 MB). The model mixes two attention geometries, which is why several internals are per-layer:

| | sliding layers (50) | full layers (10) |
|---|---|---|
| `head_dim` | 256 | 512 |
| kv heads | 16 | 4 |
| RoPE | default, theta 10000 | proportional, 0.25, theta 1e6 |
| `v_proj` | present | absent (`attention_k_eq_v`: V is K) |
| KV cache | ring buffer (window 1024) | full `max_seq_len` |

Both geometries run on FlashInfer on sm86: hd512 full layers use paged decode (including
CUDA-graph mode) and FlashInfer prefill; sliding layers use its windowed kernels. FP16 KV
decode/verify additionally routes through the fork's kvq split-KV flash-decoding kernels
(`EXL2_KV_FP16_KVQ`, default on) so long context keeps near-peak bandwidth.

Use the `gemma4` prompt format:
```
<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n
```

**Untied-head finetunes are supported:** the head loader prefers a distinct `lm_head.weight`
over the tied `embed_tokens` fallback, and head shards stored with a bare `lm_head.weight` key
(some community finetunes) are remapped automatically. Budget ~2.8 GB extra VRAM on the
head-owning rank for an fp16 untied head.

MTP runs on both TP and MP — the assistant drafter cross-attends to the target's live K/V
(distributed cross-attention by default: each rank attends its local KV shard). Setup:
[Drafting](drafting.md); serving config:
[tabbyAPI model support](https://github.com/Ready-Art/tabbyAPI-Fork/blob/ReadyArt/docs/model-support.md).

**GPU count:** 2 / 3 / 4 GPUs supported (uneven KV-head splits work). **5+ GPUs are limited by
the 4 KV heads on the full layers** — every rank must hold at least one KV head on every layer.
See [Multi-GPU inference](multi-gpu.md).

## Muse-Glimmer-1.5-30B — fully supported

Text-only port of `MuseGlimmerForConditionalGeneration` (vision tower skipped, Gemma-4 policy).
Gemma-style sandwich norms (centered `1+w`) + SWA-2048 in a 3:1 sliding:full pattern, with Muse
twists: **scaleless QK-norm** + `qk_scale_factor`, a **sigmoid output gate** from a separate
`gate_proj` (fused into `q_proj` at load), **NoPE full-attention layers** (proportional RoPE
factor 0), a weightless embedding RMSNorm, and `output_multiplier`→softcap-20 logits. MP tensor
parallel with replicated attention (2 KV heads); sequence-parallel prefill defaults **off** on
Muse (`EXL2_TP_SEQPAR=1` opts back in).

**DFlash2 assistant** (`Muse-Glimmer-1.5-30B-assistant`) via `draft_mode: dflash`
(auto-detected from the checkpoint's `dflash_config` under `mtp` mode): block-diffusion drafting
with a two-tap dynamic grouped conv around each sublayer and a low-rank pairwise candidate
selector. `EXL2_DFLASH_TP` (default on) shards the drafter across ranks to cut master-GPU VRAM.
Muse reasoning uses the `to=self` channel protocol — handled by the tabbyAPI fork.

## Mistral-Medium-3.5-128B — fully supported, with EAGLE

Dense 128B `MistralForCausalLM` (text-only): 88 layers, 96 query / 8 KV heads, head_dim 128,
vocab 131072, hidden 12288, **YaRN** rope (`rope_parameters`, factor 64, orig 4096, beta_fast 4).
Supported on **EXL2.5**: conversion (`-x25u` uniform fast lane), MP tensor parallel, and INT8 KV
cache at head_dim 128.

**EAGLE drafter** (`draft_mode: eagle`, the Mistral-native fp8 EAGLE checkpoint): EAGLE-1
feature-recurrence drafting with TP-sharded head option, INT8/Q6/INT4 weights, per-side own-KV
precision, whole-window CUDA graph. See [Drafting](drafting.md).

Text-only community finetunes of this base (e.g. TheDrummer/Behemoth-128B-v3) share the geometry
and load through the same path. The earlier Behemoth-R1-123B-v2 lineage (vocab 32768, no YaRN)
is **not** compatible with this EAGLE drafter. For very large models, split measurement from
quantization — see [Conversion](conversion.md).

## Llama-3.3-70B-Instruct / Animus finetune — EXL2.5 + EAGLE-3

Dense 70B `LlamaForCausalLM` (the fork's default architecture): 80 layers, 64 query / 8 KV
heads, head_dim 128, hidden 8192, vocab 128256, **llama3 RoPE** (factor 8, low/high freq 1/4,
orig 8192, theta 500000 — bit-matched to transformers), untied `lm_head`. Supported on
**EXL2.5**: conversion (`-x25u 6 -x25g 128 -x25h -x25a -hb 16`), MP tensor parallel, INT8/INT4
KV. No architecture-specific code was needed — the EXL2.5 fast lane is architecture-agnostic.

**EAGLE-3 drafter** (`draft_mode: eagle`, auto-detected): **this implementation is based on
[`nvidia/Llama-3.3-70B-Instruct-Eagle3`](https://huggingface.co/nvidia/Llama-3.3-70B-Instruct-Eagle3)**
and is validated for that base **and its finetunes**, specifically the
**`L3.3-70B-Animus-V18.0`** Llama-3.3-70B finetune. Single-final-hidden EAGLE-3 (rides the
EAGLE-1 state plumbing); INT8/INT4 drafter weights quantized on CPU. See [Drafting](drafting.md).

**Animus CoT thinking:** the `L3.3-70B-Animus-V18.0` finetune (and only this finetune, not the
rest of the Llama-3.3 family) defaults to thinking ON — the tabbyAPI container detects it and
applies `chat_template_kwargs: {enable_thinking: true, preserve_thinking: true}` and
`skip_special_tokens: false`. Its template uses Qwen3-style ` / ` CoT spans
(tokens 128011/128012); set `reasoning: true` to stream them as `reasoning_content`.

## Qwen3.8-27B — working and coherent, but not fast

[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (`Qwen3_5ForConditionalGeneration`,
text-only) is a **hybrid linear-attention backbone**, structurally different from Gemma-4:

- **64 layers**: 3× *gated delta net* (linear attention) then 1× output-gated full attention,
  repeating (16 full-attention layers). Delta-net layers carry **no K/V cache** — a depthwise
  short-conv state plus a fp32 recurrent state per value head (`exllamav2/gdn.py`). Decode/verify
  runs a **fused CUDA C++ delta-scan kernel** (`gdn_scan.cu`); chunked torch remains for long
  prefill and as the `EXL2_GDN_CUDA=0` fallback. **No Triton, no trellis.**
- **Full-attention layers**: output-gated q (`q_proj` 2× wide, sigmoid gate), per-head q/k
  RMSNorm (zero-centered `1+w`), partial NEOX RoPE (64 of 256 dims, theta 1e7).
- **Hybrid cache** (`ExLlamaV2Cache_Hybrid`): fp16/int8 K/V on full layers + conv/recurrent state
  on linear layers, one-deep backup for token healing, verify staging for speculative rejection.
- **TP/MP**: delta net shards by value-head groups (ranks never exchange recurrent state);
  hybrid MP CUDA graphs enabled (restore-needed rounds run eager). SP is not wired for hybrids.
- **Built-in MTP** (`mtp_qwen35.py` + `mtp_builtin_mp.py`): the drafter is a single decoder layer
  shipped inside the checkpoint (`mtp.*`). Enable with `draft_model.draft_mode: mtp` and **no**
  `draft_model_name`. **Batch 1–4**: per-row draft KV, per-row GDN staging/rewind, batched
  drafter decode. Honors `sparse_draft_head`, `mtp_weights` (int8/q6/int4), `mtp_int8_kv`.

Output is coherent — greedy and sampled, single and multi-batch — and prompt-cache offload
carries the GDN state. **Performance is below the fully-supported models**: the verify forward
(quant GEMM + collectives + attention) dominates the MTP round, and long-context speed has not
received the same optimization pass. Expect correct output, not class-leading tok/s.

## Experimental models — not finished

These architectures are implemented but **experimental and not finished**; expect rough edges,
missing optimizations, and open validation items. Do not rely on them for serving yet.

- **Qwen3.8-Flash-Next** (`Qwen4ExpForConditionalGeneration`, `qwen4_exp.py`): 125B total / ~6B
  active + 51B hashed n-gram table + 4B built-in MTP. 4-stream hyper-connections, GDN hybrid
  (sigmoid gated norm), QSA indexed sparse attention (top-512 blocks), 512-expert MoE + sigmoid
  shared expert, PLE n-gram embeddings (`convert_ngram`, disk/RAM/hybrid host storage — never
  VRAM). MP: seqpar off, attention/HC/PLE replicate, GDN shards by value heads.
- **Gemma-4-26B-A4B-it** (`enable_moe_block`, `gemma4_moe.py`): Gemma-4 attention plus a parallel
  per-layer MoE block (128 experts top-8 + dense MLP branch). CUDA graphs disabled for the MoE
  block (data-dependent torch routing).
- **NemoChonk-Nano-95B** (`nemochonk.py`): DSA indexed attention + GDP linear layers + latent
  MoE, built-in MTP, Pixtral-style vision. Long-context behavior and paged-hybrid performance
  are open work items.

## Related

[Installation](installation.md) · [Drafting](drafting.md) · [Multi-GPU inference](multi-gpu.md) ·
[EXL2.5 format](exl25-format.md) · [Conversion](conversion.md)
