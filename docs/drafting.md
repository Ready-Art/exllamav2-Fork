# Speculative decoding (drafting)

Every emitted token comes from the **target's verified logits** — the output distribution is
exactly target-autoregressive, regardless of drafter precision or acceptance rate. Drafting
only changes speed.

## The MTP protocol

A drafter proposes a window of W tokens; the target verifies all W+1 positions (including the
bonus) in **one batched forward**; accepted tokens are emitted, rejected ones rewind the cache
and state. Two acceptance schemes:

- **MP (primary): probabilistic speculative acceptance.** Accepted drafts keep the correct
  target probability; deviations resample from the target's residual distribution — no
  recommit cost. Works greedy and sampled.
- **SP: exact resync.** Every sampled deviation costs a rewind-and-recommit (correctness
  guarantee), so sampled throughput drops toward plain decode at short context.

Caveats that affect usage:

- **Acceptance-dependent.** Speed scales with how many drafted tokens the target accepts.
  Predictable content and low temperature run faster; diverse prose accepts less than
  structured/repetitive prompts.
- **Short context:** per-round fixed costs (KV gather/rewind, verify-window attention) can
  make MTP slower than plain decode at a few hundred tokens.
- **Window width:** `draft_num_tokens: 3` is a good default for prose; larger windows favor
  DFlash. Tune on your workload.

## Drafter families

| Family | Enable | Notes |
|---|---|---|
| **Gemma-4 assistant (MTP)** | `draft_mode: mtp` + `draft_model_name: gemma-4-31B-it-assistant` | 4-layer cross-attention drafter reading the target's live KV |
| **Built-in MTP** | `draft_mode: mtp`, **no** `draft_model_name` | checkpoint ships an `mtp.*` module (Qwen3.8-27B, Flash-Next, NemoChonk) |
| **DFlash / DFlash2** | `draft_mode: dflash` (auto-detected under `mtp`) | block-diffusion: a whole block in one parallel pass |
| **EAGLE** | `draft_mode: eagle` + EAGLE-1 checkpoint | EAGLE-1 feature recurrence, own KV |
| **EAGLE-3** | `draft_mode: eagle` + EAGLE-3 checkpoint (auto-detected) | single-final-hidden EAGLE-3, own KV; based on `nvidia/Llama-3.3-70B-Instruct-Eagle3` |

### Gemma-4 assistant

Cross-attends to the target's last full + last sliding layer KV — it has **no own KV**, so the
target's `kv_cache` / `swa_kv_cache` settings are what matter. **Distributed cross-attention**
(`EXL2_MTP_DIST_XATTN`, default on): the master broadcasts queries, every rank attends its
local KV head shard, NCCL combines the partials — KV never crosses the wire. Works with fp16
and quantized target KV. `mtp_tp: true` shards the drafter's vocab head across ranks.

The **whole-window draft CUDA graph** (`mtp_draft_graph` / `EXL2_MTP_DRAFT_GRAPH`, default on)
captures all W steps + head + argmax with on-device chaining; per round only the base
token/state and KV lengths are refreshed. Covers scalar B=1 and batch. With distributed
cross-attention (the default) the graphed attention reads each rank's **native** KV shard —
kvq split-KV for the full layer, a graph-mode FlashInfer wrap for the SWA ring — so **fp16 and
quantized KV both graph, with no gathered shadow**.

### Built-in MTP

The drafter loads from the checkpoint's `mtp.*` tensors (converter passes them through fp16).
On MP it runs behind `BuiltinMTPMPAdapter`: own draft KV on the master rank; the target's
GDN/PLE recurrent state is staged during verify on every rank and restored exactly by the
distributed rewind, so rejected drafts never corrupt the backbone. Qwen3.8-27B supports
**batch 1–4** (per-row draft KV + per-row GDN staging); Flash-Next is single-sequence.
Prompt-cache RAM offload carries the drafter own-KV and the hybrid recurrent state.

### DFlash / DFlash2

[DFlash](https://huggingface.co/z-lab/gemma-4-31B-it-DFlash) (z-lab,
[paper](https://arxiv.org/abs/2602.06036)) denoises a whole block — one anchor token plus up to
15 mask tokens — in **one parallel forward**, conditioned on the target's residual streams at
six layers. Draft cost is ~flat in window width, which is where DFlash wins over MTP at large
windows. **DFlash2** (the Muse-Glimmer assistant) adds a two-tap dynamic grouped conv around
each sublayer and a low-rank pairwise candidate selector; auto-detected from the checkpoint's
`dflash_config`.

VRAM: the drafter needs ~6.6 GB extra on its device at 32k cache (~9.2 GB at 160k) — on 2-GPU
splits set `draft_device` to a worker GPU. `EXL2_DFLASH_TP` (default on) shards the DFlash2
drafter across the MP ranks (Megatron col/row-parallel projections, head-local KV ring; draft
logits reuse the target's resident vocab-parallel head shards), cutting master-GPU VRAM
substantially; falls back to master-only when the layout gates aren't met. DFlash drafts
eagerly; prompt-cache cold tiers exclude DFlash lineages.

### EAGLE

EAGLE-1 (single final hidden state, feature recurrence, chain drafts) with its **own KV**.
The fp16 layer originals are dropped at load (quantization runs on CPU) — a 128B target leaves
no GPU room for both. m≤16 runs weight-only kernels; prefill block-dequantizes to fp16 + cuBLAS.
`EXL2_EAGLE_TP=1` (opt-in) TP-shards the drafter weights + own-KV across ranks.

**Own-KV precision:** `draft_model.mtp_kv_cache[_k|_v]` → `EXL2_EAGLE_KV[_K|_V]`, same
fp16/int8/q6/int4 options as the target cache, K and V independent; quantized copy is primary.
int8 group defaults to 32 (`EXL2_EAGLE_KV_GROUP` — EAGLE's `fc_in` amplifies activation
outliers, so a single per-head scale over 128 dims collapses drafts); q6/int4 use
`EXL2_EAGLE_KV_Q_GROUP` (default 32). Legacy `mtp_int8_kv: true` = int8/int8.

Diagnostics (all default off): `EXL2_EAGLE_VERIFY` (load-time verify warmup),
`EXL2_EAGLE_DEBUG_TOKENS` (per-round draft-vs-target comparison), `EXL2_EAGLE_TORCH_ATTN`
(torch-reference attention A/B), `EXL2_EAGLE_HEAD_CHECK` (periodic top-5 + KV RMS dump).

### EAGLE-3

**This EAGLE-3 implementation is based on
[`nvidia/Llama-3.3-70B-Instruct-Eagle3`](https://huggingface.co/nvidia/Llama-3.3-70B-Instruct-Eagle3)**
(the NVIDIA TensorRT Model Optimizer EAGLE-3 head for Llama-3.3-70B-Instruct), and is validated
for that base model **and its finetunes** — specifically the
`L3.3-70B-Animus-V18.0` Llama-3.3-70B finetune. It is auto-detected from the checkpoint's
`config.json` (`LlamaForCausalLMEagle3` / `eagle_config`) under the same `draft_mode: eagle`.

This is the **single-final-hidden** EAGLE-3 variant (`eagle3_layers_to_capture: [-1]`): the
target pipes its final **post-norm** hidden exactly like EAGLE-1, so it rides the same MP/TP
state plumbing (no multi-layer aux taps). Inside the drafter the `fc` (3H→H) fuses that hidden
**repeated 3×**; the `midlayer` norms the embed and fused halves separately (`input_layernorm` /
`hidden_norm`), q/k/v read 2H, and the residual is the un-normed fused hidden. Recurrence is on
the drafter's **pre-norm** output (fc is applied only to the target hidden, not the recurrence).
The draft `lm_head` is the drafter's **own** (full 128256 vocab here, so no `d2t` remap); the
target's embed is reused. Weights load from `model.safetensors` (`fc`, `midlayer.*`, `norm`,
`lm_head`; F32→fp16).

Same weight/KV precision options as EAGLE-1 (`mtp_weights: int8|q6|int4`, quantized **on CPU**;
own-KV `mtp_kv_cache`). The **whole-window draft CUDA graph works for EAGLE-3 in scalar and
batch mode** (`EXL2_MTP_DRAFT_GRAPH=1`, default): the graph's state buffer stays H-wide, the
3× target-hidden repeat is applied *inside* captured step 0, and the recurrence feeds back the
H-wide pre-norm hidden — so the 3H→H transition is captured cleanly (CPU batch free-run parity
vs the reference: logits cos ≥0.99999, argmax 1.0). `EXL2_EAGLE_TP` weight sharding remains
master-only for EAGLE-3 (its own full-vocab head + 3H fc are not wired for the target-vocab-shard
TP scheme); the master-local draft graph still captures.

> Acceptance note: the NVIDIA head was trained on **base** Llama-3.3-70B-Instruct. On a finetune
> (e.g. Animus, which adds Qwen3-style CoT) acceptance can be lower than on the base — expected
> transfer behaviour, not a fault. Verification keeps the emitted distribution exact regardless.

## Drafter weight & KV precision

- **`mtp_weights: int8|q6|int4`** (`EXL2_MTP_WEIGHTS`; legacy `mtp_int8_weights: true` = int8):
  weight-only quantized GEMVs (custom CUDA kernels, fp32 accumulate). Applies to **all**
  drafters (assistant, built-in, EAGLE, DFlash) and the sparse-head subset GEMM. INT8:
  per-output-row scales on assistant/built-in, per-group(128) on EAGLE/DFlash; q6/int4:
  per-group(32). Halves (or better) the drafter weight read; coarser draft tokens can shift
  the **acceptance rate** — never the output distribution. A/B on your workload.
- **`mtp_int8_kv: true`** (`EXL2_MTP_INT8_KV`): semantics differ by drafter —
  - *assistant*: the gathered full-layer K/V shadow becomes **INT8-primary** (~−40% shadow
    VRAM); clone/offload/restore move INT8; cross-attention reads it with the split-KV INT8
    flash-decode kernel. Direct INT8 pipe applies to symmetric-int8 full layers + fp16 SWA
    rings; other target precisions gather as fp16.
  - *built-in*: keeps an INT8 copy of the drafter's **own** KV (read on T=1 draft steps;
    multi-token prefill/commit stays fp16) — it *adds* ~50% of the own-KV VRAM.
  - *EAGLE*: legacy alias for `mtp_kv_cache: int8`.

## Sparse draft head

`sparse_draft_head: N` (`EXL2_SPARSE_DRAFT_HEAD`) restricts the drafter's vocab head to the N
most-frequent observed tokens, shrinking the draft GEMV. The target's full head still verifies.

- Activates after **256** observed tokens (`EXL2_SPARSE_MIN_OBSERVED`).
- **Miss-gate:** if the target's chosen token falls outside the subset too often, the head
  disables itself and re-enables after a cooldown (`EXL2_SPARSE_REENABLE_TOKENS`, default 8192).
- **Subset precision:** `sparse_weights` (`EXL2_SPARSE_WEIGHTS`) — fp16/int8/q6/int4,
  independent of the drafter layers; unset follows `mtp_weights`. Re-quantized from fp16 head
  rows on every rebuild.

## Related

[Model support](model-support.md) · [KV & weight quantization](kv-and-quantization.md) ·
[Prompt cache](prompt-cache.md) · [Features](features.md) ·
[Environment variables](environment-variables.md)
