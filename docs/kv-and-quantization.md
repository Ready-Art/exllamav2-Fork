# KV & weight quantization

All quantization features are **opt-in, default fp16/off**; the fp16 paths are byte-identical
when disabled. Each is independent — enable any combination. Serving keys live in tabbyAPI's
`model:` / `draft_model:` config; env vars work standalone.

## Quantized KV cache (per-side precision + separate SWA rings)

Ampere has no FP8, so K/V are quantized to symmetric **per-group integer + fp16 scales**
and read by custom split-KV attention kernels (GQA, graph-safe, per-row kv_lens + row_map).
Four precisions, **chosen independently for K and V**, and **separately for the sliding-window
layers**:

| Precision | Storage | KV VRAM vs fp16 | Notes |
|---|---|---:|---|
| `fp16` | 16-bit | — | default |
| `int8` (`q8`) | 1 byte/value | ~−50% | the original INT8-primary mode; fastest quantized path |
| `q6` | 4 values / 3 bytes | ~−62% | between int8 and fp16 in accuracy |
| `int4` (`q4`) | 2 nibbles / byte | ~−75% | coarsest; A/B against q6/int8 |

Scale granularity: `int8` defaults to one scale per (token, head) (`EXL2_KV_INT8_GROUP=0`);
`q6`/`int4` default to **per-group(32)** along head_dim (`EXL2_KV_Q_GROUP`) — a ±31 / ±7 range
needs a finer scale than a whole head to stay faithful. The group must divide head_dim and be a
multiple of the kernel's per-lane dim stripe (`head_dim/32`); illegal values fall back to per-head.

**Configuration** (tabbyAPI `model:` keys → env):

| Config key | Env | Scope |
|---|---|---|
| `kv_cache` | `EXL2_KV` | full-attention layers, both K and V |
| `kv_cache_k` / `kv_cache_v` | `EXL2_KV_K` / `EXL2_KV_V` | one side, overrides `kv_cache` |
| `swa_kv_cache` | `EXL2_KV_SWA` | sliding-window layers, both sides |
| `swa_kv_cache_k` / `swa_kv_cache_v` | `EXL2_KV_SWA_K` / `EXL2_KV_SWA_V` | one side of the SWA rings |
| `kv_cache_int8: true` | `EXL2_KV_INT8=1` | legacy alias for `kv_cache: int8` |

```yaml
model:
  kv_cache_k: fp16      # K exact — it carries most of the attention-logit error
  kv_cache_v: q6        # V compressed
  swa_kv_cache: int4    # sliding-window rings, separate budget
```

An explicit `kv_cache*` key overrides the legacy `kv_cache_int8` bool. A launch-time `EXL2_KV*`
env var survives when the corresponding config key is absent.

**Why SWA is separate:** on a hybrid model (Gemma-4-31B: 50 of 60 layers sliding) the rings are
the majority of layers, so quantizing them is often the bigger VRAM win. Their error is also
bounded by the window — it cannot accumulate over the whole context — which makes them more
tolerant of coarse precision than full-attention layers. Rings are depth-bounded, so at long
context the full layers still dominate total bytes.

**Primary storage, no shadow.** A quantized side is the **only** full-depth storage for that
side — no fp16 copy is kept alongside, so the VRAM saving is real and the decode/verify KV read
shrinks with it. fp16 full-depth buffers exist only as **transient prefill staging** (prefill
kernels read fp16): materialized lazily per layer, each chunk quantized into the primary as it
lands, freed when prefill ends (`EXL2_KV_LAZY_STAGING`, default on). A **fp16 side of a
mixed-precision layer is persistent storage**, not staging. Quantized SWA rings shift
page-aligned over the packed stripes *and* their scales.

**Kernel dispatch.** Symmetric `int8`/`int8` keeps the original verified kernels: decode uses a
multi-warp CUDA-core kernel (`int8_attn_fast`), and MTP verify on hd512 windows whose
per-kv-head query count is 16/32 (Gemma-4 W=1/W=3) uses an **FA2-style pipelined tensor-core
kernel** (`int8_attn_fa2`, `mma.m16n8k16` + `cp.async`); other verify geometries fall back to
the warp kernel. Every other combination — q6, int4, mixed K/V, quantized SWA rings — is served
by the generic `kvq_attn` kernel (`cuda/kvq.cu`, templated head_dim × K-bits × V-bits, optional
sliding-window clamp). **q6/int4 verify therefore runs on CUDA cores, not the tensor-core FA2
path** — measure total MTP tok/s, not just VRAM, before choosing them at hd512.

**FP16 KV keeps long-context speed too:** fp16 full-layer decode/verify routes through the same
kvq split-KV flash-decoding with fill-targeted splits (`EXL2_KV_FP16_KVQ`, default on; `=0`
restores the FlashInfer wrappers for A/B). The FlashInfer graph-mode decode wrapper is pinned to
`num_splits=1` for graph safety, which streams the whole prefix in one CTA per head at long
context — the kvq path removes that wall.

Kill switches / A-B: `EXL2_INT8_FA2=0` falls back to HMMA, `EXL2_INT8_HMMA=0` then to the warp
kernel.

Batch-safe (per-row kv_lens + row_map). Row clone, prompt-boundary ring snapshot/restore, and
the RAM/disk offload tiers are precision-agnostic: packed width, dtype and scale rank travel
with the tensors, so a bundle restores byte-exactly at any precision combination. With MTP,
symmetric-int8 full layers + fp16 SWA rings pipe INT8 directly to the drafter's shadow (half the
pipe bytes); **any other combination gathers as fp16** ("deq" mode) — correct, but more pipe bytes.

Supported head_dim: **64 / 128 / 256 / 512** (per layer — a layer with another head_dim stays
fp16). Models with attention logit softcapping stay fp16. Quantized KV is served on the
**TP/MP path**; the single-process scalar forward still reads fp16 rings.

## Weight-only lm_head precision (HB16 checkpoints)

`EXL2_HEAD_WEIGHTS=int8|q6|int4` (tabbyAPI `model.head_weights`; legacy `head_int8: true` = int8)
quantizes the **fp16 (HB16) lm_head** at load to symmetric per-group weight-only quant + fp16
scales and **drops the fp16 copy**:

| Mode | Group | Packing | Head VRAM (vocab-parallel Gemma-4-31B) |
|---|---:|---|---|
| `int8` | 128 | 1 byte/weight | 672 → 336 MB/rank (~−50%) |
| `q6` | 32 | 4 weights / 3 bytes | 672 → ~252 MB/rank (~−62%) |
| `int4` | 32 | 2 nibbles / byte | 672 → ~189 MB/rank (~−72%) |

The logits GEMV weight traffic drops accordingly (decode, MTP verify, prefill last-token
logits; fp32 accumulate, graph-capturable). LoRA replacement heads stay fp16. HB8/HB6 quantized
heads are untouched (still unsupported on MP — use `-hb 16`). Coarser logits move MTP/EAGLE
acceptance more: q6 sits between int8 and int4 — A/B on your workload.

Drafter weight/KV precision (`mtp_weights`, `mtp_int8_kv`, EAGLE own-KV) and the sparse draft
head's subset precision: see [Drafting](drafting.md).

## MoE expert CPU/RAM offload (by expert count)

`EXL2_MOE_OFFLOAD` (tabbyAPI `model.moe_offload_experts`) keeps the **last N experts of every
MoE layer in pinned host RAM**: `0`/`none` = all resident (default), integer `N` = last N per
layer, `all` = every expert. One GPU staging slot per projection is **shared** across the
offloaded experts of a layer, H2D-filled on demand when routing selects a cold expert — GPU
holds one expert's data, not N. Offload forces the per-expert torch loop (the fused MoE kernels
need every expert resident): slower decode, much lower VRAM — the trade-off for fitting large
MoE models on small cards. Applies to Qwen3/Qwen4-Exp MoE, Gemma-4 MoE and NemoChonk's latent
MoE.

**MP:** MoE runs with **replicated experts** by default (every rank holds the full MoE);
offload moves cold experts to pinned RAM on each rank. Resident experts use the graph-safe
fused kernel (TP graphs stay on); offloaded MoE runs eager (data-dependent routing + H2D
staging cannot be baked into a graph). **NemoChonk always shards its experts**, so its offload
moves each rank's own shard (~world× less RAM/PCIe traffic).

**Expert TP sharding (experimental):** `EXL2_MOE_TP_SHARD=1` (default 0) splits each expert's
FFN across ranks (column-parallel w1/w3, row-parallel w2) — ~world× less expert VRAM/RAM.
A Qwen3-family MP attention parity gap is still open, so sharded Qwen3 output is not yet
verified coherent — keep it opt-in. Gemma-4 (the tested family) is unaffected.

## Unified paged KV pool (MP)

`EXL2_KV_POOL=1` (tabbyAPI `model.unified_kv_cache: true`) replaces the static per-slot
full-depth K/V rows with one **vLLM-style shared page arena** per rank: slots take only the
pages they need, freed capacity holds salt-tagged idle lineages, and every page carries the
tenant identity (`cache_salt` + LoRA) so there are no cross-tenant reads or dedup. MP-only;
default off. `EXL2_KV_POOL_IDLE` sets the retained idle-lineage count per rank.

**Hybrid backbones (NemoChonk, Qwen4-Exp):** supported via `ExLlamaV2Cache_PagedHybrid`. Only
the full-attention DSA/QSA layers' per-token K/V is pooled; the GDN/GDP recurrent state,
indexer raw-key history and PLE conv state stay per-slot (recurrent state is not per-token
poolable). **FP16 KV only** for pooled hybrids; int8-primary pooling is a follow-up. Because
the DSA/QSA page gather/scatter is host page-table work, **TP graph capture is disabled** for a
hybrid on the pool (it runs eager); the row-path hybrid keeps its fused kernels + graphs.
SWA hybrids (Muse-Glimmer) are not yet pooled.

**Prompt-cache parity:** the cold tiers carry the hybrid per-slot state too — pack/restore/clone
includes the indexer raw-key history and the recurrent state alongside the gathered K/V.
Without this a restored hybrid lineage would attend the wrong tokens once `kv_len > budget`.

## Quick configuration

| Feature | TabbyAPI option | Env var | Effect | VRAM |
|---|---|---|---|---|
| Target KV INT8 **primary** | `model.kv_cache_int8: true` or `kv_cache: int8` | `EXL2_KV_INT8=1` / `EXL2_KV=int8` | decode + verify read INT8 (full layers) | **−~50% KV** |
| Target KV **q6 / int4** | `model.kv_cache: q6` \| `int4` | `EXL2_KV=q6` \| `int4` | finer VRAM/quality trade; CUDA-core verify | **−~62% / −~75% KV** |
| **Per-side** K/V precision | `model.kv_cache_k: fp16` + `kv_cache_v: q6` | `EXL2_KV_K` / `EXL2_KV_V` | K exact, V compressed | mixed |
| **SWA-ring** precision | `model.swa_kv_cache[_k\|_v]` | `EXL2_KV_SWA[_K\|_V]` | sliding layers quantized independently | **−50…75% ring KV** |
| Weight-only **lm_head** | `model.head_weights: int8\|q6\|int4` | `EXL2_HEAD_WEIGHTS` | faster logits GEMV | **−50…72% head** |
| MTP drafter **weights** | `draft_model.mtp_weights: int8\|q6\|int4` | `EXL2_MTP_WEIGHTS` | less draft weight traffic | **−62…72% drafter weights** |
| MTP KV INT8 **primary** | `draft_model.mtp_int8_kv: true` | `EXL2_MTP_INT8_KV=1` | halved long-ctx draft KV read | **−~40% MTP shadow** |
| EAGLE **own-KV** precision | `draft_model.mtp_kv_cache[_k\|_v]` | `EXL2_EAGLE_KV[_K\|_V]` | fp16/int8/q6/int4, per side | **−50…75% own KV** |
| MoE expert offload | `model.moe_offload_experts: N` \| `all` | `EXL2_MOE_OFFLOAD` | fit big MoE on small cards | experts → host RAM |
| Unified paged pool | `model.unified_kv_cache: true` | `EXL2_KV_POOL=1` | shared page arena, salt-isolated | elastic per-slot |

Example `config.yml` (MP + MTP, INT8 features on):

```yaml
model:
  model_name: Gemma-4-31B-IT-EXL25-6U-HAD-AWQ-HB16
  backend: exllamav2
  tensor_parallel: true
  tensor_parallel_backend: mp
  gpu_split: [22, 22, 22, 22]
  cache_size: 160000
  kv_cache_int8: true          # target INT8-primary KV (decode + verify; −KV VRAM)
  # moe_offload_experts: 8     # for MoE models: last 8 experts/layer -> pinned RAM
draft_model:
  draft_mode: mtp
  draft_model_name: gemma-4-31B-it-assistant
  draft_num_tokens: 3
  mtp_draft_graph: true
  mtp_int8_weights: true       # drafter INT8 GEMVs
  mtp_int8_kv: true            # drafter INT8-primary KV shadow
```

Or purely via environment (no tabbyAPI): `EXL2_KV_INT8=1 EXL2_MTP_INT8_W=1 EXL2_MTP_INT8_KV=1
EXL2_MOE_OFFLOAD=8`.

**Which KV mode to pick:** both the target cache and the MTP shadow are **PRIMARY** — the
quantized copy replaces the fp16 one, so both **reduce** VRAM. For a finer trade than int8, use
`q6` (~−62%) or `int4` (~−75%), and set the sliding-window rings separately with `swa_kv_cache`.
K and V can differ — `kv_cache_k: fp16` + `kv_cache_v: q6` keeps the attention logits exact while
compressing the value read. Mind the kernel-dispatch caveat above (q6/int4 verify runs on CUDA
cores at hd512).

## Related

[Drafting](drafting.md) · [Prompt cache](prompt-cache.md) · [EXL2.5 format](exl25-format.md) ·
[Environment variables](environment-variables.md)
