# Prompt cache & multi-batch

Serving-side concurrency and conversation caching on the **MP + MTP** path. Configuration keys
are tabbyAPI `model:` options; env overrides work standalone. The serving glue (scheduler,
reuse gates, cold stores) lives in
[tabbyAPI-Fork](https://github.com/Ready-Art/tabbyAPI-Fork) — see its
[prompt-cache & scheduler page](https://github.com/Ready-Art/tabbyAPI-Fork/blob/ReadyArt/docs/prompt-cache-and-scheduler.md).

## Multi-batch

`max_batch_size: N` runs several jobs concurrently, one cache row (slot) per job, through
`MTPMPBatchDriver`:

- Batched graphed verify rounds (`(B, W+1)` rows, one CUDA graph per batch size) with per-row
  acceptance/rewind/sampling; every round runs at the full active batch size (burst-drain
  scheduling — staggered admissions cannot desync rows into solo rounds).
- **Per-slot append-only prompt cache**: strict-prefix continuations, prompt-boundary ring
  restore, partial-prefix reuse for edited turns.
- **Cross-slot shared-prefix KV cloning**: physical copies — slots never share live K/V, so
  conversations cannot cross-contaminate. LoRA identity travels with a cloned lineage.
- Batched drafter with whole-window CUDA graphs, sparse draft head, threaded acceptance (same
  kernels, same draw order, same distribution).

VRAM scales per slot (roughly ~1.2 GB/row at 32k context on 4 GPUs, ~5 GB/row at 160k — less
with quantized KV). Batch 4 fits 24 GB cards at `cache_size: 32768` on 4 GPUs; on 2 GPUs halve
the per-slot budget again. Assistant-drafter MTP is the primary multi-batch path; hybrid
backbones (Qwen3.8-27B built-in MTP) support batch 1–4 with per-row GDN staging; DFlash is
single-sequence.

## Continuation reuse

A continuation reuses the slot's cached prefix and prefills only the new tokens. Reuse is
**strict-prefix only** and gated on sliding-window ring coverage — a prompt that diverges
inside the cached prefix resets and re-prefills (correctness first). For hybrid GDN backbones
the recurrent state cannot be truncated, so diverging prompts reset to the prompt-boundary
snapshot or re-prefill; thought-stripped / re-rendered continuations restore via the boundary
ring snapshot.

## Prompt-cache RAM offload

`prompt_cache_offload: true` + `prompt_cache_ram_limit_mb` tier idle prompt-cache lineages to
host RAM so the VRAM context budget is not a hard cap on how many conversations stay cached
(e.g. when sharing the API).

- Each rank stores its own K/V slice worker-locally (K/V never crosses the process pipe);
  restores are byte-identical and run between rounds — no VRAM allocation, no graph disturbance.
- The RAM cap is **global to the whole server** (master + all workers), enforced by the
  scheduler's cold store with LRU eviction.
- **Duplicate lineages are never stored twice**: an offload identical to an already-cached
  sequence (same tokens, LoRA identity and cache state) is skipped and the existing entry's
  LRU clock refreshed; a same prompt with a different generation is a distinct lineage.
- Failure-soft: a failed restore drops the entry and re-prefills.
- Built-in Qwen3.5/3.8 MTP supported (bundle carries the drafter own-KV row + hybrid recurrent
  state). DFlash excluded.

`cache_size` stays the per-row VRAM depth — RAM extends the *number* of cached lineages, not a
single conversation's attendable depth. Kill switch `EXL2_PROMPT_OFFLOAD=0`; decision logging
`EXL2_OFFLOAD_DEBUG=1`.

## Prompt-cache DISK tier

`prompt_cache_disk_path` + `prompt_cache_disk_limit_mb` (hard byte cap, default 100 GB) add an
NVMe/SSD tier under the RAM cold store. Works as **VRAM+DISK** (`prompt_cache_offload: false`)
or **VRAM+RAM+DISK** (both; RAM-cap evictions tier the coldest lineage to disk instead of
dropping it). Same LRU semantics at both levels; the disk never overfills past the cap.

Each rank writes/reads its **own shard files in parallel** — the KV never crosses the process
pipes. Prompts are identified from a tiny in-RAM index (token ids + metadata), never by reading
the multi-GB payloads. The disk cache is **ephemeral**: wiped on server restart and model
change. Failure-soft like the RAM tier. Env: `EXL2_PROMPT_DISK_PATH`, `EXL2_PROMPT_DISK_LIMIT_MB`,
`EXL2_PROMPT_RAM_LIMIT_MB` (0 ⇒ VRAM+DISK); kill switch `EXL2_PROMPT_DISK=0`. DFlash excluded;
hybrid GDN + built-in MTP supported.

## Prompt-cache V2 split store

A second, optional cold-store system: `prompt_cache_v2_metadata_path` (SSD/NVMe lookup index)
+ `prompt_cache_v2_data_path` (high-bandwidth low-IOPS volume, e.g. a RAID0 HDD array, for the
K/V payloads) + `prompt_cache_v2_limit_mb`. When enabled it **disables the first system**, keeps
**no prompt cache in RAM**, and survives restarts AND reboots (fsynced shards, atomic index
replace). Same strict-prefix matching and duplicate suppression.

## Precision-agnostic bundles

Both tiers store the KV at its **live precision**: full-attention layers carry their quantized
stripes + per-side scales when `kv_cache*` is set (fp16 otherwise), sliding-window rings carry
their own `swa_kv_cache*` precision, and GDN state is conv fp16 / ssm fp32. Quantizing the cache
therefore shrinks the cold tiers too. Packed width, dtype and scale rank travel with the
tensors, so a bundle restores byte-exactly at any K/V combination.

## Per-tenant isolation

`cache_salt` tags every lineage and every pooled page: matching, cloning and dedup never cross
salts (or LoRA identities). Use it to isolate tenants on a shared server.

## Related

[Multi-GPU inference](multi-gpu.md) · [KV & weight quantization](kv-and-quantization.md) ·
[Features](features.md) · [Environment variables](environment-variables.md)
