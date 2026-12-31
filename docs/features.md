# Serving features

Opt-in features on the MP + MTP path. Defaults preserve the verified single-job behavior;
each feature is independent. Serving keys are tabbyAPI `model:` / `sampling:` options.

## Priority prompt scheduler

`priority_queue: true` — shortest-prompt-first admission with a small micro-batch window
(`batch_window_ms`), so short requests are not stuck behind multi-second long prefills.

- **Reprocess-abuse penalty:** long prompts that repeatedly FULLY re-prefill from scratch
  (tracked by prompt fingerprint — prefix hash + length bucket, no API-key tracking) are
  deprioritized and held briefly (`reprocess_*` options). Re-rendered last replies take the
  partial-reuse paths and never count; auxiliary bookkeeping passes are exempt. Aging bounds
  starvation.
- **Mid-prefill preemption:** `priority_preempt` (alias `prompt_preempt`, default off) admits
  short jobs between the chunks of a running long prefill. A slot is free only when it holds
  no job; per-row GDN staging keeps hybrid rows exact across nested admissions.
- **Hard full-prefill cap:** `max_reprocess_tokens` (default 0 = off; env
  `EXL2_MAX_REPROCESS_TOKENS`) — ANY prompt over the cap that would prefill from scratch
  (brand-new or a full re-process of cached context) is rejected with HTTP 400
  (`full_reprocess_disabled`) before prefill. Partial re-processing is never gated:
  conversations grow past the cap naturally through continuations, and edits to recent history
  keep working. Rejected requests preserve the cached lineage.

Debug: `EXL2_SCHED_DEBUG=1` (effective scheduler state, reorders, preemption admissions).

## LoRA on tensor parallel + MTP

Adapters work on every TP layout, including the row-parallel `down_proj` paths
(`EXL2_TP_DOWN_RS=1`, `EXL2_TP_ROW_REPL_DOWN`). Each rank computes its shard's LoRA delta and
adds it to the full-hidden partial **before** the reduce-scatter/all-reduce, so the collective
sums every rank's contribution exactly once.

- Multi-batch applies a **per-row adapter mask** — different slots can carry different adapters
  (or none) in the same batch. LoRA identity travels with a cloned lineage; changing the LoRA
  stack purges the prompt cache.
- LoRA replacement `lm_head`s stay fp16 (weight-only head quantization is skipped).
- The MTP/DFlash drafter stays **base** (adapters don't apply to draft weights) — expect an
  acceptance dip while a LoRA is active; emitted tokens remain target-exact.

## Reasoning budget

Caps the tokens a model may spend inside its thought/reasoning channel, then makes it answer.
Settings on `ExLlamaV2Sampler.Settings` (tabbyAPI `model.reasoning_budget_tokens` /
`reasoning_budget_message`, with per-request overrides):

| Setting | Default | Meaning |
|---|---|---|
| `reasoning_budget_tokens` | 0 | Reasoning-token cap; 0 = unlimited (feature off) |
| `reasoning_budget_message` | `""` | Notice forced when the cap is hit |
| `reasoning_start_tag` / `reasoning_end_tag` | None | Channel tags (model/template specific) |
| `reasoning_suppress_header` | None | Header stripped from the channel (e.g. `thought\n`) |
| `reasoning_budget_start_open` | False | Prompt already opened the channel → count immediately |

Once the cap is reached, a notice + the channel closer + an answer opener are **forced into the
stream one token per step**, then normal sampling resumes on the answer. Forcing happens at the
token-accept point, so the KV advances normally — no re-prefill, no second request. If the model
closes the channel itself before the cap, nothing is forced.

**MTP cost is confined to the forcing window.** While merely counting, the budget never alters
a token, so probabilistic speculative acceptance runs at full speed for all reasoning tokens
and the whole answer; only the handful of injected tokens trigger the normal deviation/resync
path. **Limitation:** built-in MTP (Qwen3.5/3.8) is greedy-only and cannot rewind its GDN state
across a forced deviation, so the budget is skipped there with a logged notice.

## Thought-loop guard (default on)

A period-agnostic detector watches the thought channel for sustained verbatim looping and
forces the model to answer (notice inside the channel + closer + answer opener). Tunables:
`reasoning_loop_repeat` (sustained periods before firing, default 3), minimum period length.
Designed to avoid false positives on legitimate repetitive reasoning.

## Regex pattern banning (`ban_regex`)

Hard-ban regex patterns (antislop banlists, e.g. "not X but Y" constructions) from generated
text via **proactive logit masking** — at every sampling position, tokens that would complete a
banned pattern against the generated tail are masked before sampling; nothing is ever
regenerated. The mask applies to the target's verify logits per position, so it rides
**MP + MTP + multi-batch** through the normal speculative-acceptance math and composes with
grammar filters. Requires the `regex` Python module.

- Patterns compile with `IGNORECASE | MULTILINE | DOTALL`; typographic apostrophes fold to `'`.
  Enforcement window: the last 512 characters of generated text.
- Unarmed steps cost tens of microseconds; armed steps use precomputed literal indexes,
  signature prefilters and vectorized first-character class bans.

Through tabbyAPI: `sampling.ban_regex` (list of patterns), per-request `ban_regex` override.
Default off.

## Slop word/phrase list (`ban_slop`)

Phrase-level banning via an Aho-Corasick automaton: per-position cost is **flat in list size**,
word-boundary aware. Same proactive-masking contract as `ban_regex`. Through tabbyAPI:
`sampling.ban_slop`, per-request override. Default off.

## Structured output on MP + MTP

Grammar / JSON-schema / regex / EBNF filters apply on the multiprocess speculative path, not
just single-process. Grammar jobs run solo between batches (data-dependent masking); schema
relaxation and complexity gates keep pathological schemas from stalling the server.

## Engram (n-gram) table storage

For models with hashed n-gram embedding tables (e.g. Qwen3.8-Flash-Next): `ngram_mode`
(`EXL2_NGRAM_MODE`) = `disk` (pread per lookup from SSD/NVMe, default), `ram` (full table in
host RAM), or `hybrid` (disk + bounded LRU row cache, `ngram_hybrid_mb` /
`EXL2_NGRAM_HYBRID_MB`, default 1024). Never VRAM-resident.

## DRY & thought channels

DRY repetition penalty is kept out of open thought channels (it would punish legitimate
reasoning repetition) and applies to the answer; the accept fast path treats DRY/bias as logit
pre-transforms so MTP speed is preserved.

## Related

[Drafting](drafting.md) · [Prompt cache](prompt-cache.md) ·
[KV & weight quantization](kv-and-quantization.md) · [Server](server.md) ·
[Environment variables](environment-variables.md)
