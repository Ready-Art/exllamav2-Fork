# Generators, sampling, filters

## Contents
- [File map](#file-map)
- [Generator paths](#generator-paths)
- [Sampler](#sampler)
- [Thought guards and reasoning budget](#thought-guards-and-reasoning-budget)
- [Filters](#filters)

## File map

| File | Responsibility |
|------|----------------|
| `exllamav2/generator/base.py` | `ExLlamaV2BaseGenerator` shared plumbing. |
| `exllamav2/generator/streaming.py` | `ExLlamaV2StreamingGenerator`: scalar serving path (fp16 rings, hook-driven streaming, stop conditions). |
| `exllamav2/generator/dynamic.py` | `ExLlamaV2DynamicGenerator` + `ExLlamaV2DynamicJob` + `CachePage`: paged dynamic batching (upstream-style). |
| `exllamav2/generator/dynamic_async.py` / `dynamic_embeddings.py` | Async / embedding variants. |
| `exllamav2/generator/sampler.py` | `ExLlamaV2Sampler` + `Settings`: all sampling stages, accept fast path, DRY, thought-phase tracking. |
| `exllamav2/generator/hooks.py` | Streaming hooks (abort, capture). |
| `exllamav2/generator/ngram.py` | Prompt-lookup (n-gram) speculative drafting. |
| `exllamav2/generator/filters/` | Logit filters: `regex_ban.py`, `slop_list.py`, `prefix.py`, `select.py`, `base.py`. |
| `exllamav2/server/` | WebSocket terminal/actions bridge (open-terminal integration). |

## Generator paths

- **Serving (tabbyAPI)** uses the fork's MP batch driver (`mtp_mp.py`) through
  tabby's `ExLlamaV2ForkGeneratorAsync` — NOT the upstream dynamic generator.
  The streaming generator remains the scalar/reference path.
- `dynamic.py` keeps upstream paged-batch semantics (`CachePage`, job
  lifecycle); SWA-aware (`isinstance(cache, ExLlamaV2Cache_SWA)` branches).
- Know which path a bug lives in before editing: scalar streaming vs MP batch
  vs dynamic — they duplicate stop/emit logic and fixes often need all paths.

## Sampler

- `Settings` carries every knob (temp/top_p/top_k/min_p, DRY, XTC, mirostat,
  CFG, temperature_last, skew, ban/slop, grammar, logprobs…).
- **Accept fast path**: DRY/bias are logit PRE-transforms (`fast_fadd_cpu`,
  `apply_dry`) + O(V) `sample_probs`; only mirostat/xtc/cfg/temperature_last/
  skew take the full-sampler fallback. `return_top_tokens=vocab` is O(V²) —
  never use it on the hot path.
- `greedy_clone` wires `dry_base = dry_allowed_length` (drafter clone).
- DRY is kept OUT of open thought channels (`_dry_in_thought`, incremental
  phase tracking mirroring the budget observer; speculative rewind resets the
  frontier).

## Thought guards and reasoning budget

- **Thought-loop guard**: period-agnostic `_detect_loop` (estimate period from
  a trailing anchor, verify adjacent blocks ≥ loop_match, period ≥ 16;
  `reasoning_loop_repeat` default 3 sustained periods). Shared hook across
  Muse/Amuse/Gemma/NemoChonk.
- **Fire path**: force `notice + closer + answer opener` (NOT end_tag+message
  — bare prose after a channel closer is off-distribution and ends the turn;
  the parser drops header-less prose). `reasoning_answer_tag` per family.
- **Reasoning budget**: single-use-per-generation observer with re-arm on a
  RE-OPENED thought channel (`_observe_spent` re-arm, `_spend` tail clear);
  batch walk stays alive after spent; `_force_round` observes the resume bonus.
  Budget truncation rewinds target state from verify staging (see drafters.md).
- Diagnostic logging is opt-in via env vars — never add unconditional hot-path
  prints.

## Filters

- `regex_ban.py`: proactive logit masking; split-candidate suffix sets cached
  engine-level (start-independent, shared across rows/positions/clones);
  suffix-initial + continuation-sig restriction (the `containing(suffix)`
  explosion class — 69k tests/token). Bans must stay byte-identical across
  perf changes (differential-test old vs new).
- `slop_list.py`: Aho-Corasick phrase ban, per-position cost FLAT in list size,
  word-boundary aware; stripped for text-only endpoints.
- `prefix.py` / `select.py`: prefix-allow / selection constraints (grammar interplay).
- Grammar (kbnf/JSON schema) lives on the tabby side (`backends/exllamav2/
  grammar.py`); filters compose with it.

## Tasks touching these files

| Task | Start at |
|------|----------|
| Sampling quality / speed | sampler.py fast path + settings plumbing |
| Repetition / DRY behavior | apply_dry + thought gate + accept path |
| Thought stops / no reply | guard fire path (notice+closer+opener) + budget re-arm |
| Ban perf / false bans | regex_ban.py suffix cache + differential test |
| Stop strings / emit bugs | streaming.py AND mtp_mp.py emit loops (UTF-8 split class) |
