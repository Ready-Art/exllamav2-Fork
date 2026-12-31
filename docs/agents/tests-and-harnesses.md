# Tests and harnesses — verifying a change

## Contents
- [Where things live](#where-things-live)
- [CPU-only tests](#cpu-only-tests)
- [GPU harnesses](#gpu-harnesses)
- [Verification discipline](#verification-discipline)

## Where things live

| Dir | What |
|-----|------|
| `tests/` | Unit/plumbing tests — many run CPU-only (kernels stubbed); some need a GPU. `conftest.py` for pytest-style runs; most files also run standalone (`python -B tests/test_x.py`). |
| `mtp/` | GPU harnesses: benchmarks, parity probes, localizers, repro scripts (experimental; some local-only/untracked). |
| `eval/` | mmlu / humaneval quality evals. |
| `test_inference.py` | Quick end-to-end inference smoke. |
| `examples/` | Upstream usage examples. |

## CPU-only tests

Run from the repo root; no GPU/model needed (CUDA ext + flashinfer stubbed where
required):

| Test | Covers |
|------|--------|
| `test_kv_pool.py` | Paged pool arenas/lineages/isolation. |
| `test_dry_fast_path.py`, `test_dry_thought_gate.py` | DRY accept fast path + thought-channel gate. |
| `test_reasoning_loop_guard.py` | Period-agnostic thought-loop detector. |
| `test_gemma4_geometry.py` | Per-layer geometry splits. |
| `test_seqpar_arch_default.py` | Arch seqpar defaults (Muse off). |
| `test_sparse_head_gate.py` | Sparse draft head rebuild/invalidation gates. |
| `test_dflash_sampling.py`, `test_dflash_cpu_quant.py` | DFlash sampling/quant plumbing. |
| `lora_fused_delta_test.py`, `lora_gate_fuse_test.py` | LoRA merge/fuse math. |
| `test_bin_pack_lpt.py`, `test_adaptive_window.py`, `test_alloc.py` | Scheduling/allocation helpers. |
| `test_convert_crash_fixes.py`, `test_backend_conversion_path.py` | Conversion plumbing. |
| `test_stream_eos_order.py`, `test_sample_topk_extract.py` | Emit order / top-k extraction. |

## GPU harnesses

Need free GPUs (the maintainer serializes GPU use — check first). Key ones:

| Harness | Covers |
|---------|--------|
| `mtp/bench_window.py` | MTP round budget (verify/draft/accept/gather ms), W sweeps; `BENCH_CPROFILE=1` gates the gen-loop profiler. |
| `mtp/bench_longctx.py`, `mtp/bench_muse_longctx.py` | Long-context t/s vs kv_len. |
| `mtp/base_decode_gemma_bench.py` | Plain decode baseline. |
| `mtp/gemm_rows_test.py`, `mtp/exl25_gemm_test.py` | GEMM row-cap sweeps + rel_l2 parity. |
| `mtp/int8_verify_test.py`, `mtp/kvq_group_parity.py` | Verify kernels / kvq group parity. |
| `mtp/p2p_graph_test.py`, `mtp/p2p_topo_probe.py` | P2P collectives + graph safety. |
| `mtp/mtp_mp_parity.py`, `mtp/dflash_*_parity.py`, `mtp/eagle_tp_parity.py` | Batched-vs-solo / TP parity. |
| `mtp/offload_pack_parity.py` | Prompt-cache pack/restore parity. |
| `tests/test_flashinfer_parity.py`, `tests/test_swa_parity.py`, `tests/test_kv_dequant_parity.py` | Attention/KV numerics vs reference. |
| `tests/test_multigpu_*.py` | TP/MP end-to-end, quant placement. |
| `mtp/muse_batch_repro.py`, `mtp/nemo_gen_repro.py` | Conversational repros (multi-turn; late-onset bugs need ~50 replies, not 5). |

## Verification discipline

- **Root-cause via code first; batch fixes; then ONE short test.** No
  guess-and-check cycles.
- **Same-session A/B** for perf (kill-switch env var, identical prompt/config);
  never compare against historical numbers from another session/build.
- Greedy (temp 0) for deterministic parity A/B; temp-1 sampled for acceptance
  realism. Filler prompts inflate acceptance — judge relative gains.
- Parity probes (maxKdiff/logit-diff) are NOT ground truth for corruption —
  cross-check RAW decoded text (`decode_special_tokens=True`); position
  mismatches and staging-vs-primary scale differences produce probe artifacts.
- A fix is not verified until the build containing it has RUN (check log
  provenance: timestamps / md5 / commit markers vs the run's start).
- Python-only → restart to load; kernel change → rebuild + parity test.
- After a change, run the matching test above; broaden only on failure or a
  genuinely cross-cutting change.

## Tasks touching these files

| Task | Start at |
|------|----------|
| Add a regression test | tests/ (CPU plumbing preferred; mirror existing stub patterns) |
| Perf A/B harness | mtp/bench_window.py or bench_longctx.py (env-gated phases) |
| Corruption localizer | mtp parity probes + EXL2_*_RESDUMP/XCHECK env gates |
