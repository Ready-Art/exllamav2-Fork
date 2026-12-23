# Muse performance bench chain

Daisy-chained measurement suite for Muse-Glimmer-1.5-30B + DFlash
(and the Amuse config). All sampling is pinned: **temperature 1.0,
top_k 64, min_p 0.05, max_tokens 4096**.

```bash
cd ~/exl2work
bash exllamav2-Fork/mtp/bench_muse_chain/run_all.sh
```

Stages (each writes to `~/exl2work/bench_results/`, failures do not stop the chain):

| Stage | What it measures |
|---|---|
| `00_env_check.sh` | GPUs free? (vLLM holding them = warn), venv, models, configs |
| `01_cpu_tests.sh` | CPU-only gates: DFlash graph gate, regex-ban result cache, existing regex/DFlash/batch-budget suites |
| `02_muse_batch_repro.sh` | DFlash batch driver: eager vs `EXL2_DFLASH_DRAFT_GRAPH=1`, short + ~12k-token prompt, temp 1.0 / top_k 64 / min_p 0.05 |
| `03_server_bench.sh` | Live tabby server: cold 12k reply, sequential continuations, REGEX on/off A/B, 3 concurrent requests (TTFT + decode t/s) |
| `04_cache_save_load.sh` | Prompt-cache save/load: 12k reply, displace, restart, continuation — verdict from `[prompt-v2]` / `[prompt-offload]` / `[pcache-dbg]` log lines |

Notes:

- Stage 3/4 temporarily force `disable_auth: true` in the bench config copy
  and restore the original `config.yml` on exit. Stop your own server first
  (or set `BENCH_KILL_EXISTING=1` for stage 3).
- `BENCH_CONFIG=amuse.yml` benches the amuse config instead of `config.yml`.
- The DFlash draft graph is opt-in (`EXL2_DFLASH_DRAFT_GRAPH=1`, default
  OFF). Stage 2 runs both arms in fresh processes; stage 3 runs the eager
  arm unless you export the flag.
- Report back: `bench_results/run_*.log` plus the stage logs, especially
  any `[dflash] captured draft graph` / `graph capture failed` lines and
  the stage-4 verdict greps.
