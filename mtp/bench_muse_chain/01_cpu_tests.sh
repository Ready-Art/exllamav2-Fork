#!/bin/bash
# Stage 1: CPU-only tests (no GPU). Runs the new gates + the existing
# regex-ban / DFlash / batch-budget suites. Each test runs in its own
# subprocess; failures are recorded but the chain continues.
set -u
cd ~/exl2work || exit 1
mkdir -p bench_results
OUT="bench_results/01_cpu_tests.log"
: > "$OUT"
run() {
  echo "=== $1 ===" | tee -a "$OUT"
  timeout 600 venv/bin/python "$1" >>"$OUT" 2>&1
  echo "exit=$? ($1)" | tee -a "$OUT"
}
run exllamav2-Fork/mtp/test_dflash_graph_gate.py
run exllamav2-Fork/mtp/test_regex_ban_result_cache.py
run exllamav2-Fork/mtp/regex_ban_test.py
run exllamav2-Fork/mtp/dflash_tp_cpu_test.py
run exllamav2-Fork/mtp/test_dflash_stale_ring.py
run exllamav2-Fork/mtp/test_dflash_concurrent_rows.py
run exllamav2-Fork/mtp/batch_budget_test.py
echo "CPU_TESTS_DONE (see $OUT)"
