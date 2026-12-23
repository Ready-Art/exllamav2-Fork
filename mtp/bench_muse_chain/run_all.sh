#!/bin/bash
# Daisy-chained Muse performance bench. Run from ~/exl2work:
#   bash exllamav2-Fork/mtp/bench_muse_chain/run_all.sh
# Stages run in order and each writes to bench_results/; a stage failure is
# logged but does not stop the chain (except stage 0's GPU-busy warning,
# which only warns). All sampling is pinned: temp 1.0, top_k 64,
# min_p 0.05, max_tokens 4096.
#   BENCH_CONFIG=amuse.yml   bench the amuse config instead of config.yml
#   EXL2_DFLASH_DRAFT_GRAPH=1  stage 3 runs the graph arm
set -u
cd ~/exl2work || exit 1
mkdir -p bench_results
STAMP=$(date +%Y%m%d_%H%M%S)
echo "bench chain $STAMP (BENCH_CONFIG=${BENCH_CONFIG:-config.yml})" | tee bench_results/run_$STAMP.log
for s in 00_env_check.sh 01_cpu_tests.sh 02_muse_batch_repro.sh 03_server_bench.sh 04_cache_save_load.sh; do
  echo "########## $s ##########" | tee -a bench_results/run_$STAMP.log
  bash exllamav2-Fork/mtp/bench_muse_chain/$s 2>&1 | tee -a bench_results/run_$STAMP.log
  echo "stage $s exit=$?" | tee -a bench_results/run_$STAMP.log
done
echo "CHAIN_DONE -- collect bench_results/ (run_$STAMP.log + stage logs)"
