#!/bin/bash
# Stage 2: Muse DFlash batch-driver A/B -- eager vs draft CUDA graph.
# Sampling pinned per request: temp 1.0, top_k 64, min_p 0.05, top_p 0.95.
# Two regimes: short prompt (capture warmup + steady state) and a ~12k-token
# prompt file (long-context draft cost). Each arm runs in a fresh process
# (TP init is not re-entrant). Results land in bench_results/02_*.log
set -u
cd ~/exl2work || exit 1
mkdir -p bench_results
export DFLASH_MODEL_DIR="${DFLASH_MODEL_DIR:-models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16}"
export DFLASH_DRAFT_DIR="${DFLASH_DRAFT_DIR:-weights/Muse-Glimmer-1.5-30B-assistant}"
export DFLASH_NUM_TOKENS=3 DFLASH_TEMP=1.0 DFLASH_TOP_K=64 DFLASH_MIN_P=0.05 DFLASH_TOP_P=0.95
export DFLASH_SPLIT=20,22,22,22

# Build a ~12k-token prose prompt (token count is tokenizer-dependent; the
# bench measures it, target is >10k context before generation).
venv/bin/python - <<'PY'
para = ("The harbour at dawn was quiet, and the gulls argued over the last of the "
        "bread crusts while the fishermen mended their nets. Nobody in the town "
        "remembered a summer quite like this one, and the old lighthouse keeper "
        "insisted the sea had been talking in its sleep. She wrote it all down in "
        "a ledger bound in oilcloth, page after page, because somebody had to "
        "keep the record straight when the tide took everything else away.\n")
with open("bench_results/prompt_12k.txt", "w") as f:
    for i in range(220):
        f.write(f"Entry {i}. " + para)
print("wrote bench_results/prompt_12k.txt")
PY

run_arm() { # $1=label $2=graph(0/1) $3=prompt-env $4=maxseq $5=rounds
  local log="bench_results/02_${1}.log"
  echo "=== arm $1 (graph=$2) ===" | tee -a "$log"
  env EXL2_DFLASH_DRAFT_GRAPH="$2" DFLASH_PROMPT="$3" DFLASH_MAXSEQ="$4" DFLASH_ROUNDS="$5" \
    timeout 1200 venv/bin/python exllamav2-Fork/mtp/muse_batch_repro.py >>"$log" 2>&1
  echo "exit=$?" | tee -a "$log"
  grep -E "\[batch-repro\] (TIMING|rounds=|loaded|CLOSED)|captured draft graph|graph capture failed" "$log" | tail -8
}
run_arm_short() { # $1=label $2=graph
  local log="bench_results/02_${1}.log"
  echo "=== arm $1 (graph=$2, short) ===" | tee -a "$log"
  env EXL2_DFLASH_DRAFT_GRAPH="$2" DFLASH_PROMPT="Hello, how are you today?" DFLASH_MAXSEQ=4096 DFLASH_ROUNDS=120 \
    timeout 1200 venv/bin/python exllamav2-Fork/mtp/muse_batch_repro.py >>"$log" 2>&1
  echo "exit=$?" | tee -a "$log"
  grep -E "\[batch-repro\] (TIMING|rounds=|loaded|CLOSED)|captured draft graph|graph capture failed" "$log" | tail -8
}
run_arm_long() { # $1=label $2=graph
  local log="bench_results/02_${1}.log"
  echo "=== arm $1 (graph=$2, 12k prompt) ===" | tee -a "$log"
  env EXL2_DFLASH_DRAFT_GRAPH="$2" DFLASH_PROMPT_FILE=bench_results/prompt_12k.txt DFLASH_MAXSEQ=32768 DFLASH_ROUNDS=120 \
    timeout 1800 venv/bin/python exllamav2-Fork/mtp/muse_batch_repro.py >>"$log" 2>&1
  echo "exit=$?" | tee -a "$log"
  grep -E "\[batch-repro\] (TIMING|rounds=|loaded|CLOSED)|captured draft graph|graph capture failed" "$log" | tail -8
}

run_arm_short eager 0
run_arm_short graph 1
run_arm_long eager 0
run_arm_long graph 1
echo "MUSE_BATCH_REPRO_DONE"
