#!/bin/bash
# Stage 2: Muse DFlash batch-driver A/B.
# Sampling pinned per request: temp 1.0, top_k 64, min_p 0.05, top_p 0.95.
# Arms (each in a fresh process; TP init is not re-entrant):
#   short TP    eager vs graph flag (TP drafter: graph flag is a no-op,
#               kept as a control; EXL2_DFLASH_TP defaults ON)
#   short solo  master-only (EXL2_DFLASH_TP=0): eager vs graph -- the
#               first real graph-vs-eager comparison
#   12k TP      eager (TP feed crash repro; CUDA_LAUNCH_BLOCKING off)
#   12k solo    master-only eager vs graph
# Unique log per arm (previous version overwrote short/long in one file).
set -u
cd ~/exl2work || exit 1
mkdir -p bench_results
export DFLASH_MODEL_DIR="${DFLASH_MODEL_DIR:-models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16}"
export DFLASH_DRAFT_DIR="${DFLASH_DRAFT_DIR:-weights/Muse-Glimmer-1.5-30B-assistant}"
export DFLASH_NUM_TOKENS=3 DFLASH_TEMP=1.0 DFLASH_TOP_K=64 DFLASH_MIN_P=0.05 DFLASH_TOP_P=0.95
export DFLASH_SPLIT=20,22,22,22 DFLASH_SEED=1234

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

run_arm() { # $1=log-name $2=graph(0/1) $3=tp(0/1) $4=prompt-env $5=maxseq $6=rounds
  local log="bench_results/02_$1.log"
  echo "=== arm $1 (graph=$2 tp=$3) ===" | tee -a "$log"
  env EXL2_DFLASH_DRAFT_GRAPH="$2" EXL2_DFLASH_TP="$3" DFLASH_PROMPT="$4" \
      DFLASH_MAXSEQ="$5" DFLASH_ROUNDS="$6" \
      timeout 1800 venv/bin/python exllamav2-Fork/mtp/muse_batch_repro.py >>"$log" 2>&1
  echo "exit=$?" | tee -a "$log"
  grep -E "\[batch-repro\] (TIMING|rounds=|loaded|CLOSED)|captured draft graph|graph capture failed" "$log" | tail -8
}
run_arm_long() { # $1=log-name $2=graph(0/1) $3=tp(0/1)
  local log="bench_results/02_$1.log"
  echo "=== arm $1 (graph=$2 tp=$3, 12k prompt) ===" | tee -a "$log"
  env EXL2_DFLASH_DRAFT_GRAPH="$2" EXL2_DFLASH_TP="$3" \
      DFLASH_PROMPT_FILE=bench_results/prompt_12k.txt DFLASH_MAXSEQ=32768 DFLASH_ROUNDS=120 \
      timeout 1800 venv/bin/python exllamav2-Fork/mtp/muse_batch_repro.py >>"$log" 2>&1
  echo "exit=$?" | tee -a "$log"
  grep -E "\[batch-repro\] (TIMING|rounds=|loaded|CLOSED)|captured draft graph|graph capture failed" "$log" | tail -8
}

run_arm eager_short_tp 0 1 "Hello, how are you today?" 4096 120
run_arm graph_short_tp 1 1 "Hello, how are you today?" 4096 120
run_arm eager_short_solo 0 0 "Hello, how are you today?" 4096 120
run_arm graph_short_solo 1 0 "Hello, how are you today?" 4096 120
run_arm_long eager_12k_tp 0 1
run_arm_long eager_12k_solo 0 0
run_arm_long graph_12k_solo 1 0
echo "MUSE_BATCH_REPRO_DONE"
