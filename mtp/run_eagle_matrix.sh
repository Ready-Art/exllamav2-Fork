#!/usr/bin/env bash
# Run every EAGLE MP/batch/INT8/cache combo in a FRESH subprocess (a second
# process-group init in the same process crashes -- fork bench rule).
cd /home/westfox35/exl2work/exllamav2-Fork || exit 1
PY=/home/westfox35/exl2work/venv/bin/python
run() {
  echo "=== $1 ==="
  $PY -c "
import sys; sys.path.insert(0, '.')
from mtp.synth_mistral_eagle_test import $2
$3
" 2>&1 | grep -E "PASS|FAIL|Error|assert|stats|MISMATCH|EXACT" | tail -8
}
run "mp fp16 eager tf"      run_eagle_mp    "run_eagle_mp(int8=False, graph=False, tf=True)"
run "mp fp16 graph greedy"  run_eagle_mp    "run_eagle_mp(int8=False, graph=True, tf=False)"
run "batch fp16 eager tf"   run_eagle_batch "run_eagle_batch(int8=False, graph=False, tf=True)"
run "batch fp16 graph greedy" run_eagle_batch "run_eagle_batch(int8=False, graph=True, tf=False)"
run "mp int8 eager tf"      run_eagle_mp    "run_eagle_mp(int8=True, graph=False, tf=True)"
run "mp int8 graph greedy"  run_eagle_mp    "run_eagle_mp(int8=True, graph=True, tf=False)"
run "batch int8 eager tf"   run_eagle_batch "run_eagle_batch(int8=True, graph=False, tf=True)"
run "batch int8 graph greedy" run_eagle_batch "run_eagle_batch(int8=True, graph=True, tf=False)"
run "cache restore"         run_eagle_cache "run_eagle_cache()"
echo "=== MATRIX DONE ==="