#!/bin/bash
# Stage 3: start tabby on the user's config (auth disabled for the bench
# only, restored afterwards), run the HTTP bench, stop the server.
#   BENCH_CONFIG=amuse.yml  -> bench against amuse.yml instead of config.yml
#   EXL2_DFLASH_DRAFT_GRAPH=1 -> graph arm (default: eager)
# Requires the GPUs to be free; stops any pre-existing server on :5000
# only if BENCH_KILL_EXISTING=1.
set -u
cd ~/exl2work/tabbyAPI-Fork || exit 1
mkdir -p ../bench_results
SRC="${BENCH_CONFIG:-config.yml}"
[ -f "$SRC" ] || { echo "FAIL: $SRC not found"; exit 1; }
if curl -s -m 3 http://127.0.0.1:5000/v1/models >/dev/null 2>&1; then
  if [ "${BENCH_KILL_EXISTING:-0}" = "1" ]; then
    echo "killing existing :5000 server (BENCH_KILL_EXISTING=1)"
    pkill -f "[m]ain.py" || true
    sleep 5
  else
    echo "FAIL: a server is already on :5000 -- stop it first or BENCH_KILL_EXISTING=1"
    exit 1
  fi
fi
cp config.yml "config.yml.bench-bak-$$"
cp "$SRC" config.yml
grep -q "disable_auth" config.yml || { echo "FAIL: no disable_auth in $SRC"; mv "config.yml.bench-bak-$$" config.yml; exit 1; }
# Force auth off for the bench only (config restored on exit).
python3 - <<'PY'
import re
p = "config.yml"
s = open(p).read()
s = re.sub(r"disable_auth:\s*\S+", "disable_auth: true", s, count=1)
open(p, "w").write(s)
print("bench config: disable_auth forced true")
PY
cleanup() {
  echo "stopping bench server"
  pkill -f "[m]ain.py" || true
  sleep 3
  mv -f "config.yml.bench-bak-$$" config.yml 2>/dev/null || true
}
trap cleanup EXIT
export NCCL_P2P_LEVEL=PXB
export EXL2_DFLASH_DRAFT_GRAPH="${EXL2_DFLASH_DRAFT_GRAPH:-0}"
export EXL2_PCACHE_DBG=1
setsid nohup ../venv/bin/python main.py > ../bench_results/03_server.log 2>&1 &
echo "waiting for server..."
for i in $(seq 1 120); do
  curl -s -m 3 http://127.0.0.1:5000/v1/models >/dev/null 2>&1 && { echo "server up after ${i}0s"; break; }
  sleep 10
done
curl -s -m 3 http://127.0.0.1:5000/v1/models | head -c 200; echo
../venv/bin/python ../exllamav2-Fork/mtp/bench_muse_chain/03_server_bench.py 2>&1 | tee ../bench_results/03_server_bench.log
echo "SERVER_BENCH_STAGE_DONE (server log: bench_results/03_server.log)"
