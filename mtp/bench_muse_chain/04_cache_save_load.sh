#!/bin/bash
# Stage 4: prompt-cache save/load proof for Muse.
#   1. Start server (v2 split store, user's config).
#   2. Reply 1: 12k prompt -> lineage saved when displaced.
#   3. Reply 2: different prompt (displaces slot, triggers offload).
#   4. Restart server (fresh process, same cache paths).
#   5. Continuation of reply 1's prompt: a cold restore should reuse the
#      saved K/V (no full re-prefill). The verdict is in the server log:
#      grep for [prompt-v2] / [prompt-offload] / restore lines.
# Sampling pinned: temp 1.0, top_k 64, min_p 0.05, max_tokens 4096.
set -u
cd ~/exl2work/tabbyAPI-Fork || exit 1
mkdir -p ../bench_results
SRC="${BENCH_CONFIG:-config.yml}"
[ -f "$SRC" ] || { echo "FAIL: $SRC not found"; exit 1; }
if curl -s -m 3 http://127.0.0.1:5000/v1/models >/dev/null 2>&1; then
  echo "FAIL: a server is already on :5000 -- stop it first"; exit 1
fi
cp config.yml "config.yml.bench-bak-$$"
cp "$SRC" config.yml
python3 - <<'PY'
import re
p = "config.yml"
s = open(p).read()
s = re.sub(r"disable_auth:\s*\S+", "disable_auth: true", s, count=1)
open(p, "w").write(s)
print("bench config: disable_auth forced true")
PY
cleanup() {
  pkill -f "[m]ain.py" || true
  sleep 3
  mv -f "config.yml.bench-bak-$$" config.yml 2>/dev/null || true
}
trap cleanup EXIT

start_server() {
  export NCCL_P2P_LEVEL=PXB EXL2_PCACHE_DBG=1 EXL2_OFFLOAD_DEBUG=1
  setsid nohup ../venv/bin/python main.py > "../bench_results/04_server_$1.log" 2>&1 &
  for i in $(seq 1 120); do
    curl -s -m 3 http://127.0.0.1:5000/v1/models >/dev/null 2>&1 && { echo "server ($1) up"; return 0; }
    sleep 10
  done
  echo "FAIL: server ($1) did not come up"; return 1
}
stop_server() {
  pkill -f "[m]ain.py" || true
  # TP workers outlive the master on graceful shutdown; wait until :5000
  # is actually free or the next server falls back to :5001 and the
  # continuation request hits the wrong (dying) process.
  for i in $(seq 1 30); do
    curl -s -m 2 http://127.0.0.1:5000/v1/models >/dev/null 2>&1 || { echo "port 5000 free"; return 0; }
    sleep 5
  done
  echo "WARN: :5000 still bound after 150s"; return 1
}

start_server first || exit 1
echo "--- reply 1 (12k prompt) ---"
../venv/bin/python - <<'PY'
import json, time, urllib.request
P = ("The harbour at dawn was quiet, and the gulls argued over the last of "
     "the bread crusts while the fishermen mended their nets. Nobody in the "
     "town remembered a summer quite like this one.\n")
prompt = "".join(f"Entry {i}. {P}" for i in range(220)) + "\nWrite the next entry."
body = {"model": "bench", "messages": [{"role": "user", "content": prompt}],
        "temperature": 1.0, "top_k": 64, "min_p": 0.05, "top_p": 0.95,
        "max_tokens": 4096, "stream": False}
t0 = time.time()
req = urllib.request.Request("http://127.0.0.1:5000/v1/chat/completions",
                             data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=1800) as r:
    d = json.load(r)
print(f"reply1: {time.time()-t0:.1f}s usage={d.get('usage')}")
PY
echo "--- reply 2 (different prompt, displaces slot) ---"
curl -s -m 1800 -X POST http://127.0.0.1:5000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"bench","messages":[{"role":"user","content":"A completely different short question: what is 2+2?"}],"temperature":1.0,"top_k":64,"min_p":0.05,"top_p":0.95,"max_tokens":4096,"stream":false}' \
  | head -c 300; echo
stop_server
start_server second || exit 1
echo "--- continuation of reply 1 after restart (expect cold restore) ---"
../venv/bin/python - <<'PY'
import json, time, urllib.request
P = ("The harbour at dawn was quiet, and the gulls argued over the last of "
     "the bread crusts while the fishermen mended their nets. Nobody in the "
     "town remembered a summer quite like this one.\n")
prompt = "".join(f"Entry {i}. {P}" for i in range(220)) + "\nWrite the next entry."
body = {"model": "bench", "messages": [{"role": "user", "content": prompt}],
        "temperature": 1.0, "top_k": 64, "min_p": 0.05, "top_p": 0.95,
        "max_tokens": 4096, "stream": False}
t0 = time.time()
req = urllib.request.Request("http://127.0.0.1:5000/v1/chat/completions",
                             data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=1800) as r:
    d = json.load(r)
print(f"continuation-after-restart: {time.time()-t0:.1f}s usage={d.get('usage')}")
PY
stop_server
echo "--- verdict greps (restore vs re-prefill) ---"
grep -hE "\[prompt-v2\]|\[prompt-offload\]|\[prompt-disk\]|\[pcache-dbg\]|cold restore|re-prefill" \
  ../bench_results/04_server_first.log ../bench_results/04_server_second.log | tail -60
echo "CACHE_SAVE_LOAD_DONE"
