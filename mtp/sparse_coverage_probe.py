"""Discriminate the DFlash2 sparse acceptance collapse: coverage vs scoring bug.

Master-only (TP=0) greedy DFlash2 with the sparse head at several subset sizes and
quant modes. If agree RISES with subset size -> coverage-limited (cold subset too
small). If agree rises with fp16 subset -> int4 subset quant noise. If agree stays
~0.1 regardless -> a selector remap / scoring bug. From ~/exl2work:
  venv/bin/python exllamav2-Fork/mtp/sparse_coverage_probe.py
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(HERE, "dflash_tp_parity.py")
PY = sys.executable
PROMPT = (
    "Write a detailed technical explanation of how a modern web browser renders a "
    "page, covering parsing HTML into the DOM, constructing the CSSOM, building the "
    "render tree, layout, painting, and compositing. Then explain how the JavaScript "
    "event loop schedules tasks and microtasks, and how requestAnimationFrame fits "
    "into the rendering pipeline. Discuss common performance pitfalls such as layout "
    "thrashing, forced synchronous layouts, and excessive repaints, and describe "
    "concrete techniques to avoid them, including batching DOM reads and writes, "
    "using transform and opacity for animations, and leveraging the compositor. "
    "Finally, summarize how HTTP caching, service workers, and resource hints like "
    "preload and prefetch reduce load time. Be thorough and precise."
)
ARMS = [
    ("c16384_int4",  {"EXL2_SPARSE_DRAFT_HEAD": "16384"}),
    ("c65536_int4",  {"EXL2_SPARSE_DRAFT_HEAD": "65536"}),
    ("c131072_int4", {"EXL2_SPARSE_DRAFT_HEAD": "131072"}),
    ("c16384_fp16",  {"EXL2_SPARSE_DRAFT_HEAD": "16384", "EXL2_SPARSE_WEIGHTS": "fp16"}),
]
BASE = {
    "EXL2_DFLASH_TP": "0",
    "DFLASH_SPLIT": "15,22,22,22",
    "DFLASH_ROUNDS": "150",
    "DFLASH_NUM_TOKENS": "2",
    "DFLASH_MAXSEQ": "4096",
    "DFLASH_PROMPT": PROMPT,
    "EXL2_SPARSE_MIN_OBSERVED": "32",
    "EXL2_MTP_ACC_BYPASS": "0",   # keep drafting so agree is measured every round
}


def run(name, extra):
    env = dict(os.environ); env.update(BASE); env.update(extra)
    log = os.path.join(os.getcwd(), f"sparse_cov_{name}.log")
    print(f"\n===== {name} =====", flush=True)
    import time
    for attempt in range(4):
        with open(log, "w") as f:
            rc = subprocess.call([PY, HARNESS], env=env, stdout=f, stderr=subprocess.STDOUT)
        txt = open(log).read()
        if rc == 0 or "EADDRINUSE" not in txt:
            break
        print(f"[{name}] port collision (attempt {attempt+1}); settling 12s", flush=True)
        time.sleep(12)
    acc = re.search(r"\[parity\] rounds=(\S+) acc/round=(\S+) agree=(\S+)", txt)
    rebuilt = "sparse draft head rebuilt" in txt
    miss = re.search(r"\[sparse-head\] coverage miss.*", txt)
    print(f"[{name}] rc={rc} rebuilt={rebuilt} acc={acc.groups() if acc else None}", flush=True)
    if miss:
        print(f"[{name}] {miss.group(0)}", flush=True)
    if rc != 0:
        print("\n".join(txt.splitlines()[-20:]), flush=True)


if __name__ == "__main__":
    import time
    for i, (n, e) in enumerate(ARMS):
        if i:
            time.sleep(10)
        run(n, e)
    print("\nDONE", flush=True)
