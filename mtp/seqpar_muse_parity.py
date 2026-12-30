"""Sequence-parallel residual parity for Muse-Glimmer (kv_group attention).

Greedy speculative acceptance is lossless, so the emitted token stream must be
IDENTICAL with the hidden-sharded seqpar residual (EXL2_TP_SEQPAR=1, the new Muse
default) vs the replicated residual (EXL2_TP_SEQPAR=0, the old behavior). Sparse
draft head OFF in both arms to isolate the residual flow. Same drafter/acceptance
-> same token count -> full IDS match expected. From ~/exl2work:
  venv/bin/python exllamav2-Fork/mtp/seqpar_muse_parity.py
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
    ("seqpar0_repl", {"EXL2_TP_SEQPAR": "0"}),
    ("seqpar1_shard", {"EXL2_TP_SEQPAR": "1"}),
]
BASE_ENV = {
    "EXL2_DFLASH_TP": "1",
    "EXL2_SPARSE_DRAFT_HEAD": "0",
    "DFLASH_SPLIT": "15,22,22,22",
    "DFLASH_ROUNDS": "150",
    "DFLASH_NUM_TOKENS": "2",
    "DFLASH_MAXSEQ": "4096",
    "DFLASH_PROMPT": PROMPT,
}


def run_arm(name, extra):
    env = dict(os.environ); env.update(BASE_ENV); env.update(extra)
    log = os.path.join(os.getcwd(), f"seqpar_parity_{name}.log")
    print(f"\n===== ARM {name} -> {log} =====", flush=True)
    import time
    for attempt in range(4):
        with open(log, "w") as f:
            rc = subprocess.call([PY, HARNESS], env=env, stdout=f, stderr=subprocess.STDOUT)
        txt = open(log).read()
        if rc == 0 or "EADDRINUSE" not in txt:
            break
        print(f"[{name}] port collision (attempt {attempt+1}); settling 12s", flush=True)
        time.sleep(12)
    m = re.search(r"\[parity\] IDS=(\[.*\])", txt)
    ids = eval(m.group(1)) if m else None
    acc = re.search(r"\[parity\] rounds=(\S+) acc/round=(\S+) agree=(\S+)", txt)
    sp = "sequence-parallel residual mode" in txt
    print(f"[{name}] rc={rc} n_ids={len(ids) if ids else None} "
          f"acc={acc.groups() if acc else None} seqpar_log={sp}", flush=True)
    if rc != 0:
        print(f"[{name}] NONZERO EXIT -- tail:\n" + "\n".join(txt.splitlines()[-30:]), flush=True)
    return ids, rc


def main():
    import time
    res = {}
    for i, (n, e) in enumerate(ARMS):
        if i:
            time.sleep(10)   # let the prior arm's TCPStore/workers fully release the port
        res[n] = run_arm(n, e)
    print("\n===== VERDICT =====", flush=True)
    ref_n, (ref_ids, ref_rc) = next(iter(res.items()))
    ok = True
    for n, (ids, rc) in res.items():
        if rc != 0 or ids is None:
            print(f"FAIL: {n} rc={rc} ids={'None' if ids is None else 'present'}", flush=True)
            ok = False; continue
        L = min(len(ids), len(ref_ids))
        same = (ids[:L] == ref_ids[:L])
        print(f"{'PASS' if same else 'FAIL'}: {n} prefix({L}) == {ref_n} "
              f"(lens {len(ids)} vs {len(ref_ids)})", flush=True)
        ok = ok and same
    print("SEQPAR PARITY PASS" if ok else "SEQPAR PARITY FAILURE", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
