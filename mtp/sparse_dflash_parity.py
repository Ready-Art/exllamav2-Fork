"""Sparse-draft-head parity driver for DFlash2 on Muse-Glimmer (TP + master-only).

Greedy (temp 0) speculative acceptance is lossless: the EMITTED token stream must be
IDENTICAL whether the sparse draft head is OFF or ON, and whether the drafter is
TP-sharded or master-only -- the draft only changes speed/acceptance, never the
emitted distribution (verify always uses the target's full head). Any IDS mismatch
means the selector codebook remap / sparse logits / TP head-AG lockstep is wrong.

Runs three arms sequentially (one TPProcessGroup per subprocess), extracts the
[parity] IDS line + acc/agree from each, and asserts all three IDS lists match.
From ~/exl2work:  venv/bin/python exllamav2-Fork/mtp/sparse_dflash_parity.py
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(HERE, "dflash_tp_parity.py")
PY = sys.executable

# A few hundred tokens so observe_tokens(prompt) at begin_row crosses the sparse
# activation threshold and the subset is seeded by real text (not low-id fill).
PROMPT = (
    "Write a detailed technical explanation of how a modern web browser renders a "
    "page, covering parsing HTML into the DOM, constructing the CSSOM, building the "
    "render tree, layout, painting, and compositing. Then explain how the JavaScript "
    "event loop schedules tasks and microtasks, and how requestAnimationFrame fits "
    "into the rendering pipeline. Discuss common performance pitfalls such as layout "
    "thrashing, forced synchronous layouts, and excessive repaints, and describe "
    " concrete techniques to avoid them, including batching DOM reads and writes, "
    "using transform and opacity for animations, and leveraging the compositor. "
    "Finally, summarize how HTTP caching, service workers, and resource hints like "
    "preload and prefetch reduce load time. Be thorough and precise."
)

ARMS = [
    ("tp1_sparse_off", {"EXL2_DFLASH_TP": "1", "EXL2_SPARSE_DRAFT_HEAD": "0"}),
    ("tp1_sparse_on",  {"EXL2_DFLASH_TP": "1", "EXL2_SPARSE_DRAFT_HEAD": "16384"}),
    ("tp0_sparse_on",  {"EXL2_DFLASH_TP": "0", "EXL2_SPARSE_DRAFT_HEAD": "16384"}),
]

BASE_ENV = {
    "DFLASH_SPLIT": "15,22,22,22",
    "DFLASH_ROUNDS": "150",
    "DFLASH_NUM_TOKENS": "2",
    "DFLASH_MAXSEQ": "4096",
    "DFLASH_PROMPT": PROMPT,
    "EXL2_SPARSE_MIN_OBSERVED": "32",
}


def run_arm(name, extra):
    env = dict(os.environ)
    env.update(BASE_ENV)
    env.update(extra)
    log = os.path.join(os.getcwd(), f"sparse_parity_{name}.log")
    print(f"\n===== ARM {name} -> {log} =====", flush=True)
    with open(log, "w") as f:
        rc = subprocess.call([PY, HARNESS], env=env, stdout=f, stderr=subprocess.STDOUT)
    txt = open(log).read()
    ids = None
    m = re.search(r"\[parity\] IDS=(\[.*\])", txt)
    if m:
        ids = eval(m.group(1))
    acc = re.search(r"\[parity\] rounds=(\S+) acc/round=(\S+) agree=(\S+)", txt)
    sparse_on = "sparse draft head rebuilt" in txt or "sparse head 16384 cols" in txt
    miss = re.search(r"\[sparse-head\] coverage miss.*", txt)
    print(f"[{name}] rc={rc} n_ids={len(ids) if ids else None} "
          f"acc={acc.groups() if acc else None} sparse_active_log={sparse_on}", flush=True)
    if miss:
        print(f"[{name}] {miss.group(0)}", flush=True)
    if rc != 0:
        print(f"[{name}] NONZERO EXIT -- tail:\n" + "\n".join(txt.splitlines()[-25:]), flush=True)
    return ids, rc


def main():
    results = {}
    for name, extra in ARMS:
        results[name] = run_arm(name, extra)
    print("\n===== VERDICT =====", flush=True)
    ref_name, (ref_ids, ref_rc) = next(iter(results.items()))
    ok = True
    for name, (ids, rc) in results.items():
        if rc != 0 or ids is None:
            print(f"FAIL: {name} rc={rc} ids={'None' if ids is None else 'present'}", flush=True)
            ok = False
            continue
        same = (ids == ref_ids)
        print(f"{'PASS' if same else 'FAIL'}: {name} IDS == {ref_name} "
              f"({len(ids)} tokens)", flush=True)
        ok = ok and same
    print("ALL PARITY PASS" if ok else "PARITY FAILURE", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
