"""Element-wise comparison of EAGLE prefill state tensors dumped by the probes.

Loads /tmp/mp_states.pt (MP multiprocess delivery), /tmp/ref_states_naive.pt
(naive device-map ground truth) and /tmp/ref_states_tp.pt (single-process
load_tp). Localizes any MP divergence: per-row cos/rms/sum profiles and the
per-channel mean-diff ranking (outlier channels dominate the sum statistic).

Usage: venv/bin/python mtp/cmp_eagle_states.py
"""
import os
import torch


def load(tag):
    p = f"/tmp/{tag}.pt"
    if not os.path.exists(p):
        print(f"[cmp] MISSING {p}")
        return None
    t = torch.load(p, map_location="cpu").float()
    return t


def profile(name, t):
    rows = [0, 1, 2, 255, 256, 510, 511]
    prof = {i: (round(t[0, i].pow(2).mean().sqrt().item(), 4),
                round(t[0, i].sum().item(), 2)) for i in rows if i < t.shape[1]}
    print(f"[cmp] {name}: shape={tuple(t.shape)} "
          f"rms={t.pow(2).mean().sqrt().item():.4f} sum={t.sum().item():.3f}")
    print(f"[cmp] {name} per-row (rms, sum): {prof}")


def pair(name, a, b):
    if a is None or b is None:
        return
    af, bf = a.flatten(), b.flatten()
    cos = torch.nn.functional.cosine_similarity(af, bf, dim=0).item()
    d = (a - b).abs()
    print(f"[cmp] {name}: cos={cos:.6f} max_abs_diff={d.max().item():.4f} "
          f"mean_abs_diff={d.mean().item():.6f}")
    # per-row cos: where does the body diverge?
    rc = torch.nn.functional.cosine_similarity(a[0], b[0], dim=-1)
    bad = (rc < 0.999).nonzero().flatten().tolist()
    print(f"[cmp] {name}: rows with cos<0.999: {len(bad)}/{a.shape[1]}"
          + (f" first={bad[:8]} last={bad[-8:]}" if bad else ""))
    if len(bad):
        print(f"[cmp] {name}: row-cos min={rc.min().item():.6f} "
              f"median={rc.median().item():.6f} last_row_cos={rc[-1].item():.6f}")
    # per-channel mean diff: outlier channels dominate the sum
    cd = (a[0] - b[0]).mean(dim=0)
    top = cd.abs().topk(10)
    print(f"[cmp] {name}: top channels by |mean diff|: "
          f"{[(int(i), round(cd[i].item(), 4)) for i in top.indices.tolist()]}")
    # per-row sum diff profile (contiguous ranges?)
    rs = (a[0] - b[0]).sum(dim=-1)
    print(f"[cmp] {name}: row-sum-diff first10={[round(v, 2) for v in rs[:10].tolist()]} "
          f"last10={[round(v, 2) for v in rs[-10:].tolist()]}")


def main():
    mp = load("mp_states")
    naive = load("ref_states_naive")
    tp = load("ref_states_tp")
    for name, t in (("MP", mp), ("NAIVE", naive), ("TP", tp)):
        if t is not None:
            profile(name, t)
    pair("MP-vs-NAIVE", mp, naive)
    pair("MP-vs-TP", mp, tp)
    pair("TP-vs-NAIVE", tp, naive)


if __name__ == "__main__":
    main()
