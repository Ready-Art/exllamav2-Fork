"""Compare per-layer residual traces ([res-trace] lines) from two forward runs.

Usage: venv/bin/python mtp/cmp_residual_trace.py <logA> <logB>
Prints the first module where rms/sum diverge, plus periodic samples.
"""
import re
import sys


def parse(path):
    d = {}
    for line in open(path):
        m = re.match(r"\[res-trace\] (\d+) (\S+) rms=([\d.eE+-]+) sum=([\d.eE+-]+)", line)
        if m:
            idx = int(m.group(1))
            if idx not in d:  # keep the first (prefill) forward, not later decode steps
                d[idx] = (m.group(2), float(m.group(3)), float(m.group(4)))
    return d


def main():
    a, b = parse(sys.argv[1]), parse(sys.argv[2])
    print(f"[rtrace] parsed {len(a)} / {len(b)} modules")
    common = sorted(set(a) & set(b))
    first = None
    for idx in common:
        ka, ra, sa = a[idx]
        kb, rb, sb = b[idx]
        dr, ds = abs(ra - rb), abs(sa - sb)
        if first is None and (dr > 0.005 or ds > 10):
            first = idx
            print(f"[rtrace] FIRST DIVERGENCE at module {idx} ({ka}): "
                  f"rms {ra:.5f} vs {rb:.5f} (d{dr:.5f}), sum {sa:.2f} vs {sb:.2f} (d{ds:.2f})")
    for idx in common:
        ka, ra, sa = a[idx]
        kb, rb, sb = b[idx]
        dr, ds = abs(ra - rb), abs(sa - sb)
        if idx == first or (first is not None and first <= idx <= first + 4) \
                or idx % 40 == 0 or idx == common[-1]:
            print(f"[rtrace] {idx:3d} {ka:42s} rms {ra:.5f}/{rb:.5f} (d{dr:.5f})  "
                  f"sum {sa:.2f}/{sb:.2f} (d{ds:.2f})")


if __name__ == "__main__":
    main()
