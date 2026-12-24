"""Same-process A/B sweep: int4 + q6 GEMV v1 vs v2 across m=1..16.

Uses the forced-dispatch bench bindings (mtp_int4_gemm_force / mtp_q6_gemm_force)
so v1 and v2 run interleaved in ONE process at the current power state. Checks
parity vs the dequant reference at every m, then times both and reports the v2/v1
speed ratio. Run on a free GPU:

    CUDA_VISIBLE_DEVICES=0 venv/bin/python exllamav2-Fork/mtp/gemv_v2_sweep.py
"""
import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exllamav2.ext import exllamav2_ext as ext_c
from exllamav2.weight_quant import (quantize_int4, dequant_int4,
                                    quantize_q6, dequant_q6)

DEV = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
torch.manual_seed(1234)


def rel_l2(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-9))


def timeit(fn, iters=100):
    for _ in range(15):
        fn()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
    st.record()
    for _ in range(iters):
        fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / iters


# (N, K) draft/verify shard geometries; group 32 (eligible: K%16, group%16 for
# int4; K%8, group%8 for q6).
GEOMS = ((1024, 6656), (4992, 6656), (6656, 4992), (256, 6656), (6656, 6656))
MS = tuple(range(1, 17))


def sweep(name, quant, dequant, force):
    print(f"\n===== {name} =====", flush=True)
    worst = 0.0
    for N, K in GEOMS:
        w = torch.randn(N, K, device=DEV, dtype=torch.half) * 0.02
        q, s = quant(w, 32)
        deq = dequant(q, s, 32)
        packed = q.numel()
        # parity at every m (v2 must match dequant within intra-stripe rounding)
        for m in MS:
            x = torch.randn(m, K, device=DEV, dtype=torch.half) * 0.1
            ref = x @ deq.t()
            r1 = rel_l2(force(x, q, s, 32, False), ref)
            r2 = rel_l2(force(x, q, s, 32, True), ref)
            worst = max(worst, r1, r2)
            assert r1 < 5e-3 and r2 < 5e-3, f"{name} parity FAIL N={N} K={K} m={m}: v1={r1} v2={r2}"
        print(f"  N={N:5d} K={K:5d} parity PASS (worst rel_l2 so far {worst:.2e})", flush=True)
        print(f"    {'m':>2} {'v1 ms':>9} {'v2 ms':>9} {'v2/v1':>7} {'v1 GB/s':>8} {'v2 GB/s':>8}", flush=True)
        for m in MS:
            x = torch.randn(m, K, device=DEV, dtype=torch.half) * 0.1
            # interleave to share power/thermal state
            t1 = timeit(lambda: force(x, q, s, 32, False))
            t2 = timeit(lambda: force(x, q, s, 32, True))
            t1b = timeit(lambda: force(x, q, s, 32, False))
            t2b = timeit(lambda: force(x, q, s, 32, True))
            t1 = min(t1, t1b); t2 = min(t2, t2b)
            g1 = packed / 1e6 / (t1 / 1000) / 1e9
            g2 = packed / 1e6 / (t2 / 1000) / 1e9
            print(f"    {m:>2} {t1:>9.4f} {t2:>9.4f} {t1/t2:>7.3f} {g1:>8.1f} {g2:>8.1f}", flush=True)
    print(f"  {name} worst parity rel_l2 = {worst:.3e}", flush=True)


def main():
    print(f"device {DEV}: {torch.cuda.get_device_name(DEV)}", flush=True)
    sweep("INT4", quantize_int4, dequant_int4, ext_c.mtp_int4_gemm_force)
    sweep("Q6", quantize_q6, dequant_q6, ext_c.mtp_q6_gemm_force)
    print("\nSWEEP_DONE", flush=True)


if __name__ == "__main__":
    main()