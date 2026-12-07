"""Q6 weight-only GEMV parity: quantize_q6 -> mtp_q6_gemm vs the DEQUANTIZED weights.

Gates rel_l2 < 0.003 (fp16 accumulation floor). The reference is dequant_q6 output,
not the fp16 original: Q6 per-group(32) quant error on outlier-heavy rows is ~2%,
which is a property of the format, not the kernel (the old 0.012 vs-fp16 gate
false-failed a sound kernel). Tests m=1..16, group 32 and per-row.

Usage: venv/bin/python mtp/q6_weight_parity.py
"""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exllamav2.ext import exllamav2_ext as ext_c
from exllamav2.weight_quant import quantize_q6, dequant_q6, q6_group_for

DEV = "cuda:0"


def rel_l2(a, b):
    return (torch.linalg.vector_norm(a.float() - b.float()) /
            torch.linalg.vector_norm(b.float()).clamp_min(1e-12)).item()


def case(N, K, group, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    w = torch.randn(N, K, generator=g, device=DEV, dtype=torch.float) * 0.02
    w[:8, :] *= 8.0  # outlier rows (lm_head / drafter salient channels)
    w = w.half()
    q, s = quantize_q6(w, group)
    # dequant round-trip sanity
    dq = dequant_q6(q, s, group)
    e_dq = rel_l2(dq, w)
    ok = True
    for m in (1, 2, 3, 4, 8, 16):
        x = torch.randn(m, K, generator=g, device=DEV, dtype=torch.float).half()
        ref = (x.float() @ dq.float().t()).half()
        y = ext_c.mtp_q6_gemm(x, q, s, group)
        e = rel_l2(y, ref)
        gate = 0.003
        if e > gate:
            print(f"  FAIL N={N} K={K} g={group} m={m}: rel_l2={e:.6f} (gate {gate})")
            ok = False
    print(f"  N={N:6d} K={K:6d} g={group:5d}: dequant rel_l2={e_dq:.5f} "
          f"GEMV {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    torch.cuda.init()
    ok = True
    for (N, K) in [(4096, 12288), (12288, 4096), (131072, 12288), (28672, 12288), (12288, 28672)]:
        g = q6_group_for(K)
        ok &= case(N, K, g)
    # per-row group (K not divisible by 32 but by 4)
    ok &= case(1024, 4100, q6_group_for(4100))
    print("ALL PASS" if ok else "FAILURES PRESENT")


if __name__ == "__main__":
    main()
