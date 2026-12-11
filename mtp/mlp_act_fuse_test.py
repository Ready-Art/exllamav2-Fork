"""Fused MLP activation parity: ext_c.mlp_act_mul_f32 vs the torch fp32 chain.

Gates the decode launch-storm fusion (EXL2_MLP_ACT_FUSE). Random + massive-outlier
inputs (the ~3000-magnitude channels the fp32 intermediate exists for), silu/gelu,
sizes incl. non-multiples of 8 (scalar tail). No model needed.
Usage: venv/bin/python mtp/mlp_act_fuse_test.py
"""
import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exllamav2.ext import exllamav2_ext as ext_c

DEV = "cuda:0"
FAILS = []


def ref(gate, up, gelu):
    g32 = gate.float()
    a = torch.nn.functional.gelu(g32, approximate="tanh") if gelu \
        else torch.nn.functional.silu(g32)
    return (a * up.float()).clamp_(-65504.0, 65504.0).half()


def case(n, gelu, outliers, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    gate = (torch.randn(n, generator=g, device=DEV) * 0.5).half()
    up = (torch.randn(n, generator=g, device=DEV) * 0.5).half()
    if outliers:
        gate[:8] *= 6000.0   # ~3000-magnitude channels
        up[:8] *= 3.0
    out = torch.empty_like(gate)
    ext_c.mlp_act_mul_f32(gate, up, out, gelu)
    r = ref(gate, up, gelu)
    err = (torch.linalg.vector_norm(out.float() - r.float()) /
           torch.linalg.vector_norm(r.float()).clamp_min(1e-12)).item()
    exact = torch.equal(out, r)
    ok = err <= 1e-3
    print(f"  {'PASS' if ok else 'FAIL'} n={n} {'gelu' if gelu else 'silu'} "
          f"outliers={outliers}: rel_l2={err:.6f} bit-exact={exact}")
    if not ok:
        FAILS.append((n, gelu, outliers))


def main():
    torch.cuda.init()
    for gelu in (True, False):
        for n in (5376, 1216, 1344, 8, 1, 7, 5375, 21504):
            case(n, gelu, False, n + int(gelu))
            case(n, gelu, True, n * 3 + int(gelu))
    print("ALL PASS" if not FAILS else f"FAILURES: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()