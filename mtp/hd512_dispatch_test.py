"""Force-enable the custom hd512 prefill path and verify the DISPATCH wiring.

The kernel is gated off by default (fa2 wins every regime), so this forces
_hd512_cuda_ok=True and checks ragged_prefill() actually routes through it,
including the split-KV workspace path at small q, with parity vs fa2.

Usage: python mtp/hd512_dispatch_test.py
"""
import os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import exllamav2.attn_backend as AB
from exllamav2.ext import ext_c

DEV = "cuda:0"
HD = 512


def main():
    scale = HD ** -0.5
    g = torch.Generator(device=DEV).manual_seed(7)
    AB._hd512_cuda_ok = True          # force the custom path on
    AB.hd512_cuda_prefill_ok = lambda device: True
    fails = 0
    print(f"{'q':>6} {'kv':>7} {'nspl':>5} {'cos':>9} {'maxerr':>9} {'routed':>7}", flush=True)
    for ql, kv in ((4, 32768), (16, 32768), (64, 32768), (512, 16384), (2048, 4096)):
        H, KVH = 8, 1
        q = torch.randn((1, ql, H, HD), dtype=torch.half, device=DEV, generator=g) * 0.1
        k = torch.randn((1, kv, KVH, HD), dtype=torch.half, device=DEV, generator=g) * 0.1
        v = torch.randn((1, kv, KVH, HD), dtype=torch.half, device=DEV, generator=g) * 0.1
        ref = AB.ragged_prefill(q, k, v, scale, True, -1, backend="fa2")
        # count calls into the kernel to prove dispatch actually used it
        calls = {"n": 0}
        real = ext_c.prefill_hd512

        def spy(*a, **kw):
            calls["n"] += 1
            return real(*a, **kw)

        ext_c.prefill_hd512 = spy
        try:
            got = AB.smart_prefill(q, k, v, scale, True, -1)
        finally:
            ext_c.prefill_hd512 = real
        nspl, _, _ = AB._hd512_split_ws(DEV, ql, kv, H)
        a, b = got.float().flatten(), ref.float().flatten()
        cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
        err = (a - b).abs().max().item()
        ok = cos > 0.999 and err < 0.01 * ref.float().abs().max().item() + 1e-3 and calls["n"] > 0
        if not ok:
            fails += 1
        print(f"{ql:>6} {kv:>7} {nspl:>5} {cos:>9.5f} {err:>9.4f} {calls['n']:>7}"
              f" {'OK' if ok else 'FAIL'}", flush=True)
        del q, k, v, ref, got
        torch.cuda.empty_cache()
    # workspace cache must not grow per call in steady state
    n0 = len(AB._hd512_ws_cache)
    for _ in range(3):
        AB._hd512_split_ws(DEV, 16, 32768, 8)
    assert len(AB._hd512_ws_cache) == n0, "workspace cache grew on repeat calls"
    print(f"workspace cache stable ({n0} entries)", flush=True)
    print("ALL OK" if fails == 0 else f"{fails} FAILURES", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
