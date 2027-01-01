"""Poison-output check: does verify_hd512 actually WRITE for every q_len?

torch.empty recycles buffers, so a no-op kernel can appear to pass parity after a
previous correct call filled the same memory. Fill o with NaN first: any unwritten
element stays NaN and is caught.

Usage: python mtp/hd512_verify_noop_check.py
"""
import os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exllamav2.ext import ext_c
import exllamav2.attn_backend as AB

DEV = "cuda:0"
HD = 512


def main():
    scale = HD ** -0.5
    g = torch.Generator(device=DEV).manual_seed(3)
    print(f"{'q':>5} {'kv':>7} {'splits':>7} {'nan_frac':>9} {'cos':>9} {'maxerr':>9} {'verdict':>10}",
          flush=True)
    bad = 0
    for ql in (1, 2, 4, 7, 8, 9, 16, 17, 32):
        kv = 32768
        H, KVH = 8, 1
        q = torch.randn((1, ql, H, HD), dtype=torch.half, device=DEV, generator=g) * 0.1
        k = torch.randn((1, kv, KVH, HD), dtype=torch.half, device=DEV, generator=g) * 0.1
        v = torch.randn((1, kv, KVH, HD), dtype=torch.half, device=DEV, generator=g) * 0.1
        ref = AB.ragged_prefill(q, k, v, scale, True, -1, backend="fa2")
        splits = max(1, min(128, kv // 128))
        po = torch.full((splits, ql, H, HD), float("nan"), dtype=torch.float32, device=DEV)
        pl = torch.full((splits, ql, H, 2), float("nan"), dtype=torch.float32, device=DEV)
        kv_len_dev = torch.tensor([kv], dtype=torch.int32, device=DEV)
        o = torch.full((ql, H, HD), float("nan"), dtype=torch.half, device=DEV)
        oversized = ql * (H // KVH) > 32
        try:
            ext_c.verify_hd512(q[0].contiguous(), k[0], v[0], o, po, pl,
                               kv_len_dev, ql, H, KVH, splits, scale)
            torch.cuda.synchronize()
        except RuntimeError as ex:
            # Oversized tiles must be REJECTED loudly, never silently skipped.
            if oversized and "must be <= 32" in str(ex):
                print(f"{ql:>5} {kv:>7} {splits:>7} {'-':>9} {'-':>9} {'-':>9} "
                      f"{'REJECTED':>10}", flush=True)
                del q, k, v, ref, po, pl, o
                torch.cuda.empty_cache()
                continue
            raise
        of = o.float().flatten()
        nan_frac = torch.isnan(of).float().mean().item()
        rf = ref.float().flatten()
        if nan_frac > 0:
            cos, err = float("nan"), float("nan")
            verdict = "NO-OP"
            bad += 1
        else:
            cos = torch.nn.functional.cosine_similarity(of, rf, dim=0).item()
            err = (of - rf).abs().max().item()
            ok = cos > 0.999 and err < 0.01 * rf.abs().max().item() + 1e-3
            verdict = "OK" if ok else "WRONG"
            if not ok:
                bad += 1
        print(f"{ql:>5} {kv:>7} {splits:>7} {nan_frac:>9.3f} {cos:>9.5f} {err:>9.4f} {verdict:>10}",
              flush=True)
        del q, k, v, ref, po, pl, o
        torch.cuda.empty_cache()
    print("ALL WRITTEN+CORRECT" if bad == 0 else f"{bad} SHAPES BAD", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
