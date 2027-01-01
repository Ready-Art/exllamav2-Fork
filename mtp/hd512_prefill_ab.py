"""Same-session A/B: custom wmma hd512 prefill vs fa2/cuDNN, Gemma-4 TP-local shapes.

Interleaved in ONE process at the current power state (no historical comparisons).
Gemma-4 full-attention layer on TP4: 8 local q heads, 1 local kv head, head_dim 512.

Usage: python mtp/hd512_prefill_ab.py [--iters 20]
"""
import argparse, os, sys, time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exllamav2.ext import ext_c
from exllamav2.attn_backend import ragged_prefill

DEV = "cuda:0"
HD = 512


def timeit(fn, iters, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(True); e = torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--H", type=int, default=8)
    ap.add_argument("--KVH", type=int, default=1)
    args = ap.parse_args()
    H, KVH = args.H, args.KVH
    scale = HD ** -0.5
    g = torch.Generator(device=DEV).manual_seed(1234)
    print(f"[ab] dev={torch.cuda.get_device_name(0)} H={H} KVH={KVH} hd={HD} iters={args.iters}",
          flush=True)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    print(f"{'q_len':>7} {'kv_len':>8} {'ours_ms':>9} {'split_ms':>9} {'nspl':>5} "
          f"{'fa2_ms':>9} {'fa2/best':>9} {'cos':>9} {'maxerr':>9}", flush=True)
    shapes = [(2048, 4096), (2048, 16384), (2048, 32768), (4096, 32768),
              (4096, 102400), (512, 16384), (64, 32768), (16, 32768), (4, 32768)]
    for ql, kv in shapes:
        q = torch.randn((1, ql, H, HD), dtype=torch.half, device=DEV, generator=g) * 0.1
        k = torch.randn((1, kv, KVH, HD), dtype=torch.half, device=DEV, generator=g) * 0.1
        v = torch.randn((1, kv, KVH, HD), dtype=torch.half, device=DEV, generator=g) * 0.1
        o = torch.empty_like(q)
        ref = ragged_prefill(q, k, v, scale, True, -1, backend="fa2")

        # split-KV: enough blocks to fill the SMs (2 blocks/SM resident).
        base_blocks = H * ((ql + 15) // 16)
        nspl = max(1, min((2 * sms + base_blocks - 1) // base_blocks, kv // 32))
        po = torch.empty((nspl, H, ql, HD), dtype=torch.float32, device=DEV) if nspl > 1 \
            else torch.empty(0, dtype=torch.float32, device=DEV)
        pml = torch.empty((nspl, H, ql, 2), dtype=torch.float32, device=DEV) if nspl > 1 \
            else torch.empty(0, dtype=torch.float32, device=DEV)

        def ours():
            ext_c.prefill_hd512(q[0], k[0], v[0], o[0], ql, kv, H, KVH, scale)

        def split():
            ext_c.prefill_hd512(q[0], k[0], v[0], o[0], ql, kv, H, KVH, scale, nspl, po, pml)

        def fa2():
            ragged_prefill(q, k, v, scale, True, -1, backend="fa2")

        # interleave to cancel drift; take the min of two passes per path
        t_o = min(timeit(ours, args.iters), timeit(ours, args.iters))
        t_s = min(timeit(split, args.iters), timeit(split, args.iters)) if nspl > 1 else t_o
        t_f = min(timeit(fa2, args.iters), timeit(fa2, args.iters))
        best = min(t_o, t_s)
        (split if (nspl > 1 and t_s <= t_o) else ours)()
        torch.cuda.synchronize()
        a, b = o.float().flatten(), ref.float().flatten()
        cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
        err = (a - b).abs().max().item()
        print(f"{ql:>7} {kv:>8} {t_o:>9.3f} {t_s:>9.3f} {nspl:>5} {t_f:>9.3f} "
              f"{t_f/best:>9.2f} {cos:>9.5f} {err:>9.4f}", flush=True)
        del q, k, v, o, ref, po, pml
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
