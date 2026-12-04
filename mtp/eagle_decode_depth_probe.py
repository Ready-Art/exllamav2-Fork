"""Decisive int8_decode kernel-vs-torch parity at SERVING depth (group-12, hd128).

The Behemoth EAGLE drafter collapses (constant token 1032, acc~0) on the MP serving
path while the seed/head/KV magnitudes are correct and low-position offline compute
is exact. This probe isolates the int8_decode KERNEL itself: feed realistic INT8 KV
at serving depth and compare the kernel output against the dequantized-fp16 torch
GQA reference (the EXL2_EAGLE_TORCH_ATTN bypass). No model / no TP / no server.

If kernel != torch at depth -> kernel bug (localize by depth/splits).
If kernel == torch everywhere -> kernel exonerated; collapse is KV data/population.
"""
import os, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exllamav2.ext import exllamav2_ext as ext_c

NQ, NKV, HD = 96, 8, 128
G = NQ // NKV
DEV = "cuda:0"


def cos(a, b):
    return F.cosine_similarity(a.flatten().float(), b.flatten().float(), 0).item()


def rel(a, b):
    return ((a - b).float().norm() / b.float().norm().clamp_min(1e-9)).item()


def torch_ref(q, k8, v8, ks, vs, kv_len):
    # q (B,NQ,HD); k8/v8 (B,depth,NKV,HD); ks/vs (B,depth,NKV)
    B = q.shape[0]
    outs = []
    for b in range(B):
        n = kv_len[b]
        k = k8[b, :n].float() * ks[b, :n].float().unsqueeze(-1)
        v = v8[b, :n].float() * vs[b, :n].float().unsqueeze(-1)
        kk = k.repeat_interleave(G, dim=1)
        vv = v.repeat_interleave(G, dim=1)
        sc = torch.einsum("qd,sqd->qs", q[b].float(), kk) * (HD ** -0.5)
        ao = torch.einsum("qs,sqd->qd", torch.softmax(sc, dim=-1), vv)
        outs.append(ao.half())
    return torch.stack(outs, 0)


def run(depth, kv_len, splits, B, qmag, kmag, seed):
    torch.manual_seed(seed)
    page = 128
    stride = ((depth + page - 1) // page) * page
    k8 = torch.randint(-127, 128, (B, stride, NKV, HD), dtype=torch.int8, device=DEV)
    v8 = torch.randint(-127, 128, (B, stride, NKV, HD), dtype=torch.int8, device=DEV)
    # realistic per-(token,head) scales: dequant magnitude ~ kmag
    ks = (torch.rand(B, stride, NKV, device=DEV) * 0.5 + 0.5) * (kmag / 60.0)
    vs = (torch.rand(B, stride, NKV, device=DEV) * 0.5 + 0.5) * (kmag / 60.0)
    ks = ks.half(); vs = vs.half()
    q = (torch.randn(B, NQ, HD, device=DEV) * qmag).half()
    kvl = torch.tensor(kv_len, dtype=torch.int32, device=DEV)
    po = torch.empty(B, splits, NQ, HD, dtype=torch.float32, device=DEV)
    pl = torch.empty(B, splits, NQ, 2, dtype=torch.float32, device=DEV)
    o = torch.empty(B, NQ, HD, dtype=torch.half, device=DEV)
    none = torch.Tensor()
    ext_c.int8_decode(q.contiguous(), k8, v8, ks, vs, o, po, pl, kvl,
                      B, NQ, NKV, splits, HD ** -0.5, HD, none)
    torch.cuda.synchronize()
    ref = torch_ref(q, k8, v8, ks, vs, kv_len)
    return cos(o, ref), rel(o, ref), o, ref


def main():
    print(f"int8_decode parity probe: NQ={NQ} NKV={NKV} HD={HD} group={G}")
    print(f"{'depth':>6} {'kv_len':>7} {'splits':>7} {'B':>2} {'qmag':>5} {'kmag':>5} "
          f"{'cos':>9} {'rel':>9}  verdict")
    worst = 1.0
    # sweep depth at fixed serving-like splits=64, B=1, realistic magnitudes
    for depth in (128, 512, 1024, 2048, 4096):
        for kv_len in (1, 127, 128, 511, 1042, depth):
            if kv_len > depth:
                continue
            splits = max(8, min(256, depth // 512))
            c, r, _, _ = run(depth, [kv_len], splits, 1, 4.3, 4.3, 1234)
            worst = min(worst, c)
            v = "OK" if c > 0.999 else ("DIVERGE" if c < 0.99 else "degraded")
            print(f"{depth:>6} {kv_len:>7} {splits:>7} {1:>2} {4.3:>5.1f} {4.3:>5.1f} "
                  f"{c:>9.5f} {r:>9.4f}  {v}")
    # splits sweep at serving depth
    print("--- splits sweep @ kv_len=1042, depth=2048 ---")
    for splits in (1, 2, 8, 16, 32, 64, 128, 256):
        c, r, _, _ = run(2048, [1042], splits, 1, 4.3, 4.3, 99)
        worst = min(worst, c)
        v = "OK" if c > 0.999 else ("DIVERGE" if c < 0.99 else "degraded")
        print(f"  splits={splits:>4} cos={c:.5f} rel={r:.4f}  {v}")
    # batch sweep
    print("--- batch sweep @ kv_len~1042, depth=2048, splits=64 ---")
    for B in (1, 2, 4):
        c, r, _, _ = run(2048, [1042] * B, 64, B, 4.3, 4.3, 7)
        worst = min(worst, c)
        v = "OK" if c > 0.999 else ("DIVERGE" if c < 0.99 else "degraded")
        print(f"  B={B} cos={c:.5f} rel={r:.4f}  {v}")
    print(f"[probe] worst cos = {worst:.6f}")
    print("[probe] VERDICT:", "KERNEL BUG (diverges at depth)" if worst < 0.99
          else "kernel exonerated (parity holds) -> collapse is KV data/population")


if __name__ == "__main__":
    main()
