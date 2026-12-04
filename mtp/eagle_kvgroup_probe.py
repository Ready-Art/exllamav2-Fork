"""Validate the per-group INT8 KV chain: kv_quant_new(group) -> int8_decode(group)
vs a dequantized-fp16 torch GQA reference. Confirms the new per-group scale layout
is written and read consistently (the drafter collapse fix). Single GPU, no model.
"""
import os, sys
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exllamav2.ext import exllamav2_ext as ext_c

NQ, NKV, HD = 96, 8, 128
G = NQ // NKV
DEV = "cuda:0"
none = torch.Tensor()


def cos(a, b):
    return F.cosine_similarity(a.flatten().float(), b.flatten().float(), 0).item()


def trial(group, kv_len, B, mag, seed):
    torch.manual_seed(seed)
    depth = ((kv_len + 127) // 128) * 128
    ng = HD // group if group else 1
    splits = max(8, min(256, depth // 512))
    # fp16 source K/V with outlier-heavy rows (mimic EAGLE serving activations)
    kf = (torch.randn(B, 1, NKV, HD, device=DEV) * mag).half()
    vf = (torch.randn(B, 1, NKV, HD, device=DEV) * mag).half()
    kf[:, :, :, 0] *= 8.0   # heavy outlier dim per head
    vf[:, :, :, 0] *= 8.0
    k8 = torch.zeros(B, depth, NKV, HD, dtype=torch.int8, device=DEV)
    v8 = torch.zeros(B, depth, NKV, HD, dtype=torch.int8, device=DEV)
    ks = torch.zeros(B, depth, NKV, ng, dtype=torch.half, device=DEV)
    vs = torch.zeros(B, depth, NKV, ng, dtype=torch.half, device=DEV)
    # fill the prefix [0,kv_len) by quantizing one token at a time at its position
    for t in range(kv_len):
        kt = (torch.randn(B, 1, NKV, HD, device=DEV) * mag).half()
        vt = (torch.randn(B, 1, NKV, HD, device=DEV) * mag).half()
        kt[:, :, :, 0] *= 8.0
        vt[:, :, :, 0] *= 8.0
        pos = torch.full((B,), t, dtype=torch.int32, device=DEV)
        ext_c.kv_quant_new(kt, vt, k8, v8, ks, vs, pos, B, 1, NKV, HD, none, group)
    q = (torch.randn(B, NQ, HD, device=DEV) * mag).half()
    kvl = torch.full((B,), kv_len, dtype=torch.int32, device=DEV)
    po = torch.empty(B, splits, NQ, HD, dtype=torch.float32, device=DEV)
    pl = torch.empty(B, splits, NQ, 2, dtype=torch.float32, device=DEV)
    o = torch.empty(B, NQ, HD, dtype=torch.half, device=DEV)
    ext_c.int8_decode(q.contiguous(), k8, v8, ks, vs, o, po, pl, kvl,
                      B, NQ, NKV, splits, HD ** -0.5, HD, none, group)
    torch.cuda.synchronize()
    # torch reference: dequant the stored INT8 with the SAME per-group scales
    outs = []
    for b in range(B):
        ksl = ks[b, :kv_len].float()
        vsl = vs[b, :kv_len].float()
        if group:
            ksl = ksl.repeat_interleave(group, dim=-1)
            vsl = vsl.repeat_interleave(group, dim=-1)
        k = k8[b, :kv_len].float() * ksl
        v = v8[b, :kv_len].float() * vsl
        kk = k.repeat_interleave(G, dim=1)
        vv = v.repeat_interleave(G, dim=1)
        sc = torch.einsum("qd,sqd->qs", q[b].float(), kk) * (HD ** -0.5)
        ao = torch.einsum("qs,sqd->qd", torch.softmax(sc, -1), vv)
        outs.append(ao.half())
    ref = torch.stack(outs, 0)
    return cos(o, ref)


def main():
    print("per-group KV chain parity (quant_new -> int8_decode vs torch), outlier-heavy")
    worst = 1.0
    for group in (0, 32, 16):
        for kv_len in (128, 1042):
            for B in (1, 2):
                c = trial(group, kv_len, B, 4.3, 7)
                worst = min(worst, c)
                print(f"  group={group:>3} kv_len={kv_len:>5} B={B} cos={c:.6f} "
                      f"{'OK' if c > 0.999 else 'FAIL'}")
    print(f"[kvgroup] worst cos={worst:.6f} ->", "PASS" if worst > 0.999 else "FAIL")


if __name__ == "__main__":
    main()
