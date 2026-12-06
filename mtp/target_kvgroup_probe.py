"""Validate the TARGET per-group INT8 KV chain (EXL2_KV_INT8_GROUP fix):
  kv_quant_new(group) -> int8_attn_fast(group) decode + verify
                      -> int8_attn_fa2(group) verify   (the new CUDA scale indexing)
                      -> kv_dequant(group) roundtrip
vs a dequantized-fp16 torch GQA reference with the SAME per-group scales.

Confirms the per-group scale layout is written and read consistently across every
target attention kernel, and that group=0 (legacy per-head) is unchanged. Single
GPU, no model -- safe to run on the node without touching the 4-GPU serving config.
"""
import os, sys
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exllamav2.ext import exllamav2_ext as ext_c

DEV = "cuda:0"
none = torch.Tensor()


def cos(a, b):
    return F.cosine_similarity(a.flatten().float(), b.flatten().float(), 0).item()


def dequant(k8, v8, ks, vs, n, group, hd):
    """torch reference dequant of the stored INT8 prefix [0,n) with per-group scales."""
    ksl = ks[:n].float()
    vsl = vs[:n].float()
    if group:
        ksl = ksl.repeat_interleave(group, dim=-1)
        vsl = vsl.repeat_interleave(group, dim=-1)
    k = k8[:n].float() * ksl
    v = v8[:n].float() * vsl
    return k, v


def ref_attn(q, k, v, nq, nkv, hd, frontiers):
    """q (T, nq, hd); k/v (S, nkv, hd); frontiers[r] = #keys row r may see."""
    g = nq // nkv
    kk = k.repeat_interleave(g, dim=1)
    vv = v.repeat_interleave(g, dim=1)
    outs = []
    for r in range(q.shape[0]):
        n = frontiers[r]
        sc = torch.einsum("qd,sqd->qs", q[r].float(), kk[:n]) * (hd ** -0.5)
        ao = torch.einsum("qs,sqd->qd", torch.softmax(sc, -1), vv[:n])
        outs.append(ao.half())
    return torch.stack(outs, 0)


def build(group, kv_len, B, nkv, hd, mag, seed):
    torch.manual_seed(seed)
    depth = ((kv_len + 127) // 128) * 128
    ng = hd // group if group else 1
    k8 = torch.zeros(B, depth, nkv, hd, dtype=torch.int8, device=DEV)
    v8 = torch.zeros(B, depth, nkv, hd, dtype=torch.int8, device=DEV)
    ks = torch.zeros(B, depth, nkv, ng, dtype=torch.half, device=DEV)
    vs = torch.zeros(B, depth, nkv, ng, dtype=torch.half, device=DEV)
    src_k = torch.zeros(B, kv_len, nkv, hd, dtype=torch.half, device=DEV)
    src_v = torch.zeros(B, kv_len, nkv, hd, dtype=torch.half, device=DEV)
    for t in range(kv_len):
        kt = (torch.randn(B, 1, nkv, hd, device=DEV) * mag).half()
        vt = (torch.randn(B, 1, nkv, hd, device=DEV) * mag).half()
        kt[:, :, :, 0] *= 8.0   # heavy outlier dim per head (Mistral-class)
        vt[:, :, :, 0] *= 8.0
        src_k[:, t] = kt[:, 0]
        src_v[:, t] = vt[:, 0]
        pos = torch.full((B,), t, dtype=torch.int32, device=DEV)
        ext_c.kv_quant_new(kt, vt, k8, v8, ks, vs, pos, B, 1, nkv, hd, none, group)
    torch.cuda.synchronize()
    return k8, v8, ks, vs, src_k, src_v, depth


def run_case(group, kv_len, B, nq, nkv, hd, q_len, mag=4.3, seed=7):
    k8, v8, ks, vs, src_k, src_v, depth = build(group, kv_len, B, nkv, hd, mag, seed)
    splits = max(8, min(256, depth // 512))
    nqr = (nq // nkv) * q_len
    results = {}

    # ---- decode (q_len=1) via int8_attn_fast ----
    q = (torch.randn(B, 1, nq, hd, device=DEV) * mag).half()
    kvl = torch.full((B,), kv_len, dtype=torch.int32, device=DEV)
    po = torch.empty(B, splits, nq, hd, dtype=torch.float32, device=DEV)
    pl = torch.empty(B, splits, nq, 2, dtype=torch.float32, device=DEV)
    o = torch.empty(B, nq, hd, dtype=torch.half, device=DEV)
    ext_c.int8_attn_fast(q.view(B, nq, hd).contiguous(), k8, v8, ks, vs, o, po, pl,
                         kvl, B, 1, nq, nkv, splits, hd ** -0.5, hd, none, group)
    torch.cuda.synchronize()
    cosd = 1.0
    for b in range(B):
        k, v = dequant(k8[b], v8[b], ks[b], vs[b], kv_len, group, hd)
        ref = ref_attn(q[b], k, v, nq, nkv, hd, [kv_len])
        cosd = min(cosd, cos(o[b], ref[0]))
    results["decode_fast"] = cosd

    # ---- verify (q_len rows) via int8_attn_fast AND int8_attn_fa2 ----
    qv = (torch.randn(B, q_len, nq, hd, device=DEV) * mag).half()
    kvlv = torch.full((B,), kv_len, dtype=torch.int32, device=DEV)
    hr = nq * q_len
    pov = torch.empty(B, splits, hr, hd, dtype=torch.float32, device=DEV)
    plv = torch.empty(B, splits, hr, 2, dtype=torch.float32, device=DEV)
    ov = torch.empty(B, q_len, nq, hd, dtype=torch.half, device=DEV)
    frontiers = [kv_len - q_len + r + 1 for r in range(q_len)]
    ext_c.int8_attn_fast(qv.view(B, q_len, nq, hd).contiguous(), k8, v8, ks, vs,
                         ov, pov, plv, kvlv, B, q_len, nq, nkv, splits,
                         hd ** -0.5, hd, none, group)
    torch.cuda.synchronize()
    cosvf = 1.0
    for b in range(B):
        k, v = dequant(k8[b], v8[b], ks[b], vs[b], kv_len, group, hd)
        ref = ref_attn(qv[b], k, v, nq, nkv, hd, frontiers)
        cosvf = min(cosvf, cos(ov[b], ref))
    results["verify_fast"] = cosvf

    # FA2 tensor-core kernel: only the supported NQ geometries.
    fa2_ok = (hd == 128 and nqr in (16, 32, 48)) or (hd == 512 and nqr in (16, 32))
    if fa2_ok and (group == 0 or group % 16 == 0):
        ov2 = torch.empty(B, q_len, nq, hd, dtype=torch.half, device=DEV)
        ext_c.int8_attn_fa2(qv.view(B, q_len, nq, hd).contiguous(), k8, v8, ks, vs,
                            ov2, pov, plv, kvlv, B, q_len, nq, nkv, splits,
                            hd ** -0.5, hd, none, group)
        torch.cuda.synchronize()
        cosva = 1.0
        for b in range(B):
            k, v = dequant(k8[b], v8[b], ks[b], vs[b], kv_len, group, hd)
            ref = ref_attn(qv[b], k, v, nq, nkv, hd, frontiers)
            cosva = min(cosva, cos(ov2[b], ref))
        results["verify_fa2"] = cosva

    # ---- kv_dequant roundtrip vs the fp16 source ----
    dk = torch.empty(kv_len, nkv, hd, dtype=torch.half, device=DEV)
    dv = torch.empty(kv_len, nkv, hd, dtype=torch.half, device=DEV)
    ext_c.kv_dequant(k8[0], v8[0], ks[0], vs[0], dk, dv, 0, kv_len, nkv, hd, group)
    torch.cuda.synchronize()
    results["dequant_k"] = cos(dk, src_k[0])
    results["dequant_v"] = cos(dv, src_v[0])
    return results


def main():
    print("TARGET per-group INT8 KV chain parity (quant_new -> fast/fa2/dequant vs torch)")
    # (group, kv_len, B, nq, nkv, hd, q_len)
    cases = [
        (0, 1042, 1, 96, 8, 128, 4),    # Behemoth per-head legacy (regression guard)
        (32, 1042, 1, 96, 8, 128, 4),   # Behemoth per-group FIX, W=3 -> NQ48
        (32, 128, 2, 96, 8, 128, 4),    # batched, short
        (32, 2048, 1, 32, 8, 512, 4),   # Gemma hd512 NQ16 (watch regression)
        (0, 2048, 1, 32, 8, 512, 4),    # Gemma hd512 per-head legacy
        (32, 1024, 1, 64, 8, 512, 4),   # hd512 NQ32
        (32, 1042, 1, 32, 8, 256, 4),   # Qwen3.8 hd256 (EXL2_MTP_KV_GROUP path)
        (0, 1042, 1, 32, 8, 256, 4),    # Qwen3.8 hd256 per-head legacy
        (32, 512, 2, 32, 8, 256, 4),    # hd256 batched
    ]
    worst = 1.0
    allok = True
    for group, kv_len, B, nq, nkv, hd, q_len in cases:
        r = run_case(group, kv_len, B, nq, nkv, hd, q_len)
        line = " ".join(f"{k}={v:.6f}" for k, v in r.items())
        ok = all(v > 0.999 for v in r.values())
        allok &= ok
        worst = min(worst, min(r.values()))
        print(f"  g={group:>3} kv={kv_len:>5} B={B} nq{nq}/nkv{nkv} hd{hd} ql{q_len}: "
              f"{line} {'OK' if ok else 'FAIL'}")
    print(f"[target-kvgroup] worst cos={worst:.6f} ->", "PASS" if allok else "FAIL")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
