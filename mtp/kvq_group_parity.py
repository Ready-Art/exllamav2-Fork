"""KV scale-group inference parity: row-view (restore) paths must equal the 4-D
reference at every per-side precision, plus q6 weight GEMM parity.

Root cause gated here: kvq_group_of / kv_i8_group used to infer per-group scales
ONLY from 4-D tensors. Every restore/dequant caller passes row views (ks[r],
ks[row:row+1]) -> group 0 -> wrong scale stride + one scale per head -> corrupted
restored staging (followup/swipe degeneration + thought-drop on q6/int4/mixed KV).

No model needed; <2 GB VRAM. Usage: venv/bin/python mtp/kvq_group_parity.py
"""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exllamav2.ext import exllamav2_ext as ext_c
from exllamav2.cache import (kv_storage_shape, kv_storage_dtype, kv_scale_shape,
                             kvq_quant_chunk, kvq_dequant, kvq_attn, kv_i8_group)

DEV = "cuda:0"
FAILS = []


def rel_l2(a, b):
    return (torch.linalg.vector_norm(a.float() - b.float()) /
            torch.linalg.vector_norm(b.float()).clamp_min(1e-12)).item()


def check(name, err, gate):
    ok = err <= gate
    print(f"  {'PASS' if ok else 'FAIL'} {name}: rel_l2={err:.6f} (gate {gate})")
    if not ok:
        FAILS.append(name)


def kv_case(kb, vb, hd, kvh, depth=384, int8_group=0, gqa=4):
    os.environ["EXL2_KV_INT8_GROUP"] = str(int8_group)
    B = 2
    g = torch.Generator(device=DEV).manual_seed(1234)
    kq = torch.zeros(kv_storage_shape(B, depth, kvh, hd, kb),
                     dtype=kv_storage_dtype(kb), device=DEV)
    vq = torch.zeros(kv_storage_shape(B, depth, kvh, hd, vb),
                     dtype=kv_storage_dtype(vb), device=DEV)
    kss = kv_scale_shape(B, depth, kvh, hd, kb)
    vss = kv_scale_shape(B, depth, kvh, hd, vb)
    ks = torch.zeros(kss, dtype=torch.half, device=DEV) if kss else None
    vs = torch.zeros(vss, dtype=torch.half, device=DEV) if vss else None
    src_k = (torch.randn(depth, kvh, hd, generator=g, device=DEV) * 0.5).half()
    src_v = (torch.randn(depth, kvh, hd, generator=g, device=DEV) * 0.5).half()
    src_k[:, 0, :8] *= 6.0   # outlier channels (real K/V have salient dims)
    src_v[:, 0, :8] *= 6.0
    kvq_quant_chunk(src_k, src_v, kq, vq, ks, vs, 0, depth, kvh, hd)

    tag = f"K{kb}/V{vb} hd{hd} kvh{kvh} g{int8_group}"
    # Reference dequant: full 4-D tensors (the fresh-path view rank).
    rk = torch.empty(depth, kvh, hd, dtype=torch.half, device=DEV)
    rv = torch.empty(depth, kvh, hd, dtype=torch.half, device=DEV)
    kvq_dequant(kq, vq, ks, vs, rk, rv, 0, depth, kvh, hd)
    # Quant-error floor vs the fp16 source (outlier-heavy synthetic rows):
    # per-head int8 ~2%, per-group int8 ~1%, q6 ~2%, int4 ~8%.
    def floor_gate(bits):
        return {16: 0.001, 8: 0.02 if int8_group else 0.03, 6: 0.05, 4: 0.12}[bits]
    check(f"{tag} quant floor K", rel_l2(rk, src_k), floor_gate(kb))
    check(f"{tag} quant floor V", rel_l2(rv, src_v), floor_gate(vb))

    # Restore path 1: [r] row views (cache._stage_dequant, _dequant_full_slice).
    ok_ = torch.empty_like(rk); ov_ = torch.empty_like(rv)
    kvq_dequant(kq[0], vq[0],
                ks[0] if ks is not None else None,
                vs[0] if vs is not None else None,
                ok_, ov_, 0, depth, kvh, hd)
    check(f"{tag} dequant [r] K", rel_l2(ok_, rk), 1e-3)
    check(f"{tag} dequant [r] V", rel_l2(ov_, rv), 1e-3)

    # Restore path 2: [r:r+1] views (EAGLE own-KV, shadow staging).
    ok2 = torch.empty_like(rk); ov2 = torch.empty_like(rv)
    kvq_dequant(kq[0:1], vq[0:1],
                ks[0:1] if ks is not None else None,
                vs[0:1] if vs is not None else None,
                ok2, ov2, 0, depth, kvh, hd)
    check(f"{tag} dequant [r:r+1] K", rel_l2(ok2, rk), 1e-3)
    check(f"{tag} dequant [r:r+1] V", rel_l2(ov2, rv), 1e-3)

    # Partial-range restore (rewind fill): rows [100, 300).
    ok3 = torch.empty(200, kvh, hd, dtype=torch.half, device=DEV)
    ov3 = torch.empty_like(ok3)
    kvq_dequant(kq[1], vq[1],
                ks[1] if ks is not None else None,
                vs[1] if vs is not None else None,
                ok3, ov3, 100, 200, kvh, hd)
    # row 1 was never written -> zeros; just exercise the stride path on row 0
    kvq_dequant(kq[0], vq[0],
                ks[0] if ks is not None else None,
                vs[0] if vs is not None else None,
                ok3, ov3, 100, 200, kvh, hd)
    check(f"{tag} dequant partial K", rel_l2(ok3, rk[100:300]), 1e-3)
    check(f"{tag} dequant partial V", rel_l2(ov3, rv[100:300]), 1e-3)

    # Attention: full 4-D vs [0:1] row view (EAGLE _i8_attn_decode/verify rank).
    nq = kvh * gqa
    for q_len in (1, 3):
        q = (torch.randn(1, q_len, nq, hd, generator=g, device=DEV) * 0.3).half()
        kvl = torch.tensor([depth], dtype=torch.int32, device=DEV)
        splits = 8
        hr = nq * q_len
        def attn(kq_, vq_, ks_, vs_):
            po = torch.empty(1, splits, hr, hd, dtype=torch.float32, device=DEV)
            pl = torch.empty(1, splits, hr, 2, dtype=torch.float32, device=DEV)
            o = torch.empty(1, q_len, nq, hd, dtype=torch.half, device=DEV)
            kvq_attn(q, kq_, vq_, ks_, vs_, o, po, pl, kvl, 1, q_len, nq, kvh,
                     splits, hd ** -0.5, hd)
            return o
        o_full = attn(kq, vq, ks, vs)
        o_row = attn(kq[0:1], vq[0:1],
                     ks[0:1] if ks is not None else None,
                     vs[0:1] if vs is not None else None)
        check(f"{tag} attn q_len{q_len} row-view", rel_l2(o_row, o_full), 1e-3)
        # fp32 torch reference on the DEQUANTIZED KV -- gates the GQA smem-tiled
        # decode kernel's numerics/layout (row-view parity alone compares the
        # same kernel on both sides and cannot catch a wrong-tile/scale bug).
        qf = q[0].float()
        rep = nq // kvh
        kf = rk.float().repeat_interleave(rep, dim=1)
        vf = rv.float().repeat_interleave(rep, dim=1)
        ref = torch.empty(q_len, nq, hd, device=DEV)
        for r in range(q_len):
            front = depth - q_len + r + 1
            sc = torch.einsum("nh,knh->nk", qf[r], kf[:front]) * (hd ** -0.5)
            pr = torch.softmax(sc, dim=-1)
            ref[r] = torch.einsum("nk,knh->nh", pr, vf[:front])
        check(f"{tag} attn q_len{q_len} fp32-ref", rel_l2(o_full[0], ref), 0.02)

    # Sliding-window ring (kvq GQA window path): only the last `win` keys.
    win = 128
    q1 = (torch.randn(1, 1, nq, hd, generator=g, device=DEV) * 0.3).half()
    po = torch.empty(1, splits, nq, hd, dtype=torch.float32, device=DEV)
    pl = torch.empty(1, splits, nq, 2, dtype=torch.float32, device=DEV)
    ow = torch.empty(1, 1, nq, hd, dtype=torch.half, device=DEV)
    kvq_attn(q1, kq, vq, ks, vs, ow, po, pl, kvl, 1, 1, nq, kvh,
             splits, hd ** -0.5, hd, window=win)
    rep = nq // kvh
    kf = rk.float().repeat_interleave(rep, dim=1)[depth - win:]
    vf = rv.float().repeat_interleave(rep, dim=1)[depth - win:]
    sc = torch.einsum("nh,knh->nk", q1[0, 0].float(), kf) * (hd ** -0.5)
    refw = torch.einsum("nk,knh->nh", torch.softmax(sc, dim=-1), vf)
    check(f"{tag} attn window{win} fp32-ref", rel_l2(ow[0, 0], refw), 0.02)

    # Group helper: row views must report the same granularity as full tensors.
    if ks is not None:
        gf = kv_i8_group(ks, hd, kq)
        gr = kv_i8_group(ks[0], hd, kq[0])
        gr2 = kv_i8_group(ks[0:1], hd, kq[0:1])
        ok = gf == gr == gr2
        print(f"  {'PASS' if ok else 'FAIL'} {tag} kv_i8_group full/[r]/[r:r+1] = {gf}/{gr}/{gr2}")
        if not ok:
            FAILS.append(f"{tag} kv_i8_group")
    os.environ["EXL2_KV_INT8_GROUP"] = "0"


def weight_case(N, K, group, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    w = (torch.randn(N, K, generator=g, device=DEV) * 0.02).half()
    w[:8, :] *= 8.0
    from exllamav2.weight_quant import quantize_q6, dequant_q6
    q, s = quantize_q6(w, group)
    dq = dequant_q6(q, s, group)
    check(f"q6w N{N} K{K} g{group} dequant", rel_l2(dq, w), 0.05)
    ok = True
    for m in (1, 2, 3, 4, 8, 16):
        x = torch.randn(m, K, generator=g, device=DEV).half()
        y = ext_c.mtp_q6_gemm(x, q, s, group)
        # Kernel-exactness gate: the GEMM must reproduce the DEQUANTIZED weights
        # (isolates kernel error from the q6 quant-error floor, ~2% on outlier rows).
        refd = torch.empty(m, N, dtype=torch.half, device=DEV)
        for c0 in range(0, N, 4096):
            c1 = min(c0 + 4096, N)
            refd[:, c0:c1] = (x.float() @ dq[c0:c1].float().t()).half()
        e = rel_l2(y, refd)
        if e > 0.003:
            print(f"  FAIL q6w N{N} K{K} g{group} m{m}: vs-dequant rel_l2={e:.6f}")
            ok = False
    print(f"  {'PASS' if ok else 'FAIL'} q6w N{N} K{K} g{group} GEMV m=1..16 (vs dequant)")
    if not ok:
        FAILS.append(f"q6w N{N} K{K}")
    del w, q, s, dq
    torch.cuda.empty_cache()


def main():
    torch.cuda.init()
    print("[kvq group parity] restore row-view vs 4-D reference")
    kv_case(6, 6, 512, 1)          # Gemma-4 full layer, per-rank shard
    kv_case(6, 6, 512, 2)
    kv_case(8, 6, 512, 1)          # the earlier K=int8/V=q6 broken config
    kv_case(6, 6, 128, 2)          # Mistral-class hd128
    kv_case(4, 4, 256, 2)          # SWA int4
    kv_case(8, 8, 512, 1, int8_group=32)   # legacy per-group int8
    kv_case(8, 8, 512, 1)          # legacy per-head int8 (working config)
    kv_case(8, 8, 512, 1, gqa=8)   # Gemma-4 full-layer GQA group 8 (GQA smem kernel)
    kv_case(4, 4, 512, 1, gqa=8)   # int4 KV, group 8
    kv_case(6, 6, 256, 2, gqa=2)   # SWA-class hd256, group 2
    kv_case(16, 8, 512, 1)         # mixed fp16 K / per-head int8 V
    print("[q6 weight parity] quantize_q6 -> mtp_q6_gemm vs fp32 reference")
    from exllamav2.weight_quant import q6_group_for
    for (N, K) in [(4096, 12288), (12288, 4096), (28672, 12288),
                   (12288, 28672), (65536, 4096)]:
        weight_case(N, K, q6_group_for(K))
    weight_case(1024, 4100, q6_group_for(4100))   # per-row fallback
    print("ALL PASS" if not FAILS else f"FAILURES: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
