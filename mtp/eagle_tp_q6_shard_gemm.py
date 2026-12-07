"""GPU kernel-contract gate for TP-sharded quantized EAGLE weights.

The row-parallel shard slice must satisfy the GEMM bindings' shape contracts
(w6 (N, K*3/4), scale (N, K/gs)) AND reproduce the full-weight GEMM: fp32
partials summed across ranks == full mtp_*_gemm_f32, and == x @ dequant(w).
Catches the q6 packed-width bug (K taken from byte width -> scale shape
mismatch / wrong byte offsets). int8/int4 regression included.

No model needed; <300 MB VRAM. Usage: venv/bin/python mtp/eagle_tp_q6_shard_gemm.py
"""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exllamav2.ext import exllamav2_ext as ext_c
from exllamav2.weight_quant import quantize_q6, dequant_q6, quantize_int4, dequant_int4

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


def quant(w, bits, grp):
    if bits == 6:
        return quantize_q6(w, grp)
    if bits == 4:
        return quantize_int4(w, grp)
    N, K = w.shape
    ng = K // grp
    blk = w.float().view(N, ng, grp)
    s = blk.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127.0
    w8 = torch.round(blk / s).clamp(-127, 127).to(torch.int8).view(N, K)
    return w8, s.squeeze(-1).half()


def dequant(w8, ws, grp, bits):
    if bits == 6:
        return dequant_q6(w8, ws, grp)
    if bits == 4:
        return dequant_int4(w8, ws, grp)
    return w8.half() * ws.repeat_interleave(grp, dim=1)


def shard(w8, ws, grp, is_col, bits, world):
    N = w8.shape[0]
    if bits == 4:
        K = w8.shape[1] * 2
    elif bits == 6:
        K = w8.shape[1] * 4 // 3
    else:
        K = w8.shape[1]
    out = []
    for r in range(world):
        if is_col:
            a, b = N * r // world, N * (r + 1) // world
            out.append((w8[a:b].contiguous(), ws[a:b].contiguous(), grp, a, b))
        else:
            ka, kb = K * r // world, K * (r + 1) // world
            assert ka % grp == 0 and kb % grp == 0
            if bits == 4:
                sw = w8[:, ka // 2:kb // 2].contiguous()
            elif bits == 6:
                sw = w8[:, ka * 3 // 4:kb * 3 // 4].contiguous()
            else:
                sw = w8[:, ka:kb].contiguous()
            out.append((sw, ws[:, ka // grp:kb // grp].contiguous(), grp, ka, kb))
    return out


def gemm(x, w8, ws, grp, bits, f32):
    if bits == 6:
        return ext_c.mtp_q6_gemm_f32(x, w8, ws, grp) if f32 else ext_c.mtp_q6_gemm(x, w8, ws, grp)
    if bits == 4:
        return ext_c.mtp_int4_gemm_f32(x, w8, ws, grp) if f32 else ext_c.mtp_int4_gemm(x, w8, ws, grp)
    return ext_c.mtp_int8_gemm_f32(x, w8, ws, grp) if f32 else ext_c.mtp_int8_gemm(x, w8, ws, grp)


def case(bits, world, H=4096, inter=11264):
    grp = 128 if bits == 8 else 32
    g = torch.Generator(device=DEV).manual_seed(7)
    shapes = [("fc", (H, 2 * H), False), ("o", (H, H), False),
              ("w2", (H, inter), False), ("q", (H, H), True)]
    for name, (N, K), is_col in shapes:
        w = (torch.randn(N, K, generator=g, device=DEV) * 0.02).half()
        w8, ws = quant(w, bits, grp)
        sh = shard(w8, ws, grp, is_col, bits, world)
        dq = dequant(w8, ws, grp, bits)
        for m in (1, 3):
            x = torch.randn(m, K, generator=g, device=DEV).half()
            ref = x.float() @ dq.float().t()
            full = gemm(x, w8, ws, grp, bits, f32=True)
            tag = f"b{bits} w{world} {name} m{m}"
            check(f"{tag} full-vs-dequant", rel_l2(full, ref), 3e-3)
            if is_col:
                y = torch.cat([gemm(x, sw, ss, sg, bits, f32=False)
                               for sw, ss, sg, _, _ in sh], dim=-1)
                check(f"{tag} col-concat", rel_l2(y, full), 1e-3)
            else:
                y = torch.zeros(m, N, dtype=torch.float32, device=DEV)
                for sw, ss, sg, ka, kb in sh:
                    y += gemm(x[:, ka:kb].contiguous(), sw, ss, sg, bits, f32=True)
                check(f"{tag} row-sum-vs-full", rel_l2(y, full), 1e-3)
                check(f"{tag} row-sum-vs-dequant", rel_l2(y, ref), 3e-3)
        del w, w8, ws, dq
        torch.cuda.empty_cache()


def main():
    torch.cuda.init()
    for bits in (6, 4, 8):
        for world in (4, 2):
            print(f"[eagle-tp-shard] bits={bits} world={world}")
            case(bits, world)
    print("ALL PASS" if not FAILS else f"FAILURES: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
