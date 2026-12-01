"""Parity + speed harness for the fused GDN recurrent scan kernel and the
built-in drafter's ext-norm / FlashInfer-attention replacements.

    python mtp/gdn_scan_test.py            # on the rig, one GPU

Checks:
  1. gdn_recurrent_scan kernel vs the torch reference (_recurrent_scan):
     output + advanced state rel_L2 <= 1e-4, B in {1,2,4}, T in {1,2,4,8}.
  2. _scan small-T dispatch (kernel) vs torch chunked reference at T=4.
  3. Qwen35MTPDrafter._attn_own_kv (FlashInfer paged decode/prefill) vs the
     fp32 materialized-matmul reference it replaced, incl. page boundaries.
  4. ext rms_norm with pre-added (1+w) bias vs the torch zero-centered chain.
  5. Rough per-call timing: torch scan loop vs kernel (T=4, H=12, B=1).
"""

import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exllamav2.ext import exllamav2_ext as ext_c, none_tensor
from exllamav2.gdn import _l2norm, _recurrent_scan, _chunk_scan, _recurrent_scan_raw, ExLlamaV2GatedDeltaNet

DEV = "cuda:0"
torch.manual_seed(1234)


def rel_l2(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def check_kernel():
    H, dk, dv = 12, 128, 128
    worst = 0.0
    for B in (1, 2, 4):
        for T in (1, 2, 4, 8):
            q = torch.randn(B, T, H, dk, dtype=torch.half, device=DEV)
            k = torch.randn(B, T, H, dk, dtype=torch.half, device=DEV)
            v = torch.randn(B, T, H, dv, dtype=torch.half, device=DEV)
            g = -torch.rand(B, T, H, device=DEV) * 0.1
            beta = torch.rand(B, T, H, dtype=torch.half, device=DEV)
            s0 = torch.randn(B, H, dk, dv, device=DEV) * 0.05

            sr = s0.clone()
            ref = _recurrent_scan(_l2norm(q.float()), _l2norm(k.float()),
                                  v.float(), g, beta.float(), sr)
            sc = s0.clone()
            out = torch.empty(B, T, H, dv, device=DEV)
            ext_c.gdn_recurrent_scan(q, k, v, g, beta, sc, out, none_tensor)
            eo, es = rel_l2(out, ref), rel_l2(sc, sr)
            worst = max(worst, eo, es)
            assert eo <= 1e-4 and es <= 1e-4, f"B={B} T={T}: out {eo:.2e} state {es:.2e}"
    print(f"1. kernel parity B=1/2/4 T=1/2/4/8: PASS (worst rel_L2 {worst:.2e})")


def check_scan_dispatch():
    B, T, H, dk, dv = 1, 4, 12, 128, 128
    q = torch.randn(B, T, H, dk, dtype=torch.half, device=DEV)
    k = torch.randn(B, T, H, dk, dtype=torch.half, device=DEV)
    v = torch.randn(B, T, H, dv, dtype=torch.half, device=DEV)
    g = -torch.rand(B, T, H, device=DEV) * 0.1
    beta = torch.rand(B, T, H, dtype=torch.half, device=DEV)
    s0 = torch.randn(B, H, dk, dv, device=DEV) * 0.05
    sr = s0.clone()
    ref = _chunk_scan(_l2norm(q.float()), _l2norm(k.float()), v.float(), g, beta.float(), sr)
    sc = s0.clone()
    out = ExLlamaV2GatedDeltaNet._scan(None, q, k, v, g, beta, sc, chunked=True)
    eo, es = rel_l2(out, ref), rel_l2(sc, sr)
    assert eo <= 1e-4 and es <= 1e-4, f"dispatch: out {eo:.2e} state {es:.2e}"
    print(f"2. _scan T=4 dispatch vs chunked ref: PASS (out {eo:.2e}, state {es:.2e})")


def check_drafter_attn():
    from exllamav2.mtp_qwen35 import Qwen35MTPDrafter
    d = Qwen35MTPDrafter.__new__(Qwen35MTPDrafter)
    d.device = torch.device(DEV)
    d._row = 0
    d.max_batch = 1
    d.kv_lens = [0]
    d.nq, d.nkv, d.hd = 24, 4, 256
    d.page_size = 128
    d.max_seq_len = 4096
    d.npages = d.max_seq_len // d.page_size
    d.k_cache = torch.randn(1, d.max_seq_len, d.nkv, d.hd, dtype=torch.half, device=DEV)
    d.v_cache = torch.randn(1, d.max_seq_len, d.nkv, d.hd, dtype=torch.half, device=DEV)
    d._fi_decode = None
    d._fi_prefill = None
    nkg = d.nq // d.nkv
    worst = 0.0
    for T in (1, 4):
        for kv_len in (1, 127, 128, 129, 1000):
            if kv_len < T:
                continue
            q = torch.randn(1, T, d.nq, d.hd, dtype=torch.half, device=DEV)
            out = d._attn_own_kv(q, kv_len)
            # fp32 reference: lower-right causal mask over the KV prefix.
            qf = q.transpose(1, 2).float()
            kf = d.k_cache[:, :kv_len].transpose(1, 2).float().repeat_interleave(nkg, dim=1)
            vf = d.v_cache[:, :kv_len].transpose(1, 2).float().repeat_interleave(nkg, dim=1)
            qpos = torch.arange(kv_len - T, kv_len, device=DEV)[:, None]
            kpos = torch.arange(kv_len, device=DEV)[None, :]
            mask = kpos <= qpos
            attn = torch.matmul(qf, kf.transpose(-1, -2)) * (d.hd ** -0.5)
            attn = attn.masked_fill(~mask[None, None, :, :], float("-inf"))
            ref = torch.matmul(torch.softmax(attn, dim=-1), vf).transpose(1, 2)
            e = rel_l2(out.float(), ref)
            worst = max(worst, e)
            assert e <= 2e-3, f"T={T} kv={kv_len}: {e:.2e}"
    print(f"3. drafter FI attention vs fp32 ref (page boundaries): PASS (worst {worst:.2e})")


def check_norm():
    from exllamav2.mtp_qwen35 import _rms_norm
    rows, dim, eps = 64, 5120, 1e-6
    x = torch.randn(rows, dim, dtype=torch.half, device=DEV)
    w = torch.randn(dim, dtype=torch.half, device=DEV) * 0.02
    xf = x.float()
    ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())).half()
    wp = (w.float() + 1.0).half()
    out = _rms_norm(x, wp, eps)
    e = rel_l2(out.float(), ref.float())
    assert e <= 2e-3, f"norm: {e:.2e}"
    print(f"4. ext norm (1+w) vs torch chain: PASS ({e:.2e})")


def time_scan():
    B, T, H, dk, dv = 1, 4, 12, 128, 128
    q = torch.randn(B, T, H, dk, dtype=torch.half, device=DEV)
    k = torch.randn(B, T, H, dk, dtype=torch.half, device=DEV)
    v = torch.randn(B, T, H, dv, dtype=torch.half, device=DEV)
    g = -torch.rand(B, T, H, device=DEV) * 0.1
    beta = torch.rand(B, T, H, dtype=torch.half, device=DEV)
    s0 = torch.randn(B, H, dk, dv, device=DEV) * 0.05
    n = 200

    def bench(fn):
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        a = torch.cuda.Event(True); b = torch.cuda.Event(True)
        a.record()
        for _ in range(n):
            fn()
        b.record(); torch.cuda.synchronize()
        return a.elapsed_time(b) / n

    def torch_path():
        s = s0.clone()
        _recurrent_scan(_l2norm(q.float()), _l2norm(k.float()), v.float(), g, beta.float(), s)

    def cuda_path():
        s = s0.clone()
        _recurrent_scan_raw(q, k, v, g, beta, s)

    t_torch, t_cuda = bench(torch_path), bench(cuda_path)
    print(f"5. scan T=4 H=12 B=1: torch {t_torch:.3f} ms -> kernel {t_cuda:.3f} ms "
          f"({t_torch / t_cuda:.1f}x)")


if __name__ == "__main__":
    check_kernel()
    check_scan_dispatch()
    check_drafter_attn()
    check_norm()
    time_scan()
    print("ALL PASS")
