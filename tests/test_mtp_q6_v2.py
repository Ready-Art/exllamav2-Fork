"""CPU reference for the Q6 GEMV v2 kernel (mtp_q6.cu, default ON via EXL2_MTP_Q6_V2).

Re-implements the v2 stripe partitioning exactly (8-weight stripes via 6 byte
loads, lane*8 stepping 256, dual even/odd FMA chains summed per stripe then
scaled by the group scale, defensive 4-weight tail) and checks it against the
dequant_q6 reference. Validates indexing / tail / group-boundary logic at draft
geometries (K=6656 hidden, K=4992 TP shard, group 32, m=1..4).

Dispatch eligibility (m <= 4, K % 8 == 0, group % 8 == 0) is enforced in
mtp_q6_gemm_cuda_t; group % 8 == 0 plus K % group == 0 implies K % 8 == 0, so
the 4-weight tail is defensive only.
"""
import importlib.util
import os

import torch

_spec = importlib.util.spec_from_file_location(
    "weight_quant", os.path.join(os.path.dirname(__file__), "..", "exllamav2", "weight_quant.py"))
_wq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_wq)
quantize_q6, dequant_q6 = _wq.quantize_q6, _wq.dequant_q6


def _se6(v):
    return torch.where(v >= 32, v - 64, v)


def _unpack_q6(q: torch.Tensor) -> torch.Tensor:
    """Packed uint8 (N, K*3/4) -> signed weights (N, K), 4 weights per 3 bytes."""
    N = q.shape[0]
    K = q.shape[1] * 4 // 3
    b = q.view(N, K // 4, 3).to(torch.int32)
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    w0 = _se6(b0 & 63)
    w1 = _se6((b0 >> 6) | ((b1 & 15) << 2))
    w2 = _se6((b1 >> 4) | ((b2 & 3) << 4))
    w3 = _se6((b2 >> 2) & 63)
    return torch.stack((w0, w1, w2, w3), dim=-1).view(N, K)


def _stripe(x, w, k, width):
    a0 = torch.zeros(x.shape[0], dtype=torch.float64)
    a1 = torch.zeros(x.shape[0], dtype=torch.float64)
    for j in range(0, width, 2):
        a0 += x[:, k + j].to(torch.float64) * w[k + j].to(torch.float64)
        if j + 1 < width:
            a1 += x[:, k + j + 1].to(torch.float64) * w[k + j + 1].to(torch.float64)
    return a0 + a1


def q6_v2_reference(x, q, s, group):
    w_all = _unpack_q6(q)
    out = torch.zeros((x.shape[0], q.shape[0]), dtype=torch.float64)
    for n in range(q.shape[0]):
        for lane in range(32):
            k = lane * 8
            while k + 8 <= x.shape[1]:
                out[:, n] += _stripe(x, w_all[n], k, 8) * s[n, k // group].to(torch.float64)
                k += 256
            if k < x.shape[1]:
                assert x.shape[1] - k == 4, f"unexpected tail at k={k}, K={x.shape[1]}"
                out[:, n] += _stripe(x, w_all[n], k, 4) * s[n, k // group].to(torch.float64)
    return out.half()


def _stripe_coverage(K):
    counts = torch.zeros(K, dtype=torch.int64)
    for lane in range(32):
        k = lane * 8
        while k + 8 <= K:
            counts[k:k + 8] += 1
            k += 256
        if k < K:
            counts[k:k + 4] += 1
    return counts


def _rel_l2(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-9))


def test_stripe_coverage_exactly_once():
    for K in (8, 256, 260, 1024, 4992, 6656):
        counts = _stripe_coverage(K)
        assert torch.equal(counts, torch.ones(K, dtype=torch.int64)), \
            f"K={K}: stripe partition does not cover each k exactly once"


def test_v2_reference_parity_draft_geometries():
    torch.manual_seed(1234)
    cases = [(37, 4992, 32), (16, 6656, 32), (8, 1024, 16), (5, 8, 8)]
    for N, K, grp in cases:
        w = torch.randn(N, K, dtype=torch.half) * 0.02
        q, s = quantize_q6(w, grp)
        deq = dequant_q6(q, s, grp)
        for m in (1, 2, 3, 4):
            x = torch.randn(m, K, dtype=torch.half) * 0.1
            got = q6_v2_reference(x, q, s, grp)
            assert got.shape == (m, N)
            assert _rel_l2(got, x @ deq.t()) < 5e-3, f"N={N} K={K} grp={grp} m={m}"


def test_incremental_group_index_matches_division():
    for K, grp in ((4992, 32), (6656, 32), (1024, 16), (960, 48),
                   (512, 512), (6656, 128)):
        assert K % grp == 0 and grp % 8 == 0
        for lane in range(32):
            gi = (lane * 8) // grp
            gs_divides_step = (256 % grp == 0)
            gs_step = (256 // grp) if gs_divides_step else 0
            k = lane * 8
            while k + 8 <= K:
                assert gi == k // grp, f"K={K} grp={grp} lane={lane} k={k}"
                if gs_divides_step:
                    gi += gs_step
                else:
                    gi = (k + 256) // grp
                k += 256


if __name__ == "__main__":
    test_stripe_coverage_exactly_once()
    test_v2_reference_parity_draft_geometries()
    test_incremental_group_index_matches_division()
    print("test_mtp_q6_v2: ALL PASS")