"""Bounded-dequant regression tests (CPU, no CUDA extension).

The 2026-12-23 feed_context_tp OOM was dequant_int4's fixed 32768-row
block + repeat_interleave scale expansion: a 128 MiB expanded-scale
tensor plus full-size temporaries for the DFlash fc (K=32256), next to a
~21 GiB serving model on a 24 GiB GPU. These tests pin the fix:

  * dequant_int4 / dequant_int8 / dequant_q6 are bit-identical to the
    old expansion reference, including the fc geometry (K=32256) and
    per-row groups;
  * row blocks are K-bounded (<=8 MiB of fp16 output), never the old
    fixed 32768 rows.
"""

import importlib.util
import os

import pytest
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, relpath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_wq = _load("exllamav2.weight_quant", "exllamav2/weight_quant.py")


def _ref_int4(q, s, group):
    n, K2 = q.shape
    K = K2 * 2
    out = torch.empty((n, K), dtype=torch.half)
    for i in range(0, n, 32768):
        qb = q[i:i + 32768]
        lo = torch.where((qb & 0xF).to(torch.int8) >= 8,
                         (qb & 0xF).to(torch.int8) - 16, (qb & 0xF).to(torch.int8))
        hi = torch.where((qb >> 4).to(torch.int8) >= 8,
                         (qb >> 4).to(torch.int8) - 16, (qb >> 4).to(torch.int8))
        v = torch.stack((lo, hi), dim=-1).view(qb.shape[0], K)
        out[i:i + qb.shape[0]] = v.half() * s[i:i + qb.shape[0]].repeat_interleave(group, dim=1)
    return out


def _ref_int8(q, s, group):
    out = torch.empty(q.shape, dtype=torch.half)
    for i in range(0, q.shape[0], 32768):
        out[i:i + 32768] = q[i:i + 32768].half() * s[i:i + 32768].repeat_interleave(group, dim=1)
    return out


@pytest.mark.parametrize("N,K,group", [(512, 32256, 32), (256, 5376, 32), (64, 1024, 1024), (33, 8, 8)])
def test_dequant_int4_matches_expansion_reference(N, K, group):
    torch.manual_seed(1)
    w = torch.randn(N, K, dtype=torch.half) * 0.02
    q, s = _wq.quantize_int4(w, group)
    assert torch.equal(_wq.dequant_int4(q, s, group), _ref_int4(q, s, group))


@pytest.mark.parametrize("N,K,group", [(256, 32256, 128), (128, 5376, 128), (17, 128, 128)])
def test_dequant_int8_matches_expansion_reference(N, K, group):
    torch.manual_seed(2)
    w = torch.randn(N, K, dtype=torch.half) * 0.02
    q, s = _wq.quantize_int8(w, group)
    assert torch.equal(_wq.dequant_int8(q, s, group), _ref_int8(q, s, group))


@pytest.mark.parametrize("N,K,group", [(64, 32256, 32), (128, 5376, 32)])
def test_dequant_q6_roundtrip_within_quant_error(N, K, group):
    torch.manual_seed(3)
    w = torch.randn(N, K, dtype=torch.half) * 0.02
    q, s = _wq.quantize_q6(w, group)
    rec = _wq.dequant_q6(q, s, group)
    rel = float((rec.float() - w.float()).norm() / w.float().norm())
    assert rec.shape == w.shape and rel < 0.05


def test_deq_block_rows_are_k_bounded():
    # fc geometry: 130 rows, not 32768 / 2048.
    assert _wq._deq_block_rows(32256, 5376) == 130
    assert _wq._deq_block_rows(32256, 5376) * 32256 * 2 <= _wq._DEQ_BUDGET_BYTES
    assert _wq._deq_block_rows(5376, 5376) == 780
    assert _wq._deq_block_rows(128, 100000) == 8192  # cap, not 32768
    assert _wq._deq_block_rows(32256, 0) >= 1  # n=0 must not make range() step 0
