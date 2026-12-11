"""Sparse-head miss gate: coverage-based probing (CPU, no checkpoint).

The gate must distinguish quantization-noise argmax flips (token IS in the
subset -- disabling drops the TP draft graph and collapses draft speed) from
genuine coverage loss (full-head argmax token absent from the subset).
"""

import pytest
import torch

from exllamav2 import sparse_head as sh
from exllamav2.sparse_head import SparseHead


VOCAB = 32
HID = 8
COLS = 8


@pytest.fixture
def head(tmp_path, monkeypatch):
    monkeypatch.setattr(sh, "_STATS_DIR", str(tmp_path))
    full = torch.eye(VOCAB, HID) * 10.0
    h = SparseHead(full, columns=COLS, stats_key="gate-test",
                   vocab_size=VOCAB, device=torch.device("cpu"))
    h.counts[1:COLS + 1] = 100
    h.observed = 800
    assert h.rebuild()
    # rebuild zeroes pad id 0 -> the top-frequency subset is ids 1..COLS
    assert torch.equal(h.ids, torch.arange(1, COLS + 1))
    return h


def probe(head, full_id, sparse_id):
    """One probe with controlled full/sparse argmaxes (sparse noise simulated)."""
    x = torch.zeros(1, HID)
    x[0, full_id % HID] = 1.0
    # full head is one-hot rows: argmax of x @ full.t() is the row whose hot
    # column matches; use full_id < HID for covered ids and craft the rest via
    # a provider fn when full_id >= HID.
    if full_id >= HID:
        logits = torch.full((1, VOCAB), -1.0)
        logits[0, full_id] = 1.0
        head.full_logits_fn = lambda _x: logits
    else:
        head.full_logits_fn = None
        x = torch.zeros(1, HID)
        x[0, full_id] = 1.0
    head.argmax = lambda _x: torch.tensor([sparse_id])
    head.probe(x)
    head.full_logits_fn = None


def test_noise_argmax_misses_do_not_disable(head):
    # 6/64 argmax flips (9.4% > old 5% gate) but every full argmax IS covered.
    for i in range(64):
        probe(head, full_id=3, sparse_id=5 if i < 6 else 3)
    assert head.argmax_misses == 6
    assert head.misses == 0
    assert head.active


def test_coverage_misses_disable(head):
    for i in range(64):
        probe(head, full_id=20 if i < 6 else 3, sparse_id=0)
    assert head.misses == 6
    assert head.disabled
    assert not head.active


def test_below_threshold_stays_active(head):
    for i in range(64):
        probe(head, full_id=20 if i < 3 else 3, sparse_id=0 if i < 3 else 3)
    assert head.misses == 3
    assert head.active


def test_early_bad_subset_disables_fast(head):
    for i in range(16):
        probe(head, full_id=20 if i < 9 else 3, sparse_id=0)
    assert head.disabled


def test_argmax_catastrophe_guard(head):
    # Covered tokens but >50% argmax divergence = broken subset, not noise.
    for i in range(64):
        probe(head, full_id=3, sparse_id=5 if i < 40 else 3)
    assert head.misses == 0
    assert head.disabled


def test_rebuild_resets_and_reenables(head):
    for i in range(64):
        probe(head, full_id=20 if i < 6 else 3, sparse_id=0)
    assert head.disabled
    head.observed += sh._REENABLE_TOKENS
    assert head.rebuild()
    assert not head.disabled
    assert head.probes == 0 and head.misses == 0 and head.argmax_misses == 0