"""CPU-only gate tests for the DFlash whole-block draft graph
(EXL2_DFLASH_DRAFT_GRAPH). No GPU / no model load: the graph itself is
GPU-validated by the bench chain (bench_dflash_graph_ab.sh), this file
pins the host-side contract:

1. _dg_enabled() is OFF by default and ON only with EXL2_DFLASH_DRAFT_GRAPH=1.
2. TP mode never graphs (fanout workers cannot capture a master graph).
3. A failed capture is remembered per (row, window) and refresh_sparse_head
   drops every captured graph + failed mark (subset change).
4. _draft_window_graph returns None (eager fallback) when the key is in
   the failed set -- it must never raise for a failed key.

Run: venv/bin/python exllamav2-Fork/mtp/test_dflash_graph_gate.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from exllamav2.dflash_drafter import DFlashDrafter


def _bare():
    d = DFlashDrafter.__new__(DFlashDrafter)
    d._dg_graphs = {}
    d._dg_failed = set()
    d._tp_enabled = False
    d.sparse = None
    d._cur_row = 0
    d.is_dflash2 = False
    d._kv_int8 = False
    return d


def test_env_gate():
    d = _bare()
    os.environ.pop("EXL2_DFLASH_DRAFT_GRAPH", None)
    assert not d._dg_enabled(), "graph must be OFF by default"
    os.environ["EXL2_DFLASH_DRAFT_GRAPH"] = "0"
    assert not d._dg_enabled()
    os.environ["EXL2_DFLASH_DRAFT_GRAPH"] = "1"
    assert d._dg_enabled()
    d._tp_enabled = True
    assert not d._dg_enabled(), "TP mode must never graph"
    d._tp_enabled = False
    os.environ.pop("EXL2_DFLASH_DRAFT_GRAPH", None)


def test_failed_key_falls_back():
    d = _bare()
    d._dg_failed.add((2, 3))
    assert d._draft_window_graph.__self__ is d  # method bound, not called
    # Calling with a failed key must return None without touching CUDA.
    assert d._draft_window_graph(None, 0, 3) is None


def test_sparse_refresh_drops_graphs():
    d = _bare()
    d._dg_graphs[(0, 3)] = {"graph": object()}
    d._dg_failed.add((1, 3))

    class _FakeSparse:
        def rebuild(self):
            return True

        @property
        def subset(self):
            class _S:
                shape = (7,)
            return _S()

    d.sparse = _FakeSparse()
    d.refresh_sparse_head()
    assert d._dg_graphs == {}, "subset rebuild must drop captured graphs"
    assert d._dg_failed == set(), "subset rebuild must clear failed marks"


def test_plan_geometry():
    """Pure FI plan geometry: 128-page plan and page_size-1 ring plan."""
    g = DFlashDrafter._dg_plan_geometry
    assert g(4, 128) == ([0, 1], [128], 1, 128)
    assert g(4, 129) == ([0, 2], [1], 2, 128)
    assert g(4, 2048) == ([0, 16], [128], 16, 128)
    assert g(4, 20397) == ([0, 160], [45], 160, 128)
    assert g(4, 2048, ring_length=2051) == ([0, 2051], [1], 2051, 1)
    assert g(4, 0) == ([0, 0], [0], 0, 128) or g(4, 1) == ([0, 1], [1], 1, 128)


def test_eligibility_predicate():
    d = _bare()
    d.is_dflash2 = True
    d.sliding_window = 2048
    d._ring = 2176
    d._ctx_len = [3000]
    d._ring_hi = [3000]
    d._kv_int8 = False
    assert d._dg_eligible(0, 3, 2047)      # steady state, no stale band
    assert not d._dg_eligible(0, 3, 2046)  # pre-steady-state
    d._ring_hi = [9000]                    # rolled-back tail -> clamp shifts
    assert not d._dg_eligible(0, 3, 3000)
    d._ring_hi = [3000]
    d.is_dflash2 = False
    d._kv_int8 = True
    assert not d._dg_eligible(0, 3, 3000)  # non-ring INT8 stays eager
    d._kv_int8 = False
    assert d._dg_eligible(0, 3, 3000)
    d._dg_failed.add((0, 3))
    assert not d._dg_eligible(0, 3, 3000)


def test_eligibility_gates():
    """_draft_window_graph must return None (eager fallback) without
    touching CUDA for: pre-steady-state ring positions, non-ring INT8
    draft KV, and a failed key."""
    d = _bare()
    d.is_dflash2 = True
    d.sliding_window = 2048
    d._ring = 2176
    d._ctx_len = [100]
    d._ring_hi = [100]
    d._kv_int8 = False
    # Pre-steady-state: pos < sliding_window - 1 -> eager.
    assert d._draft_window_graph(None, 100, 3) is None
    # Non-ring INT8: always eager.
    d.is_dflash2 = False
    d._kv_int8 = True
    assert d._draft_window_graph(None, 100, 3) is None
    # Failed key: eager.
    d._kv_int8 = False
    d._dg_failed.add((0, 3))
    assert d._draft_window_graph(None, 100, 3) is None


if __name__ == "__main__":
    test_env_gate()
    test_failed_key_falls_back()
    test_sparse_refresh_drops_graphs()
    test_plan_geometry()
    test_eligibility_predicate()
    test_eligibility_gates()
    print("test_dflash_graph_gate: ALL PASS")
