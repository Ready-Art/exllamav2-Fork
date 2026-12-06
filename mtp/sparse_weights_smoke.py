"""CPU-only smoke test for the sparse-head weight-precision option.

Verifies (no GPU, no model load):
  1. resolve_sparse_weight_mode: unset follows the drafter mode; fp16/int8/
     int4/q6 (+aliases) override; unrecognized values fall back.
  2. SparseHead rebuild quantizes the subset correctly in every mode
     (fp16 / int8 per-group(128) / int4 per-group(32) / q6 per-group(32)):
     packed dtype + shapes + scale shapes.
  3. The override is independent of the drafter mode (drafter int8 + subset
     fp16, drafter fp16 + subset int4, etc.).

Run:  CUDA_VISIBLE_DEVICES="" python mtp/sparse_weights_smoke.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

import exllamav2.sparse_head as sh
from exllamav2.sparse_head import SparseHead
from exllamav2.weight_quant import resolve_sparse_weight_mode, resolve_weight_mode

FAILURES = []


def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        FAILURES.append(name)


def test_resolver():
    print("[resolver]")
    os.environ.pop("EXL2_SPARSE_WEIGHTS", None)
    for fallback in ("fp16", "int8", "int4", "q6"):
        check(f"unset follows drafter ({fallback})",
              resolve_sparse_weight_mode(fallback) == fallback)
    for value, expect in (("fp16", "fp16"), ("f16", "fp16"), ("int8", "int8"),
                          ("int4", "int4"), ("q6", "q6"), ("int6", "q6"),
                          ("6bit", "q6"), (" INT4 ", "int4")):
        os.environ["EXL2_SPARSE_WEIGHTS"] = value
        check(f"{value!r} -> {expect} (overrides int8 drafter)",
              resolve_sparse_weight_mode("int8") == expect)
    os.environ["EXL2_SPARSE_WEIGHTS"] = "bogus"
    check("unrecognized falls back to drafter", resolve_sparse_weight_mode("q6") == "q6")
    os.environ.pop("EXL2_SPARSE_WEIGHTS", None)
    # independence from the drafter gate
    os.environ["EXL2_MTP_WEIGHTS"] = "int8"
    os.environ["EXL2_SPARSE_WEIGHTS"] = "fp16"
    drafter = resolve_weight_mode("EXL2_MTP_WEIGHTS", "EXL2_MTP_INT8_W")
    check("drafter int8 + sparse fp16",
          drafter == "int8" and resolve_sparse_weight_mode(drafter) == "fp16")
    os.environ["EXL2_MTP_WEIGHTS"] = "fp16"
    os.environ["EXL2_SPARSE_WEIGHTS"] = "int4"
    drafter = resolve_weight_mode("EXL2_MTP_WEIGHTS", "EXL2_MTP_INT8_W")
    check("drafter fp16 + sparse int4",
          drafter == "fp16" and resolve_sparse_weight_mode(drafter) == "int4")
    os.environ.pop("EXL2_MTP_WEIGHTS", None)
    os.environ.pop("EXL2_SPARSE_WEIGHTS", None)


def test_rebuild_modes():
    print("[rebuild per mode]")
    torch.manual_seed(0)
    vocab, hidden, columns = 512, 128, 64
    full = torch.randn(vocab, hidden, dtype=torch.half)
    ids = torch.randint(1, vocab, (400,))  # >= _MIN_OBSERVED (256)
    expectations = {
        # mode: (subset8 dtype, subset8 shape, scales shape)
        "fp16": None,
        "int8": (torch.int8, (columns, hidden), (columns, 1)),
        "int4": (torch.uint8, (columns, hidden // 2), (columns, hidden // 32)),
        "q6": (torch.uint8, (columns, hidden * 3 // 4), (columns, hidden // 32)),
    }
    for mode, expect in expectations.items():
        head = SparseHead(
            full, columns, f"smoke-{mode}", vocab, torch.device("cpu"),
            int8=(mode == "int8"), int4=(mode == "int4"), q6=(mode == "q6"))
        head.observe(ids)
        changed = head.rebuild()
        check(f"{mode}: rebuild changed subset", changed)
        check(f"{mode}: fp16 subset shape", tuple(head.subset.shape) == (columns, hidden))
        if expect is None:
            check(f"{mode}: no packed copy", head.subset8 is None and head.subset_s is None)
        else:
            dtype, shape8, shapes = expect
            check(f"{mode}: packed dtype/shape",
                  head.subset8 is not None and head.subset8.dtype == dtype
                  and tuple(head.subset8.shape) == shape8)
            check(f"{mode}: scale shape",
                  head.subset_s is not None and head.subset_s.dtype == torch.half
                  and tuple(head.subset_s.shape) == shapes)
            # dequantized reconstruction stays close to the fp16 source rows
            from exllamav2.weight_quant import dequant_int4, dequant_q6
            if mode == "int4":
                rec = dequant_int4(head.subset8, head.subset_s, head._group)
            elif mode == "q6":
                rec = dequant_q6(head.subset8, head.subset_s, head._group)
            else:
                rec = head.subset8.half() * head.subset_s.repeat_interleave(head._group, dim=1)
            rel = (rec - head.subset).norm() / head.subset.norm()
            check(f"{mode}: dequant rel_l2 {rel:.4f} < 0.15", rel.item() < 0.15)


def main():
    # keep stats writes out of the user's real cache
    tmp = tempfile.TemporaryDirectory()
    sh._STATS_DIR = tmp.name
    test_resolver()
    test_rebuild_modes()
    tmp.cleanup()
    if FAILURES:
        print(f"\nFAILED: {len(FAILURES)} checks: {FAILURES}")
        sys.exit(1)
    print("\nALL CHECKS PASS")


if __name__ == "__main__":
    main()
