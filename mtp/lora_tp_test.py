"""
LoRA TP geometry parity (theplan.md §13) -- no model needed.

Verifies the exact delta formulas used by linear.forward_tp / forward_tp_row /
prepare_tp_lora against a dense single-device reference:
  1. column-parallel: (x @ A) @ B[a:b] == dense_delta[:, a:b]
  2. output_map perm (gate/up carry down's q_perm): B[perm[a:b]] rows
  3. permuted-input column (down unmap): (x[:, P] @ A[P]) @ B == dense
  4. row-parallel: sum_r (x_r @ A_r) @ B == dense (the reduce sums the partials)
  5. per-row mask expansion to token rows (B, q_len) -> base/LoRA rows coexist
  6. rank-0-only full delta before a row-parallel allreduce (no world multiply)

Run: venv/bin/python mtp/lora_tp_test.py
"""

import torch

def main():
    torch.manual_seed(7)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    ok = True

    def check(label, a, b):
        nonlocal ok
        err = (a.float() - b.float()).abs().max().item()
        good = err < 2e-2
        print(f"[lora-tp] {'PASS' if good else 'FAIL'}: {label} (maxerr {err:.5f})")
        ok = ok and good

    rows, cin, cout, r = 6, 256, 384, 32
    x = torch.randn(rows, cin, dtype=torch.half, device=dev) * 0.1
    # Storage orientation as in lora.py: A (in, r), B (r, out); delta = (x @ A) @ B.
    A = torch.randn(cin, r, dtype=torch.half, device=dev) * 0.1
    B = torch.randn(r, cout, dtype=torch.half, device=dev) * 0.1
    dense = (x.float() @ A.float()) @ B.float()                   # (rows, cout)

    # 1. column-parallel shard (world 4, uneven split like the rig)
    split = [(0, 0, 96), (1, 96, 192), (2, 192, 288), (3, 288, 384)]
    for dev_i, a, b in split:
        shard = (x.float() @ A.float()) @ B[:, a:b].float()
        check(f"column shard [{a}:{b}]", shard, dense[:, a:b])

    # 2. output_map permutation: shard outputs live in permuted order
    perm = torch.randperm(cout, device=dev)
    for dev_i, a, b in split:
        idx = perm[a:b]
        shard = (x.float() @ A.float()) @ B.index_select(1, idx).float()
        check(f"permuted column shard [{a}:{b}]", shard, dense[:, idx])

    # 3. permuted-input column (down unmap): input arrives pre-permuted
    P = torch.randperm(cin, device=dev)
    xP = x[:, P]
    AP = A.index_select(0, P)
    outP = (xP.float() @ AP.float()) @ B.float()
    check("permuted-input column (down unmap)", outP, dense)

    # 4. row-parallel partials: sum over input shards == dense
    total = torch.zeros(rows, cout, device=dev)
    for dev_i, a, b in split:
        partial = (x[:, a:b].float() @ A[a:b].float()) @ B.float()
        total += partial
    check("row-parallel partial sum", total, dense)

    # 5. per-row mask expansion (B=3 batch rows, q_len=2 token rows each)
    Bb, qlen = 3, 2
    mask = torch.tensor([1.0, 0.0, 1.0], dtype=torch.half, device=dev)
    xb = torch.randn(Bb * qlen, cin, dtype=torch.half, device=dev) * 0.1
    delta = (xb.float() @ A.float()) @ B.float()
    m = mask[:Bb].repeat_interleave(qlen).unsqueeze(-1)
    masked = delta * m
    ref = delta.clone()
    ref[qlen:2 * qlen] = 0  # row 1 is base
    check("per-row mask expansion", masked, ref)

    # 6. rank-0-only full delta before allreduce: exactly one delta in the sum
    partials = [torch.zeros(rows, cout, device=dev) for _ in split]
    partials[0] += dense  # rank 0 adds the COMPLETE delta once
    check("rank-0 full delta (no world multiply)", sum(partials), dense)

    print("ALL PASS" if ok else "FAILURES PRESENT")
    raise SystemExit(0 if ok else 1)

if __name__ == "__main__":
    main()
