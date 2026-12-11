"""GPU parity: per-layer requant forward vs the EXL2.5 GEMM (run on the rig).

Validates the "keep rotated space" requant mechanic: dequantize the EXL2.5 weight
(rotated space), weight-only quantize, and at forward apply the SAME EXL2.5
activation transform + weight-only matmul. If the transform or matmul were wrong
the cosine would collapse to ~0; INT8 grp128 is high-fidelity so cosine ~0.999.

Loads INDIVIDUAL linears from the checkpoint (set_device_map assigns devices +
scratch without loading weights, then each target linear.load() pulls just its
tensor) -- so this fits one GPU even for a 31B model. For each EXL2.5 linear it
captures the original EXL2.5 GEMM output, requantizes int8->q6->int4, and compares
requant_gemm + the full forward path at decode (m=8) and prefill (m=64) rows.

Usage (rig venv):
  cd ~/exl2work/exllamav2-Fork && ~/exl2work/venv/bin/python mtp/requant_parity.py \
      --model ~/exl2work/models/Gemma-4-31B-IT-EXL25-8U-HAD-AWQ-HB16
"""

import argparse
import torch

from exllamav2 import ExLlamaV2, ExLlamaV2Config
from exllamav2.linear import ExLlamaV2Linear
from exllamav2.requant import (
    requantize_linear, requant_gemm, source_bpw, guard_allows, _iter_linears,
)
from exllamav2.model import set_device_streams


def cos(a, b):
    a = a.float().flatten()
    b = b.float().flatten()
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--targets", default="int8,q6,int4")
    ap.add_argument("--num", type=int, default=4, help="how many linears to test")
    args = ap.parse_args()

    cfg = ExLlamaV2Config(args.model)
    cfg.max_input_len = 2048
    cfg.max_seq_len = 4096
    cfg.max_batch_size = 1
    model = ExLlamaV2(cfg)
    # Assign devices + scratch WITHOUT loading weights; then load linears one by one.
    model.set_device_map([99999])
    set_device_streams()

    cands = [m for m in _iter_linears(model)
             if isinstance(m, ExLlamaV2Linear) and not m.key.endswith("lm_head")]
    # Spread picks across the model (early / middle / late layers).
    picks = []
    for frac in (0.0, 0.25, 0.5, 0.75, 0.9):
        i = min(len(cands) - 1, int(frac * len(cands)))
        if cands[i] not in picks:
            picks.append(cands[i])
    picks = picks[:args.num]
    assert picks, "no candidate linears found"

    torch.manual_seed(0)
    ok = True
    for lin in picks:
        lin.set_device_idx(args.device)
        lin.load()
        if not isinstance(lin.q_tensors, dict) or \
                int(lin.q_tensors.get("q_uniform_bits", 0) or 0) == 0:
            print(f"\n== {lin.key}: not EXL2.5 uniform; skip")
            lin.unload()
            continue
        K = lin.in_features
        src = source_bpw(lin)
        print(f"\n== {lin.key}  (source {src:g} bpw, K={K}, N={lin.out_features})")
        refs = {}
        for m in (8, 64):
            x = torch.randn(1, m, K, dtype=torch.half, device=lin.device()) * 0.5
            ref = lin.forward(x.clone())
            ref = ref["hidden_states"] if isinstance(ref, dict) else ref
            refs[m] = (x, ref)
        for tgt in args.targets.split(","):
            if not guard_allows(source_bpw(lin), tgt):
                print(f"   {tgt:5s} SKIP (guard)")
                continue
            if not requantize_linear(lin, tgt):
                print(f"   {tgt:5s} SKIP (geometry)")
                continue
            for m in (8, 64):
                x, ref = refs[m]
                out = requant_gemm(lin, x.view(-1, K)).view(ref.shape)
                fwd = lin.forward(x.clone())
                fwd = fwd["hidden_states"] if isinstance(fwd, dict) else fwd
                c_gemm, c_fwd = cos(ref, out), cos(ref, fwd)
                gate = 0.99 if tgt == "int8" else (0.97 if tgt == "q6" else 0.88)
                passed = c_gemm > gate and c_fwd > gate
                ok = ok and passed
                print(f"   m={m:3d} {tgt:5s} cos(gemm)={c_gemm:.5f} cos(fwd)={c_fwd:.5f} "
                      f"{'PASS' if passed else 'FAIL'} (gate {gate})")
        lin.unload()
        torch.cuda.empty_cache()
    print("\nRESULT:", "ALL PASS" if ok else "FAILURES PRESENT")


if __name__ == "__main__":
    main()
