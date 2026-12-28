"""CPU unit test: combine-mode fused LoRA delta == sum of per-adapter deltas.

Verifies ExLlamaV2Linear._build_lora_fused / _lora_fused_mm produce the same
result as applying each adapter separately (mask=1), for column-parallel and
row-parallel (input-sliced) geometry. No model load, no GPU.

Usage: python tests/lora_fused_delta_test.py
"""
import sys
import torch

from exllamav2.linear import ExLlamaV2Linear


def make_lin():
    lin = object.__new__(ExLlamaV2Linear)
    lin.lora_a_tensors = {}
    lin.lora_b_tensors = {}
    lin.lora_a_tp = {}
    lin.lora_b_tp = {}
    lin.lora_a_fused = None
    lin.lora_b_fused = None
    return lin


def run_case(name, n_adapters, in_f, out_f, r_list, rows=5, a_slice=None):
    torch.manual_seed(7)
    lin = make_lin()
    loras = [object() for _ in range(n_adapters)]
    aa, bb = [], []
    for l, r in zip(loras, r_list):
        a = torch.randn(in_f, r, dtype=torch.float32) * 0.1
        b = torch.randn(r, out_f, dtype=torch.float32) * 0.1
        lin.lora_a_tp[l] = a.half()
        lin.lora_b_tp[l] = b.half()
        aa.append(a)
        bb.append(b)
    lin._build_lora_fused(loras)
    full_in = in_f
    local_in = (a_slice[1] - a_slice[0]) if a_slice else in_f
    x = torch.randn(rows, local_in, dtype=torch.float32).half()
    # out must BE the fp16 buffer addmm writes into (out.half() would copy and
    # discard the result). Compare fused vs per-adapter in the SAME fp16 precision.
    out = torch.zeros(rows, out_f, dtype=torch.half)
    lin._lora_fused_mm(x, out, a_slice=a_slice)
    expect = torch.zeros(rows, out_f, dtype=torch.half)
    for l in loras:
        a = lin.lora_a_tp[l]
        b = lin.lora_b_tp[l]
        a_use = a[a_slice[0]:a_slice[1]] if a_slice else a
        expect += torch.matmul(torch.matmul(x, a_use), b)
    err = (out.float() - expect.float()).abs().max().item()
    ok = err < 1e-2
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: max_abs_err={err:.5f} "
          f"A_fused{tuple(lin.lora_a_fused.shape)} B_fused{tuple(lin.lora_b_fused.shape)}")
    return ok


def main():
    ok = True
    ok &= run_case("2 adapters column (Spiced+v1h)", 2, 6656, 4992, [32, 64])
    ok &= run_case("3 adapters column", 3, 512, 256, [16, 32, 8])
    ok &= run_case("1 adapter column", 1, 512, 256, [64])
    ok &= run_case("2 adapters row-parallel (down/o)", 2, 6656, 4992, [32, 64],
                   a_slice=(1000, 2664))
    print("ALL PASS" if ok else "FAILURES PRESENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
