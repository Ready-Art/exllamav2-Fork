"""CPU-only unit test: Muse-Glimmer gate-fused q_proj LoRA expansion.

Verifies ExLlamaV2Lora._finalize_gate_fuse produces a fused (A, B) whose delta
(x @ A) @ B equals the per-head interleave of the separate q / gate deltas:
    fused rows = [q(hd), gate(hd)] per head.
Covers q-only, gate-only, and q+gate (rank-concat) adapters. No model load, no GPU.

Usage: python tests/lora_gate_fuse_test.py
"""
import sys
import torch

from exllamav2.lora import ExLlamaV2Lora


class StubModule:
    # Identity-hashable like ExLlamaV2Linear (SimpleNamespace is not).
    def __init__(self, nq, hd, hidden):
        self.key = "model.language_model.layers.0.self_attn.q_proj"
        self.in_features = hidden
        self.out_features = nq * hd * 2
        self._gate_fuse_heads = nq
        self._gate_fuse_hd = hd
        self.lora_a_tensors = {}
        self.lora_b_tensors = {}

    def device(self):
        return torch.device("cpu")


def make_qmod(nq, hd, hidden):
    return StubModule(nq, hd, hidden)


def interleave(dq, dg, nq, hd):
    # dq/dg: (rows, nq*hd) -> (rows, nq, 2, hd) stacked on the head-slot axis
    rows = dq.shape[0]
    out = torch.empty(rows, nq, 2, hd, dtype=dq.dtype)
    out[:, :, 0, :] = dq.view(rows, nq, hd)
    out[:, :, 1, :] = dg.view(rows, nq, hd)
    return out.reshape(rows, nq * 2 * hd)


def run_case(name, halves, nq=4, hd=8, hidden=16, rows=5, scaling=1.0):
    torch.manual_seed(42)
    qmod = make_qmod(nq, hd, hidden)
    lora = object.__new__(ExLlamaV2Lora)
    lora.lora_path = f"test:{name}"
    lora.tensors = {}
    lora.target_modules = {}
    lora._gate_fuse_buf = {}
    x = torch.randn(rows, hidden, dtype=torch.float32)
    expect = torch.zeros(rows, nq * 2 * hd, dtype=torch.float32)
    for half in ("q", "gate"):
        if half not in halves:
            continue
        r = halves[half]
        a = torch.randn(r, hidden, dtype=torch.float32) * 0.1
        b = torch.randn(nq * hd, r, dtype=torch.float32) * 0.1
        # PEFT storage: lora_A (r, in), lora_B (out, r); loader transposes.
        buf = lora._gate_fuse_buf.setdefault(qmod, {}).setdefault(half, {})
        buf["lora_A"] = a.T.contiguous().half()
        buf["lora_B"] = (b.T.contiguous() * scaling).half()
        delta = (x @ a.T) @ b.T * scaling
        slot = 0 if half == "q" else 1
        e = torch.zeros(rows, nq, 2, hd)
        e[:, :, slot, :] = delta.view(rows, nq, hd)
        expect += e.reshape(rows, nq * 2 * hd)
        tk = f"model.language_model.layers.0.self_attn.{'q_proj' if half == 'q' else 'gate_proj'}.lora_A.weight"
        lora.target_modules[tk] = qmod
        tkb = tk.replace("lora_A", "lora_B")
        lora.target_modules[tkb] = qmod
    lora._finalize_gate_fuse()
    a_f = qmod.lora_a_tensors[lora].float()
    b_f = qmod.lora_b_tensors[lora].float()
    got = (x @ a_f) @ b_f
    err = (got - expect).abs().max().item()
    ok = err < 2e-2  # fp16 storage noise
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: max_abs_err={err:.5f} "
          f"A{tuple(a_f.shape)} B{tuple(b_f.shape)}")
    assert a_f.shape[0] == hidden and b_f.shape[1] == nq * 2 * hd
    return ok


def main():
    ok = True
    ok &= run_case("gate-only (Spiced-Musings shape)", {"gate": 32})
    ok &= run_case("q-only (Amuse-v1-LoRA shape)", {"q": 64})
    ok &= run_case("q+gate rank-concat", {"q": 32, "gate": 16})
    ok &= run_case("gate-only scaling 0.5", {"gate": 32}, scaling=0.5)
    print("ALL PASS" if ok else "FAILURES PRESENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
