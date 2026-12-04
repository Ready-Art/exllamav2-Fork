"""INT8 weight-only lm_head harness (single GPU, no process group).

Covers EXL2_HEAD_INT8 (tabby model.head_int8):
  [1] mtp_int8_gemm kernel parity m=1..16 at vocab-shard geometry vs the EXACT
      dequant reference (rel_l2 < 2e-3) + quantization error vs the fp16 original.
  [2] _quant_rows round-trip cosine on a head-sized matrix.
  [3] _maybe_quant_head_int8 gating: env on quantizes the head and DROPS fp16;
      env off / non-head key / quantized (q_handle) module are no-ops.
  [4] head_int8_matmul row-chunking (m=20 -> 16+4) parity + head_int8_dequant.
  [5] greedy argmax agreement fp16 vs INT8 logits (random activations).
  [6] microbench: fp16 matmul vs INT8 GEMV at m=1/4/16 (decode / B=4 / verify).

Run: venv/bin/python mtp/head_int8_test.py [device]
"""
import os, sys, time, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.pop("EXL2_HEAD_WEIGHTS", None)   # string gate would override the legacy bool

from exllamav2.ext import exllamav2_ext as ext_c
from exllamav2.mtp_drafter import Gemma4AssistantDrafter
from exllamav2.linear import ExLlamaV2Linear

DEV = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
N, K = 65536, 5376          # Gemma-4-31B head, 4-way vocab shard
torch.manual_seed(1234)


def rel_l2(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-9))


def cos(a, b):
    return float(torch.nn.functional.cosine_similarity(
        a.float().flatten(), b.float().flatten(), dim=0))


def kernel_parity():
    w = (torch.randn(N, K, device=DEV, dtype=torch.half) * 0.02)
    w8, s = Gemma4AssistantDrafter._quant_rows(w)
    deq = (w8.float() * s.float().unsqueeze(1)).to(torch.half)
    worst_k = worst_q = 0.0
    for m in list(range(1, 17)):
        x = torch.randn(m, K, device=DEV, dtype=torch.half) * 0.1
        got = ext_c.mtp_int8_gemm(x, w8, s)
        rk = rel_l2(got, x @ deq.t())
        rq = rel_l2(got, x @ w.t())
        worst_k = max(worst_k, rk)
        worst_q = max(worst_q, rq)
        assert rk < 2e-3, f"KERNEL FAIL m={m}: rel_l2 vs dequant {rk}"
    print(f"[1] kernel parity m=1..16 ALL PASS (worst vs dequant {worst_k:.6f}; "
          f"worst quant error vs fp16 {worst_q:.5f})", flush=True)
    return w, w8, s


def quant_roundtrip(w, w8, s):
    deq = w8.half() * s.unsqueeze(1)
    c = cos(deq, w)
    assert c > 0.9999, f"quant round-trip cos {c}"
    print(f"[2] _quant_rows round-trip cos {c:.6f} PASS", flush=True)


def bare_head(w):
    h = ExLlamaV2Linear.__new__(ExLlamaV2Linear)
    h.key = "lm_head"
    h.q_handle = None
    h._head_int8 = False
    h._w8_scale = None
    h.linear = torch.nn.Linear(K, N, bias=False, device="meta")
    h.linear.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
    return h


def gating(w):
    h = bare_head(w)
    os.environ["EXL2_HEAD_INT8"] = "0"
    h._maybe_quant_head_int8()
    assert not h._head_int8 and h.linear.weight.dtype == torch.half
    os.environ["EXL2_HEAD_INT8"] = "1"
    h._maybe_quant_head_int8()
    assert h._head_int8 and h.linear.weight.dtype == torch.int8
    # Per-group(128) since e07e39f: scales are (N, K/128), not per-row (N,).
    assert h._w8_scale.dtype == torch.half and h._w8_scale.numel() == N * (K // 128)
    # non-head key and quantized module are no-ops
    h2 = bare_head(w); h2.key = "model.layers.0.mlp.down_proj"
    h2._maybe_quant_head_int8(); assert not h2._head_int8
    h3 = bare_head(w); h3.q_handle = object()
    h3._maybe_quant_head_int8(); assert not h3._head_int8
    print("[3] load-gating PASS (env on -> int8 primary, fp16 dropped; "
          "off / non-head / q_handle no-op)", flush=True)
    return h


def chunk_and_dequant(h, w):
    x = torch.randn(20, K, device=DEV, dtype=torch.half) * 0.1
    got = h.head_int8_matmul(x)
    deq = h.linear.weight.half() * h._w8_scale.repeat_interleave(h._head_int8_group, dim=1)
    rk = rel_l2(got, x @ deq.t())
    assert got.shape == (20, N) and rk < 2e-3, f"chunk m=20 FAIL {rk}"
    dq = h.head_int8_dequant()
    assert dq.dtype == torch.half and rel_l2(dq, deq) < 1e-6
    print(f"[4] head_int8_matmul m=20 chunking + dequant PASS (rel_l2 {rk:.6f})",
          flush=True)


def argmax_agreement(w, w8, s):
    x = torch.randn(256, K, device=DEV, dtype=torch.half) * 0.1
    ref = (x @ w.t()).argmax(dim=-1)
    got = ext_c.mtp_int8_gemm(x[:16], w8, s)
    for a in range(16, 256, 16):
        got = torch.cat([got, ext_c.mtp_int8_gemm(x[a:a + 16], w8, s)], dim=0)
    agree = float((got.argmax(dim=-1) == ref).float().mean())
    print(f"[5] greedy argmax agreement fp16 vs INT8: {100 * agree:.2f}% "
          f"(random activations, 256 rows)", flush=True)


def microbench(w, w8, s):
    wt = w.t().contiguous().t()  # keep (N,K); matmul uses w.t()
    for m in (1, 4, 16):
        x = torch.randn(m, K, device=DEV, dtype=torch.half) * 0.1
        def timeit(fn):
            for _ in range(10): fn()
            torch.cuda.synchronize()
            st, en = torch.cuda.Event(True), torch.cuda.Event(True)
            st.record()
            for _ in range(50): fn()
            en.record(); torch.cuda.synchronize()
            return st.elapsed_time(en) / 50
        t16 = timeit(lambda: x @ w.t())
        t8 = timeit(lambda: ext_c.mtp_int8_gemm(x, w8, s))
        print(f"[6] m={m:2d}: fp16 {t16:.3f} ms  INT8 {t8:.3f} ms  "
              f"({t16 / t8:.2f}x)", flush=True)


if __name__ == "__main__":
    w, w8, s = kernel_parity()
    quant_roundtrip(w, w8, s)
    h = gating(w)
    chunk_and_dequant(h, w)
    argmax_agreement(w, w8, s)
    microbench(w, w8, s)
    print("ALL PASS", flush=True)
