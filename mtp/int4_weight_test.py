"""INT4 weight-only harness (single GPU, no process group).

Covers EXL2_MTP_WEIGHTS / EXL2_HEAD_WEIGHTS = int4 (tabby draft_model.mtp_weights
/ model.head_weights), alongside the unchanged INT8 paths:
  [1] mtp_int4_gemm kernel parity m=1..16 vs the EXACT dequant reference
      (rel_l2 < 5e-3) at head-shard + drafter geometries, group 32 and per-row.
  [2] quantize_int4 / dequant_int4 round-trip: nibble order (low = even k),
      sign extension, scale expansion; quant error vs the fp16 original.
  [3] head load gating: EXL2_HEAD_WEIGHTS=int4 -> packed uint8 primary, fp16
      dropped, _head_bits=4; legacy EXL2_HEAD_INT8=1 -> int8 unchanged; the
      string gate overrides the legacy bool; off / non-head / q_handle no-ops.
  [4] head_int8_matmul m=20 chunking (INT4) + head_int8_dequant parity.
  [5] drafter _lin INT4 path (m<=8 kernel, m>8 fp16 fallback) + SparseHead
      INT4 subset logits + EAGLE _w8a16_mm INT4 prefill dequant.
  [6] greedy argmax agreement fp16 vs INT4 logits (random activations).
  [7] microbench: fp16 matmul vs INT8 vs INT4 GEMV at m=1/4/16.

Run: venv/bin/python mtp/int4_weight_test.py [device]
"""
import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.pop("EXL2_HEAD_WEIGHTS", None)
os.environ.pop("EXL2_HEAD_INT8", None)
os.environ.pop("EXL2_MTP_WEIGHTS", None)
os.environ.pop("EXL2_MTP_INT8_W", None)

from exllamav2.ext import exllamav2_ext as ext_c
from exllamav2.linear import ExLlamaV2Linear
from exllamav2.weight_quant import (
    resolve_weight_mode, quantize_int4, dequant_int4, int4_group_for, INT4_GROUP)
from exllamav2.mtp_drafter import Gemma4AssistantDrafter
from exllamav2.eagle_drafter import EagleMistralDrafter
from exllamav2.sparse_head import SparseHead

DEV = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
torch.manual_seed(1234)


def rel_l2(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-9))


def cos(a, b):
    return float(torch.nn.functional.cosine_similarity(
        a.float().flatten(), b.float().flatten(), dim=0))


def kernel_parity():
    worst_k = worst_q = 0.0
    for N, K, grp in ((8192, 5376, 32), (1024, 5376, 32), (512, 1024, 32),
                      (256, 4096, 32), (64, 8, 8), (128, 1024, 1024)):
        w = torch.randn(N, K, device=DEV, dtype=torch.half) * 0.02
        q, s = quantize_int4(w, grp)
        deq = dequant_int4(q, s, grp)
        for m in range(1, 17):
            x = torch.randn(m, K, device=DEV, dtype=torch.half) * 0.1
            got = ext_c.mtp_int4_gemm(x, q, s, grp)
            rk = rel_l2(got, x @ deq.t())
            rq = rel_l2(got, x @ w.t())
            worst_k = max(worst_k, rk)
            worst_q = max(worst_q, rq)
            assert rk < 5e-3, f"KERNEL FAIL N={N} K={K} grp={grp} m={m}: {rk}"
    print(f"[1] mtp_int4_gemm parity m=1..16 x 6 geometries ALL PASS "
          f"(worst vs dequant {worst_k:.6f}; worst quant error vs fp16 {worst_q:.5f})",
          flush=True)


def quant_roundtrip():
    # Known-pattern nibble check: row [ -7, 7, -1, 1, -8+1, 0, 3, -3 ] (K=8).
    w = torch.tensor([[-7., 7., -1., 1., -7., 0., 3., -3.]], device=DEV, dtype=torch.half)
    q, s = quantize_int4(w, 8)
    # scale = 7/7 = 1 -> q values equal the inputs; low nibble = even k.
    b = int(q[0, 0]) | (int(q[0, 1]) << 8) | (int(q[0, 2]) << 16) | (int(q[0, 3]) << 24)
    expect = ((-7 & 0xF) | ((7 & 0xF) << 4) | ((-1 & 0xF) << 8) | ((1 & 0xF) << 12)
              | ((-7 & 0xF) << 16) | ((0 & 0xF) << 20) | ((3 & 0xF) << 24) | ((-3 & 0xF) << 28))
    assert b == expect, f"nibble pack/order mismatch: {b:#x} != {expect:#x}"
    dq = dequant_int4(q, s, 8)
    assert torch.equal(dq, w), f"round-trip mismatch: {dq} vs {w}"
    # Random head-sized matrix: group-32 quant error + dequant consistency.
    N, K = 4096, 5376
    w = torch.randn(N, K, device=DEV, dtype=torch.half) * 0.02
    q, s = quantize_int4(w, INT4_GROUP)
    assert q.dtype == torch.uint8 and q.shape == (N, K // 2)
    assert s.dtype == torch.half and s.shape == (N, K // INT4_GROUP)
    deq = dequant_int4(q, s, INT4_GROUP)
    c = cos(deq, w)
    rq = rel_l2(deq, w)
    # INT4 on Gaussian weights: step ~ amax/7 ~ 0.4 sigma -> ~11% RMS error is
    # EXPECTED (cos ~0.995). The exactness gate is kernel-vs-dequant parity [1];
    # this bounds the quantizer itself (real weights are not Gaussian).
    assert c > 0.99 and rq < 0.15, f"quant round-trip cos {c} rel {rq}"
    # dequant_int4 must equal the kernel's implicit dequant (scale expansion).
    manual = torch.stack(((q & 0xF).to(torch.int8), (q >> 4).to(torch.int8)), dim=-1)
    manual = manual.view(N, K)
    manual = torch.where(manual >= 8, manual - 16, manual).half() \
        * s.repeat_interleave(INT4_GROUP, dim=1)
    assert rel_l2(deq, manual) < 1e-6
    print(f"[2] quantize/dequant round-trip PASS (nibble order exact; cos {c:.6f}, "
          f"rel_l2 vs fp16 {rq:.5f})", flush=True)


def bare_head(w, K, N):
    h = ExLlamaV2Linear.__new__(ExLlamaV2Linear)
    h.key = "lm_head"
    h.q_handle = None
    h._head_int8 = False
    h._w8_scale = None
    h._head_bits = 8
    h.linear = torch.nn.Linear(K, N, bias=False, device="meta")
    h.linear.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
    return h


def gating():
    N, K = 16384, 5376
    w = torch.randn(N, K, device=DEV, dtype=torch.half) * 0.02
    # int4 via the string gate
    os.environ["EXL2_HEAD_WEIGHTS"] = "int4"
    h = bare_head(w, K, N)
    h._maybe_quant_head_int8()
    assert h._head_int8 and h._head_bits == 4
    assert h.linear.weight.dtype == torch.uint8
    assert h.linear.weight.shape == (N, K // 2)
    assert h._w8_scale.shape == (N, K // 32) and h._head_int8_group == 32
    # string gate overrides the legacy bool (both directions)
    os.environ["EXL2_HEAD_INT8"] = "1"
    h2 = bare_head(w, K, N)
    h2._maybe_quant_head_int8()
    assert h2._head_bits == 4
    os.environ["EXL2_HEAD_WEIGHTS"] = "fp16"
    h3 = bare_head(w, K, N)
    h3._maybe_quant_head_int8()
    assert not h3._head_int8 and h3.linear.weight.dtype == torch.half
    # legacy bool alone -> int8 (unchanged scheme)
    del os.environ["EXL2_HEAD_WEIGHTS"]
    h4 = bare_head(w, K, N)
    h4._maybe_quant_head_int8()
    assert h4._head_int8 and h4._head_bits == 8
    assert h4.linear.weight.dtype == torch.int8
    assert h4._w8_scale.shape == (N, K // 128)
    # off / non-head / q_handle are no-ops
    os.environ["EXL2_HEAD_INT8"] = "0"
    h5 = bare_head(w, K, N)
    h5._maybe_quant_head_int8(); assert not h5._head_int8
    os.environ["EXL2_HEAD_WEIGHTS"] = "int4"
    h6 = bare_head(w, K, N); h6.key = "model.layers.0.mlp.down_proj"
    h6._maybe_quant_head_int8(); assert not h6._head_int8
    h7 = bare_head(w, K, N); h7.q_handle = object()
    h7._maybe_quant_head_int8(); assert not h7._head_int8
    os.environ.pop("EXL2_HEAD_WEIGHTS", None)
    os.environ.pop("EXL2_HEAD_INT8", None)
    print("[3] head load-gating PASS (int4 primary packed uint8, fp16 dropped; "
          "string gate > legacy bool; legacy int8 unchanged; off/no-head no-op)",
          flush=True)
    return h, w


def chunk_and_dequant(h, w):
    N, K = w.shape
    x = torch.randn(20, K, device=DEV, dtype=torch.half) * 0.1
    got = h.head_int8_matmul(x)
    deq = dequant_int4(h.linear.weight, h._w8_scale, h._head_int8_group)
    rk = rel_l2(got, x @ deq.t())
    assert got.shape == (20, N) and rk < 5e-3, f"chunk m=20 FAIL {rk}"
    dq = h.head_int8_dequant()
    assert dq.dtype == torch.half and rel_l2(dq, deq) < 1e-6
    print(f"[4] head_int8_matmul m=20 chunking (INT4) + dequant PASS (rel_l2 {rk:.6f})",
          flush=True)


def drafter_paths():
    # Assistant drafter _lin: m<=8 INT4 kernel, m>8 fp16 fallback.
    K, N = 1024, 512
    w = torch.randn(N, K, device=DEV, dtype=torch.half) * 0.02
    d = Gemma4AssistantDrafter.__new__(Gemma4AssistantDrafter)
    d._int8_w = False
    d._int4_w = True
    d._w8 = {}
    grp = int4_group_for(K)
    d._w4 = {id(w): (*quantize_int4(w, grp), grp)}
    deq = dequant_int4(*d._w4[id(w)][:2], grp)
    for m in (1, 3, 8):
        x = torch.randn(m, K, device=DEV, dtype=torch.half) * 0.1
        got = d._lin(x, w)
        assert rel_l2(got, x @ deq.t()) < 5e-3, f"_lin m={m} FAIL"
    x = torch.randn(9, K, device=DEV, dtype=torch.half) * 0.1
    assert torch.equal(d._lin(x, w), x @ w.t()), "_lin m=9 must stay fp16"
    # SparseHead INT4 subset (force a rebuild with synthetic counts).
    vocab, hidden, cols = 4096, 1024, 512
    full = torch.randn(vocab, hidden, device=DEV, dtype=torch.half) * 0.02
    sp = SparseHead(full, cols, "int4_test", vocab, torch.device(DEV),
                    int8=True, int4=True)
    sp.counts += torch.arange(vocab, 0, -1)
    sp.observed = int(sp.counts.sum())
    assert sp.rebuild() and sp.active and sp.subset8 is not None
    assert sp.subset8.dtype == torch.uint8 and sp._group == 32
    x = torch.randn(4, hidden, device=DEV, dtype=torch.half) * 0.1
    got = sp.logits(x)
    deq = dequant_int4(sp.subset8, sp.subset_s, sp._group)
    assert rel_l2(got, x @ deq.t()) < 5e-3, "sparse INT4 logits FAIL"
    # EAGLE W8A16 prefill dequant GEMM (m > 16).
    N, K = 1024, 2048
    w = torch.randn(N, K, device=DEV, dtype=torch.half) * 0.02
    q, s = quantize_int4(w, 32)
    x = torch.randn(64, K, device=DEV, dtype=torch.half) * 0.1
    got = EagleMistralDrafter._w8a16_mm(x, q, s, 32, 4)
    deq = dequant_int4(q, s, 32)
    assert rel_l2(got, x @ deq.t()) < 5e-3, "W8A16 INT4 prefill FAIL"
    print("[5] drafter _lin / SparseHead subset / EAGLE W8A16 INT4 paths PASS",
          flush=True)


def argmax_agreement():
    N, K = 8192, 5376
    w = torch.randn(N, K, device=DEV, dtype=torch.half) * 0.02
    q, s = quantize_int4(w, 32)
    x = torch.randn(256, K, device=DEV, dtype=torch.half) * 0.1
    ref = (x @ w.t()).argmax(dim=-1)
    got = ext_c.mtp_int4_gemm(x[:16], q, s, 32)
    for a in range(16, 256, 16):
        got = torch.cat([got, ext_c.mtp_int4_gemm(x[a:a + 16], q, s, 32)], dim=0)
    agree = float((got.argmax(dim=-1) == ref).float().mean())
    print(f"[6] greedy argmax agreement fp16 vs INT4: {100 * agree:.2f}% "
          f"(random activations, 256 rows)", flush=True)


def microbench():
    N, K = 65536, 5376      # Gemma-4-31B head, 4-way vocab shard
    w = torch.randn(N, K, device=DEV, dtype=torch.half) * 0.02
    q4, s4 = quantize_int4(w, 32)
    w8, s8 = Gemma4AssistantDrafter._quant_rows(w)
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
        t8 = timeit(lambda: ext_c.mtp_int8_gemm(x, w8, s8))
        t4 = timeit(lambda: ext_c.mtp_int4_gemm(x, q4, s4, 32))
        print(f"[7] m={m:2d}: fp16 {t16:.3f} ms  INT8 {t8:.3f} ms  INT4 {t4:.3f} ms  "
              f"(INT4 {t16 / t4:.2f}x vs fp16, {t8 / t4:.2f}x vs INT8)", flush=True)


def mode_resolution():
    os.environ["EXL2_TEST_WEIGHTS"] = "int4"
    os.environ["EXL2_TEST_INT8"] = "1"
    assert resolve_weight_mode("EXL2_TEST_WEIGHTS", "EXL2_TEST_INT8") == "int4"
    os.environ["EXL2_TEST_WEIGHTS"] = "f16"
    assert resolve_weight_mode("EXL2_TEST_WEIGHTS", "EXL2_TEST_INT8") == "fp16"
    del os.environ["EXL2_TEST_WEIGHTS"]
    assert resolve_weight_mode("EXL2_TEST_WEIGHTS", "EXL2_TEST_INT8") == "int8"
    os.environ["EXL2_TEST_INT8"] = "0"
    assert resolve_weight_mode("EXL2_TEST_WEIGHTS", "EXL2_TEST_INT8") == "fp16"
    os.environ.pop("EXL2_TEST_INT8", None)
    print("[0] resolve_weight_mode precedence PASS", flush=True)


if __name__ == "__main__":
    mode_resolution()
    kernel_parity()
    quant_roundtrip()
    h, w = gating()
    chunk_and_dequant(h, w)
    drafter_paths()
    argmax_agreement()
    microbench()
    print("ALL PASS", flush=True)
