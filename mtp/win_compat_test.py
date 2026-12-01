"""
Windows-compat regression harness (no model needed).

1. Gate tests (CPU, subprocess-isolated):
   - Linux: missing/too-old FlashInfer must STILL raise ImportError (Change98 gate).
   - Windows (os.name == "nt"): missing/too-old FlashInfer must soft-fail to
     has_flashinfer=False (FA2/torch fallbacks), never raise.
2. GPU parity: the new no-FlashInfer torch attention fallbacks vs the FlashInfer
   kernels they replace (Gemma-4 assistant drafter cross-attn; Qwen3.5/3.8 built-in
   drafter own-KV decode + prefill).

Run: venv/bin/python mtp/win_compat_test.py
"""

import importlib.util
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.join(HERE, "..", "exllamav2", "attn_backend.py")

_GATE_SNIPPET = r"""
import importlib.util, os, sys, types
import torch  # pre-import with the REAL os.name: patching os.name later must not
              # affect stdlib/torch import machinery (_ctypes etc.), only the gate

class _BlockFI:
    def find_spec(self, name, path=None, target=None):
        if name == "flashinfer" or name.startswith("flashinfer."):
            raise ModuleNotFoundError("No module named 'flashinfer' (blocked by test)")
        return None

mode = sys.argv[1]
if mode == "old":
    fake = types.ModuleType("flashinfer")
    fake.__version__ = "0.7.3"
    sys.modules["flashinfer"] = fake
else:
    sys.meta_path.insert(0, _BlockFI())

if mode in ("win_missing", "win_old"):
    os.name = "nt"

spec = importlib.util.spec_from_file_location("attn_backend_probe", r"%BACKEND%")
mod = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(mod)
except ImportError as e:
    print("RAISED:", str(e).splitlines()[0])
    sys.exit(0)
print("LOADED has_flashinfer=%s error=%s" % (mod.has_flashinfer, mod.flashinfer_error is not None))
"""


def gate_tests() -> bool:
    ok = True
    cases = [
        # (mode, expect_raise, label)
        ("linux_missing", True, "Linux + missing FI -> hard ImportError"),
        ("old", True, "Linux + FI 0.7.3 -> hard ImportError"),
        ("win_missing", False, "Windows + missing FI -> soft fallback"),
        ("win_old", False, "Windows + FI 0.7.3 -> soft fallback"),
    ]
    for mode, expect_raise, label in cases:
        code = _GATE_SNIPPET.replace("%BACKEND%", os.path.abspath(BACKEND))
        p = subprocess.run([sys.executable, "-c", code, mode],
                           capture_output=True, text=True, timeout=120)
        out = p.stdout.strip()
        raised = out.startswith("RAISED:")
        good = p.returncode == 0 and raised == expect_raise
        if not expect_raise:
            good = good and "has_flashinfer=False" in out
        print(f"[gate] {'PASS' if good else 'FAIL'}: {label} :: {out or p.stderr.strip()[:200]}")
        ok = ok and good
    return ok


def parity_tests() -> bool:
    import torch
    import flashinfer
    from exllamav2.mtp_drafter import Gemma4AssistantDrafter
    from exllamav2.mtp_qwen35 import Qwen35MTPDrafter

    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(1234)
    ok = True

    def rnd(*shape):
        return torch.randn(shape, dtype=torch.half, device=dev, generator=g) * 0.1

    def check(label, a, b):
        nonlocal ok
        a, b = a.float().flatten(), b.float().flatten()
        cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
        err = (a - b).abs().max().item()
        good = cos > 0.9999 and err < 0.02 * b.abs().max().item() + 1e-3
        print(f"[parity] {'PASS' if good else 'FAIL'}: {label} (cos {cos:.6f}, maxerr {err:.5f})")
        ok = ok and good

    # --- Gemma-4 assistant drafter cross-attn (sm_scale 1.0, NHD, inclusive window) ---
    for (nq, nkv, hd, S, wl) in [(16, 1, 512, 4096, -1),   # global hd512
                                 (8, 2, 256, 4096, 511),   # SWA hd256, window 512
                                 (8, 2, 256, 300, 511),    # window wider than kv
                                 (16, 1, 512, 1, -1)]:     # single key
        q2, k2, v2 = rnd(nq, hd), rnd(S, nkv, hd), rnd(S, nkv, hd)
        ref = flashinfer.single_decode_with_kv_cache(
            q2, k2, v2, kv_layout="NHD", pos_encoding_mode="NONE",
            window_left=wl, sm_scale=1.0)
        out = Gemma4AssistantDrafter._cross_attn_torch(None, q2, k2, v2, wl)
        check(f"assistant cross-attn nq{nq}/nkv{nkv}/hd{hd}/S{S}/wl{wl}", out, ref)

    # --- Qwen3.5/3.8 built-in drafter own-KV (paged FI decode/prefill reference) ---
    nq, nkv, hd, page = 8, 2, 128, 128
    depth = 4096
    npages = depth // page
    kc = rnd(1, depth, nkv, hd)
    vc = rnd(1, depth, nkv, hd)
    kp, vp = kc[0].view(npages, page, nkv, hd), vc[0].view(npages, page, nkv, hd)
    ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=dev)

    class _Dummy:
        _row = 0

    dummy = _Dummy()
    dummy.nq, dummy.nkv, dummy.hd = nq, nkv, hd
    dummy.k_cache, dummy.v_cache = kc, vc
    for T, kv_len in [(1, 2000), (1, 128), (4, 2000), (3, 129), (1, 4096)]:
        q = rnd(1, T, nq, hd)
        pv = (kv_len + page - 1) // page
        indptr = torch.tensor([0, pv], dtype=torch.int32, device=dev)
        indices = torch.arange(pv, dtype=torch.int32, device=dev)
        lpl = torch.tensor([kv_len - (pv - 1) * page], dtype=torch.int32, device=dev)
        if T == 1:
            w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", backend="fa2")
            w.plan(indptr=indptr, indices=indices, last_page_len=lpl,
                   num_qo_heads=nq, num_kv_heads=nkv, head_dim=hd, page_size=page,
                   pos_encoding_mode="NONE", logits_soft_cap=None, sm_scale=hd ** -0.5,
                   q_data_type=torch.half, kv_data_type=torch.half)
            ref = w.run(q.view(1, nq, hd), (kp, vp)).view(1, T, nq, hd)
        else:
            w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend="fa2")
            w.plan(qo_indptr=torch.tensor([0, T], dtype=torch.int32, device=dev),
                   paged_kv_indptr=indptr, paged_kv_indices=indices, paged_kv_last_page_len=lpl,
                   num_qo_heads=nq, num_kv_heads=nkv, head_dim_qk=hd, page_size=page,
                   causal=True, pos_encoding_mode="NONE", logits_soft_cap=None,
                   sm_scale=hd ** -0.5, q_data_type=torch.half, kv_data_type=torch.half)
            ref = w.run(q.view(T, nq, hd), (kp, vp)).view(1, T, nq, hd)
        out = Qwen35MTPDrafter._attn_own_kv_torch(dummy, q, kv_len)
        check(f"builtin own-KV T{T}/kv{kv_len}", out, ref)

    return ok


if __name__ == "__main__":
    ok = gate_tests()
    if "--gates-only" not in sys.argv:
        ok = parity_tests() and ok
    print("ALL PASS" if ok else "FAILURES PRESENT")
    sys.exit(0 if ok else 1)
