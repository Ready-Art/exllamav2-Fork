"""
NemoChonk compile-integrity check (CPU-only, no model load).

Phase 1: every fp16 pass-through tensor in the compiled EXL2.5 dir must equal
the BF16 working-ckpt source cast to fp16 (compile copies them verbatim).
Catches compile extraction-order corruption (zeros / wrong tensor / stale refs).

Phase 2 (optional, --gpu N): quantized GEMM parity on representative compiled
tensors vs the fp32 logical-space source reference. Catches quantize/compile
weight damage and HAD/AWQ transform mismatches on the REAL compiled tensors.

Usage: venv/bin/python tests/nemo_compile_integrity.py [--gpu 0]
"""

import argparse
import json
import os

import torch
from safetensors import safe_open

COMPILED = "/home/westfox35/exl2work/models/NemoChonk-Nano-95B-A7B-EXL25-6U-HAD-AWQ-HB16"
BF16 = "/home/westfox35/exl2work/models/NemoChonk-Nano-95B-A7B-BF16"

# compile writes the head under the module key; source keeps the native key
RENAME = {"lm_head.weight": "output.weight"}

Q_SUFFIXES = (".q_weight", ".q_invperm", ".q_scale", ".q_scale_max", ".q_groups",
              ".q_perm", ".q_uniform_bits", ".q_group_size", ".q_hadamard",
              ".q_awq_scale")


def open_shards(d):
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    handles = {}
    for f in sorted(set(wm.values())):
        handles[f] = safe_open(os.path.join(d, f), framework="pt", device="cpu")
    return wm, handles


def get(wm, handles, key):
    return handles[wm[key]].get_tensor(key)


def rel_l2(a, b):
    return (torch.linalg.vector_norm(a.float() - b.float()) /
            torch.linalg.vector_norm(b.float()).clamp_min(1e-12)).item()


def phase1():
    cwm, ch = open_shards(COMPILED)
    swm, sh = open_shards(BF16)
    fp16_keys = [k for k in cwm if not any(k.endswith(s) for s in Q_SUFFIXES)]
    print(f"compiled: {len(cwm)} tensors, {len(fp16_keys)} fp16 pass-through", flush=True)
    bad, ok, missing = [], 0, []
    for k in sorted(fp16_keys):
        sk = RENAME.get(k, k)
        if sk not in swm:
            missing.append((k, sk))
            continue
        tc = get(cwm, ch, k)
        ts = get(swm, sh, sk).to(torch.float16)
        if tc.shape != ts.shape:
            bad.append((k, f"SHAPE {tuple(tc.shape)} vs {tuple(ts.shape)}"))
            continue
        if torch.equal(tc, ts):
            ok += 1
            continue
        e = rel_l2(tc, ts)
        mx = (tc.float() - ts.float()).abs().max().item()
        ninf = torch.isinf(tc).sum().item()
        nnan = torch.isnan(tc).sum().item()
        nzero_c = (tc == 0).sum().item()
        nzero_s = (ts == 0).sum().item()
        bad.append((k, f"rel_l2={e:.6f} max_abs={mx:.6g} inf={ninf} nan={nnan} "
                       f"zeros {nzero_c}/{tc.numel()} (src {nzero_s})"))
    print(f"\nPHASE 1: {ok} exact-match, {len(bad)} MISMATCH, {len(missing)} missing-in-source")
    for k, why in bad:
        print(f"  BAD {k}: {why}")
    for k, sk in missing:
        print(f"  MISSING {k} (source key {sk})")
    return len(bad) + len(missing)


# (compiled key prefix, source key override, expert slice, k, n) -- k=input, n=output
GPU_CASES = [
    ("layers.0.attention.wq", None, None, 3072, 3072),        # GDP wq
    ("layers.0.attention.wo", None, None, 1536, 3072),        # GDP wo (v-heads 24*64)
    ("layers.5.attention.wq", None, None, 3072, 4096),        # DSA wq (16*256)
    ("layers.5.attention.wo", None, None, 4096, 3072),        # DSA wo
    ("layers.5.experts.0.w1", "layers.5.experts.w1", 0, 768, 4096),
    ("layers.5.experts.0.w2", "layers.5.experts.w2", 0, 4096, 768),
    ("layers.5.experts.37.w1", "layers.5.experts.w1", 37, 768, 4096),
    ("layers.5.experts.511.w2", "layers.5.experts.w2", 511, 4096, 768),
    ("layers.5.routed_expert_down_proj", None, None, 3072, 768),
    ("layers.5.routed_expert_up_proj", None, None, 768, 3072),
    ("layers.5.shared_experts.w1", None, None, 3072, 4096),
    ("layers.5.shared_experts.w2", None, None, 4096, 3072),
    ("layers.1.ffn.ffn.w1", None, None, 3072, 12288),         # dense FFN
    ("layers.1.ffn.ffn.w2", None, None, 12288, 3072),
]


def phase2(dev):
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from exllamav2.ext import exllamav2_ext as ext_c, make_q_matrix

    cwm, ch = open_shards(COMPILED)
    swm, sh = open_shards(BF16)
    MAX_DQ = 16 * 1024 * 1024
    g = torch.Generator(device="cpu").manual_seed(1234)
    print(f"\nPHASE 2 (cuda:{dev}): quantized GEMM vs fp32 source reference", flush=True)
    fails = 0
    for prefix, src_key, eslice, k, n in GPU_CASES:
        try:
            w = {}
            for suf in Q_SUFFIXES:
                key = prefix + suf
                if key in cwm:
                    w[suf[1:]] = get(cwm, ch, key).to(dev).clone()
            if "q_weight" not in w:
                print(f"  SKIP {prefix}: no q_weight")
                continue
            w["q_perm"] = torch.argsort(w["q_invperm"]).to(torch.int)
            temp_dq = torch.empty(2 * min(k * n, MAX_DQ), dtype=torch.uint8, device=dev)
            handle = make_q_matrix(w, temp_dq, max_dq_rows=MAX_DQ // n)
            sk = src_key if src_key else RENAME.get(prefix + ".weight", prefix + ".weight")
            src = get(swm, sh, sk)
            if eslice is not None:
                src = src[eslice]                        # fused 3D -> (n, k)
            src = src.to(torch.float32)                  # (n, k) CPU -- keep VRAM tiny
            if src.shape != (n, k):
                src = src.T.contiguous()
            worst = 0.0
            detail = []
            # (m, force_cuda): decode fast lane + PREFILL reconstruct/cuBLAS lane
            for m, fc in ((1, True), (8, True), (17, False), (64, False), (256, False)):
                x = torch.randn(m, k, generator=g, device="cpu", dtype=torch.float32)
                x[:, :8] *= 8.0                          # salient channels
                ref = (x @ src.T).half()                 # fp32 CPU reference
                out = torch.empty(m, n, dtype=torch.half, device=dev)
                ext_c.gemm_half_q_half(x.half().to(dev), handle, out, fc)
                torch.cuda.synchronize(dev)
                e = rel_l2(out.cpu(), ref)
                detail.append(f"m{m}{'fc' if fc else 'rc'}={e:.4f}")
                worst = max(worst, e)
            status = "OK " if worst < 0.08 else "FAIL"
            if worst >= 0.08:
                fails += 1
            print(f"  {status} {prefix}: worst={worst:.5f} [{' '.join(detail)}]", flush=True)
            del handle, temp_dq, w, src, out, ref, x
            torch.cuda.empty_cache()
        except Exception as ex:
            fails += 1
            print(f"  ERROR {prefix}: {type(ex).__name__}: {ex}", flush=True)
            torch.cuda.empty_cache()
    print(f"PHASE 2: {fails} failures / {len(GPU_CASES)} cases")
    return fails


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--skip-phase1", action="store_true")
    args = ap.parse_args()
    n1 = 0 if args.skip_phase1 else phase1()
    n2 = phase2(args.gpu) if args.gpu is not None else 0
    print(f"\nTOTAL: phase1={n1} phase2={n2}")
