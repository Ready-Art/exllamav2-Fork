"""EAGLE weight-quant fidelity (single GPU).

Loads the REAL Mistral-Medium-3.5-128B-EAGLE fp8 weights, quantizes them with the
fork's serving scheme (INT8 per-group 128 / INT4 per-group 32), runs the serving
GEMV kernels with serving-magnitude activations (h_rms~4.3 + outlier channels),
and compares against the fp16 matmul. Large error on fc_in / attention q,k pins
the constant-token collapse on weight-quant granularity (not a kernel bug).

Usage: python mtp/eagle_weight_quant_probe.py
"""
import os, sys
import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exllamav2.ext import exllamav2_ext as ext_c
from exllamav2.weight_quant import quantize_int4, int4_group_for

EAGLE = "/home/westfox35/exl2work/models/Mistral-Medium-3.5-128B-EAGLE"
DEV = "cuda:0"
H = 12288


def cos(a, b):
    return F.cosine_similarity(a.flatten().float(), b.flatten().float(), 0).item()


def rel_l2(a, b):
    return ((a.float() - b.float()).norm() / (b.float().norm() + 1e-9)).item()


def deq(f, key):
    w = f.get_tensor(key + ".weight")
    if w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        s = f.get_tensor(key + ".qscale_weight").float()
        w = (w.to(torch.float32) * s).half()
    else:
        w = w.half()
    return w.contiguous().to(DEV)


def quant8(w, grp=128):
    N, K = w.shape
    ng = K // grp
    blk = w.float().view(N, ng, grp)
    s = blk.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    q8 = torch.round(blk / s).clamp_(-127, 127).to(torch.int8).view(N, K)
    return q8.contiguous(), s.squeeze(-1).half().contiguous()


def main():
    f = safe_open(os.path.join(EAGLE, "consolidated.safetensors"), framework="pt")
    torch.manual_seed(0)
    # serving-like activation: rms ~4.3 with a few large outlier channels
    def act(K, rms=4.3, n_out=8, omag=40.0):
        x = (torch.randn(1, K, device=DEV) * rms).half()
        for c in range(n_out):
            x[0, c * (K // n_out)] = omag
        return x

    matrices = [("fc", "eagle_linear", 2 * H)]
    for dst, key in (("q", "attention.wq"), ("k", "attention.wk"),
                     ("v", "attention.wv"), ("o", "attention.wo"),
                     ("w1", "feed_forward.w1"), ("w3", "feed_forward.w3")):
        matrices.append((dst, "layers.0." + key, H))
    matrices.append(("w2", "layers.0.feed_forward.w2", 28672))  # down_proj K=I

    print(f"{'mat':5s} {'K':>6s} | {'INT8 cos':>9s} {'relL2':>7s} | {'INT4 cos':>9s} {'relL2':>7s}")
    for name, key, K in matrices:
        W = deq(f, key)
        N = W.shape[0]
        x = act(K)
        ref = (x.float() @ W.float().t())
        # INT8 per-group 128
        q8, s8 = quant8(W, 128)
        o8 = ext_c.mtp_int8_gemm(x, q8, s8, 128).float()
        # INT4 per-group 32
        g4 = int4_group_for(K)
        q4, s4 = quantize_int4(W, g4)
        o4 = ext_c.mtp_int4_gemm(x, q4, s4, g4).float()
        print(f"{name:5s} {K:6d} | {cos(o8,ref):9.5f} {rel_l2(o8,ref):7.4f} | "
              f"{cos(o4,ref):9.5f} {rel_l2(o4,ref):7.4f}")
        del W, q8, s8, q4, s4
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
