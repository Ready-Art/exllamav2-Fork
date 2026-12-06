"""EXL2.5 MLP torch-reference probe (real Behemoth, naive plain forward).

Settles which fork MLP path matches exact math: captures layer-2 MLP input/output
on the naive plain forward, reconstructs the real EXL2.5 gate/up/down weights, and
computes a torch-reference MLP (norm -> transform_x @ dq -> silu*mul -> down -> +res).
If the naive MLP output matches the reference, the plain/MP path is CORRECT and the
fused-TP path is the outlier; if it differs, the plain/MP EXL2.5 MLP is buggy.

Usage: venv/bin/python mtp/exl25_mlp_reference_probe.py [LAYER]
"""
import os, sys
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exllamav2.ext import exllamav2_ext as ext_c
from exllamav2.hadamard.hadamard import had_rotate_activations

MODEL = "/home/westfox35/exl2work/models/Behemoth-128B-v3-EXL25-4U-HAD-AWQ-HB16"
TEXT = "/home/westfox35/exl2work/behemoth_sample.txt"
T = 512
LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 2
DEV = "cuda:0"


def transform_x(x, awq, had):
    if awq is not None and awq.numel() > 1:
        x = x * awq.float()[None, :]
    if had:
        x = had_rotate_activations(x.float(), int(had))
    return x.half()


def reconstruct(proj):
    k, n = proj.in_features, proj.out_features
    dq = torch.empty(k, n, dtype=torch.half, device=DEV)
    ext_c.reconstruct(proj.q_handle, dq)
    return dq


def rel_l2(a, b):
    return (torch.linalg.vector_norm(a.float() - b.float()) /
            torch.linalg.vector_norm(b.float()).clamp_min(1e-12)).item()


def main():
    from exllamav2 import ExLlamaV2, ExLlamaV2Config, ExLlamaV2Tokenizer
    from exllamav2.mlp import ExLlamaV2MLP
    cfg = ExLlamaV2Config(MODEL); cfg.max_seq_len = T + 8; cfg.no_graphs = True
    model = ExLlamaV2(cfg)
    model.load(gpu_split=[16, 22, 22, 22])
    tok = ExLlamaV2Tokenizer(cfg)
    ids = tok.encode(open(TEXT).read()).tolist()
    if isinstance(ids[0], list): ids = ids[0]
    x = torch.tensor(ids[:T], dtype=torch.long).unsqueeze(0)

    mlp = None
    for m in model.modules:
        if isinstance(m, ExLlamaV2MLP) and m.key.endswith(f"layers.{LAYER}"):
            mlp = m; break
    assert mlp is not None, f"layer {LAYER} MLP not found"
    print(f"[mlp-ref] layer {LAYER} MLP key={mlp.key}", flush=True)

    gate_dq = reconstruct(mlp.gate_proj)
    up_dq = reconstruct(mlp.up_proj)
    down_dq = reconstruct(mlp.down_proj)
    g_awq, g_had = mlp.gate_proj._exl25_awq, mlp.gate_proj._exl25_had
    u_awq, u_had = mlp.up_proj._exl25_awq, mlp.up_proj._exl25_had
    d_awq, d_had = mlp.down_proj._exl25_awq, mlp.down_proj._exl25_had
    norm_w = mlp.pre_layernorm.weight
    if isinstance(norm_w, list): norm_w = norm_w[0]
    norm_w = norm_w.to(DEV).float()
    eps = mlp.pre_layernorm.variance_epsilon
    print(f"[mlp-ref] gate had={g_had} awq={g_awq is not None}; "
          f"down had={d_had} awq={d_awq is not None}; eps={eps}", flush=True)

    cap = {}
    orig_forward = mlp.forward
    def wrapped(hidden_states, *a, **kw):
        cap["in"] = hidden_states.detach().clone()
        out = orig_forward(hidden_states, *a, **kw)
        cap["out"] = (out if isinstance(out, torch.Tensor) else out[0]).detach().clone()
        return out
    mlp.forward = wrapped
    with torch.inference_mode():
        model.forward(x, last_id_only=True)
    mlp.forward = orig_forward

    inp = cap["in"].to(DEV).float()
    out = cap["out"].to(DEV).float()
    inp2 = inp.view(-1, inp.shape[-1])
    # torch reference MLP
    var = inp2.pow(2).mean(-1, keepdim=True)
    pn = (inp2 * torch.rsqrt(var + eps)) * norm_w
    pn = pn.half()
    gate = (transform_x(pn, g_awq, g_had).float() @ gate_dq.float())
    up = (transform_x(pn, u_awq, u_had).float() @ up_dq.float())
    inter = (F.silu(gate) * up).half()
    down = (transform_x(inter, d_awq, d_had).float() @ down_dq.float())
    ref = (down + inp2.float()).view(out.shape)
    e = rel_l2(out, ref)
    cos = F.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    print(f"[mlp-ref] layer {LAYER}: naive MLP out rms={out.pow(2).mean().sqrt().item():.5f} "
          f"sum={out.sum().item():.2f}", flush=True)
    print(f"[mlp-ref] reference   rms={ref.pow(2).mean().sqrt().item():.5f} "
          f"sum={ref.sum().item():.2f}", flush=True)
    print(f"[mlp-ref] naive-vs-reference rel_l2={e:.6f} cos={cos:.6f}", flush=True)
    if e < 0.02:
        print(f"[mlp-ref] VERDICT: naive/MP MLP MATCHES exact math (rel_l2 {e:.4f}) "
              f"-> plain/MP path CORRECT; fused-TP is the outlier", flush=True)
    else:
        print(f"[mlp-ref] VERDICT: naive/MP MLP DIVERGES from exact math (rel_l2 {e:.4f}) "
              f"-> plain/MP EXL2.5 MLP reconstruction BUGGY", flush=True)


if __name__ == "__main__":
    main()
