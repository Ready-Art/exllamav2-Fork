"""EXL2.5 weight-fidelity probe (single GPU, no serving).

Compares the fork's EXL2.5 GEMM output (activation transform + dequant + dot) against
the ORIGINAL BF16 matmul x @ W.T for the same projection. If the EXL2.5 quantization /
dequantization is faithful, cosine ~0.999+. A low cosine pins the degeneration on the
EXL2.5 weight path (conversion or dequant), not rope/attention/KV.

Usage: python exl25_weight_fidelity_probe.py <exl25_dir> <original_bf16_dir>
"""
import os, sys, json
import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exllamav2 import ExLlamaV2, ExLlamaV2Config
from exllamav2.linear import ExLlamaV2Linear

EXL25 = sys.argv[1] if len(sys.argv) > 1 else "/home/westfox35/exl2work/models/Behemoth-128B-v3-EXL25-4U-HAD-AWQ-HB16"
ORIG = sys.argv[2] if len(sys.argv) > 2 else "/home/westfox35/exl2work/models/Behemoth-128B-v3"
DEV = "cuda:0"


def cos(a, b):
    return F.cosine_similarity(a.flatten().float(), b.flatten().float(), 0).item()


def rel_l2(a, b):
    return ((a.float() - b.float()).norm() / (b.float().norm() + 1e-9)).item()


def load_orig(key):
    idx = json.load(open(os.path.join(ORIG, "model.safetensors.index.json")))
    shard = idx["weight_map"][key + ".weight"]
    with safe_open(os.path.join(ORIG, shard), framework="pt") as f:
        return f.get_tensor(key + ".weight").to(DEV).float()


def main():
    cfg_json = json.load(open(os.path.join(EXL25, "config.json")))
    H = cfg_json["hidden_size"]
    nq = cfg_json["num_attention_heads"]
    nkv = cfg_json["num_key_value_heads"]
    hd = cfg_json.get("head_dim", H // nq)
    I = cfg_json["intermediate_size"]
    print(f"geometry: H={H} nq={nq} nkv={nkv} hd={hd} I={I}")

    config = ExLlamaV2Config()
    config.model_dir = EXL25
    config.prepare()
    model = ExLlamaV2(config)

    # (key, in_features, out_features)
    probes = [
        ("model.layers.0.self_attn.q_proj", H, nq * hd),
        ("model.layers.0.self_attn.k_proj", H, nkv * hd),
        ("model.layers.0.self_attn.o_proj", nq * hd, H),
        ("model.layers.0.mlp.gate_proj", H, I),
        ("model.layers.0.mlp.down_proj", I, H),
        ("model.layers.40.self_attn.q_proj", H, nq * hd),
        ("model.layers.40.mlp.down_proj", I, H),
    ]
    torch.manual_seed(0)
    worst = 1.0
    for key, inf, outf in probes:
        if key + ".weight" not in json.load(open(os.path.join(ORIG, "model.safetensors.index.json")))["weight_map"]:
            print(f"  {key}: SKIP (not in original)")
            continue
        lin = ExLlamaV2Linear(model, key, inf, outf, False)
        lin.set_device_idx(0)
        lin.load(device_context=False)
        W = load_orig(key)  # (outf, inf) fp32
        # Realistic Mistral activations: bulk ~N(0,1), a FEW outlier channels large.
        for omag in (0.0, 100.0, 1000.0, 3000.0, 10000.0):
            x = torch.randn(4, inf, device=DEV).half()
            if omag > 0:
                for ch in (0, 137, 4096, 8192):
                    if ch < inf:
                        x[:, ch] = omag
            with torch.inference_mode():
                fork = lin.forward(x).float()
            ref = (x.float() @ W.t())
            c = cos(fork, ref)
            r = rel_l2(fork, ref)
            n_nan = int(torch.isnan(fork).sum() + torch.isinf(fork).sum())
            if omag == 0.0:
                worst = min(worst, c)
            print(f"  {key.split('.',2)[-1]:28s} outlier={omag:7.0f} cos={c:.6f} "
                  f"relL2={r:.5f} nan/inf={n_nan} {'OK' if c > 0.99 and n_nan==0 else 'BAD'}")
        del lin, W
        torch.cuda.empty_cache()
    print(f"[exl25-fidelity] worst cos={worst:.6f} ->",
          "QUANT FAITHFUL (bug elsewhere)" if worst > 0.99 else "EXL2.5 WEIGHT PATH BAD")


if __name__ == "__main__":
    main()
