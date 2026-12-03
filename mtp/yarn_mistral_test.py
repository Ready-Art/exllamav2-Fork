"""YaRN parity: fork rope vs transformers 5.x _compute_yarn_parameters.

Mistral Medium 3.5 (Behemoth-128B-v3) ships yarn in `rope_parameters` with
beta_fast=4, beta_slow=1, factor=64, original_max_position_embeddings=4096,
mscale=1.0, mscale_all_dim=0.0. The fork must bit-match the HF reference:
correction range over the ORIGINAL ctx, config betas, mscale attention factor,
and unconditional application (even at max_seq_len <= original).

Run on the rig (venv python). Uses the real Behemoth config.json when present,
else an inline copy of its rope block.
"""
import json
import math
import os
import sys
import types

import torch

MODEL_CFG = "/home/westfox35/exl2work/models/Behemoth-128B-v3/config.json"

ROPE_PARAMS = {
    "beta_fast": 4.0,
    "beta_slow": 1.0,
    "factor": 64.0,
    "llama_4_scaling_beta": 0,
    "mscale": 1.0,
    "mscale_all_dim": 0.0,
    "original_max_position_embeddings": 4096,
    "rope_theta": 1000000.0,
    "rope_type": "yarn",
    "type": "yarn",
}


def hf_reference(rope_parameters, head_dim=128, max_position_embeddings=262144):
    from transformers.modeling_rope_utils import _compute_yarn_parameters
    cfg = types.SimpleNamespace(
        head_dim=head_dim,
        hidden_size=12288,
        num_attention_heads=96,
        max_position_embeddings=max_position_embeddings,
        rope_parameters=dict(rope_parameters),
        per_layer_config=None,
    )
    # standardize_rope_params is a PretrainedConfig method; emulate its no-op for
    # an already-standard dict (the reference calls it for legacy-format configs).
    cfg.standardize_rope_params = lambda: None
    return _compute_yarn_parameters(cfg, device="cpu")


def fork_params(rope_parameters, head_dim=128, max_seq_len=262144):
    from exllamav2 import rope
    cfg = types.SimpleNamespace(
        head_dim=head_dim,
        partial_rotary_factor=1.0,
        scale_alpha_value=1.0,
        max_seq_len=max_seq_len,
        yarn_rope_factor=rope_parameters["factor"],
        yarn_rope_original_max_position_embeddings=rope_parameters["original_max_position_embeddings"],
        yarn_rope_beta_fast=rope_parameters.get("beta_fast"),
        yarn_rope_beta_slow=rope_parameters.get("beta_slow"),
        yarn_rope_attention_factor=rope_parameters.get("attention_factor"),
        yarn_rope_mscale=rope_parameters.get("mscale"),
        yarn_rope_mscale_all_dim=rope_parameters.get("mscale_all_dim"),
        arch=types.SimpleNamespace(lm=types.SimpleNamespace(rope_freq_half=False)),
        alt_rope_method="yarn",
    )
    return rope.get_rope_params("cpu", cfg, rope_parameters["rope_theta"])


def compare(name, a, b, tol=0.0):
    a = torch.as_tensor(a).float()
    b = torch.as_tensor(b).float()
    diff = (a - b).abs().max().item()
    ok = diff <= tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: max|diff| = {diff:.3e}")
    return ok


def main():
    rp = dict(ROPE_PARAMS)
    if os.path.exists(MODEL_CFG):
        with open(MODEL_CFG) as f:
            cfg_json = json.load(f)
        rp = cfg_json.get("rope_parameters", rp)
        print(f"Using real config: {MODEL_CFG}")
    else:
        print("Using inline rope_parameters copy")

    ok = True
    print("== inv_freq + attention_factor vs transformers ==")
    hf_inv, hf_sf = hf_reference(rp)
    fk_inv, fk_sf = fork_params(rp)
    ok &= compare("inv_freq", fk_inv, hf_inv)
    ok &= compare("attention_factor", fk_sf, hf_sf)
    print(f"  attention_factor = {fk_sf:.6f} (expected {0.1 * math.log(64) + 1:.6f})")

    print("== short ctx (max_seq_len 2048 < original 4096): yarn stays ON ==")
    fk_inv2, fk_sf2 = fork_params(rp, max_seq_len=2048)
    ok &= compare("inv_freq @2048", fk_inv2, hf_inv)
    ok &= compare("attention_factor @2048", fk_sf2, hf_sf)

    print("== paper-default betas (32/1) regression ==")
    rp32 = dict(rp)
    rp32.pop("beta_fast")
    rp32.pop("beta_slow")
    hf_inv32, hf_sf32 = hf_reference(rp32)
    fk_inv32, fk_sf32 = fork_params(rp32)
    ok &= compare("inv_freq beta32", fk_inv32, hf_inv32)
    ok &= compare("sf beta32", fk_sf32, hf_sf32)

    print("== mscale ratio branch (mscale_all_dim nonzero) ==")
    rpm = dict(rp)
    rpm["mscale"] = 1.0
    rpm["mscale_all_dim"] = 1.0
    hf_invm, hf_sfm = hf_reference(rpm)
    fk_invm, fk_sfm = fork_params(rpm)
    ok &= compare("inv_freq mscale", fk_invm, hf_invm)
    ok &= compare("sf mscale (ratio=1)", fk_sfm, hf_sfm)

    print("== config.prepare parses rope_parameters (no_tensors) ==")
    if os.path.exists(MODEL_CFG):
        from exllamav2 import ExLlamaV2Config
        c = ExLlamaV2Config()
        c.model_dir = os.path.dirname(MODEL_CFG)
        c.prepare(no_tensors=True)
        checks = [
            ("alt_rope_method", c.alt_rope_method, "yarn"),
            ("yarn factor", c.yarn_rope_factor, 64.0),
            ("yarn original", c.yarn_rope_original_max_position_embeddings, 4096),
            ("yarn beta_fast", c.yarn_rope_beta_fast, 4.0),
            ("yarn beta_slow", c.yarn_rope_beta_slow, 1.0),
            ("head_dim", c.head_dim, 128),
            ("num_kv_heads", c.num_key_value_heads, 8),
            ("num_q_heads", c.num_attention_heads, 96),
            ("hidden", c.hidden_size, 12288),
            ("intermediate", c.intermediate_size, 28672),
            ("layers", c.num_hidden_layers, 88),
            ("vocab", c.vocab_size, 131072),
            ("rope_theta", c.rotary_embedding_base, 1000000.0),
            ("sliding_window", c.sliding_window, 0),
            ("supports_tp", c.arch.lm.supports_tp, True),
        ]
        for name, got, want in checks:
            good = got == want
            ok &= good
            print(f"  [{'PASS' if good else 'FAIL'}] {name}: {got!r} (want {want!r})")
        # full get_rope_params dispatch through the parsed config
        from exllamav2 import rope
        inv, sf = rope.get_rope_params("cpu", c, c.rotary_embedding_base)
        ok &= compare("parsed-config inv_freq", inv, hf_inv)
        ok &= compare("parsed-config sf", sf, hf_sf)

    print("ALL PASS" if ok else "FAILURES PRESENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()