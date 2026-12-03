"""YaRN parity: fork rope vs transformers 5.x reference, on the real
Behemoth-128B-v3 (Mistral Medium 3.5) config. CPU-only, no model load.

Run: venv/bin/python mtp/yarn_parity_test.py [model_dir]
"""
import sys, os, json, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch

MODEL = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/westfox35/exl2work/models/Behemoth-128B-v3"

from exllamav2.config import ExLlamaV2Config
from exllamav2 import rope

cfg = ExLlamaV2Config(MODEL)
cfg.prepare(no_tensors=True)
print(f"arch={cfg.architecture} layers={cfg.num_hidden_layers} "
      f"hidden={cfg.hidden_size} heads={cfg.num_attention_heads}/{cfg.num_key_value_heads} "
      f"hd={cfg.head_dim} vocab={cfg.vocab_size}")
print(f"alt_rope={cfg.alt_rope_method} factor={cfg.yarn_rope_factor} "
      f"orig={cfg.yarn_rope_original_max_position_embeddings} "
      f"beta_fast={cfg.yarn_rope_beta_fast} beta_slow={cfg.yarn_rope_beta_slow} "
      f"mscale={cfg.yarn_rope_mscale} mscale_all_dim={cfg.yarn_rope_mscale_all_dim} "
      f"theta={cfg.rotary_embedding_base}")
assert cfg.alt_rope_method == "yarn", "yarn not detected from rope_parameters"
assert cfg.yarn_rope_beta_fast == 4.0 and cfg.yarn_rope_beta_slow == 1.0
assert cfg.yarn_rope_original_max_position_embeddings == 4096
assert cfg.head_dim == 128 and cfg.num_key_value_heads == 8
assert cfg.sliding_window == 0, f"sliding_window={cfg.sliding_window}"

inv_f, sf = rope.get_rope_params_yarn("cpu", cfg, cfg.rotary_embedding_base)

# Reference: installed transformers
import transformers
from transformers import AutoConfig
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
hf_cfg = AutoConfig.from_pretrained(MODEL)
print(f"transformers {transformers.__version__}, hf rope_parameters={hf_cfg.rope_parameters}")
ref_inv, ref_sf = ROPE_INIT_FUNCTIONS["yarn"](hf_cfg, device="cpu")

d = (inv_f - ref_inv).abs().max().item()
rel = d / ref_inv.abs().max().item()
print(f"inv_freq max abs diff {d:.3e} (rel {rel:.3e}); attn factor fork={sf:.8f} ref={ref_sf:.8f}")
assert torch.allclose(inv_f, ref_inv, atol=1e-7, rtol=1e-6), "inv_freq mismatch"
assert abs(sf - ref_sf) < 1e-9, "attention factor mismatch"

# Also at a short runtime max_seq_len (yarn must stay ON -- trained-with-yarn model)
cfg.max_seq_len = 2048
inv_s, sf_s = rope.get_rope_params("cpu", cfg, cfg.rotary_embedding_base)
assert torch.allclose(inv_s, ref_inv, atol=1e-7, rtol=1e-6), "short-ctx yarn mismatch"
assert abs(sf_s - ref_sf) < 1e-9

# And the full dispatch path at the model's native 262144
cfg.max_seq_len = 262144
inv_l, sf_l = rope.get_rope_params("cpu", cfg, cfg.rotary_embedding_base)
assert torch.allclose(inv_l, ref_inv, atol=1e-7, rtol=1e-6)
print("YARN PARITY PASS")