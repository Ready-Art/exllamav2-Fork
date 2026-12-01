"""Regression tests for two conversion crashes (2026-11-28, er2/g4.txt + er2/qfn.txt):

1. EXL2.5 hadamard-skip diagnostic referenced ``lq.layer.key``, but AdaptiveGPTQ
   wraps a bare ``nn.Linear`` (no ``.key``) -> AttributeError on the first MoE
   expert whose K is not divisible by the hadamard block (Gemma-4 w2, K=704).
   The earlier test_had_skip.py faked ``.key`` with SimpleNamespace and missed it.
2. GDN forward left ``split_scan`` unbound on the cache-less converter path ->
   UnboundLocalError at the first GatedDeltaNet layer (Qwen3.8-Flash-Next).

Part A runs anywhere (CPU, meta tensors). Part B needs a Flash-Next HF checkpoint
and one GPU: set EXL2_GDN_HF_DIR, or run directly with the path as argv[1]:

    python tests/test_convert_crash_fixes.py /path/to/qwen3.8-flash-next
"""

import os
import sys
import torch
from torch import nn

from exllamav2.conversion.adaptivegptq import AdaptiveGPTQ
from exllamav2.conversion.quantize import _configure_exl25

JOB = {"exl25": {"hadamard": True, "uniform_bits": 6, "awq": True, "group_size": 128}}


def test_hadamard_skip_bare_linear():
    # module.w2[i].linear is a bare nn.Linear; K=704 % 128 != 0 hits the skip branch.
    lq = AdaptiveGPTQ(nn.Linear(704, 2048, bias = False, device = "meta"))
    _configure_exl25(lq, JOB, "layers.0.block_sparse_moe.experts.0.down_proj")
    assert lq.exl25_had == 0
    assert lq.exl25_uniform_bits == 6
    assert lq.exl25_awq is True
    assert lq.exl25_identity_perm is True


def test_hadamard_skip_name_fallback():
    lq = AdaptiveGPTQ(nn.Linear(704, 2048, bias = False, device = "meta"))
    _configure_exl25(lq, JOB)
    assert lq.exl25_had == 0
    assert lq.exl25_uniform_bits == 6


def test_hadamard_kept_divisible_k():
    lq = AdaptiveGPTQ(nn.Linear(2560, 2048, bias = False, device = "meta"))
    _configure_exl25(lq, JOB, "layers.0.experts.0.gate_proj")
    assert lq.exl25_had == 128


def test_gdn_converter_forward(hf_dir = None):
    hf_dir = hf_dir or os.environ.get("EXL2_GDN_HF_DIR")
    if not hf_dir:
        try:
            import pytest
            pytest.skip("EXL2_GDN_HF_DIR not set (needs a Qwen3.8-Flash-Next HF checkpoint)")
        except ImportError:
            print("SKIP: EXL2_GDN_HF_DIR not set")
            return

    from exllamav2 import ExLlamaV2, ExLlamaV2Config
    from exllamav2.gdn import ExLlamaV2GatedDeltaNet

    config = ExLlamaV2Config()
    config.model_dir = hf_dir
    config.prepare()
    config.arch_compat_overrides()
    model = ExLlamaV2(config)
    model.load(lazy = True)

    gdn = next(m for m in model.modules if isinstance(m, ExLlamaV2GatedDeltaNet))
    gdn.load()
    dev = gdn.in_proj_q.linear.weight.device

    # Exactly the quantize.py / measure.py converter call: cache=None, intermediates=True.
    with torch.inference_mode():
        for T in (64, 1):
            x = torch.randn(1, T, config.hidden_size, dtype = torch.float16, device = dev)
            out = gdn.forward(x, None, None, intermediates = True)
            assert {"hidden_states", "post_norm", "pre_out"} <= set(out)
            assert torch.isfinite(out["hidden_states"].float()).all()
    print(f"GDN converter forward (cache=None, T=64/1) on {dev}: OK")


if __name__ == "__main__":
    test_hadamard_skip_bare_linear()
    print("hadamard skip on bare nn.Linear (K=704, named): OK")
    test_hadamard_skip_name_fallback()
    print("hadamard skip on bare nn.Linear (K=704, name fallback): OK")
    test_hadamard_kept_divisible_k()
    print("hadamard kept on divisible K=2560: OK")
    test_gdn_converter_forward(sys.argv[1] if len(sys.argv) > 1 else None)
    print("ALL PASS")
