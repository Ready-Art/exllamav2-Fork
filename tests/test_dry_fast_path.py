"""CPU tests for the DRY fast-path refactor in MTPMPDriver._dense_probs.

DRY (and token bias) used to route through ExLlamaV2Sampler.sample with
return_top_tokens=vocab -- an O(V^2) extraction that crawled at ~0.5 tok/s and
made DRY unusable under MTP/DFlash. The fix applies DRY/bias as logit-space
pre-transforms and then runs the fast O(V) ext_c.sample_probs scatter, falling
back to the full sampler only for pipeline modifiers (mirostat/xtc/cfg/
temperature_last/skew). These tests pin the gating, the penalty math, and the
greedy_clone dry_base wiring without a GPU (ext_c is stubbed with a CPU softmax).

Usage: cd exllamav2-Fork && python tests/test_dry_fast_path.py
"""
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exllamav2.generator.sampler import ExLlamaV2Sampler
from exllamav2.mtp_mp import MTPMPDriver
import exllamav2.ext as extmod


class _Tok:
    actual_vocab_size = 64
    def get_vocab_size(self):
        return 64
    def get_id_to_piece_list(self, include_special_tokens=False):
        return [f"t{i}" for i in range(64)]
    extended_id_to_piece = {}


def _settings(**kw):
    s = ExLlamaV2Sampler.Settings()
    s.temperature = 1.0
    s.top_k = 0
    s.top_p = 0.0
    s.dry_multiplier = 0.8
    s.dry_base = 1.75
    s.dry_allowed_length = 2
    s.dry_range = 0
    s.dry_sequence_breakers = set()
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_greedy_clone_dry_base():
    s = _settings(dry_base=1.75, dry_allowed_length=2)
    c = s.greedy_clone()
    assert c.dry_base == 1.75, f"greedy_clone dry_base={c.dry_base} (want 1.75)"
    assert c.dry_allowed_length == 2
    assert c.dry_multiplier == 0.8
    print("PASS greedy_clone preserves dry_base (was wired to dry_allowed_length)")


def test_apply_dry_penalty():
    tok = _Tok()
    s = _settings()
    seq = torch.tensor([[1, 2, 5, 6, 7, 3, 4, 5, 6, 7]], dtype=torch.long)
    logits = torch.zeros(1, 1, 64)
    ExLlamaV2Sampler.apply_dry(s, tok, seq, logits)
    # DRY penalizes the token that would EXTEND the repeated n-gram: the earlier
    # [5,6,7] was followed by 3, so token 3 (not 7) is penalized.
    assert logits[0, 0, 3] < 0, f"expected penalty on continuation token 3, got {logits[0,0,3]}"
    assert logits[0, 0, 60] == 0
    print(f"PASS apply_dry penalizes repeated-ngram continuation ({logits[0,0,3]:.3f})")


class _CPUExt:
    """CPU stand-in for the CUDA ext: records sample_probs calls + the logits it
    receives, and implements the logit-space helpers used by the fast path."""
    def __init__(self):
        self.sample_probs_calls = 0
        self.last_logits = None
    def sample_probs(self, lg, temp, top_k, top_p, top_a, min_p, tfs, typical,
                     out, meta_filter, tl, min_temp, max_temp, temp_exponent,
                     smoothing_factor):
        self.sample_probs_calls += 1
        self.last_logits = lg.detach().clone()
        out.copy_(torch.softmax(lg.view(-1), dim=-1).view(out.shape))
    def apply_rep_penalty(self, *a, **k):
        pass
    def fast_fadd_cpu(self, lg, bias):
        lg += bias


def test_dense_probs_dry_fast():
    tok = _Tok()
    stub = _CPUExt()
    real = extmod.exllamav2_ext
    extmod.exllamav2_ext = stub
    try:
        s = _settings()
        seq = torch.tensor([[1, 2, 5, 6, 7, 3, 4, 5, 6, 7]], dtype=torch.long)
        logits = torch.zeros(1, 1, 64)
        p = MTPMPDriver._dense_probs(logits, s, tok, seq, [])
        assert stub.sample_probs_calls == 1, "DRY must use the fast sample_probs path"
        assert stub.last_logits[0, 0, 3] < 0, "DRY penalty must be applied to logits pre-sample_probs"
        assert abs(float(p.sum()) - 1.0) < 1e-5, "dense probs must sum to 1"
        # bias also rides the fast path
        stub.sample_probs_calls = 0
        s2 = _settings(dry_multiplier=0.0, token_bias=torch.full((64,), 0.5))
        MTPMPDriver._dense_probs(logits, s2, tok, seq, [])
        assert stub.sample_probs_calls == 1, "token_bias must use the fast path"
        assert abs(float(stub.last_logits[0, 0, 0]) - 0.5) < 1e-6, "bias must be added to logits"
    finally:
        extmod.exllamav2_ext = real
    print("PASS DRY + bias route through fast sample_probs with logit pre-transforms")


def test_dense_probs_pipeline_fallback():
    tok = _Tok()
    stub = _CPUExt()
    real_ext = extmod.exllamav2_ext
    real_sample = ExLlamaV2Sampler.sample
    extmod.exllamav2_ext = stub
    calls = {"sample": 0}
    def _fake_sample(logits, settings, *a, **k):
        calls["sample"] += 1
        kt = torch.zeros(1, 1, 64, dtype=torch.long)
        kp = torch.full((1, 1, 64), 1.0 / 64)
        return None, kt, kp, None, False
    ExLlamaV2Sampler.sample = staticmethod(_fake_sample)
    try:
        seq = torch.tensor([[1, 2, 3]], dtype=torch.long)
        logits = torch.zeros(1, 1, 64)
        for kw in ({"mirostat": True}, {"xtc_probability": 0.5},
                   {"temperature_last": True}):
            calls["sample"] = 0
            stub.sample_probs_calls = 0
            MTPMPDriver._dense_probs(logits, _settings(**kw), tok, seq, [])
            assert calls["sample"] == 1, f"{kw} must fall back to the full sampler"
            assert stub.sample_probs_calls == 0
    finally:
        extmod.exllamav2_ext = real_ext
        ExLlamaV2Sampler.sample = real_sample
    print("PASS mirostat/xtc/temperature_last fall back to the full sampler")


if __name__ == "__main__":
    test_greedy_clone_dry_base()
    test_apply_dry_penalty()
    test_dense_probs_dry_fast()
    test_dense_probs_pipeline_fallback()
    print("ALL CPU TESTS PASS")
