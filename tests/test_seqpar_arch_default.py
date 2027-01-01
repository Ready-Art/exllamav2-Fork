"""Muse-Glimmer seqpar default OFF (tp_seqpar_default_off) — CPU-only, no GPU.

User A/B 2026-12-30: seqpar residual measured a LARGE gen-t/s regression on
Muse-Glimmer vs the replicated residual, so the arch defaults seqpar OFF while
Gemma-4 keeps the global default ON. An explicit EXL2_TP_SEQPAR always wins;
the tp_no_seqpar hard override (Qwen4-Exp etc.) is unchanged.

Binds the REAL decision lines from ExLlamaV2.load_tp_rank (extracted from the
model.py source, not re-implemented) against REAL ExLlamaV2ArchParams instances.
"""

import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from exllamav2.architecture import ExLlamaV2ArchParams

_MODEL_PY = os.path.join(os.path.dirname(__file__), "..", "exllamav2", "model.py")


def _decision_block() -> str:
    """Extract the seqpar decision lines from load_tp_rank (dedented)."""
    with open(_MODEL_PY, encoding = "utf-8") as f:
        lines = f.read().splitlines()
    start = next(i for i, l in enumerate(lines)
                 if l.strip().startswith("_seqpar_supported ="))
    end = next(i for i in range(start, len(lines))
               if lines[i].strip() == "self.tp_context.seqpar = False")
    return "\n".join(l[8:] for l in lines[start:end + 1])


def _resolve_seqpar(arch_string: str, env: str | None) -> bool:
    arch = ExLlamaV2ArchParams(arch_string, {})
    stub = types.SimpleNamespace(config = types.SimpleNamespace(arch = arch),
                                 tp_context = types.SimpleNamespace())
    saved = os.environ.pop("EXL2_TP_SEQPAR", None)
    if env is not None:
        os.environ["EXL2_TP_SEQPAR"] = env
    try:
        exec(compile(_decision_block(), "<model.py seqpar decision>", "exec"),
             {"os": os}, {"self": stub})
    finally:
        os.environ.pop("EXL2_TP_SEQPAR", None)
        if saved is not None:
            os.environ["EXL2_TP_SEQPAR"] = saved
    return stub.tp_context.seqpar


class TestSeqparArchDefault(unittest.TestCase):

    def test_muse_arch_flags(self):
        for s in ("MuseGlimmerForCausalLM", "MuseGlimmerForConditionalGeneration"):
            arch = ExLlamaV2ArchParams(s, {})
            self.assertTrue(arch.lm.tp_seqpar_default_off, s)
            self.assertTrue(arch.lm.tp_kv_replicate, s)
            self.assertTrue(arch.lm.supports_tp, s)
            self.assertFalse(getattr(arch.lm, "tp_no_seqpar", False), s)

    def test_gemma4_keeps_global_default(self):
        arch = ExLlamaV2ArchParams("Gemma4ForCausalLM", {})
        self.assertFalse(getattr(arch.lm, "tp_seqpar_default_off", False))

    def test_muse_default_off(self):
        for s in ("MuseGlimmerForCausalLM", "MuseGlimmerForConditionalGeneration"):
            self.assertFalse(_resolve_seqpar(s, None), s)

    def test_gemma4_default_on(self):
        self.assertTrue(_resolve_seqpar("Gemma4ForCausalLM", None))

    def test_plain_dense_default_off(self):
        # Plain head-sharded dense archs have neither tp_per_layer_geometry nor
        # tp_kv_replicate -> seqpar must default OFF (the load assert would fire).
        for s in ("LlamaForCausalLM", "MistralForCausalLM", "Qwen3ForCausalLM"):
            arch = ExLlamaV2ArchParams(s, {})
            self.assertFalse(getattr(arch.lm, "tp_per_layer_geometry", False), s)
            self.assertFalse(getattr(arch.lm, "tp_kv_replicate", False), s)
            self.assertFalse(_resolve_seqpar(s, None), s)

    def test_plain_dense_explicit_env_wins(self):
        self.assertTrue(_resolve_seqpar("LlamaForCausalLM", "1"))
        self.assertFalse(_resolve_seqpar("LlamaForCausalLM", "0"))

    def test_explicit_env_wins(self):
        self.assertTrue(_resolve_seqpar("MuseGlimmerForCausalLM", "1"))
        self.assertFalse(_resolve_seqpar("MuseGlimmerForCausalLM", "0"))
        self.assertFalse(_resolve_seqpar("Gemma4ForCausalLM", "0"))
        self.assertTrue(_resolve_seqpar("Gemma4ForCausalLM", "1"))

    def test_no_seqpar_hard_override_unchanged(self):
        arch = ExLlamaV2ArchParams("Qwen4ExpForCausalLM", {})
        self.assertTrue(arch.lm.tp_no_seqpar)
        self.assertFalse(_resolve_seqpar("Qwen4ExpForCausalLM", None))
        self.assertFalse(_resolve_seqpar("Qwen4ExpForCausalLM", "1"))


if __name__ == "__main__":
    unittest.main(verbosity = 2)
