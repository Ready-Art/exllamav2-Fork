"""CPU tests: DRY must not penalize the thought channel (only the answer).

Repetition penalties applied to private reasoning suppress/derail thinking
several replies in. _dry_in_thought tracks the thought-vs-answer phase
incrementally (32-token special-token-decode window, same logic as the
reasoning-budget observer) and apply_dry skips the penalty while in thought.

Usage: cd exllamav2-Fork && python tests/test_dry_thought_gate.py
"""
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exllamav2.generator.sampler import ExLlamaV2Sampler

OPENER = " to=self<|message|>"
CLOSER = "<|eom|>"
ANSWER = " to=user<|message|>"


class _Tok:
    actual_vocab_size = 128
    extended_id_to_piece = {}
    SPECIAL = {100: OPENER, 101: CLOSER, 102: ANSWER}
    def get_id_to_piece_list(self, include_special_tokens=False):
        return [self.SPECIAL.get(i, f"w{i}") for i in range(128)]
    def decode(self, ids, decode_special_tokens=False):
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        out = []
        for i in ids:
            p = self.SPECIAL.get(i, f"w{i}")
            if not decode_special_tokens and i in self.SPECIAL:
                p = ""
            out.append(p)
        return "".join(out)


def _settings():
    s = ExLlamaV2Sampler.Settings()
    s.reasoning_start_tag = OPENER
    s.reasoning_end_tag = CLOSER
    s.reasoning_channel_tag = " to="
    s.reasoning_self_channel = " to=self"
    s.dry_multiplier = 0.8
    s.dry_base = 1.75
    s.dry_allowed_length = 2
    s.dry_range = 0
    s.dry_sequence_breakers = set()
    return s


def test_phase_tracking():
    tok = _Tok()
    s = _settings()
    f = ExLlamaV2Sampler._dry_in_thought
    assert f(s, tok, torch.tensor([[1, 2, 3]])) is False
    assert f(s, tok, torch.tensor([[1, 2, 3, 100]])) is True          # opener
    assert f(s, tok, torch.tensor([[1, 2, 3, 100, 4, 5, 6]])) is True  # thought body
    assert f(s, tok, torch.tensor([[1, 2, 3, 100, 4, 5, 6, 101]])) is False  # closer
    assert f(s, tok, torch.tensor([[1, 2, 3, 100, 4, 5, 6, 101, 7, 8]])) is False
    assert f(s, tok, torch.tensor([[1, 2, 3, 100, 4, 5, 6, 101, 7, 8, 100]])) is True  # re-open
    assert f(s, tok, torch.tensor([[1, 2, 3, 100, 4, 5, 6, 101, 7, 8, 100, 9, 102]])) is False  # transition out
    print("PASS phase tracking: answer/thought/closer/re-open/transition")


def test_dry_skips_thought():
    tok = _Tok()
    # repeated 3-gram [5,6,7] earlier; in ANSWER it penalizes the continuation (3).
    answer_seq = torch.tensor([[1, 2, 5, 6, 7, 3, 4, 5, 6, 7]])
    s = _settings()
    lg = torch.zeros(1, 1, 128)
    ExLlamaV2Sampler.apply_dry(s, tok, answer_seq, lg)
    assert lg[0, 0, 3] < 0, "answer-phase repetition must be penalized"
    # Same content but inside an OPEN thought channel -> no penalty at all.
    s2 = _settings()
    thought_seq = torch.tensor([[1, 2, 5, 6, 7, 3, 4, 5, 6, 7, 100, 8, 9]])
    lg2 = torch.zeros(1, 1, 128)
    ExLlamaV2Sampler.apply_dry(s2, tok, thought_seq, lg2)
    assert float(lg2.abs().sum()) == 0.0, "DRY must not touch logits inside thought"
    print("PASS apply_dry penalizes answer repetition but skips thought entirely")


def test_no_reasoning_tags_unchanged():
    tok = _Tok()
    s = _settings()
    s.reasoning_start_tag = None
    seq = torch.tensor([[1, 2, 5, 6, 7, 3, 4, 5, 6, 7]])
    lg = torch.zeros(1, 1, 128)
    ExLlamaV2Sampler.apply_dry(s, tok, seq, lg)
    assert lg[0, 0, 3] < 0, "without reasoning tags DRY behaves as before"
    print("PASS no reasoning tags -> DRY unchanged")


if __name__ == "__main__":
    test_phase_tracking()
    test_dry_skips_thought()
    test_no_reasoning_tags_unchanged()
    print("ALL CPU TESTS PASS")
