"""CPU tests for streaming EOS ordering (upstream exllamav3 6225815 + 4c1f7b5).

Drives ExLlamaV2StreamingGenerator._stream with a scripted _gen_single_token and
a tiny tokenizer (no model/cache). Validates:
  - stop token flushes a held banned-prefix (text AND tokens), no stop-token piece;
  - filter-EOS trims a stop string completed on the final token;
  - filter-EOS flushes a partial banned prefix instead of holding past the limit.
Run on the rig (ext built): CUDA_VISIBLE_DEVICES= python tests/test_stream_eos_order.py
"""
import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exllamav2.generator.streaming import ExLlamaV2StreamingGenerator as SG


class FakeTok:
    pieces = ["a", "b", "<eos>", "c", "x"]

    def get_id_to_piece_list(self, decode_special_tokens):
        if decode_special_tokens:
            return list(self.pieces)
        return [("" if i == 2 else p) for i, p in enumerate(self.pieces)]

    def decode(self, ids, decode_special_tokens=False):
        pl = self.get_id_to_piece_list(decode_special_tokens)
        return ["".join(pl[int(t)] for t in ids.flatten())]


class _Cache:
    current_seq_len = 1


def make_gen(script, stop_tokens=(2,), stop_strings=(), banned_strings=(), decode_special=False):
    g = object.__new__(SG)
    g.tokenizer = FakeTok()
    g.decode_special_tokens = decode_special
    g.stop_tokens = set(stop_tokens)
    g.return_probabilities = False
    g.return_top_tokens = 0
    g.return_logits = False
    g.no_tokens = torch.empty((1, 0), dtype=torch.long)
    g.no_probs = torch.empty((1, 0), dtype=torch.float)
    g.no_ptokens = torch.empty((1, 0, 0), dtype=torch.long)
    g.no_pprobs = torch.empty((1, 0, 0), dtype=torch.float)
    g.no_logits = torch.empty((0, 32), dtype=torch.float)
    g.held_text = ""
    g.held_tokens = g.no_tokens
    g.held_probs = g.no_probs
    g.held_ptokens = g.no_ptokens
    g.held_pprobs = g.no_pprobs
    g.held_logits = g.no_logits
    g.heal_next_token = False
    g.first_token = True
    g.filters = []
    g.settings = None
    g.sequence_ids = torch.tensor([[0]], dtype=torch.long)
    g.cache = _Cache()
    g.ban_checkpoint = None
    g.blocked_tokens = []
    g.blocked_position = -1
    g.current_blocked_tokens = []
    g.reuse_logits = None
    g.future_logits = None
    g.future_tokens = None
    g.mtp_state = None
    g.mtp_pending_logits = None
    g.mtp_pending_tokens = []
    g.mtp_pending_pos = 0
    g.mtp_base_logits = None
    g.mtp_pending_decided = False
    g.mtp_pending_probs = []
    g.banned_strings = [s.lower() for s in banned_strings]
    g.banned_strings_utf32_buffer, g.banned_strings_utf32_offsets = SG.strings_to_utf32(g, g.banned_strings)
    g.stop_strings = set(stop_strings)
    g.stop_strings_utf32_buffer, g.stop_strings_utf32_offsets = SG.strings_to_utf32(g, list(g.stop_strings))
    g._script = list(script)
    g._i = 0

    def gen(settings, prefix_token=None):
        t, eos = g._script[g._i]
        g._i += 1
        tok = torch.tensor([[t]], dtype=torch.long)
        return tok, None, None, None, eos, torch.empty((1, 1, 32)), None

    g._gen_single_token = gen
    return g


def run(g):
    out = []
    for _ in range(len(g._script)):
        text, eos, toks, probs, pt, pp, lg, extra = SG._stream(g)
        out.append((text, eos, int(toks.shape[-1]), extra))
        if eos:
            break
    return out


def test_stop_token_flushes_banned_prefix():
    g = make_gen([(0, False), (2, True)], banned_strings=["abc"], decode_special=True)
    out = run(g)
    assert out[0] == ("", False, 0, None), out[0]          # "a" held (prefix of abc)
    text, eos, ntok, _ = out[-1]
    assert eos is True and text == "a" and ntok == 1, out[-1]
    assert "<eos>" not in text
    assert g.held_text == "" and g.held_tokens.shape[-1] == 0


def test_filter_eos_trims_completed_stop_string():
    g = make_gen([(0, False), (1, True)], stop_strings=["ab"])
    out = run(g)
    assert out[0][0] == "" and out[0][1] is False         # "a" held (prefix of ab)
    text, eos, _, _ = out[-1]
    assert eos is True and text == "", out[-1]            # "ab" stop string trimmed


def test_filter_eos_flushes_partial_banned_prefix():
    g = make_gen([(0, False), (1, True)], banned_strings=["abc"])
    out = run(g)
    assert out[0][0] == "" and out[0][1] is False         # "a" held
    text, eos, ntok, _ = out[-1]
    assert eos is True and text == "ab" and ntok == 2, out[-1]   # partial flushed at limit


def test_complete_banned_string_suppressed():
    g = make_gen([(0, False), (1, False), (3, False), (4, False)], banned_strings=["abc"])
    out = run(g)
    # "abc" completes on token 3 -> rewound + suppressed; then "x" streams.
    assert any(e and e.get("suppressed") == "abc" for _, _, _, e in out), out
    assert g.held_text == "" or "abc" not in g.held_text


if __name__ == "__main__":
    test_stop_token_flushes_banned_prefix()
    test_filter_eos_trims_completed_stop_string()
    test_filter_eos_flushes_partial_banned_prefix()
    test_complete_banned_string_suppressed()
    print("test_stream_eos_order: ALL PASS")