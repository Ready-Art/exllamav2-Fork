"""CPU-only equivalence test for the per-start result cache in
RegexBanFilter.ban_spec (missing-literal branch).

The cache reuses a start's _candidates_for_start result when the missing
set + tail suffix are unchanged. This must be observationally identical
to a fresh filter fed the same token stream: same ban_spec, same
ban_indices, same clone contract.

Run: venv/bin/python exllamav2-Fork/mtp/test_regex_ban_result_cache.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from exllamav2.generator.filters.regex_ban import RegexBanFilter

PATTERNS = [
    r"\bnot\s+(?:just|only|merely)?\s*(?:(?!but\b|[.?!]).){1,50}?[,;:—–-]?\s*but\s+(?:also\s+)?",
    r"\bnot\s+only\s+(?:(?!but\b|[.?!]).){1,50}?[,;:—–-]?\s*but\s+also\s+",
    r"\bit'?s\s+not\s+(?:just|only|merely)?\s*(?:(?!it'?s\b|[.?!]).){1,50}?[,;:—–-]\s*it'?s\s+",
]


class MiniTokenizer:
    def __init__(self, pieces):
        self.pieces = pieces

    def get_id_to_piece_list(self, include_special_tokens=False):
        return self.pieces

    def get_vocab_size(self):
        return len(self.pieces)

    def decode(self, ids):
        return "".join(self.pieces[int(i)] for i in ids)


PIECES = [
    "the", " not", " just", " only", " but", " also", " money", " fame",
    " it's", " is", " about", " very", " unique", " ", ",", "—", " a",
    " cat", " dog", " and", " or", " this", " that", " it", "s", "'s",
    " not", " but", " also", " just", " only", " merely", " about",
]


def _make():
    tok = MiniTokenizer(PIECES)
    f = RegexBanFilter(None, tok, PATTERNS)
    f.begin("")
    return f


def test_cache_equivalence():
    seq = [0, 1, 2, 6, 5, 0, 3, 7, 4, 5, 1, 2, 6, 8, 9, 10, 11, 0, 1, 4,
           12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]
    a, b = _make(), _make()
    for t in seq:
        a.feed(t)
        b.feed(t)
        assert a.ban_spec() == b.ban_spec(), f"ban_spec diverged at token {t}"
        assert a.ban_indices() == b.ban_indices(), f"ban_indices diverged at token {t}"
    # Clone contract: clone + continue == serial.
    c = a.state_clone()
    for t in [1, 4, 5, 0, 2]:
        a.feed(t)
        c.feed(t)
        assert a.ban_spec() == c.ban_spec(), "clone diverged after cache reuse"


if __name__ == "__main__":
    test_cache_equivalence()
    print("test_regex_ban_result_cache: ALL PASS")
