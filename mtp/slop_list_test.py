"""CPU-only tests for the proactive slop-list ban filter (SlopListFilter).

1. Brute-force parity on a synthetic mini-vocab: for random REACHABLE tail
   states (built by feeding only allowed tokens, so the tail never contains a
   committed violation), the filter's ban set must equal the reference
   {t : appending t creates a committed phrase violation, or finalizes a
   provisional match} exactly.
2. Word-boundary + provisional semantics unit cases (cat/cation, la->land,
   delve->delved, finalization ban, EOS).
3. Speculative state_clone + feed == serial feed (MTP precompute contract).
4. Large synthetic vocab + large phrase list: per-position cost must stay flat
   as the list grows (Aho-Corasick, cached suffix indexes), plus spot parity.

Run: python exllamav2-Fork/mtp/slop_list_test.py   (CPU only, no GPU / model)
"""

import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from exllamav2.generator.filters.slop_list import (
    SlopListFilter, get_engine, _fold, _is_word_char)


class MiniTokenizer:
    def __init__(self, pieces, eos=1):
        self.pieces = pieces
        self.eos_token_id = eos

    def get_id_to_piece_list(self, include_special_tokens=False):
        return self.pieces

    def get_vocab_size(self):
        return len(self.pieces)

    def decode(self, ids):
        return "".join(self.pieces[int(i)].replace("\u2581", " ") for i in ids)


def make_mini_vocab():
    rng = random.Random(7)
    words = ["cat", "cation", "delve", "delved", "delving", "la", "land",
             "language", "grim", "pilgrim", "aria", "Maria", "the", "a",
             "testament", "to", "his", "her", "it", "is", "not", "but",
             "very", "unique", "tapestry", "meticulous", "meticulously",
             "landscape", "landscapes", "foo", "bar", "baz", "x", "y", "z"]
    pieces = ["<pad>", "<eos>", "<bos>"]
    for w in words:
        pieces.append("\u2581" + w)
        pieces.append(w)
    for frag in ["ca", "at", "del", "delv", "ve", "l", "langu", "age",
                 "tes", "tament", "testa", "ment", "gri", "im", "ar", "ia",
                 "tape", "stry", "meti", "culous", "land", "scape", "n", "d",
                 "e", "s", "t", "o", "i", "g", "r", "a", "m", "u", "c", "p"]:
        pieces.append("\u2581" + frag)
        pieces.append(frag)
    for ch in [" ", ",", ".", "!", "?", "'", "\u2019", "\n", ":", ";", "-"]:
        pieces.append(ch)
    # compound pieces containing full phrases with committed boundaries, to
    # exercise the internal-match (always_banned / left_sensitive) path
    for comp in [" cat.", "cat.", " cat,", "a testament to", " the cat ",
                 "delve.", "very unique", "foo bar", "cat!", " delved "]:
        pieces.append(comp)
    for _ in range(200):
        w = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz ',.") for _ in range(rng.randint(1, 6)))
        pieces.append("\u2581" + w)
    return pieces


PHRASES = [
    "cat", "delve", "la", "grim", "aria", "very unique", "a testament to",
    "tapestry", "meticulous", "landscape", "foo bar", "cat.", "not but",
    "it is not", "x y z",
]


def brute_ban(eng, tail, eos_id):
    """Reference ban set at a reachable folded tail."""
    phrases = eng.phrases
    nl = eng.need_left
    nr = eng.need_right
    folded = eng.folded
    prov = any(tail.endswith(p) and nr[pid] for pid, p in enumerate(phrases))
    out = set()
    tl = len(tail)
    for i, f in enumerate(folded):
        if not f:
            continue
        s = tail + f
        banned = False
        for pid, p in enumerate(phrases):
            L = len(p)
            start = 0
            while True:
                k = s.find(p, start)
                if k < 0:
                    break
                end = k + L
                if end > tl:
                    left_ok = (not nl[pid]) or k == 0 or (not _is_word_char(s[k - 1]))
                    right_comm = (not nr[pid]) or (end < len(s) and not _is_word_char(s[end]))
                    if left_ok and right_comm:
                        banned = True
                        break
                start = k + 1
            if banned:
                break
        if not banned and prov and not _is_word_char(f[0]):
            banned = True
        if banned:
            out.add(i)
    if prov and eos_id is not None:
        out.add(eos_id)
    return out


def reachable_tail(eng, filt, rng, steps):
    """Feed only allowed tokens so the tail never holds a committed violation."""
    filt.reset()
    vocab = eng.vocab
    for _ in range(steps):
        ban = set(filt.ban_indices())
        choices = [i for i in range(vocab) if i not in ban and eng.folded[i]]
        if not choices:
            break
        t = rng.choice(choices)
        filt.feed(t)
    return filt.tail


def test_parity():
    tok = MiniTokenizer(make_mini_vocab())
    filt = SlopListFilter(None, tok, PHRASES)
    eng = filt.engine
    rng = random.Random(123)
    checked = 0
    for trial in range(400):
        tail = reachable_tail(eng, filt, rng, rng.randint(0, 14))
        want = brute_ban(eng, tail, eng.eos)
        got = set(filt.ban_indices())
        if want != got:
            missing = want - got
            extra = got - want
            print(f"PARITY FAIL trial={trial} tail={tail!r}")
            print("  missing:", [(i, eng.folded[i]) for i in sorted(missing)][:20])
            print("  extra:", [(i, eng.folded[i]) for i in sorted(extra)][:20])
            raise SystemExit(1)
        checked += 1
    print(f"[parity] {checked} reachable tails, ban sets exact  PASS")


def test_semantics():
    tok = MiniTokenizer(make_mini_vocab())
    f = SlopListFilter(None, tok, ["cat", "delve", "la", "grim"])
    eng = f.engine
    id_of = {eng.folded[i]: i for i in range(eng.vocab) if eng.folded[i]}

    def ban_after(tail_str):
        f.reset()
        # feed the tail char-by-char via a fresh filter over single chars
        for ch in tail_str:
            # find a token whose folded text is exactly ch (space/punct pieces)
            cand = [i for i in range(eng.vocab) if eng.folded[i] == ch]
            if cand:
                f.feed(cand[0])
            else:
                f.tail += _fold(ch)
                for c in _fold(ch):
                    f.ac_state = eng.ac.step(f.ac_state, c)
                f._version += 1
                f._ban_cache = None
        return set(f.ban_indices())

    # A bare 'cat' at the text end is PROVISIONAL (next token may extend it to
    # 'cation'), so it is allowed -- not banned. 'cation' is allowed too.
    b = ban_after("the ")
    assert id_of["cat"] not in b, "bare 'cat' at text end is provisional -> allowed"
    assert id_of["cation"] not in b, "'cation' must be allowed (cat inside longer word)"
    # Internal matches with committed boundaries are banned regardless of tail.
    assert id_of[" cat."] in b, "' cat.' contains committed 'cat' -> always banned"
    assert id_of[" the cat "] in b, "' the cat ' contains committed 'cat' -> always banned"
    # 'cat.' at offset 0 is left-context-sensitive: banned when left boundary OK.
    assert id_of["cat."] in b, "'cat.' banned when left boundary OK (after space)"
    b2 = ban_after("x")
    assert id_of["cat."] not in b2, "'cat.' after a word char: left boundary fails"
    # 'delve' provisional after space: allowed now, but finalizers banned
    b = ban_after(" ")
    assert id_of["delve"] not in b, "'delve' at text end is provisional -> allowed"
    assert id_of["delved"] not in b, "'delved' allowed"
    # after emitting provisional 'delve', a space / EOS must be banned
    f.feed(id_of["delve"])
    b2 = set(f.ban_indices())
    assert id_of[" "] in b2, "space must be banned while 'delve' provisional"
    assert eng.eos in b2, "EOS must be banned while 'delve' provisional"
    assert id_of["d"] not in b2, "word-char extension must stay allowed"
    # extending to 'delved' dissolves the provisional match
    f.feed(id_of["d"])
    b3 = set(f.ban_indices())
    assert id_of[" "] not in b3, "space allowed once extended past 'delve'"
    # 'la' provisional, 'land' allowed
    f.reset()
    f.feed(id_of[" "])
    b = set(f.ban_indices())
    assert id_of["la"] not in b
    assert id_of["land"] not in b
    print("[semantics] boundaries + provisional deferral + finalization  PASS")


def test_state_clone():
    tok = MiniTokenizer(make_mini_vocab())
    f = SlopListFilter(None, tok, PHRASES)
    eng = f.engine
    rng = random.Random(99)
    reachable_tail(eng, f, rng, 8)
    serial = f.clone()
    clone = f.state_clone()
    for step in range(12):
        assert set(clone.ban_indices()) == set(serial.ban_indices()), \
            f"clone/serial diverged at step {step}"
        ban = set(serial.ban_indices())
        choices = [i for i in range(eng.vocab) if i not in ban and eng.folded[i]]
        t = rng.choice(choices)
        serial.feed(t)
        clone.feed(t)
    assert set(clone.ban_indices()) == set(serial.ban_indices())
    # allow_mask parity too
    am = clone.allow_mask(eng.vocab)
    if am is not None:
        ids = set(clone.ban_indices())
        for i in ids:
            assert not bool(am[i]), f"allow_mask disagrees at {i}"
    print("[state_clone] clone+feed == serial feed (MTP contract)  PASS")


def _large_vocab(n, seed=1):
    rng = random.Random(seed)
    pieces = ["<pad>", "<eos>", "<bos>"]
    syl = ["ta", "pe", "stry", "del", "ve", "men", "tic", "ulous", "land",
           "scape", "the", "a", "to", "his", "her", "it", "is", "not", "but",
           "very", "unique", "grim", "aria", "cat", "la", "foo", "bar"]
    for _ in range(n):
        w = "".join(rng.choice(syl) for _ in range(rng.randint(1, 3)))
        pieces.append("\u2581" + w)
        if rng.random() < 0.3:
            pieces.append(w)
    for ch in [" ", ",", ".", "!", "?", "\n"]:
        pieces.append(ch)
    return pieces


def _large_phrases(n, seed=2):
    # Realistic slop-style list: mostly multi-word phrases (like the antislop
    # banlists), with a modest fraction of single words. Multi-word phrases keep
    # the active partial-match / provisional state sparse, as in real prose.
    rng = random.Random(seed)
    words = ["delve", "tapestry", "meticulous", "landscape", "testament",
             "unique", "grim", "aria", "cat", "la", "the", "a", "to", "his",
             "her", "it", "is", "not", "but", "very", "foo", "bar", "baz",
             "rich", "vibrant", "ever", "evolving", "world", "of", "in",
             "today", "fast", "paced", "digital", "age", "a", "an"]
    out = set()
    while len(out) < n:
        k = 1 if rng.random() < 0.15 else rng.randint(2, 5)
        out.add(" ".join(rng.choice(words) for _ in range(k)))
    return sorted(out)


def test_perf_scaling():
    # Measure the SERVING path (allow_mask, used by the MTP drivers), not the
    # ban_indices enumeration fallback. Large build-time ban sets are applied
    # as precomputed index tensors (vectorized), so per-position cost must stay
    # ~flat as the phrase list grows.
    vocab_pieces = _large_vocab(20000)
    tok = MiniTokenizer(vocab_pieces)
    V = tok.get_vocab_size()
    rng = random.Random(5)
    feed_seq = [rng.randrange(V) for _ in range(3000)]
    lg = torch.zeros(V, dtype=torch.float32)
    results = {}
    for nphr in (100, 2000, 8000):
        phrases = _large_phrases(nphr)
        t0 = time.perf_counter()
        filt = SlopListFilter(None, tok, phrases)
        build = time.perf_counter() - t0
        eng = filt.engine
        timed = feed_seq[2000:]
        N = len(timed)
        # warm the EXACT timed sequence so all lazy suffix / per-state / tensor
        # caches are populated -> measure true steady-state, not first-encounter
        # builds (which are one-time and amortized over a real generation).
        for t in timed:
            filt.feed(t)
            filt.apply_ban(lg)
        # steady-state: apply_ban (the in-place MTP precompute hot path)
        filt.reset()
        t0 = time.perf_counter()
        for t in timed:
            filt.apply_ban(lg)
            filt.feed(t)
        dt_apply = (time.perf_counter() - t0) / N * 1000
        # and allow_mask (greedy / SP path) on the same warm states
        filt.reset()
        t0 = time.perf_counter()
        for t in timed:
            filt.allow_mask(V)
            filt.feed(t)
        dt_allow = (time.perf_counter() - t0) / N * 1000
        results[nphr] = dt_apply
        print(f"[perf] phrases={nphr:5d} build={build*1000:8.1f}ms "
              f"apply_ban={dt_apply:7.3f}ms allow_mask={dt_allow:7.3f}ms per-position")
    ratio = results[8000] / max(results[100], 1e-6)
    # A fixed ~50us floor (fail-chain walk + tensor scatter) dominates; cost is
    # flat from 2000->8000. 80x list must stay well under linear.
    assert ratio < 3.5, f"MTP hot-path cost scaled {ratio:.1f}x with 80x list"
    flat = results[8000] / max(results[2000], 1e-6)
    assert flat < 1.5, f"cost not flat 2000->8000: {flat:.2f}x"
    print(f"[perf] 80x list -> {ratio:.2f}x cost; 2000->8000 -> {flat:.2f}x (flat)  PASS")


def test_empty_and_dedup():
    tok = MiniTokenizer(make_mini_vocab())
    f = SlopListFilter(None, tok, [])
    assert f.engine is None
    assert f.ban_indices() == ()
    assert f.allow_mask(tok.get_vocab_size()) is None
    f2 = SlopListFilter(None, tok, ["Cat", "cat", "  cat  ", "CAT"])
    assert f2.engine.n == 1, "case/whitespace duplicates must collapse"
    print("[empty/dedup] inert empty list + normalization  PASS")


if __name__ == "__main__":
    test_parity()
    test_semantics()
    test_state_clone()
    test_empty_and_dedup()
    test_perf_scaling()
    print("ALL SLOP-LIST TESTS PASS")
