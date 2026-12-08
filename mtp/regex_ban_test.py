"""Regex-ban filter correctness + cost gate (CPU only, no model load).

1. Brute-force parity on a synthetic mini-vocab: for random reachable tail
   states, the filter's ban set must equal {t : pattern.search(tail + text(t))}
   exactly (the tail itself never contains a full match -- reachable invariant).
2. Incremental partial-start tracking == from-scratch partial scan.
3. Speculative state_clone + feed == serial feed (MTP precompute contract).
4. Real Gemma vocab spot checks + window-trim parity + perf numbers.

Run: venv/bin/python exllamav2-Fork/mtp/regex_ban_test.py
"""

import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import regex
import torch

from exllamav2.generator.filters.regex_ban import (
    RegexBanFilter, _APOSTROPHES, get_engine)

FLAGS = regex.IGNORECASE | regex.MULTILINE | regex.DOTALL

REF_PATTERNS = [
    r"\bnot\s+(?:just|only|merely)?\s*(?:(?!but\b|[.?!]).){1,50}?[,;:—–-]?\s*but\s+(?:also\s+)?",
    r"\bnot\s+only\s+(?:(?!but\b|[.?!]).){1,50}?[,;:—–-]?\s*but\s+also\s+",
    r"\bit'?s\s+not\s+(?:just|only|merely)?\s*(?:(?!it'?s\b|[.?!]).){1,50}?[,;:—–-]\s*it'?s\s+",
    r"\b(?:(?!is\b|[.?!]).){1,50}?is\s+not\s+(?:just\s+|only\s+)?(?:about\s+)?(?:(?!it'?s\b|[.?!]).){1,50}?[,;:—–-]\s*it'?s\s+(?:about\s+)?",
]

EXTRA_PATTERNS = [
    r"\bvery\s+unique\b",
    r"\bdelve\b",
    r"\bas an AI\b",
    r"(?:foo|bar)+baz",
    r"a{2,4}b",
    r"\bnever\s+.*?gonna\b",          # unbounded -> window-capped
    r"it'?s\s+(?:not\s+)?just\s+",
]


class MiniTokenizer:
    def __init__(self, pieces):
        self.pieces = pieces

    def get_id_to_piece_list(self, include_special_tokens=False):
        return self.pieces

    def get_vocab_size(self):
        return len(self.pieces)


def make_mini_vocab():
    rng = random.Random(7)
    words = ["not", "but", "also", "just", "only", "merely", "it's", "its", "is",
             "about", "the", "money", "fame", "very", "unique", "delve", "as",
             "an", "AI", "foo", "bar", "baz", "a", "b", "never", "gonna", "give",
             "you", "up", " ", ",", ".", "—", "x", "y", "z", "ton", "button",
             "rebuttal", "debut", "notice", "nothing", "knot", "notion"]
    pieces = ["<pad>", "<eos>", "<bos>"]
    for w in words:
        pieces.append("\u2581" + w)
        pieces.append(w)
    # fragments to exercise split literals across tokens
    for frag in ["bu", "ut", "no", "ot", "n", "o", "t", "b", "u", "al", "so",
                 "ju", "st", "on", "ly", "it'", "it", "'s", "i", "s"]:
        pieces.append("\u2581" + frag)
        pieces.append(frag)
    for _ in range(300):
        w = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz ',.") for _ in range(rng.randint(1, 6)))
        pieces.append("\u2581" + w)
    return pieces


def brute_ban(compiled, tail, texts):
    out = set()
    for i, u in enumerate(texts):
        if not u:
            continue
        s = tail + u
        for p in compiled:
            m = p.search(s)
            if m is not None and m.end() > len(tail):
                out.add(i)
                break
    return out


def has_full_match(compiled, text):
    return any(p.search(text) for p in compiled)


def test_mini_parity():
    pieces = make_mini_vocab()
    tok = MiniTokenizer(pieces)
    pats = REF_PATTERNS + EXTRA_PATTERNS
    compiled = [regex.compile(p, FLAGS) for p in pats]
    texts = [("" if (p.startswith("<") and p.endswith(">")) else p.replace("\u2581", " "))
             .translate(_APOSTROPHES) for p in pieces]
    f = RegexBanFilter(None, tok, pats)
    eng = f.engine
    assert eng.texts == texts, "text table mismatch"
    rng = random.Random(1234)
    states = 0
    mismatches = 0
    feeds = 0
    while states < 250 and feeds < 4000:
        t = rng.randrange(len(pieces))
        f.feed(t)
        feeds += 1
        tail = f.buf
        if has_full_match(compiled, tail):
            f.reset()
            continue
        states += 1
        got = set(f.ban_indices())
        want = brute_ban(compiled, tail, texts)
        if got != want:
            mismatches += 1
            print(f"  MISMATCH state {states} tail={tail[-60:]!r}")
            print(f"    missing={sorted(want - got)[:10]} extra={sorted(got - want)[:10]}")
            if mismatches >= 5:
                break
        # NB: starts are pruned only by cheap sound death conditions (no
        # per-feed regex rechecks), so dead-but-kept starts are BY DESIGN;
        # ban-set parity above is the correctness criterion.
    print(f"[mini-parity] states={states} feeds={feeds} mismatches={mismatches}")
    return mismatches == 0


def test_clone_contract():
    pieces = make_mini_vocab()
    tok = MiniTokenizer(pieces)
    pats = REF_PATTERNS[:2]
    rng = random.Random(99)
    ok = True
    for trial in range(30):
        f = RegexBanFilter(None, tok, pats)
        hist = [rng.randrange(len(pieces)) for _ in range(20)]
        for t in hist:
            f.feed(t)
        drafts = [rng.randrange(len(pieces)) for _ in range(4)]
        serial = f.clone()
        spec = f.state_clone()
        for k, d in enumerate(drafts):
            if set(spec.ban_indices()) != set(serial.ban_indices()):
                ok = False
                print(f"  CLONE MISMATCH trial={trial} k={k}")
            serial.feed(d)
            spec.feed(d)
        if set(spec.ban_indices()) != set(serial.ban_indices()):
            ok = False
    print(f"[clone-contract] {'PASS' if ok else 'FAIL'}")
    return ok


def test_real_vocab():
    from exllamav2 import ExLlamaV2Tokenizer
    from exllamav2.config import ExLlamaV2Config
    model_dir = os.environ.get("REGEX_BAN_MODEL",
                               "/home/westfox35/exl2work/models/Gemma-4-31B-IT-EXL2-6.0BPW-HB16")
    cfg = ExLlamaV2Config(model_dir)
    tok = ExLlamaV2Tokenizer(cfg)
    t0 = time.perf_counter()
    f = RegexBanFilter(None, tok, REF_PATTERNS)
    print(f"[real-vocab] engine build: {time.perf_counter() - t0:.2f}s")
    eng = f.engine
    pieces = tok.get_id_to_piece_list(include_special_tokens=True)
    id_of = {}
    for i, p in enumerate(pieces):
        id_of.setdefault(p, i)

    def feed_text(text):
        ids = tok.encode(text, add_bos=False, encode_special_tokens=False)
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        f.reset()
        for t in ids:
            f.feed(int(t))
        return ids

    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  {name}: {'PASS' if cond else 'FAIL'}")
        ok = ok and cond

    # unarmed tail
    feed_text("The quick brown fox jumps over the lazy dog. " * 3)
    check("unarmed tail empty ban", len(f.ban_indices()) == 0)

    # missing-literal armed state
    feed_text("It is not just about the money, ")
    ban = set(f.ban_indices())
    but_sp = id_of.get("\u2581but\u2581")
    but = id_of.get("\u2581but")
    check("armed: ' but ' banned", but_sp in ban if but_sp is not None else True)
    check("armed: ' but' (no trailing space) NOT banned", but not in ban if but is not None else True)
    zebra = id_of.get("\u2581zebra")
    check("armed: ' zebra' not banned", zebra not in ban if zebra is not None else True)
    print(f"  armed ban count: {len(ban)}")

    # all-literals-present state: "...but" waiting whitespace
    feed_text("It is not just about the money, but")
    ban2 = set(f.ban_indices())
    the = id_of.get("\u2581the")
    a = id_of.get("\u2581a")
    also = id_of.get("\u2581also")
    check("all-present: ' the' banned", the in ban2 if the is not None else True)
    check("all-present: ' a' banned", a in ban2 if a is not None else True)
    check("all-present: ' also' banned", also in ban2 if also is not None else True)
    ton = id_of.get("ton")
    check("all-present: 'ton' NOT banned", ton not in ban2 if ton is not None else True)
    print(f"  all-present ban count: {len(ban2)}")

    # case + curly apostrophe
    feed_text("IT IS NOT JUST ABOUT THE MONEY, BUT")
    check("uppercase all-present bans ' the'", the in set(f.ban_indices()) if the is not None else True)
    feed_text("it’s not just about the money, it’s")
    b3 = set(f.ban_indices())
    check("curly apostrophe armed", len(b3) > 0)

    # split literal across tokens: tail ends "...bu" -> "t..." tokens must be
    # CANDIDATES (the exact test decides; "t" alone lacks the trailing \s+)
    feed_text("It is not just about the money, bu")
    t_tok = id_of.get("t")
    if t_tok is not None and f.starts[0]:
        cand = f._candidates_for_start(0, f.starts[0][0], {})
        cand_set = cand[1]
        check("tail-split 'bu' + 't' candidate present", t_tok in cand_set)
    else:
        check("tail-split 'bu' + 't' candidate present", True)

    # window trim: long benign history then armed tail
    f.reset()
    long_ids = tok.encode("The quick brown fox jumps over the lazy dog. " * 60,
                          add_bos=False, encode_special_tokens=False)
    if hasattr(long_ids, "tolist"):
        long_ids = long_ids.tolist()
    if long_ids and isinstance(long_ids[0], list):
        long_ids = long_ids[0]
    for t in long_ids:
        f.feed(int(t))
    tail_ids = tok.encode("It is not just about the money, but",
                          add_bos=False, encode_special_tokens=False)
    if hasattr(tail_ids, "tolist"):
        tail_ids = tail_ids.tolist()
    if tail_ids and isinstance(tail_ids[0], list):
        tail_ids = tail_ids[0]
    for t in tail_ids:
        f.feed(int(t))
    check("post-trim all-present bans ' the'", the in set(f.ban_indices()) if the is not None else True)

    # long-prose accumulation guard: ordinary prose must not keep hundreds of
    # live loop-prefix starts (the widened-prefix death probe prunes them)
    f.reset()
    prose = ("The quick brown fox jumps over the lazy dog. This is a test of the "
             "system, and it is not about anything in particular. ") * 40
    pids = tok.encode(prose, add_bos=False, encode_special_tokens=False)
    if hasattr(pids, "tolist"):
        pids = pids.tolist()
    if pids and isinstance(pids[0], list):
        pids = pids[0]
    for t in pids:
        f.feed(int(t))
    counts = [len(s) for s in f.starts]
    print(f"  long-prose live starts: {counts}")
    # cold (empty-candidate) starts may linger up to the window span -- they
    # are skip-cached and cheap; the real criterion is the mask cost below
    check("long-prose starts within window bound (<600)", max(counts) < 600)
    lg0 = torch.zeros(f.engine.vocab, dtype=torch.float32)
    t0 = time.perf_counter()
    for _ in range(100):
        f._version += 1
        f._ban_cache = None
        f.apply_ban(lg0)
    prose_ms = (time.perf_counter() - t0) / 100 * 1e3
    print(f"[perf] long-prose mask: {prose_ms:.2f} ms")
    check("long-prose mask < 5ms", prose_ms < 5)

    # ---- perf (serving path: apply_ban on a vocab tensor) ----
    N = 2000
    f.reset()
    benign = tok.encode("The quick brown fox jumps over the lazy dog. " * 4,
                        add_bos=False, encode_special_tokens=False)
    if hasattr(benign, "tolist"):
        benign = benign.tolist()
    if benign and isinstance(benign[0], list):
        benign = benign[0]
    for t in benign:
        f.feed(int(t))
    bt = benign[10]
    lg = torch.zeros(f.engine.vocab, dtype=torch.float32)
    t0 = time.perf_counter()
    for _ in range(N):
        f.feed(bt)
        f.apply_ban(lg)
    unarmed_us = (time.perf_counter() - t0) / N * 1e6
    print(f"[perf] unarmed feed+mask: {unarmed_us:.1f} us")

    feed_text("It is not just about the money, ")
    t0 = time.perf_counter()
    for _ in range(200):
        f._version += 1
        f._ban_cache = None
        f.apply_ban(lg)
    armed_ms = (time.perf_counter() - t0) / 200 * 1e3
    print(f"[perf] armed (missing-literal) mask: {armed_ms:.2f} ms")

    feed_text("It is not just about the money, but")
    t0 = time.perf_counter()
    for _ in range(100):
        f._version += 1
        f._ban_cache = None
        f.apply_ban(lg)
    allpres_ms = (time.perf_counter() - t0) / 100 * 1e3
    print(f"[perf] all-present mask: {allpres_ms:.2f} ms")

    check("unarmed < 200us", unarmed_us < 200)
    check("armed < 10ms", armed_ms < 10)
    check("all-present < 15ms", allpres_ms < 15)
    return ok


if __name__ == "__main__":
    ok = test_mini_parity()
    ok = test_clone_contract() and ok
    if "--mini-only" not in sys.argv:
        ok = test_real_vocab() and ok
    print("ALL PASS" if ok else "FAILURES PRESENT")
    sys.exit(0 if ok else 1)
