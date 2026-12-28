r"""Proactive slop-list (word / phrase) banning as a logit-mask filter.

The word-list counterpart of RegexBanFilter, mirroring the antislop-vllm
reference's SlopPhraseValidator semantics (exact phrase matching, case-folded,
typographic apostrophes/quotes folded, word-boundary aware) but enforced
PROACTIVELY: at every sampling position it masks exactly the tokens whose
decoded text would create a banned-phrase violation against the generated tail.
Because banned tokens are never emitted there is no detect-and-rewind /
backtracking loop, so the feature composes with speculative decoding
(MTP/EAGLE/DFlash), tensor parallelism and multi-batch exactly like RegexBanFilter
(`is_ban_filter` marks it for the drivers' stateful-precompute fast path).

Matching semantics (faithful to the reference):
  * Phrases are lower-cased and typographic apostrophes/quotes folded to ASCII
    one-char-for-one-char (offset preserving).
  * A phrase occurrence is a violation only when it is bookended by non-word
    chars on the sides whose edge char is a word char (Unicode L/N/M). "cat"
    does not fire inside "cation"; a phrase ending in punctuation needs no right
    neighbour.
  * A match whose right edge is the end of the generated text and whose last
    char is a word char is PROVISIONAL: the next token may extend the word
    ("la" -> "land"), so the completing token is allowed, but the filter then
    bans the tokens that would FINALIZE it (any token starting with a non-word
    char, plus EOS) until the word is extended past the phrase. This is the
    proactive equivalent of the reference's deferred trailing partial-word
    match, and avoids over-banning legitimate words that merely start with a
    banned short phrase.

Performance design (the point of this filter -- large lists stay cheap):
  * An Aho-Corasick automaton over the whole phrase list scans text in O(chars)
    INDEPENDENT of the number of phrases. The tail is fed incrementally (one
    automaton step per emitted char); the active partial matches are the current
    state's failure-link chain, which is short in ordinary prose.
  * Continuation completions (a phrase started in the tail, finished by the next
    token) reduce to "token starts with the phrase's remaining suffix". The
    suffix -> completing-token set depends ONLY on the suffix, so it is built
    once and cached engine-wide (shared across rows / positions / state clones),
    then unioned per active state. Per-state continuation bans are likewise
    cached. No per-token full-list scan ever happens on the serving path.
  * Tokens that contain a full phrase internally are classified once at build
    time into an unconditional ban set and a left-context-sensitive set; both
    are applied as precomputed index tensors (vectorized), never materialized
    into per-position Python sets.
  * Unarmed / clean-prose steps cost a short failure-chain walk plus a couple of
    cached-set lookups -- tens of microseconds, comparable to RegexBanFilter.

The tail is kept to a window of max_phrase_len + a lead char (for the left
boundary); the automaton state is unaffected by trimming.
"""

from __future__ import annotations

import threading
import unicodedata
from collections import deque
from functools import lru_cache

import torch

from exllamav2.generator.filters.base import ExLlamaV2Filter
from exllamav2.generator.filters.regex_ban import _Engine as _RegexTextEngine


# One-to-one typographic apostrophe/quote fold (offset preserving), as in the
# reference slop_helpers.fold_for_matching.
_FOLD_TABLE = str.maketrans({
    "\u2019": "'", "\u2018": "'", "\u02bc": "'",
    "\u201c": '"', "\u201d": '"',
})


def _fold(text):
    """Lower-case + fold quotes WITHOUT changing length (str.lower can lengthen
    e.g. 'İ', which would shift every later match offset)."""
    text = text.translate(_FOLD_TABLE)
    lowered = text.lower()
    if len(lowered) == len(text):
        return lowered
    return "".join(c.lower() if len(c.lower()) == 1 else c for c in text)


@lru_cache(maxsize=65536)
def _is_word_char(ch):
    """Word char = Unicode general category L (letter), N (number) or M (mark),
    as in the reference (covers diacritics + CJK). Empty -> False."""
    if not ch:
        return False
    cat = unicodedata.category(ch)
    return bool(cat) and cat[0] in ("L", "N", "M")


class _AC:
    """Aho-Corasick automaton: goto / failure / output + dictionary-suffix links."""

    def __init__(self, phrases):
        self.goto = [{}]
        self.fail = [0]
        self.out = [[]]          # state -> phrase ids ending exactly here
        self.depth = [0]
        self.dlink = [0]         # nearest proper-suffix state with an output
        for pid, p in enumerate(phrases):
            s = 0
            for ch in p:
                nxt = self.goto[s].get(ch)
                if nxt is None:
                    nxt = len(self.goto)
                    self.goto[s][ch] = nxt
                    self.goto.append({})
                    self.fail.append(0)
                    self.out.append([])
                    self.depth.append(self.depth[s] + 1)
                    self.dlink.append(0)
                s = nxt
            self.out[s].append(pid)
        q = deque()
        for ch, s in self.goto[0].items():
            self.fail[s] = 0
            q.append(s)
        while q:
            r = q.popleft()
            for ch, s in self.goto[r].items():
                q.append(s)
                f = self.fail[r]
                while f and ch not in self.goto[f]:
                    f = self.fail[f]
                fs = self.goto[f].get(ch, 0)
                self.fail[s] = 0 if fs == s else fs
                f2 = self.fail[s]
                self.dlink[s] = f2 if self.out[f2] else self.dlink[f2]

    def step(self, s, ch):
        while s and ch not in self.goto[s]:
            s = self.fail[s]
        return self.goto[s].get(ch, 0)

    def outputs(self, s):
        """Phrase ids ending at the current position (output + dict-suffix chain)."""
        t = s if self.out[s] else self.dlink[s]
        while t:
            yield from self.out[t]
            t = self.dlink[t]


# Text table is tokenizer-scoped and expensive to build (per-token decode on the
# non-sentencepiece branch). Cache it per tokenizer so changing the phrase list
# does not re-decode the vocab.
_TEXT_TABLES = {}
_TEXT_TABLES_LOCK = threading.Lock()


def _get_text_table(tokenizer):
    key = id(tokenizer)
    with _TEXT_TABLES_LOCK:
        tt = _TEXT_TABLES.get(key)
        if tt is None:
            texts, _ = _RegexTextEngine._build_text_table(tokenizer)
            folded = [_fold(t) for t in texts]
            tt = (texts, folded)
            _TEXT_TABLES[key] = tt
        return tt


class _SlopEngine:
    """Shared, tokenizer-scoped compiled state: the phrase automaton, the token
    text table, the internal-match ban sets and the lazy suffix / per-state
    continuation indexes. Built once per (tokenizer, phrase set)."""

    def __init__(self, tokenizer, phrases):
        self.tokenizer = tokenizer
        self.phrases = phrases
        self.n = len(phrases)
        self.plen = [len(p) for p in phrases]
        self.need_left = [_is_word_char(p[0]) for p in phrases]
        self.need_right = [_is_word_char(p[-1]) for p in phrases]
        self.ac = _AC(phrases)
        self.maxlen = max(self.plen, default=0)
        self.window = self.maxlen + 1
        try:
            self.eos = int(tokenizer.eos_token_id)
        except Exception:
            self.eos = None

        texts, folded = _get_text_table(tokenizer)
        self.texts = texts
        self.folded = folded
        self.vocab = len(texts)

        # state -> phrase ids for which the state's string is a PROPER prefix
        # (continuation candidates). The full-phrase state is excluded: a tail
        # ending in the whole phrase is a completed match, not a partial one.
        self.state_phrases = {}
        for pid, p in enumerate(phrases):
            s = 0
            for ch in p[:-1]:
                s = self.ac.goto[s][ch]
                self.state_phrases.setdefault(s, []).append(pid)

        # first-character index (token ids grouped by their first folded char)
        fc = {}
        for i, f in enumerate(folded):
            if f:
                fc.setdefault(f[0], []).append(i)
        self._first_char = {c: tuple(v) for c, v in fc.items()}
        self.nonword_first_chars = frozenset(
            c for c in self._first_char if not _is_word_char(c))
        # provisional-finalization ban set: every token starting with a non-word
        # char (applied as ONE precomputed tensor, not a per-char scatter loop)
        nw = set()
        for c in self.nonword_first_chars:
            nw.update(self._first_char[c])
        self.nonword_start_ids = frozenset(nw)

        # internal-match classification (one-time scan of every token text)
        always = set()
        left_sens = set()
        for i, f in enumerate(folded):
            if not f or len(f) < min(self.plen, default=1):
                continue
            s = 0
            for j, ch in enumerate(f):
                s = self.ac.step(s, ch)
                for pid in self.ac.outputs(s):
                    L = self.plen[pid]
                    off = j + 1 - L
                    if off < 0:
                        continue
                    end = off + L
                    nl = self.need_left[pid]
                    nr = self.need_right[pid]
                    if not nl:
                        left_ok, left_ctx = True, False
                    elif off > 0:
                        left_ok, left_ctx = not _is_word_char(f[off - 1]), False
                    else:
                        left_ok, left_ctx = False, True
                    if not nr:
                        right_committed = True
                    elif end < len(f):
                        right_committed = not _is_word_char(f[end])
                    else:
                        right_committed = False   # provisional at token end
                    if right_committed:
                        if left_ok:
                            always.add(i)
                        elif left_ctx:
                            left_sens.add(i)
        self.always_banned = frozenset(always)
        self.left_sensitive = frozenset(left_sens)

        self.nonword_first_chars_tuple = tuple(sorted(self.nonword_first_chars))

        self._lock = threading.Lock()
        self._cont_cache = {}        # (suffix, need_right) -> completing token ids
        self._state_cont_cache = {}  # ac state -> union of continuation bans
        self._state_cont_tensors = {}  # (state, vocab) -> continuation ban ids tensor
        self._fc_tensors = {}
        self._always_tensors = {}
        self._left_tensors = {}
        self._prov_tensors = {}

    def first_char_index(self):
        return self._first_char

    def fc_tensor(self, c, vocab):
        with self._lock:
            key = (c, vocab)
            t = self._fc_tensors.get(key)
            if t is None:
                ids = [i for i in self._first_char.get(c, ()) if i < vocab]
                t = torch.tensor(ids, dtype=torch.long)
                self._fc_tensors[key] = t
            return t

    def _ids_tensor(self, cache, ids, vocab):
        with self._lock:
            t = cache.get(vocab)
            if t is None:
                t = torch.tensor([i for i in sorted(ids) if i < vocab],
                                 dtype=torch.long)
                cache[vocab] = t
            return t

    def always_tensor(self, vocab):
        return self._ids_tensor(self._always_tensors, self.always_banned, vocab)

    def left_tensor(self, vocab):
        return self._ids_tensor(self._left_tensors, self.left_sensitive, vocab)

    def prov_tensor(self, vocab):
        return self._ids_tensor(self._prov_tensors, self.nonword_start_ids, vocab)

    def cont_ban(self, suffix, need_right):
        """Tokens that complete a phrase whose remaining suffix is `suffix`,
        with a COMMITTED right boundary. Depends only on (suffix, need_right)
        -> cached engine-wide. Provisional completions (token == suffix, word
        right edge) are excluded; they are handled by the finalization ban."""
        key = (suffix, need_right)
        with self._lock:
            c = self._cont_cache.get(key)
        if c is not None:
            return c
        out = set()
        sl = len(suffix)
        for i in self._first_char.get(suffix[0], ()):
            f = self.folded[i]
            if not f.startswith(suffix):
                continue
            if not need_right:
                out.add(i)                     # phrase ends non-word: committed
            elif len(f) > sl and not _is_word_char(f[sl]):
                out.add(i)                     # right neighbour non-word
            # token == suffix (provisional) or word right neighbour: not banned
        c = frozenset(out)
        with self._lock:
            self._cont_cache[key] = c
        return c

    def state_cont_ban(self, state):
        """Union of continuation bans over every phrase continuing from this
        automaton state (all share the same match start / left boundary)."""
        with self._lock:
            c = self._state_cont_cache.get(state)
        if c is not None:
            return c
        k = self.ac.depth[state]
        out = set()
        for pid in self.state_phrases.get(state, ()):
            suffix = self.phrases[pid][k:]
            if suffix:
                out |= self.cont_ban(suffix, self.need_right[pid])
        c = frozenset(out)
        with self._lock:
            self._state_cont_cache[state] = c
        return c

    def state_cont_tensor(self, state, vocab):
        """Index tensor of the per-state continuation ban set (cached). The
        serving path scatters these directly -- it never unions them into a
        Python set per position (that union is what scales with list size)."""
        with self._lock:
            key = (state, vocab)
            t = self._state_cont_tensors.get(key)
        if t is None:
            ids = self.state_cont_ban(state)
            t = torch.tensor([i for i in sorted(ids) if i < vocab],
                             dtype=torch.long)
            with self._lock:
                self._state_cont_tensors[key] = t
        return t


_ENGINES = {}
_ENGINES_LOCK = threading.Lock()


def _normalize(phrases):
    seen = set()
    out = []
    for p in phrases:
        if not isinstance(p, str):
            continue
        f = _fold(p).strip()
        if f and f not in seen:
            seen.add(f)
            out.append(f)
    return out


def get_engine(tokenizer, phrases):
    norm = _normalize(phrases)
    if not norm:
        return None
    key = (id(tokenizer), tuple(sorted(norm)))
    with _ENGINES_LOCK:
        eng = _ENGINES.get(key)
        if eng is None:
            eng = _SlopEngine(tokenizer, norm)
            _ENGINES[key] = eng
        return eng


class SlopListFilter(ExLlamaV2Filter):
    """Per-job incremental slop-list state. Feed every emitted token; the mask
    for the next position bans exactly the tokens that would create a banned
    phrase violation against the generated tail. `is_ban_filter` marks it for
    the MTP drivers' stateful-precompute fast path (the mask at verify position
    k depends only on the tail + the first k drafts)."""

    is_ban_filter = True

    def __init__(self, model, tokenizer, phrases):
        super().__init__(model, tokenizer)
        if isinstance(phrases, str):
            phrases = [phrases]
        self.engine = get_engine(tokenizer, phrases) if phrases else None
        self.tail = ""          # folded generated tail (windowed)
        self.ac_state = 0
        self._version = 0
        self._ban_cache = None

    # -- state lifecycle ----------------------------------------------------

    def begin(self, prefix_str):
        # bans apply to GENERATED text only (the reference validates the
        # generated portion); the prompt prefix is not tracked
        self.reset()

    def reset(self):
        self.tail = ""
        self.ac_state = 0
        self._version += 1
        self._ban_cache = None

    def clone(self, c=None):
        if c is None:
            c = SlopListFilter.__new__(SlopListFilter)
        c.model = self.model
        c.tokenizer = self.tokenizer
        c.engine = self.engine
        c.sequence_str = self.sequence_str
        c.background_result = None
        c.tail = self.tail
        c.ac_state = self.ac_state
        c._version = self._version
        c._ban_cache = self._ban_cache
        return c

    def state_clone(self):
        return self.clone()

    # -- incremental tracking -----------------------------------------------

    def feed(self, token):
        if self.engine is None:
            return
        i = int(token)
        if not (0 <= i < self.engine.vocab):
            return
        f = self.engine.folded[i]
        if not f:
            return
        self.tail += f
        ac = self.engine.ac
        s = self.ac_state
        for ch in f:
            s = ac.step(s, ch)
        self.ac_state = s
        # trim the window (keep one lead char for the left boundary)
        w = self.engine.window
        if len(self.tail) > 2 * w:
            self.tail = self.tail[len(self.tail) - w - 1:]
        self._version += 1
        self._ban_cache = None

    # -- mask computation ---------------------------------------------------

    def _left_ok(self):
        return (not self.tail) or (not _is_word_char(self.tail[-1]))

    def _ban_plan(self):
        """Cached per-position DYNAMIC ban plan: (cont_tensors, dyn_ids, chars).
        cont_tensors are precomputed per-active-state index tensors (scattered
        vectorized by apply_ban / allow_mask -- never unioned into a Python set
        on the serving path). dyn_ids / chars carry the provisional-finalization
        ban. The large build-time sets (always_banned / left_sensitive) are
        applied separately as static tensors."""
        if self.engine is None:
            return (), (), ()
        if self._ban_cache is not None and self._ban_cache[0] == self._version:
            return self._ban_cache[1]
        eng = self.engine
        fold = self.tail
        n = len(fold)
        cont = []
        t = self.ac_state
        while t:
            k = eng.ac.depth[t]
            if 0 < k <= n:
                need_left = _is_word_char(fold[n - k])
                if not need_left or self._left_ok_at(n - k):
                    cont.append(t)
            t = eng.ac.fail[t]
        dyn_ids = ()
        chars = ()
        # provisional finalization: a phrase ends at the tail with a word right
        # edge -> ban tokens that would supply the right boundary (non-word
        # first char) plus EOS, until the word is extended past the phrase.
        for pid in eng.ac.outputs(self.ac_state):
            if eng.need_right[pid]:
                chars = eng.nonword_first_chars_tuple
                if eng.eos is not None:
                    dyn_ids = (eng.eos,)
                break
        plan = (tuple(cont), dyn_ids, chars)
        self._ban_cache = (self._version, plan)
        return plan

    def _left_ok_at(self, start):
        """Left boundary for a match starting at index `start` in the tail."""
        if start <= 0:
            return True
        return not _is_word_char(self.tail[start - 1])

    def ban_spec(self):
        """(ids, chars) materialized DYNAMIC bans (tests / enumeration). The
        serving path uses _ban_plan + tensor scatters instead."""
        if self.engine is None:
            return (), ()
        eng = self.engine
        cont, dyn_ids, chars = self._ban_plan()
        banned = set(dyn_ids)
        for t in cont:
            banned |= eng.state_cont_ban(t)
        return tuple(sorted(banned)), tuple(chars)

    def ban_indices(self):
        """Materialized banned ids (tests / enumeration fallback)."""
        if self.engine is None:
            return ()
        eng = self.engine
        ids, chars = self.ban_spec()
        s = set(ids)
        s |= eng.always_banned
        if self._left_ok():
            s |= eng.left_sensitive
        fc = eng.first_char_index()
        for c in chars:
            s.update(fc.get(c, ()))
        return tuple(sorted(s))

    # -- ExLlamaV2Filter interface ------------------------------------------

    def can_mask_logits(self):
        return True

    def use_background_worker(self):
        return False

    def prepare_logit_mask(self):
        self._ban_plan()
        return True

    def apply_ban(self, lg):
        """Set banned logits to -1e30 in-place (vocab-sized 1-D tensor)."""
        if self.engine is None:
            return lg
        eng = self.engine
        V = lg.shape[-1]
        if eng.always_banned:
            t = eng.always_tensor(V)
            if t.numel():
                lg[t] = -1e30
        if eng.left_sensitive and self._left_ok():
            t = eng.left_tensor(V)
            if t.numel():
                lg[t] = -1e30
        cont, dyn_ids, chars = self._ban_plan()
        for t in cont:
            tt = eng.state_cont_tensor(t, V)
            if tt.numel():
                lg[tt] = -1e30
        if dyn_ids:
            lg[[i for i in dyn_ids if i < V]] = -1e30
        if chars:
            t = eng.prov_tensor(V)
            if t.numel():
                lg[t] = -1e30
        return lg

    def mask_logits(self, logits):
        return self.apply_ban(logits)

    def allow_mask(self, vocab):
        """Bool allow-mask for the MTP drivers (None = nothing banned)."""
        if self.engine is None:
            return None
        eng = self.engine
        cont, dyn_ids, chars = self._ban_plan()
        left_ok = self._left_ok()
        if not cont and not dyn_ids and not chars and not eng.always_banned \
                and not (left_ok and eng.left_sensitive):
            return None
        allow = torch.ones(vocab, dtype=torch.bool)
        if eng.always_banned:
            t = eng.always_tensor(vocab)
            if t.numel():
                allow[t] = False
        if eng.left_sensitive and left_ok:
            t = eng.left_tensor(vocab)
            if t.numel():
                allow[t] = False
        for t in cont:
            tt = eng.state_cont_tensor(t, vocab)
            if tt.numel():
                allow[tt] = False
        if dyn_ids:
            allow[[i for i in dyn_ids if i < vocab]] = False
        if chars:
            t = eng.prov_tensor(vocab)
            if t.numel():
                allow[t] = False
        return allow

    def next(self):
        # enumeration fallback (unused when the can_mask_logits path is taken)
        ban = set(self.ban_indices())
        vocab = self.tokenizer.get_vocab_size()
        return [i for i in range(vocab) if i not in ban], None
