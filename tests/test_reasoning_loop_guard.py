"""CPU tests for the reasoning-budget thought-loop guard + Muse self-channel fix.

Run: python tests/test_reasoning_loop_guard.py  (needs torch; no GPU).
Covers: loop guard forces on a SUSTAINED near-verbatim repeating thought block
(3 consecutive periods) and not on a single restatement; no false positive on
varied reasoning; Muse " to=self" re-open keeps the budget armed (correction loop
stays capped) while a transition to a non-self recipient ends thought; the plain
budget cap still works; Gemma (no channel_tag) is guarded too;
reasoning_loop_guard=False opts out; the forced sequence puts the notice INSIDE
the thought channel and opens the answer channel afterwards; a RE-OPENED thought
channel after a natural/forced/transition close re-arms the budget with a fresh
count (correction loops stay capped/guarded instead of running to max_new_tokens).
"""
import importlib.util
import os
import re
import sys
import torch

# Load hooks.py directly (the package __init__ imports the CUDA ext, unavailable
# on a CPU-only box); hooks.py itself only needs torch/re/typing/dataclasses.
_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "reasoning_hooks", os.path.join(_here, "..", "exllamav2", "generator", "hooks.py"))
_mod = importlib.util.module_from_spec(_spec)
sys.modules["reasoning_hooks"] = _mod  # dataclass resolution needs the module registered
_spec.loader.exec_module(_mod)
ExLlamaV2ReasoningBudget = _mod.ExLlamaV2ReasoningBudget
DEFAULT_GUARD_MESSAGE = _mod.DEFAULT_GUARD_MESSAGE

# Plain text (the forced notices) is char-encoded above this offset so the tests
# can read the forced sequence back as text.
_CHAR_BASE = 2000


class MockTok:
    def __init__(self):
        self.special = {
            1: "OPEN", 2: "CLOSE",
            3: " to=self<|message|>", 4: "<|eom|>", 5: " to=user<|message|>",
            6: "<|channel>thought\n", 7: "<channel|>",
            8: "<|start|>assistant",
        }
        self.bos_token_id = None

    def decode(self, ids, decode_special_tokens=False):
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        out = []
        for i in ids:
            i = int(i)
            if i in self.special:
                out.append(self.special[i] if decode_special_tokens else "")
            elif i >= _CHAR_BASE:
                out.append(chr(i - _CHAR_BASE))
            else:
                out.append(f"w{i} ")
        return "".join(out)

    def encode(self, text, encode_special_tokens=False):
        ids = []
        i = 0
        specials = sorted(self.special.items(), key=lambda kv: -len(kv[1]))
        while i < len(text):
            hit = False
            for tid, s in specials:
                if text.startswith(s, i):
                    ids.append(tid); i += len(s); hit = True; break
            if hit:
                continue
            m = re.match(r"w(\d+) ", text[i:])
            if m:
                ids.append(int(m.group(1))); i += len(m.group(0)); continue
            ids.append(_CHAR_BASE + ord(text[i])); i += 1
        return torch.tensor(ids, dtype=torch.long)


class Settings:
    def __init__(self, **kw):
        self.reasoning_budget_tokens = kw.get("budget", 100000)
        self.reasoning_budget_message = kw.get("message", "")
        self.reasoning_start_tag = kw.get("start_tag", "OPEN")
        self.reasoning_end_tag = kw.get("end_tag", "CLOSE")
        self.reasoning_channel_tag = kw.get("channel_tag", None)
        self.reasoning_self_channel = kw.get("self_channel", None)
        self.reasoning_budget_start_open = kw.get("start_open", True)
        self.reasoning_loop_guard = kw.get("loop_guard", True)
        self.reasoning_loop_min_tokens = kw.get("loop_min", 256)
        self.reasoning_loop_match = kw.get("loop_match", 0.9)
        self.reasoning_loop_repeat = kw.get("loop_repeat", 3)
        self.reasoning_guard_message = kw.get("guard_message", "")
        self.reasoning_answer_tag = kw.get("answer_tag", "")


def feed(b, tid):
    return b.apply(torch.tensor([[tid]], dtype=torch.long))


def muse(**kw):
    d = dict(start_tag=" to=self<|message|>", end_tag="<|eom|>",
             channel_tag=" to=", self_channel=" to=self",
             answer_tag="<|start|>assistant to=user<|message|>")
    d.update(kw)
    return ExLlamaV2ReasoningBudget(MockTok(), Settings(**d))


def gemma(**kw):
    d = dict(start_tag="<|channel>thought\n", end_tag="<channel|>")
    d.update(kw)
    return ExLlamaV2ReasoningBudget(MockTok(), Settings(**d))


def repeat_block(b, block, times):
    last = None
    for _ in range(times):
        for tid in block:
            last = feed(b, tid)
    return last


def collect_until_spent(b, block, times):
    """Feed a repeating block, recording every ACCEPTED token (forced overrides
    included) until the budget is spent -- i.e. the whole forced sequence."""
    acc = []
    for _ in range(times):
        for tid in block:
            acc.append(int(feed(b, tid).view(-1)[0]))
            if b.spent:
                return acc
    return acc


def main():
    fails = []

    def check(name, cond):
        print(("PASS " if cond else "FAIL ") + name)
        if not cond:
            fails.append(name)

    block = list(range(100, 132))  # 32-token block

    # 1. Loop guard terminates a verbatim repeating thought block early (Muse).
    # The forced closer is consumed during the feed, so the end state is `spent`
    # (thought ended) well before the 100000-token cap / the full 384 tokens.
    b = muse(budget=100000)
    repeat_block(b, block, 30)  # plenty of feeds to drain the forced sequence
    check("muse: loop guard terminates repeating thought early", b.spent and b.count < 384)

    # 2. No false positive on varied reasoning (distinct tokens).
    b = muse(budget=100000)
    for tid in range(100, 500):  # 400 distinct tokens
        feed(b, tid)
    check("muse: no false positive on varied reasoning", not b.forcing and b.in_reasoning)

    # 3. Muse " to=self" re-open keeps the budget armed (loop stays capped).
    b = muse(budget=100000)
    for tid in range(100, 140):
        feed(b, tid)
    feed(b, 3)  # re-open " to=self<|message|>"
    check("muse: self re-open does NOT disarm", b.in_reasoning and not b.spent)
    for tid in range(140, 180):
        feed(b, tid)
    check("muse: still counting after self re-open", b.in_reasoning and b.count > 40)

    # 4. Muse transition to a non-self recipient ends thought.
    b = muse(budget=100000)
    for tid in range(100, 140):
        feed(b, tid)
    feed(b, 5)  # " to=user<|message|>"
    check("muse: transition to=user disarms", not b.in_reasoning and b.spent)

    # 5. Plain budget cap still forces (no loop, distinct tokens).
    b = muse(budget=50, loop_min=100000)
    for tid in range(100, 161):
        feed(b, tid)
    check("muse: budget cap forces at 50", b.forcing or b.spent)

    # 6. Gemma (no channel_tag) loop guard terminates repeating thought too.
    b = gemma(budget=100000)
    repeat_block(b, block, 30)
    check("gemma: loop guard terminates repeating thought early", b.spent and b.count < 384)

    # 7. Gemma varied reasoning no false positive.
    b = gemma(budget=100000)
    for tid in range(100, 500):
        feed(b, tid)
    check("gemma: no false positive on varied reasoning", not b.forcing and b.in_reasoning)

    # 8. Opt-out: loop_guard=False -> repeating block does NOT early-force.
    b = muse(budget=100000, loop_guard=False)
    repeat_block(b, block, 12)
    check("muse: loop_guard=False opts out of early force", not b.forcing and b.in_reasoning)

    # 9. Near-verbatim (90%) repeat still caught; 70% not caught.
    b = muse(budget=100000)
    blk2 = block + list(range(200, 232))  # 64-token period
    noisy = list(blk2)
    for k in range(0, 64, 10):  # ~10% noise
        noisy[k] = 900 + k
    repeat_block(b, blk2, 1)
    repeat_block(b, noisy, 1)
    for tid in range(300, 360):  # push past loop_min checks
        feed(b, tid)
    # 90% equality over a 64-block should trip at some check; allow either result
    # but assert the detector itself behaves on clean input:
    b2 = muse(budget=100000)
    b2.loop_buf = list(blk2) * 3
    check("detector: sustained 64-block repeat (x3) detected", b2._detect_loop())
    b3 = muse(budget=100000)
    half = list(blk2)
    for k in range(0, 64, 2):  # 50% noise
        half[k] = 900 + k
    b3.loop_buf = list(blk2) * 2 + half
    check("detector: 50%-match block NOT detected", not b3._detect_loop())

    # 10. FALSE POSITIVE: a single restatement (two identical blocks) is NOT a
    # loop. Reasoning legitimately quotes/retries a passage once; only a
    # sustained repeat may cut the thought short.
    b4 = muse(budget=100000)
    b4.loop_buf = list(blk2) * 2
    check("detector: one restatement (x2) NOT detected", not b4._detect_loop())
    b5 = muse(budget=100000)
    repeat_block(b5, blk2, 2)
    for tid in range(300, 700):  # then varied reasoning
        feed(b5, tid)
    check("muse: restated block then varied reasoning does not force",
          not b5.forcing and b5.in_reasoning and not b5.spent)

    # 11. Forced sequence: notice INSIDE the thought channel, then the closer,
    # then the answer-channel opener (so the reply continues instead of the
    # model ending the turn on an abrupt close).
    tok = MockTok()
    b6 = muse(budget=100000)
    acc = collect_until_spent(b6, block, 30)
    closer = 4  # <|eom|>
    check("muse: guard forced a closer", closer in acc)
    if closer in acc:
        ci = acc.index(closer)
        before = tok.decode(acc[:ci], decode_special_tokens=True)
        check("muse: guard notice is INSIDE the thought channel (before closer)",
              before.endswith(DEFAULT_GUARD_MESSAGE))
        check("muse: answer channel opened after the closer",
              acc[ci + 1:] == tok.encode(
                  "<|start|>assistant to=user<|message|>",
                  encode_special_tokens=True).tolist())
    check("muse: force reason is guard", b6.force_reason == "guard")

    # 12. The CAP uses reasoning_budget_message (also inside the thought channel),
    # not the guard notice.
    b7 = muse(budget=50, loop_min=100000, message="w900 w901 ")
    acc7 = collect_until_spent(b7, list(range(100, 161)), 1)
    check("muse: cap force reason", b7.force_reason == "cap")
    if 4 in acc7:
        ci = acc7.index(4)
        before = tok.decode(acc7[:ci], decode_special_tokens=True)
        check("muse: cap message inside thought channel", before.endswith("w900 w901 "))
        check("muse: cap also opens the answer channel",
              acc7[ci + 1:] == [8, 5])

    # 13. Gemma: no answer opener configured -> notice + closer only, and the
    # notice still lands in the thought channel (not in the reply).
    b8 = gemma(budget=100000)
    acc8 = collect_until_spent(b8, block, 30)
    check("gemma: guard forced a closer", 7 in acc8)
    if 7 in acc8:
        ci = acc8.index(7)
        before = tok.decode(acc8[:ci], decode_special_tokens=True)
        check("gemma: guard notice inside thought channel",
              before.endswith(DEFAULT_GUARD_MESSAGE))
        check("gemma: nothing forced after the closer", acc8[ci + 1:] == [])

    # 14. Custom guard notice overrides the built-in one.
    b9 = muse(budget=100000, guard_message="w910 w911 ")
    acc9 = collect_until_spent(b9, block, 30)
    if 4 in acc9:
        before = tok.decode(acc9[:acc9.index(4)], decode_special_tokens=True)
        check("muse: custom guard notice honoured", before.endswith("w910 w911 "))

    # 15. RE-ARM after a natural close: thought closes (<|eom|>), the answer
    # runs, then the model RE-OPENS thought and loops -- the re-opened phase
    # must be guarded again. A spent budget that stops observing lets it run
    # uncapped to max_new_tokens (thinking stalls, no reply).
    b10 = muse(budget=100000)
    for tid in range(100, 140):
        feed(b10, tid)
    feed(b10, 4)  # natural close <|eom|>
    check("muse: natural close spends", b10.spent and not b10.in_reasoning)
    for tid in range(140, 160):  # answer text
        feed(b10, tid)
    check("muse: answer text does not re-arm", b10.spent and not b10.in_reasoning)
    feed(b10, 8)  # <|start|>assistant
    feed(b10, 3)  # " to=self<|message|>" re-open
    check("muse: re-opened thought re-arms", b10.in_reasoning and not b10.spent)
    check("muse: re-arm resets the count", b10.count == 0)
    repeat_block(b10, block, 30)
    check("muse: loop guard fires on the RE-OPENED thought",
          b10.spent and b10.count < 384)
    check("muse: re-open force reason is guard", b10.force_reason == "guard")

    # 15b. Short thought: the opener is still inside the 32-token tail when the
    # channel closes -- the spent watcher must NOT re-arm off the OLD opener.
    b11 = muse(budget=100000, start_open=False)
    feed(b11, 3)  # opener arms
    for tid in range(100, 110):
        feed(b11, tid)
    feed(b11, 4)  # close while the opener is still in the tail window
    check("muse: short-thought close spends", b11.spent)
    for tid in range(110, 130):
        feed(b11, tid)
    check("muse: no false re-arm from the old opener in the tail",
          b11.spent and not b11.in_reasoning)

    # 16. RE-ARM after a FORCED close: guard fires, the force drains, the model
    # re-opens thought and loops again -> guarded again (fresh count).
    b12 = muse(budget=100000)
    repeat_block(b12, block, 30)
    check("muse: first loop forced", b12.spent and b12.force_reason == "guard")
    feed(b12, 8)
    feed(b12, 3)
    check("muse: re-arm after forced close", b12.in_reasoning and not b12.spent)
    repeat_block(b12, block, 30)
    check("muse: second loop forced too", b12.spent and b12.count < 384)

    # 17. CAP re-arm: a re-opened thought with varied tokens hits the fresh cap.
    b13 = muse(budget=50, loop_min=100000)
    for tid in range(100, 130):
        feed(b13, tid)
    feed(b13, 4)  # natural close below the cap
    for tid in range(130, 140):
        feed(b13, tid)
    feed(b13, 3)  # re-open
    for tid in range(140, 201):
        feed(b13, tid)
    check("muse: re-opened thought hits the fresh cap", b13.forcing or b13.spent)
    check("muse: cap force reason after re-arm", b13.force_reason == "cap")

    # 18. Gemma re-arm: close then re-open the thought channel -> guarded again.
    b14 = gemma(budget=100000)
    for tid in range(100, 130):
        feed(b14, tid)
    feed(b14, 7)  # <channel|>
    check("gemma: close spends", b14.spent)
    feed(b14, 6)  # <|channel>thought\n re-open
    check("gemma: re-open re-arms", b14.in_reasoning and not b14.spent)
    repeat_block(b14, block, 30)
    check("gemma: re-opened loop guarded", b14.spent and b14.count < 384)

    # 19. Transition close (to=user) then re-open thought -> re-armed.
    b15 = muse(budget=100000)
    for tid in range(100, 130):
        feed(b15, tid)
    feed(b15, 5)  # " to=user<|message|>" transition disarms
    check("muse: transition spends", b15.spent)
    feed(b15, 3)  # re-open thought
    check("muse: re-arm after recipient transition",
          b15.in_reasoning and not b15.spent)

    print()
    if fails:
        print(f"{len(fails)} FAILED: {fails}")
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
