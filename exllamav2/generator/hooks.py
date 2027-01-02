from __future__ import annotations
import re
import torch
from typing import Callable
from dataclasses import dataclass, field

@dataclass
class ExLlamaV2PostSamplingResult:

    sampled_token: torch.Tensor | None = None
    sampled_prob: torch.Tensor | None = None
    candidate_tokens: torch.Tensor | None = None
    candidate_probs: torch.Tensor | None = None
    logits: torch.Tensor | None = None

    feed_filters: bool = True

ExLlamaV2PostSamplingHook = Callable[[ExLlamaV2PostSamplingResult], None]


# Notice forced INTO the thought channel when the loop guard cuts a thought short.
# It has to be visible there: a silent close looks like the model simply stopped.
DEFAULT_GUARD_MESSAGE = (
    "\n\n[Thought guard engaged: this reasoning has started repeating itself. "
    "Closing the thought block here and answering with what I have so far.]"
)


class ExLlamaV2ReasoningBudget:
    """Caps the tokens a model may spend inside its thought (reasoning) channel.

    Once `reasoning_budget_tokens` reasoning tokens have been emitted (or the loop
    guard cuts a repeating thought short), a notice + the channel closer + the
    answer-channel opener are FORCED into the stream one token per step, and normal
    sampling resumes on the answer. Forcing at the token-accept point means the KV
    advances normally -- no re-prefill, no second job, and the forced text is part of
    the sequence the model then continues from.

    Tags are model/template specific and supplied by the caller (e.g. Gemma-4
    `<|channel>` / `<channel|>` with header `thought\\n`, or `</think>`).
    Disabled (budget 0) -> `apply` is a pass-through and nothing is tracked.
    """

    def __init__(self, tokenizer, gen_settings):
        self.tokenizer = tokenizer
        self.budget = int(getattr(gen_settings, "reasoning_budget_tokens", 0) or 0)
        self.message = getattr(gen_settings, "reasoning_budget_message", "") or ""
        self.guard_message = (getattr(gen_settings, "reasoning_guard_message", "") or "") \
            or DEFAULT_GUARD_MESSAGE
        self.start_tag = getattr(gen_settings, "reasoning_start_tag", None)
        self.end_tag = getattr(gen_settings, "reasoning_end_tag", None)
        # Answer-channel opener forced AFTER the closer (Muse
        # "<|start|>assistant to=user<|message|>"). Empty for templates whose answer
        # follows the closer directly (Gemma-4, [THINK]-style).
        self.answer_tag = getattr(gen_settings, "reasoning_answer_tag", "") or ""
        # Turn-end EOS ids (Muse <|eot|>/<|end_of_text|>). When the thought has
        # closed but NO answer channel opened and the model emits one of these, it
        # is ending the turn with an empty reply ("thinks then <|eot|>", common at
        # medium reasoning effort). Force the answer opener instead so the model
        # answers from the reasoning it already has. Empty -> guard disabled.
        self.turn_end_ids = set(int(t) for t in (getattr(gen_settings, "reasoning_turn_end_ids", None) or []))
        self.answer_opened = False
        # Latch: force the answer opener AT MOST ONCE per thought phase. The forced
        # opener is committed by the driver (not observed), so without this the guard
        # could re-fire on the next turn-end and loop. Cleared only on a thought re-open.
        self.answer_forced = False
        self._answer_tail: list = []
        # Muse recipient channels close by transitioning to a NEW channel header
        # (" to=<tool/user><|message|>"), not always by the end_tag (<|eom|>).
        # Without this the observer stays in_reasoning across the transition and
        # counts tool/answer tokens against the thought cap, forcing the closer
        # mid-tool-call (truncating long write_file content). A new channel header
        # ends the thought phase cleanly (no force).
        self.channel_tag = getattr(gen_settings, "reasoning_channel_tag", None)
        # The thought channel's OWN recipient header (Muse " to=self"). A re-open
        # of it is still reasoning, not a transition out -- see _observe.
        self.self_channel = getattr(gen_settings, "reasoning_self_channel", None)
        self.in_reasoning = bool(getattr(gen_settings, "reasoning_budget_start_open", False))
        self.count = 0
        self.spent = False
        self.force_ids: list = []
        self.force_pos = 0
        self.tail: list = []
        # Thought-loop guard (model-agnostic): a model stuck "correcting" itself
        # near-verbatim repeats a thought block; force the closer early instead of
        # burning the whole budget (or running free if the channel disarmed). Opt
        # out with reasoning_loop_guard=False. Conservative: a >=loop_match fraction
        # of a >=16-token period, sustained over loop_repeat consecutive blocks,
        # checked after loop_min thought tokens.
        self.loop_guard = bool(getattr(gen_settings, "reasoning_loop_guard", True))
        self.loop_min = int(getattr(gen_settings, "reasoning_loop_min_tokens", 256) or 256)
        self.loop_match = float(getattr(gen_settings, "reasoning_loop_match", 0.9) or 0.9)
        # Consecutive near-verbatim periods required before the guard fires. Two
        # adjacent blocks also match when the model legitimately restates/quotes a
        # passage once; a stuck loop keeps going, so require a SUSTAINED repeat.
        self.loop_repeat = max(2, int(getattr(gen_settings, "reasoning_loop_repeat", 3) or 3))
        self.loop_buf: list = []
        self._loop_next_check = self.loop_min
        self.force_reason = ""

    @property
    def enabled(self) -> bool:
        return self.budget > 0 and bool(self.end_tag)

    @property
    def forcing(self) -> bool:
        """True ONLY while the closer/message tokens are being injected. The rest
        of the time the budget is a pure observer (it counts but never alters the
        token), so MTP probabilistic acceptance stays valid and fast. This is what
        lets the budget cost a few resyncs instead of slowing the whole request."""
        return self.enabled and self.force_pos < len(self.force_ids)

    @property
    def answer_guard(self) -> bool:
        """Force the answer opener on a premature turn-end after a closed thought.
        Needs an answer opener, turn-end EOS ids, and a thought closer tag."""
        return bool(self.answer_tag and self.turn_end_ids and self.end_tag)

    def _prepare_answer_force(self):
        """Queue ONLY the answer opener: the thought already closed naturally
        (<|eom|> emitted), so no notice/closer is needed -- just open the reply
        channel so the model answers instead of ending the turn empty."""
        self.force_reason = "answer"
        self.answer_forced = True
        bos = getattr(self.tokenizer, "bos_token_id", None)
        enc = self.tokenizer.encode(self.answer_tag, encode_special_tokens=True)
        piece = enc.view(-1).tolist() if hasattr(enc, "view") else list(enc)
        if bos is not None and piece and piece[0] == bos:
            piece = piece[1:]
        self.force_ids = [int(i) for i in piece]
        self.force_pos = 0

    def _prepare_force(self, reason: str = "cap"):
        """Queue: notice (INSIDE the thought channel) + closer + answer opener.

        The notice goes BEFORE the closer. After the closer the stream is outside
        the thought channel, so text there never reaches the thought block: Muse's
        channel parser drops header-less prose, and on Gemma it lands in the reply.
        Worse, bare prose after Muse's <|eom|> is off-distribution -- the template
        expects a new "<|start|>assistant to=..." header there -- so the model often
        ended the turn instead of answering: thought visible, reply empty.

        The answer opener then puts the model in the reply channel, so it continues
        with the reasoning it already has rather than stopping or re-thinking.

        Each part is encoded separately: the pieces meet at special-token
        boundaries, so a joint encode could BPE-merge the notice into the closer.
        encode_special_tokens keeps extended-vocab tags ([/THINK], <|eom|>) as
        single tokens instead of literal text.
        """
        self.force_reason = reason
        notice = self.guard_message if reason == "guard" else self.message
        bos = getattr(self.tokenizer, "bos_token_id", None)
        ids: list = []
        for part in (notice, self.end_tag, self.answer_tag):
            if not part:
                continue
            enc = self.tokenizer.encode(part, encode_special_tokens=True)
            piece = enc.view(-1).tolist() if hasattr(enc, "view") else list(enc)
            # encode() may prepend BOS; drop it so only the intended text is forced.
            if bos is not None and piece and piece[0] == bos:
                piece = piece[1:]
            ids.extend(int(i) for i in piece)
        self.force_ids = ids
        self.force_pos = 0

    def _next_forced(self, device):
        tid = self.force_ids[self.force_pos]
        self.force_pos += 1
        if self.force_pos >= len(self.force_ids):
            self._spend()
        return torch.tensor([[tid]], dtype = torch.long, device = device)

    def _spend(self):
        """End this thought phase. Clear the tail so the re-open watcher
        (_observe_spent) starts a fresh window: the OLD opener must not still
        sit in it and re-arm the budget immediately after the close."""
        self.spent = True
        self.in_reasoning = False
        self.tail = []
        self.answer_opened = False
        self._answer_tail = []

    def _observe_spent(self, tid: int):
        """Watch for a RE-OPENED thought channel after the budget was spent.

        Muse correction loops close the thought (<|eom|> or a recipient
        transition) and later re-open " to=self<|message|>". A spent budget
        that stops observing lets the re-opened phase run uncapped and
        unguarded to max_new_tokens -- thinking stalls with no reply. Re-arm
        with a fresh count and loop state when the opener reappears."""
        self.tail.append(tid)
        if len(self.tail) > 32:
            del self.tail[0]
        # Answer-guard: the thought closed; watch for the answer channel opening.
        # If a turn-end EOS arrives BEFORE any answer channel, the model is ending
        # the turn with an empty reply -- force the answer opener instead.
        if self.answer_guard and not self.answer_opened and not self.answer_forced:
            self._answer_tail.append(tid)
            if len(self._answer_tail) > 32:
                del self._answer_tail[0]
            if self.channel_tag:
                win = self.tokenizer.decode(
                    torch.tensor(self._answer_tail, dtype=torch.long), decode_special_tokens=True)
                recipients = re.findall(re.escape(self.channel_tag) + r"([A-Za-z_][A-Za-z0-9_]*)", win)
                self_rec = self.self_channel[len(self.channel_tag):] if self.self_channel else None
                if any(r != self_rec for r in recipients):
                    self.answer_opened = True
            if not self.answer_opened and tid in self.turn_end_ids:
                self._prepare_answer_force()
                return
        if self.start_tag and self.start_tag in self.tokenizer.decode(
                torch.tensor(self.tail, dtype=torch.long), decode_special_tokens=True):
            self.spent = False
            self.in_reasoning = True
            self.count = 0
            self.tail = [tid]
            self.loop_buf = []
            self._loop_next_check = self.loop_min
            self.force_reason = ""
            self.answer_opened = False
            self.answer_forced = False
            self._answer_tail = []

    def _observe(self, tid: int):
        """Track thought-channel tokens and ARM forcing at the cap (prepare the
        closer/message id queue) without consuming any forced id. Shared by
        apply() (scalar: consumes immediately) and observe() (batch: the driver
        commits forced ids one per round)."""
        self.tail.append(tid)
        if len(self.tail) > 32:
            del self.tail[0]

        if not self.in_reasoning:
            # decode() takes a Tensor, not list[int]; special-token decode keeps
            # extended-vocab tags ([THINK], <|channel>) visible -- default drops them.
            if self.start_tag and self.start_tag in self.tokenizer.decode(
                    torch.tensor(self.tail, dtype=torch.long), decode_special_tokens=True):
                self.in_reasoning = True
                self.count = 0
                self.tail = [tid]
            return

        self.count += 1
        if self.loop_guard:
            self.loop_buf.append(tid)
            if len(self.loop_buf) > 4096:
                del self.loop_buf[0]
        window = self.tokenizer.decode(torch.tensor(self.tail, dtype=torch.long), decode_special_tokens=True)
        if self.end_tag in window:
            # Model closed the channel itself -- this thought phase is done
            # (a later re-open re-arms via _observe_spent).
            self._spend()
            return
        if self.channel_tag and self.count > 1 and self.channel_tag in window:
            # Muse: a recipient channel header (" to=<recipient><|message|>").
            # Only a transition to a NON-self recipient (answer/tool) ends thought.
            # A re-open of the SAME thought channel (" to=self") is still reasoning
            # -- a correction loop that re-opens thought must stay capped/guarded,
            # not disarm the budget and run free. A forming header (no complete
            # recipient yet) is ignored until the recipient token arrives.
            recipients = re.findall(re.escape(self.channel_tag) + r"([A-Za-z_][A-Za-z0-9_]*)", window)
            self_rec = self.self_channel[len(self.channel_tag):] if self.self_channel else None
            if any(r != self_rec for r in recipients):
                self._spend()
                return
            if recipients:
                # Self re-open: reset the frontier past the re-opened header so it
                # does not re-trigger, and keep counting thought tokens.
                self.tail = [tid]
        # Thought-loop guard: a near-verbatim repeating block means the model is
        # stuck correcting itself -- force the closer now rather than burn the cap.
        if self.loop_guard and self.count >= self._loop_next_check:
            self._loop_next_check = self.count + 32
            if self._detect_loop():
                self._prepare_force("guard")
                if not self.force_ids:
                    self._spend()
                return
        if self.count >= self.budget:
            self._prepare_force("cap")
            if not self.force_ids:
                self._spend()

    def _detect_loop(self):
        """True when the recent thought is a SUSTAINED near-verbatim loop.

        Conservative: >=16-token period, >=loop_match token equality between EACH
        pair of adjacent blocks, over `loop_repeat` (default 3) consecutive blocks.
        Two blocks alone are not evidence of a loop -- reasoning legitimately
        restates a rule, re-quotes a passage or retries a sentence once, and an
        8-token anchor recurs by chance in structured thinking. Requiring the
        repeat to persist across a third block is what separates a stuck model
        from a model that said the same thing twice.

        Period-agnostic: the old fixed-period probe (32/64/128/256) missed any
        loop whose period fell between those values (a ~58-token sentence loop
        never aligned, so the guard never fired and the thought ran to the cap).
        Estimate the period from the most recent prior occurrence of a short
        trailing anchor, then verify the consecutive period-blocks match."""
        buf = self.loop_buf
        n = len(buf)
        min_p = 16
        reps = self.loop_repeat
        if n < reps * min_p:
            return False
        anchor = 8
        sig = buf[n - anchor:]
        first = sig[0]
        found = -1
        for j in range(n - anchor - min_p, -1, -1):
            if buf[j] == first and buf[j:j + anchor] == sig:
                found = j
                break
        if found < 0:
            return False
        P = (n - anchor) - found
        if P < min_p or n < reps * P:
            return False
        need = self.loop_match * P
        for k in range(1, reps):
            a = buf[n - (k + 1) * P: n - k * P]
            b = buf[n - k * P: n - (k - 1) * P]
            eq = 0
            for x, y in zip(a, b):
                if x == y:
                    eq += 1
            if eq < need:
                return False
        return True

    def observe(self, token):
        """Batch-driver observer: track the token and arm forcing at the cap, but
        do NOT consume forced ids -- the driver commits them one per round via
        solo decode forwards. Returns nothing; query `forcing` afterwards.
        After the budget is spent this keeps watching for a re-opened thought
        channel (_observe_spent) so a correction loop stays capped/guarded."""
        if not self.enabled or self.force_pos < len(self.force_ids):
            return
        tid = int(token.view(-1)[0]) if hasattr(token, "view") else int(token)
        if self.spent:
            self._observe_spent(tid)
        else:
            self._observe(tid)

    def apply(self, token: torch.Tensor) -> torch.Tensor:
        """Return the token to accept, overriding it while forcing the closer."""
        if not self.enabled:
            return token

        if self.force_pos < len(self.force_ids):
            return self._next_forced(token.device)

        tid = int(token.view(-1)[0])
        if self.spent:
            self._observe_spent(tid)
            if self.force_pos < len(self.force_ids):
                return self._next_forced(token.device)
            return token

        self._observe(tid)
        if self.force_pos < len(self.force_ids):
            return self._next_forced(token.device)
        return token