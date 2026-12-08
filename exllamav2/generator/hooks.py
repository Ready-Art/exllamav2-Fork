from __future__ import annotations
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


class ExLlamaV2ReasoningBudget:
    """Caps the tokens a model may spend inside its thought (reasoning) channel.

    Once `reasoning_budget_tokens` reasoning tokens have been emitted, the channel
    closer tag followed by `reasoning_budget_message` is FORCED into the stream one
    token per step, and normal sampling resumes on the answer. Forcing at the
    token-accept point means the KV advances normally -- no re-prefill, no second
    job, and the forced text is part of the sequence the model then continues from.

    Tags are model/template specific and supplied by the caller (e.g. Gemma-4
    `<|channel>` / `<channel|>` with header `thought\\n`, or `</think>`).
    Disabled (budget 0) -> `apply` is a pass-through and nothing is tracked.
    """

    def __init__(self, tokenizer, gen_settings):
        self.tokenizer = tokenizer
        self.budget = int(getattr(gen_settings, "reasoning_budget_tokens", 0) or 0)
        self.message = getattr(gen_settings, "reasoning_budget_message", "") or ""
        self.start_tag = getattr(gen_settings, "reasoning_start_tag", None)
        self.end_tag = getattr(gen_settings, "reasoning_end_tag", None)
        self.in_reasoning = bool(getattr(gen_settings, "reasoning_budget_start_open", False))
        self.count = 0
        self.spent = False
        self.force_ids: list = []
        self.force_pos = 0
        self.tail: list = []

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

    def _prepare_force(self):
        # encode_special_tokens: the closer tag (e.g. [/THINK]) is an extended-vocab
        # token; without this it would be forced as literal text pieces.
        enc = self.tokenizer.encode(self.end_tag + self.message, encode_special_tokens=True)
        ids = enc.view(-1).tolist() if hasattr(enc, "view") else list(enc)
        # encode() may prepend BOS; drop it so only the intended text is forced.
        bos = getattr(self.tokenizer, "bos_token_id", None)
        if bos is not None and ids and ids[0] == bos:
            ids = ids[1:]
        self.force_ids = [int(i) for i in ids]
        self.force_pos = 0

    def _next_forced(self, device):
        tid = self.force_ids[self.force_pos]
        self.force_pos += 1
        if self.force_pos >= len(self.force_ids):
            self.spent = True
            self.in_reasoning = False
        return torch.tensor([[tid]], dtype = torch.long, device = device)

    def apply(self, token: torch.Tensor) -> torch.Tensor:
        """Return the token to accept, overriding it while forcing the closer."""
        if not self.enabled:
            return token

        if self.force_pos < len(self.force_ids):
            return self._next_forced(token.device)
        if self.spent:
            return token

        tid = int(token.view(-1)[0])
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
            return token

        self.count += 1
        window = self.tokenizer.decode(torch.tensor(self.tail, dtype=torch.long), decode_special_tokens=True)
        if self.end_tag in window:
            # Model closed the channel itself -- the budget no longer applies.
            self.in_reasoning = False
            self.spent = True
            return token
        if self.count >= self.budget:
            self._prepare_force()
            if self.force_ids:
                return self._next_forced(token.device)
            self.spent = True
            self.in_reasoning = False
        return token