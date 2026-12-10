"""CPU-only tests for batch-path logprobs (top-k reporting) plumbing.

Covers: MTPMPBatchDriver.begin_row/step_batch top_k_map contract, per-branch
distribution semantics (greedy softmax, precompute accept/reject/full-accept,
serial penalty walk), forced-token None entries, mixed per-row K, W=0 bypass
rounds, and the no-top_k_map return-shape compatibility.

Run: venv/bin/python exllamav2-Fork/mtp/batch_logprobs_test.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from types import SimpleNamespace

from exllamav2.generator import ExLlamaV2Sampler
from exllamav2.mtp_mp import MTPMPDriver, MTPMPBatchDriver

PASS = 0
FAIL = 0


def check(name, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}")


# The ext AVX2 softmax pads to a multiple of 32 and writes the padding into its
# output buffer -- keep the test vocab 32-aligned like every real model vocab.
V = 32
W = 2
H = 4
FIRST_BONUS = 5


class FakeTok:
    bos_token_id = None
    eos_token_id = 15

    def get_vocab_size(self):
        return V

    def decode(self, t, decode_special_tokens=False):
        return "".join(chr(ord("a") + int(i)) for i in t.view(-1).tolist())


def make_settings(temp=0.8, rep=1.0):
    s = ExLlamaV2Sampler.Settings()
    s.temperature = temp
    s.token_repetition_penalty = rep
    return s


def onehot(idx, hot=50.0, cold=-50.0):
    lg = torch.full((V,), cold)
    lg[idx] = hot
    return lg


class MockPG:
    """vlogits_fn(vids, pos, rows) -> (B, W+1, V) target verify logits."""

    def __init__(self, B, vlogits_fn):
        self.cache = SimpleNamespace(seq_lens=[0] * B, window_begs=[0] * B,
                                     max_seq_len=1024)
        self._mtp_kv = {}
        self._fn = vlogits_fn

    def mtp_set_seq_len_row(self, r, n):
        self.cache.seq_lens[r] = n

    def mtp_set_seq_lens(self, lens):
        self.cache.seq_lens = list(lens)

    def forward_state_row(self, r, ids, last_id_only=True):
        self.cache.seq_lens[r] += int(ids.shape[-1])
        lg = onehot(FIRST_BONUS).view(1, 1, V)
        return lg, torch.zeros(1, 1, H)

    def gather_kv_mtp_batch(self, rows):
        pass

    def forward_batch(self, vids, pos, rows, last_id_only=False, graph_verify=True,
                      return_row_states=True):
        vl = self._fn(vids, pos, rows)
        return vl, torch.zeros(vids.shape[0], vids.shape[1], H)


class MockDrafter:
    is_builtin = False

    def __init__(self, drafts):
        self.drafts = drafts          # (B, W) long CPU

    def gather_target_batch(self, rows):
        pass

    def draft_window_batch(self, base_tok, base_state, pos, W):
        return self.drafts


def build(B, drafts, vlogits_fn, window=W):
    pg = MockPG(B, vlogits_fn)
    drv = MTPMPBatchDriver(pg, MockDrafter(drafts), window=window, heal=True)
    return drv, pg


def arm(drv, r, prompt, settings, top_k):
    ids = torch.tensor([prompt], dtype=torch.long)
    drv.begin_row(r, ids, None, None, settings=settings, tokenizer=FakeTok(),
                  seq_ids=ids.clone(), top_k=top_k)


def dense(vl_row, settings, seq):
    """Independent reference: the sampler pipeline on one verify row (V,)."""
    return MTPMPDriver._dense_probs(vl_row.view(1, 1, V), settings, FakeTok(),
                                    seq, None)


def pair_matches(top, p, tok, k, name):
    tt, tp, sel = top
    ev, ei = torch.topk(p, k)
    check(name + " ids", torch.equal(tt.view(-1), ei))
    check(name + " probs", torch.allclose(tp.view(-1), ev, atol=1e-5))
    check(name + " sel prob", abs(sel - float(p[tok])) < 1e-5)


def accept_fn(vids, pos, rows):
    vl = torch.full((1, W + 1, V), -50.0)
    vl[0, 0, 7] = 50.0
    vl[0, 1, 8] = 50.0
    vl[0, 2, 9] = 50.0
    return vl


def test_greedy_topk():
    print("greedy row: first bonus + accepted drafts + bonus, softmax top-k")
    drafts = torch.tensor([[7, 8]], dtype=torch.long)
    drv, pg = build(1, drafts, accept_fn)
    arm(drv, 0, [1, 2, 3], None, 3)
    row = drv.rows[0]
    check("first bonus queued", row["pending"] == [FIRST_BONUS])
    tt, tp, sel = row["pending_top"][0]
    check("first bonus top1", int(tt[0, 0, 0]) == FIRST_BONUS and sel > 0.99)

    seq = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out1, tops1 = drv.step_batch([0], {0: None}, FakeTok(), {0: seq},
                                 top_k_map={0: 3})
    check("first drain = bonus only", out1[0] == [FIRST_BONUS] and len(tops1[0]) == 1)
    out, tops = drv.step_batch([0], {0: None}, FakeTok(), {0: seq},
                               top_k_map={0: 3})
    check("greedy burst", out[0] == [7, 8, 9])
    check("aligned tops", len(tops[0]) == len(out[0]))
    for j, tok in enumerate(out[0]):
        tt, tp, sel = tops[0][j]
        check(f"greedy tok{j} top1 == emitted", int(tt[0, 0, 0]) == tok)
        check(f"greedy tok{j} desc", bool((tp.view(-1)[:-1] >= tp.view(-1)[1:]).all()))
    check("tokens history", drv.rows[0]["tokens"] == [1, 2, 3, FIRST_BONUS, 7, 8, 9])


def test_sampled_precompute_accept():
    print("sampled penalty-free row (precompute): full acceptance, exact probs")
    drafts = torch.tensor([[7, 8]], dtype=torch.long)
    s = make_settings()
    drv, pg = build(1, drafts, accept_fn)
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    arm(drv, 0, [1, 2, 3], s, 4)
    out1, tops1 = drv.step_batch([0], {0: s}, FakeTok(), {0: prompt.clone()},
                                 top_k_map={0: 4})
    pair_matches(tops1[0][0], dense(onehot(FIRST_BONUS), s, prompt),
                 FIRST_BONUS, 4, "first bonus")
    out, tops = drv.step_batch([0], {0: s}, FakeTok(), {0: prompt.clone()},
                               top_k_map={0: 4})
    check("all accepted + bonus", out[0] == [7, 8, 9])
    vl = accept_fn(None, None, None)[0]
    pair_matches(tops[0][0], dense(vl[0], s, prompt), 7, 4, "draft0")
    pair_matches(tops[0][1], dense(vl[1], s, prompt), 8, 4, "draft1")
    pair_matches(tops[0][2], dense(vl[2], s, prompt), 9, 4, "bonus")


def test_sampled_rejection_residual():
    print("sampled row: rejection at draft0 -> residual distribution reported")
    drafts = torch.tensor([[7, 8]], dtype=torch.long)
    s = make_settings()

    def fn(vids, pos, rows):
        vl = torch.full((1, W + 1, V), -50.0)
        vl[0, 0, 10] = 50.0        # target strongly disagrees with draft 7
        vl[0, 1, 8] = 50.0
        vl[0, 2, 9] = 50.0
        return vl

    drv, pg = build(1, drafts, fn)
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    arm(drv, 0, [1, 2, 3], s, 4)
    drv.step_batch([0], {0: s}, FakeTok(), {0: prompt.clone()}, top_k_map={0: 4})
    out, tops = drv.step_batch([0], {0: s}, FakeTok(), {0: prompt.clone()},
                               top_k_map={0: 4})
    check("rejected -> single residual bonus", out[0] == [10])
    p = dense(fn(None, None, None)[0, 0], s, prompt)
    resid = p.clone()
    resid[7] = 0.0
    resid = resid / resid.sum()
    pair_matches(tops[0][0], resid, 10, 4, "residual bonus")
    tt, tp, sel = tops[0][0]
    check("draft point mass removed", 7 not in tt.view(-1).tolist())


def test_serial_penalties():
    print("sampled row with rep penalty (serial walk): history-aware probs")
    drafts = torch.tensor([[7, 8]], dtype=torch.long)
    s = make_settings(rep=1.2)

    def fn(vids, pos, rows):
        vl = torch.full((1, W + 1, V), -10.0)
        vl[0, 0, 7] = 10.0
        vl[0, 1, 8] = 10.0
        vl[0, 2, 9] = 10.0
        return vl

    drv, pg = build(1, drafts, fn)
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    arm(drv, 0, [1, 2, 3], s, 3)
    drv.step_batch([0], {0: s}, FakeTok(), {0: prompt.clone()}, top_k_map={0: 3})
    out, tops = drv.step_batch([0], {0: s}, FakeTok(), {0: prompt.clone()},
                               top_k_map={0: 3})
    check("serial burst", out[0] == [7, 8, 9])
    vl = fn(None, None, None)[0]
    seq = prompt.clone()
    pair_matches(tops[0][0], dense(vl[0], s, seq), 7, 3, "serial draft0")
    seq = torch.cat([seq, torch.tensor([[7]])], dim=-1)
    pair_matches(tops[0][1], dense(vl[1], s, seq), 8, 3, "serial draft1")
    seq = torch.cat([seq, torch.tensor([[8]])], dim=-1)
    pair_matches(tops[0][2], dense(vl[2], s, seq), 9, 3, "serial bonus")


def test_mixed_batch_distinct_k():
    print("B=2 mixed rows: per-row K shapes + alignment")
    drafts = torch.tensor([[7, 8], [7, 8]], dtype=torch.long)
    s = make_settings()

    def fn(vids, pos, rows):
        vl = torch.full((2, W + 1, V), -50.0)
        for b in range(2):
            vl[b, 0, 7] = 50.0
            vl[b, 1, 8] = 50.0
            vl[b, 2, 9] = 50.0
        return vl

    drv, pg = build(2, drafts, fn)
    arm(drv, 0, [1, 2, 3], None, 2)
    arm(drv, 1, [4, 5], s, 5)
    smap = {0: None, 1: s}
    seqs = {0: torch.tensor([[1, 2, 3]]), 1: torch.tensor([[4, 5]])}
    drv.step_batch([0, 1], smap, FakeTok(), seqs, top_k_map={0: 2, 1: 5})
    out, tops = drv.step_batch([0, 1], smap, FakeTok(), seqs, top_k_map={0: 2, 1: 5})
    check("row0 K=2 shape", tops[0][0][0].shape == (1, 1, 2))
    check("row1 K=5 shape", tops[1][0][0].shape == (1, 1, 5))
    check("row0 aligned", len(tops[0]) == len(out[0]))
    check("row1 aligned", len(tops[1]) == len(out[1]))
    check("row1 bonus top1", int(tops[1][-1][0][0, 0, 0]) == 9)


def test_no_topk_compat():
    print("no top_k_map: legacy dict return, no reporting computed")
    drafts = torch.tensor([[7, 8]], dtype=torch.long)
    drv, pg = build(1, drafts, accept_fn)
    arm(drv, 0, [1, 2, 3], None, 0)
    check("first bonus top None", drv.rows[0]["pending_top"] == [None])
    seq = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out1 = drv.step_batch([0], {0: None}, FakeTok(), {0: seq})
    check("legacy first drain", isinstance(out1, dict) and out1[0] == [FIRST_BONUS])
    out = drv.step_batch([0], {0: None}, FakeTok(), {0: seq})
    check("legacy dict return", isinstance(out, dict) and out[0] == [7, 8, 9])
    check("pending_top drained", drv.rows[0]["pending_top"] == [])


def test_forced_none_and_resume():
    print("forcing window: forced token -> None entry; resume bonus queued + reported")
    from exllamav2.generator.hooks import ExLlamaV2ReasoningBudget

    class BudgetTok(FakeTok):
        def decode(self, t, decode_special_tokens=False):
            return "".join({0: "<s>", 2: "x", 11: "<e>"}.get(int(i), "?")
                           for i in t.view(-1).tolist())

        def encode(self, text, encode_special_tokens=False):
            return torch.tensor([11], dtype=torch.long)

    bs = SimpleNamespace(reasoning_budget_tokens=1, reasoning_budget_message="",
                         reasoning_start_tag="<s>", reasoning_end_tag="<e>",
                         reasoning_budget_start_open=False)
    b = ExLlamaV2ReasoningBudget(BudgetTok(), bs)
    b.observe(torch.tensor([[0]]))
    b.observe(torch.tensor([[2]]))      # cap -> forcing armed
    check("forcing armed", b.forcing)

    drafts = torch.tensor([[7, 8]], dtype=torch.long)
    drv, pg = build(1, drafts, accept_fn)
    pg.cache.seq_lens[0] = 10
    drv.rows[0] = {"budget": b, "forcing": True, "pending": [], "pending_top": [],
                   "tokens": [0, 2], "n_prompt": 1}
    drv._force_round([0], {0: None}, BudgetTok(), {0: None}, None, top_k_map={0: 3})
    row = drv.rows[0]
    check("forced + resume queued", len(row["pending"]) == 2)
    check("forced entry None", row["pending_top"][0] is None)
    check("resume bonus top present", row["pending_top"][1] is not None)
    out, tops = drv.step_batch([0], {0: None}, BudgetTok(), {0: None},
                               top_k_map={0: 3})
    check("drain aligned with None", len(tops[0]) == len(out[0]) == 2
          and tops[0][0] is None and tops[0][1] is not None)
    check("resume bonus emitted", out[0][1] == row["pending_bonus"])


def test_bypass_w0():
    print("acc-bypass W=0 round: single bonus token still reported")
    drafts = torch.zeros((1, 0), dtype=torch.long)
    s = make_settings()

    def fn(vids, pos, rows):
        vl = torch.full((1, 1, V), -50.0)
        vl[0, 0, 9] = 50.0
        return vl

    drv, pg = build(1, drafts, fn)
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    arm(drv, 0, [1, 2, 3], s, 3)
    # begin_row resets bypass (fresh-job trial) -- engage it AFTER arming.
    drv._bypass = True
    drv._bypass_rounds = 0
    drv.step_batch([0], {0: s}, FakeTok(), {0: prompt.clone()}, top_k_map={0: 3})
    out, tops = drv.step_batch([0], {0: s}, FakeTok(), {0: prompt.clone()},
                               top_k_map={0: 3})
    check("bypass round emits 1", out[0] == [9])
    check("bypass tops aligned", len(tops[0]) == 1)
    pair_matches(tops[0][0], dense(fn(None, None, None)[0, 0], s, prompt), 9, 3,
                 "bypass bonus")


if __name__ == "__main__":
    torch.manual_seed(0)
    for fn_ in (test_greedy_topk, test_sampled_precompute_accept,
                test_sampled_rejection_residual, test_serial_penalties,
                test_mixed_batch_distinct_k, test_no_topk_compat,
                test_forced_none_and_resume, test_bypass_w0):
        fn_()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
