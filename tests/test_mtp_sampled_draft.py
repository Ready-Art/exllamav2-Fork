"""Sampled MTP draft + generalized-q rejection accept — CPU math gates (no GPU).

Validates the two pieces the Gemma-4 MTP drafter now shares with DFlash2:
  1. _sample_topk draws the draft FROM the top-k proposal q (inverse-CDF), so the
     exported qinfo describes the actual proposal.
  2. The driver's accept rule -- accept min(1, p/q), resample the first rejection
     from normalize(max(0, p - q)), bonus from p -- emits the exact target
     distribution p for ANY proposal q (Monte Carlo). This is the contract
     _accept_precompute implements (A[k] = min(1, P/q_chosen); R = max(0, P - q)).
"""

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from exllamav2.mtp_drafter import _sample_topk


class TestSampleTopk(unittest.TestCase):

    def test_draws_from_q(self):
        torch.manual_seed(0)
        V, k, B = 50, 8, 1
        logits = torch.randn(B, V)
        temp = torch.tensor([0.7])
        tv, ti = logits.topk(k, dim = -1)
        q = torch.softmax(tv / temp.unsqueeze(-1), dim = -1)[0]
        counts = torch.zeros(k)
        N = 200000
        for _ in range(N):
            u = torch.rand(B)
            rank, greedy, cand, qq = _sample_topk(logits, temp, u, k)
            counts[int(rank[0])] += 1
            self.assertTrue(torch.equal(cand[0], ti[0]))
            self.assertAlmostEqual(float(qq.sum()), 1.0, places = 5)
        emp = counts / N
        # inverse-CDF sampling reproduces q within Monte Carlo noise
        self.assertLess(float((emp - q).abs().max()), 0.01)

    def test_greedy_is_top1(self):
        logits = torch.randn(1, 30)
        temp = torch.tensor([1.0])
        rank, greedy, cand, q = _sample_topk(logits, temp, torch.zeros(1), 8)
        # greedy/rank are POSITIONS within the top-k (greedy == 0 == the argmax
        # slot); cand maps them to vocab ids. The greedy choice is cand[greedy].
        self.assertEqual(int(greedy[0]), 0)
        self.assertEqual(int(cand[0, int(greedy[0])]), int(logits.argmax()))
        self.assertEqual(int(cand[0, 0]), int(logits.argmax()))
        # u=0 -> rank 0 (top-1)
        self.assertEqual(int(rank[0]), 0)


class TestRejectionExactness(unittest.TestCase):
    """Reference implementation of the driver's accept rule; emitted dist == p."""

    def _emit(self, p, q, cand, rng):
        # draft d ~ q (over cand)
        cq = torch.cumsum(q, 0)
        j = int(torch.searchsorted(cq, torch.tensor(rng.random())).clamp(max = len(cand) - 1))
        d = int(cand[j])
        qd = float(q[j])
        thr = min(1.0, float(p[d]) / qd) if qd > 1e-12 else 1.0
        if rng.random() < thr:
            return d
        resid = p.clone()
        resid[cand] -= q
        resid.clamp_(min = 0.0)
        s = float(resid.sum())
        resid = resid / s if s > 1e-12 else p
        cr = torch.cumsum(resid, 0)
        return int(torch.searchsorted(cr, torch.tensor(rng.random())).clamp(max = len(p) - 1))

    def test_emits_target_distribution(self):
        import random
        rng = random.Random(123)
        torch.manual_seed(3)
        V, k = 40, 6
        p = torch.softmax(torch.randn(V), 0)
        # proposal: top-k of a DIFFERENT (noisy) score, renormalized -- q != p
        score = torch.randn(V)
        cand = score.topk(k).indices
        q = torch.softmax(score[cand] / 0.9, 0)
        counts = torch.zeros(V)
        N = 300000
        for _ in range(N):
            counts[self._emit(p, q, cand, rng)] += 1
        emp = counts / N
        self.assertLess(float((emp - p).abs().max()), 0.01)
        # total variation small
        self.assertLess(float(0.5 * (emp - p).abs().sum()), 0.02)


if __name__ == "__main__":
    unittest.main(verbosity = 2)
