"""Sparse-subset drafter embed table: EXACTNESS + VRAM (CPU, no model load).

The drafter's captured window used to index a FULL fp16 copy of the target embed
table on the master (Gemma-4: 262144x5376 = 2688 MiB). With an active sparse head
every DRAFTED id is in sparse.ids, so the table holds only those rows plus one
scratch row per batch row for the SEED token (which can be any id).

These tests bind the REAL methods to a bare instance and check the lookup is
bit-exact against the full table for: in-subset ids, out-of-subset seeds, mixed
batch rows, and the normalize_embeddings scale fold.

Usage: python tests/test_mtp_subset_embed.py   (rig venv; CPU only)
"""

import pathlib
import sys
import types
import unittest

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from exllamav2.mtp_drafter import Gemma4AssistantDrafter as MTPDrafter

VOCAB, H, COLS, MB = 512, 32, 64, 4


def make(normalize=False, scale_h=H):
    d = MTPDrafter.__new__(MTPDrafter)
    d.dev = torch.device("cpu")
    d.device = 0
    d.vocab_size = VOCAB
    d.backbone_hidden_size = scale_h
    d._t_embed_full = torch.randn(VOCAB, H, dtype=torch.half)
    d.t_embed = types.SimpleNamespace(
        archparams=types.SimpleNamespace(normalize_embeddings=normalize),
        embedding=types.SimpleNamespace(weight=d._t_embed_full))
    ids = torch.sort(torch.randperm(VOCAB)[:COLS]).values
    d.sparse = types.SimpleNamespace(active=True, ids=ids)
    d.target = types.SimpleNamespace(max_batch=MB)
    d._gpu_embed = None
    d._gpu_embed_map = None
    d._gpu_embed_oos = -1
    d._gpu_embed_rows = 0
    d._gpu_embed_ids = None
    d._embed_row_arange = None
    return d


def full_rows(d, tok):
    r = d._t_embed_full[tok.reshape(-1).long()]
    if d.t_embed.archparams.normalize_embeddings:
        r = r * (d.backbone_hidden_size ** 0.5)
    return r


class TestSubsetEmbed(unittest.TestCase):
    def test_table_is_subset_sized(self):
        d = make()
        d._ensure_gpu_embed()
        self.assertEqual(d._gpu_embed.shape[0], COLS + MB)
        self.assertEqual(d._gpu_embed_rows, COLS)
        self.assertEqual(d._gpu_embed_oos, COLS)
        self.assertLess(d._gpu_embed.numel(), d._t_embed_full.numel())

    def test_in_subset_ids_exact(self):
        d = make()
        d._ensure_gpu_embed()
        # B <= max_batch (one token per batch row) -- the graph's contract.
        tok = d.sparse.ids[:MB]
        self.assertTrue(torch.equal(d._embed_rows(tok, MB), full_rows(d, tok)))
        one = d.sparse.ids[:1]
        self.assertTrue(torch.equal(d._embed_rows(one, 1), full_rows(d, one)))

    def test_out_of_subset_seed_exact_after_staging(self):
        d = make()
        d._ensure_gpu_embed()
        oos = torch.tensor([int(i) for i in range(VOCAB)
                            if not bool((d.sparse.ids == i).any())][:1])
        d._stage_seed_embed(oos)
        got = d._embed_rows(oos, 1)
        self.assertTrue(torch.equal(got, full_rows(d, oos)))

    def test_mixed_batch_rows_exact(self):
        d = make()
        d._ensure_gpu_embed()
        # row0 in-subset, row1 out-of-subset, row2 in-subset, row3 out-of-subset
        inset = d.sparse.ids[:2]
        oos = torch.tensor([int(i) for i in range(VOCAB)
                            if not bool((d.sparse.ids == i).any())][:2])
        tok = torch.tensor([inset[0], oos[0], inset[1], oos[1]])
        d._stage_seed_embed(tok)
        got = d._embed_rows(tok, 4)
        self.assertTrue(torch.equal(got, full_rows(d, tok)))

    def test_scale_fold_matches(self):
        d = make(normalize=True)
        d._ensure_gpu_embed()
        tok = d.sparse.ids[:3]
        self.assertTrue(torch.equal(d._embed_rows(tok, 3), full_rows(d, tok)))
        oos = torch.tensor([int(i) for i in range(VOCAB)
                            if not bool((d.sparse.ids == i).any())][:1])
        d._stage_seed_embed(oos)
        self.assertTrue(torch.equal(d._embed_rows(oos, 1), full_rows(d, oos)))

    def test_rebuild_on_new_ids(self):
        d = make()
        d._ensure_gpu_embed()
        first = d._gpu_embed
        d._ensure_gpu_embed()
        self.assertIs(d._gpu_embed, first)          # stable while ids unchanged
        d.sparse.ids = torch.sort(torch.randperm(VOCAB)[:COLS]).values
        d._ensure_gpu_embed()
        self.assertIsNot(d._gpu_embed, first)       # rebuilt on re-selection
        tok = d.sparse.ids[:4]
        self.assertTrue(torch.equal(d._embed_rows(tok, 4), full_rows(d, tok)))

    def test_full_table_when_sparse_inactive(self):
        d = make()
        d.sparse.active = False
        d._ensure_gpu_embed()
        self.assertIsNone(d._gpu_embed_map)
        self.assertEqual(d._gpu_embed.shape[0], VOCAB)
        tok = torch.tensor([0, 7, VOCAB - 1])
        self.assertTrue(torch.equal(d._embed_rows(tok, 3), full_rows(d, tok)))

    def test_gemma_vram_saving(self):
        # Real Gemma-4 geometry: full vs 16384-row subset (+3 scratch), fp16.
        full = 262144 * 5376 * 2 / 2**20
        sub = (16384 + 3) * 5376 * 2 / 2**20
        self.assertAlmostEqual(full, 2688, delta=1)
        self.assertLess(sub, 172)
        self.assertGreater(full - sub, 2500)        # >2.5 GiB freed on the master


if __name__ == "__main__":
    unittest.main(verbosity=2)
