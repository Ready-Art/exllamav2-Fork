"""SWA ring depth decoupled from chunk_size (no GPU, no model load).

The SWA ring is allocated per sliding layer, per batch slot (+ per retained idle
lineage). Sizing it as window + chunk_size made chunk 2048->4096 add ~2 GiB of KV
per rank on Gemma-4 (50 of 60 layers sliding). cfg.swa_ring_overp() is now the single
resolver for the row cache, the unified paged pool AND the load-time VRAM
reservation, bounded by swa_prefill_tile instead of max_input_len.

Covers:
  * resolver precedence: explicit sliding_window_overp > swa_prefill_tile > legacy.
  * page alignment + the 2-page floor.
  * ring depth is INVARIANT to chunk_size (the fix).
  * tile 0 restores the legacy chunk-coupled depth.
  * the anti-truncation invariant: model.forward caps the chunk at ring-window+1,
    so the retained prefix after the shift is always >= window-1 (SWA truncation
    is silent, so this is the property that must hold for every tile size).
  * Gemma-4 VRAM: ring pages, and the chunk 2048 vs 4096 delta.

Usage: python tests/test_swa_ring_tile.py   (needs torch importable; CPU only)
"""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from exllamav2.config import ExLlamaV2Config

PAGE = 128
# Gemma-4-31B-IT real geometry (text_config): 50 sliding + 10 full, window 1024,
# SWA head_dim 256 / 16 KV heads; TP4 -> 4 KV heads per rank.
SWA_LAYERS, WINDOW, SWA_HD, SWA_KV_LOCAL = 50, 1024, 256, 4


def cfg(chunk, tile=2048, overp=None):
    c = ExLlamaV2Config.__new__(ExLlamaV2Config)
    c.max_input_len = chunk
    c.swa_prefill_tile = tile
    c.sliding_window_overp = overp
    c.sliding_window = WINDOW
    return c


def ring(c):
    raw = WINDOW + c.swa_ring_overp(PAGE)
    return ((raw + PAGE - 1) // PAGE) * PAGE


class TestResolver(unittest.TestCase):
    def test_bounded_by_tile_not_chunk(self):
        self.assertEqual(cfg(2048).swa_ring_overp(PAGE), 2048)
        self.assertEqual(cfg(4096).swa_ring_overp(PAGE), 2048)
        self.assertEqual(cfg(8192).swa_ring_overp(PAGE), 2048)

    def test_chunk_below_tile_uses_chunk(self):
        # Never allocate MORE slack than the configured chunk needs.
        self.assertEqual(cfg(512).swa_ring_overp(PAGE), 512)

    def test_explicit_overp_wins(self):
        self.assertEqual(cfg(4096, tile=2048, overp=1024).swa_ring_overp(PAGE), 1024)

    def test_legacy_tile_zero(self):
        self.assertEqual(cfg(4096, tile=0).swa_ring_overp(PAGE), 4096)
        self.assertEqual(cfg(2048, tile=0).swa_ring_overp(PAGE), 2048)

    def test_page_aligned_and_floor(self):
        for chunk, tile, overp in ((4096, 1000, None), (4096, 0, 100), (4096, 1, None)):
            o = cfg(chunk, tile, overp).swa_ring_overp(PAGE)
            self.assertEqual(o % PAGE, 0, f"overp {o} not page aligned")
            self.assertGreaterEqual(o, 2 * PAGE)


class TestRingDecoupled(unittest.TestCase):
    def test_ring_invariant_to_chunk(self):
        self.assertEqual(ring(cfg(2048)), ring(cfg(4096)))
        self.assertEqual(ring(cfg(2048)), ring(cfg(8192)))
        self.assertEqual(ring(cfg(2048)), 3072)  # window 1024 + tile 2048

    def test_legacy_ring_grew_with_chunk(self):
        self.assertEqual(ring(cfg(2048, tile=0)), 3072)
        self.assertEqual(ring(cfg(4096, tile=0)), 5120)

    def test_no_truncation_for_any_tile(self):
        # model.forward: chunk = min(chunk, ring - window + 1). After the overflow
        # shift the ring retains ring - chunk prefix rows; the chunk's first row
        # needs window - 1 of them. Must hold for every tile/chunk combination.
        for tile in (0, 256, 512, 1024, 2048, 4096):
            for chunk in (256, 1024, 2048, 4096, 8192):
                c = cfg(chunk, tile)
                r = ring(c)
                eff = min(chunk, r, max(1, r - WINDOW + 1))
                self.assertGreaterEqual(r - eff, WINDOW - 1,
                                        f"tile={tile} chunk={chunk}: prefix {r-eff} < {WINDOW-1}")
                self.assertLessEqual(eff, r)


class TestGemmaVram(unittest.TestCase):
    def _ring_mib(self, r, slots):
        pages = r // PAGE
        per_page = PAGE * SWA_KV_LOCAL * SWA_HD * 2 * 2  # K+V fp16, one layer, one rank
        return pages * per_page * SWA_LAYERS * slots / 1024 ** 2

    def test_chunk_4096_no_longer_costs_ring_vram(self):
        slots = 3 + 2  # max_batch_size 3 + idle_lineages 2 (live rig config)
        a = self._ring_mib(ring(cfg(2048)), slots)
        b = self._ring_mib(ring(cfg(4096)), slots)
        self.assertEqual(a, b)
        self.assertEqual(a, 3000)  # 24 pages * 25 MiB/page * 5 slots

    def test_legacy_delta_was_gigabytes(self):
        slots = 5
        d = self._ring_mib(ring(cfg(4096, tile=0)), slots) - self._ring_mib(ring(cfg(2048, tile=0)), slots)
        self.assertEqual(d, 2000)  # MiB per rank -> ~8 GiB across 4 GPUs

    def test_smaller_tile_saves_more(self):
        slots = 5
        self.assertLess(self._ring_mib(ring(cfg(4096, tile=1024)), slots),
                        self._ring_mib(ring(cfg(4096, tile=2048)), slots))


if __name__ == "__main__":
    unittest.main(verbosity=2)
