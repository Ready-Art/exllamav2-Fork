"""Batched paged gather/scatter must be byte-identical to the per-page loop.

_gather_range/_scatter_range used one GPU copy per 128-token page: at 145k tokens
that is ~59k launches for the full layers alone (~64k per offload pack), which made
a lineage save take 6-13 s on the scheduler thread. They now do one index_copy_ /
index_select per whole-page run. This checks equivalence on CPU (no GPU needed),
including unaligned starts, partial head/tail pages, empty ranges and the
short-table fallback.

Run: python -m unittest tests.test_paged_range_batch
"""
import random
import types
import unittest

import torch

from exllamav2.cache import ExLlamaV2Cache_Paged


def old_scatter(arena, table, start, n, src, page):
    done = 0
    while done < n:
        lp = (start + done) // page
        off = (start + done) % page
        take = min(page - off, n - done)
        arena[table[lp], off:off + take].copy_(src[0, done:done + take])
        done += take


def old_gather(arena, table, start, n, dst, page):
    done = 0
    while done < n:
        lp = (start + done) // page
        off = (start + done) % page
        take = min(page - off, n - done)
        dst[0, done:done + take].copy_(arena[table[lp], off:off + take])
        done += take


class TestPagedRangeBatch(unittest.TestCase):
    def setUp(self):
        self.page = 128
        self.stub = types.SimpleNamespace(page_size=self.page)
        self.stub._page_run = types.MethodType(
            ExLlamaV2Cache_Paged._page_run, self.stub)
        self.scatter = types.MethodType(ExLlamaV2Cache_Paged._scatter_range, self.stub)
        self.gather = types.MethodType(ExLlamaV2Cache_Paged._gather_range, self.stub)

    def _arena(self, npages, kvh=2, hd=8, dtype=torch.int8):
        return torch.arange(npages * self.page * kvh * hd, dtype=torch.int64).to(dtype) \
            .reshape(npages, self.page, kvh, hd)

    def test_scatter_matches_old(self):
        rng = random.Random(7)
        for npages in (4, 17, 40):
            table = list(range(npages))
            rng.shuffle(table)
            for start in (0, 1, 63, 127, 128, 129, 255, 300):
                for n in (0, 1, 5, 127, 128, 129, 256, 300, 511, 1000):
                    if start + n > npages * self.page:
                        continue
                    a = self._arena(npages)
                    b = a.clone()
                    src = torch.full((1, n, 2, 8), -3, dtype=torch.int8)
                    old_scatter(a, table, start, n, src, self.page)
                    self.scatter(b, table, start, n, src)
                    self.assertTrue(torch.equal(a, b),
                                    f"scatter npages={npages} start={start} n={n}")

    def test_gather_matches_old(self):
        rng = random.Random(11)
        for npages in (4, 17, 40):
            table = list(range(npages))
            rng.shuffle(table)
            for start in (0, 1, 63, 127, 128, 129, 255, 300):
                for n in (0, 1, 5, 127, 128, 129, 256, 300, 511, 1000):
                    if start + n > npages * self.page:
                        continue
                    arena = self._arena(npages)
                    a = torch.zeros(1, n, 2, 8, dtype=torch.int8)
                    b = a.clone()
                    old_gather(arena, table, start, n, a, self.page)
                    self.gather(arena, table, start, n, b)
                    self.assertTrue(torch.equal(a, b),
                                    f"gather npages={npages} start={start} n={n}")

    def test_roundtrip(self):
        """scatter then gather through the same table returns the source."""
        npages = 40
        table = list(range(npages))
        random.Random(3).shuffle(table)
        arena = torch.zeros(npages, self.page, 2, 8, dtype=torch.int8)
        n = 3000
        src = torch.randint(-127, 127, (1, n, 2, 8), dtype=torch.int8)
        self.scatter(arena, table, 17, n, src)
        out = torch.zeros_like(src)
        self.gather(arena, table, 17, n, out)
        self.assertTrue(torch.equal(src, out))

    def test_fp16_and_scales_shapes(self):
        """The real arenas are int8 stripes plus fp16 per-(token,head) scales."""
        npages = 12
        table = list(range(npages))
        random.Random(5).shuffle(table)
        for shape, dtype in (((npages, self.page, 2, 128), torch.int8),
                             ((npages, self.page, 2, 1), torch.float16),
                             ((npages, self.page, 2, 128), torch.float16)):
            arena = torch.zeros(shape, dtype=dtype)
            n = 1000
            src = torch.randn((1, n) + shape[2:]).to(dtype)
            self.scatter(arena, table, 5, n, src)
            out = torch.zeros_like(src)
            self.gather(arena, table, 5, n, out)
            self.assertTrue(torch.equal(src, out), f"shape={shape} dtype={dtype}")

    def test_short_table_falls_back(self):
        """A table too short for the whole-page run must behave like the old loop."""
        npages = 8
        table = list(range(npages))
        arena = self._arena(npages)
        b = arena.clone()
        n = 300
        src = torch.full((1, n, 2, 8), -1, dtype=torch.int8)
        # 300 tokens need 2 whole pages; a 1-entry table cannot cover the run, so
        # the batched path must fall back and fail exactly where the old loop did.
        short = table[:1]
        with self.assertRaises(IndexError):
            old_scatter(arena, short, 0, n, src, self.page)
        with self.assertRaises(IndexError):
            self.scatter(b, short, 0, n, src)


@unittest.skipUnless(torch.cuda.is_available(), "cross-device staging needs a GPU")
class TestPagedRangeCrossDevice(unittest.TestCase):
    """index_copy_ / index_select(out=) require same-device operands, but the
    per-page copy_ they replaced did H2D/D2H implicitly. The cold-restore path
    (_restore_row_offload_paged) passes a HOST flat slice into a GPU arena, which
    crashed rank 3 with 'source is on cpu ... wrapper_CUDA_index_copy_'. Both
    helpers must stage across devices and stay byte-identical to the old loop."""

    page = 128

    def setUp(self):
        self.stub = types.SimpleNamespace(page_size=self.page)
        self.stub._page_run = types.MethodType(
            ExLlamaV2Cache_Paged._page_run, self.stub)
        self.scatter = types.MethodType(ExLlamaV2Cache_Paged._scatter_range, self.stub)
        self.gather = types.MethodType(ExLlamaV2Cache_Paged._gather_range, self.stub)
        self.dev = "cuda:0"

    def test_scatter_host_src_into_device_arena(self):
        npages, n, start = 40, 3000, 17
        table = list(range(npages))
        random.Random(3).shuffle(table)
        src = torch.randint(-127, 127, (1, n, 2, 8), dtype=torch.int8)  # CPU
        a = torch.zeros(npages, self.page, 2, 8, dtype=torch.int8, device=self.dev)
        b = a.clone()
        old_scatter(a, table, start, n, src, self.page)   # per-page H2D
        self.scatter(b, table, start, n, src)             # staged + batched
        self.assertTrue(torch.equal(a, b))

    def test_gather_device_arena_into_host_dst(self):
        npages, n, start = 40, 3000, 17
        table = list(range(npages))
        random.Random(5).shuffle(table)
        arena = torch.randint(-127, 127, (npages, self.page, 2, 8),
                              dtype=torch.int8, device=self.dev)
        a = torch.zeros(1, n, 2, 8, dtype=torch.int8)     # CPU
        b = a.clone()
        old_gather(arena, table, start, n, a, self.page)  # per-page D2H
        self.gather(arena, table, start, n, b)            # staged + batched
        self.assertTrue(torch.equal(a, b))

    def test_cross_device_roundtrip(self):
        npages, n, start = 40, 3000, 17
        table = list(range(npages))
        random.Random(7).shuffle(table)
        arena = torch.zeros(npages, self.page, 2, 8, dtype=torch.int8, device=self.dev)
        src = torch.randint(-127, 127, (1, n, 2, 8), dtype=torch.int8)
        self.scatter(arena, table, start, n, src)
        out = torch.zeros_like(src)
        self.gather(arena, table, start, n, out)
        self.assertTrue(torch.equal(src, out))


if __name__ == "__main__":
    unittest.main()
