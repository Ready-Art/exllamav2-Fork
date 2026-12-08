"""Offload pack/restore BYTE parity across KV precisions (model-free, <2 GB).

Gates the rank-agnostic per-row sizing in _pack_row_offload / _restore_row_offload.
The cold-tier pack used to index t.shape[3] on every kv_i8 tensor, but per-head
int8 / q6 scales are 3-D (batch, depth, kvh) -> IndexError on EVERY offload for
per-head int8 KV (the user's config). The exception was swallowed, so the cold
tier stayed empty and displaced continuations always full-re-prefilled.

Builds a synthetic SWA cache (full + ring layers) at each precision combination,
fills the storage deterministically, packs row 0, clobbers it, restores, and
asserts byte-identical storage + bookkeeping. Also partial (truncated) restore.

Usage: venv/bin/python exllamav2-Fork/mtp/offload_pack_parity.py
"""
import os, sys, types, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exllamav2.cache import (kv_storage_shape, kv_storage_dtype, kv_scale_shape,
                             kvq_quant_chunk)
from exllamav2.tp_mp import _pack_row_offload, _restore_row_offload

DEV = "cuda:0"
B = 2
KVH = 2
RING = 2304          # page-aligned ring (sw 1024 + chunk 1280)
MAXSEQ = 4096
FAILS = []


def byte_sum(t):
    return int(t.contiguous().view(torch.uint8).to(torch.int64).sum().item())


def make_cache(layers, hd):
    """layers: list of (kb, vb, is_swa). Mirrors ExLlamaV2Cache_SWA storage layout."""
    c = types.SimpleNamespace()
    c.batch_size = B
    c.max_seq_len = MAXSEQ
    c.kv_state_size = RING
    c.is_swa_layer = [swa for (_, _, swa) in layers]
    c.key_states = [None] * len(layers)
    c.value_states = [None] * len(layers)
    c.kv_i8 = {}
    c.seq_lens = [0] * B
    c.window_begs = [0] * B
    c.gdn_conv_states = []
    c.gdn_ssm_states = []
    g = torch.Generator(device=DEV).manual_seed(7)
    for i, (kb, vb, swa) in enumerate(layers):
        depth = RING if swa else MAXSEQ
        kq = torch.zeros(kv_storage_shape(B, depth, KVH, hd, kb),
                         dtype=kv_storage_dtype(kb), device=DEV)
        vq = torch.zeros(kv_storage_shape(B, depth, KVH, hd, vb),
                         dtype=kv_storage_dtype(vb), device=DEV)
        kss = kv_scale_shape(B, depth, KVH, hd, kb)
        vss = kv_scale_shape(B, depth, KVH, hd, vb)
        ks = torch.zeros(kss, dtype=torch.half, device=DEV) if kss else None
        vs = torch.zeros(vss, dtype=torch.half, device=DEV) if vss else None
        # Deterministic fill: quantize random fp16 sources so scales/stripes carry
        # realistic, distinct bytes (a pure byte-copy parity gate).
        sk = (torch.randn(depth, KVH, hd, generator=g, device=DEV) * 0.5).half()
        sv = (torch.randn(depth, KVH, hd, generator=g, device=DEV) * 0.5).half()
        sk[:, 0, :8] *= 6.0
        sv[:, 0, :8] *= 6.0
        if kb == 16 and vb == 16:
            kq[0].copy_(sk); vq[0].copy_(sv)
            c.key_states[i] = kq
            c.value_states[i] = vq
        else:
            kvq_quant_chunk(sk, sv, kq, vq, ks, vs, 0, depth, KVH, hd)
            c.kv_i8[i] = (kq, vq, ks, vs)
            if kb == 16:
                c.key_states[i] = kq
            if vb == 16:
                c.value_states[i] = vq
    return c


def fingerprint(c, row, pos, wb):
    fp = {}
    n = max(0, min(pos - wb, RING))
    for i in range(len(c.key_states)):
        swa = c.is_swa_layer[i]
        rows = n if swa else pos
        if i in c.kv_i8:
            for j, t in enumerate(c.kv_i8[i]):
                if t is not None:
                    fp[(i, j)] = byte_sum(t[row, :rows])
        else:
            fp[(i, "k")] = byte_sum(c.key_states[i][row, :rows])
            fp[(i, "v")] = byte_sum(c.value_states[i][row, :rows])
    return fp


def clobber(c, row):
    g = torch.Generator(device=DEV).manual_seed(99)
    for i in range(len(c.key_states)):
        ts = list(c.kv_i8[i]) if i in c.kv_i8 else [c.key_states[i], c.value_states[i]]
        for t in ts:
            if t is None:
                continue
            if t.dtype == torch.half:
                t[row].copy_(torch.randn(t.shape[1:], generator=g, device=DEV).half())
            elif t.dtype == torch.int8:
                t[row].copy_(torch.randint(-128, 127, t.shape[1:], generator=g,
                                           device=DEV, dtype=torch.int8))
            else:
                t[row].copy_(torch.randint(0, 255, t.shape[1:], generator=g,
                                           device=DEV, dtype=torch.uint8))


def case(name, layers, hd, group_env=None):
    if group_env is not None:
        os.environ["EXL2_KV_INT8_GROUP"] = str(group_env)
    elif "EXL2_KV_INT8_GROUP" in os.environ:
        del os.environ["EXL2_KV_INT8_GROUP"]
    # q6/int4 group envs default; set per-group for the q6 case via EXL2_KV_Q6_GROUP
    c = make_cache(layers, hd)
    pos, wb = 3000, 3000 - RING      # full layers [0,3000); ring prefix [wb,3000)
    c.seq_lens[0] = pos
    c.window_begs[0] = wb
    ctx = {"cache": c}
    fp0 = fingerprint(c, 0, pos, wb)
    flat, meta = _pack_row_offload(ctx, 0, pos, wb)
    assert flat.numel() > 0
    clobber(c, 0)
    fp_c = fingerprint(c, 0, pos, wb)
    assert fp_c != fp0, "clobber did not change storage"
    _restore_row_offload(c, 0, flat, meta, pos, wb)
    fp_r = fingerprint(c, 0, pos, wb)
    full_ok = fp_r == fp0
    book_ok = (c.seq_lens[0] == pos and c.window_begs[0] == wb)
    # partial restore at p: must equal full-restore-then-truncate prefix
    p = pos - 400
    clobber(c, 0)
    _restore_row_offload(c, 0, flat, meta, p, wb)
    fp_part = fingerprint(c, 0, p, wb)
    clobber(c, 0)
    _restore_row_offload(c, 0, flat, meta, pos, wb)
    # truncate in place: zero rows [p, pos) on full layers, ring rows above p-wb
    n_full = p
    n_ring = max(0, min(p - wb, RING))
    for i in range(len(c.key_states)):
        rows = n_ring if c.is_swa_layer[i] else n_full
        ts = list(c.kv_i8[i]) if i in c.kv_i8 else [c.key_states[i], c.value_states[i]]
        for t in ts:
            if t is not None:
                t[0, rows:pos if not c.is_swa_layer[i] else RING].zero_()
    fp_trunc = fingerprint(c, 0, p, wb)
    part_ok = fp_part == fp_trunc
    ok = full_ok and book_ok and part_ok
    print(f"  {'PASS' if ok else 'FAIL'} {name} hd{hd}: full={full_ok} "
          f"book={book_ok} partial={part_ok} bytes={flat.numel()/2**20:.2f}MB")
    if not ok:
        FAILS.append(name)


if __name__ == "__main__":
    print("offload pack/restore byte parity:")
    # per-head int8 (3-D scales) -- THE crashing config (user kv_cache_k/v int8)
    case("per-head int8 full+swa", [(8, 8, False), (8, 8, True)], 128, group_env=0)
    case("per-head int8 hd512", [(8, 8, False), (8, 8, True)], 512, group_env=0)
    # per-group int8 (4-D scales)
    case("per-group int8 g32", [(8, 8, False), (8, 8, True)], 128, group_env=32)
    # q6 (uint8 stripes + per-head 3-D scales by default)
    case("q6 full+swa", [(6, 6, False), (6, 6, True)], 128)
    case("q6 hd512", [(6, 6, False), (6, 6, True)], 512)
    # int4 (uint8 stripes + per-group scales)
    case("int4 full+swa", [(4, 4, False), (4, 4, True)], 128)
    # fp16 (no kv_i8) -- the originally-working path
    case("fp16 full+swa", [(16, 16, False), (16, 16, True)], 128)
    # mixed K-int8 / V-fp16 (3-D K scale + 4-D fp16 V in one kv_i8 entry)
    case("mixed K8/Vfp16", [(8, 16, False), (8, 16, True)], 128, group_env=0)
    # mixed-precision layer set resembling Gemma-4 (int8 full + fp16 SWA)
    case("int8 full + fp16 swa", [(8, 8, False), (16, 16, True)], 512, group_env=0)
    print("ALL PASS" if not FAILS else f"FAILS: {FAILS}")
    sys.exit(0 if not FAILS else 1)