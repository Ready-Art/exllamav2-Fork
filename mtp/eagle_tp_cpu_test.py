"""CPU-only correctness checks for the TP-sharded EAGLE drafter's NOVEL layout logic
(no GPU / no model): (1) Megatron col/row weight sharding reconstructs the full
GEMM (INT8 per-group + INT4 packed nibbles + Q6 4-values/3-bytes, scale slicing),
(2) the uneven-VC head-logit allgather places each rank's rows at its vocab range.

Run: CUDA_VISIBLE_DEVICES="" venv/bin/python mtp/eagle_tp_cpu_test.py
"""
import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 4
FAIL = []


def check(name, ok, extra=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {extra}", flush=True)
    if not ok:
        FAIL.append(name)


def shard_weights(w8, ws, grp, is_col, bits, world):
    """Mirror EagleMistralDrafter.setup_tp's slicing exactly."""
    N = w8.shape[0]
    if bits == 4:
        K = w8.shape[1] * 2
    elif bits == 6:
        K = w8.shape[1] * 4 // 3
    else:
        K = w8.shape[1]
    shards = []
    for r in range(world):
        if is_col:
            a, b = N * r // world, N * (r + 1) // world
            sw, ss = w8[a:b].contiguous(), ws[a:b].contiguous()
        else:
            ka, kb = K * r // world, K * (r + 1) // world
            if bits == 4:
                sw = w8[:, ka // 2:kb // 2].contiguous()
            elif bits == 6:
                sw = w8[:, ka * 3 // 4:kb * 3 // 4].contiguous()
            else:
                sw = w8[:, ka:kb].contiguous()
            ss = ws[:, ka // grp:kb // grp].contiguous()
        shards.append((sw, ss, grp))
    return shards


def dequant(w8, ws, grp, bits):
    if bits == 4:
        from exllamav2.weight_quant import dequant_int4
        return dequant_int4(w8, ws, grp)
    if bits == 6:
        from exllamav2.weight_quant import dequant_q6
        return dequant_q6(w8, ws, grp)
    return w8.half() * ws.repeat_interleave(grp, dim=1)


def test_sharding():
    torch.manual_seed(0)
    B, H, inter = 3, 512, 1024
    grp8, g4 = 128, 32
    cases = [
        ("q (col, int8)", (H, H), grp8, True, 8),
        ("k (col, int8)", (H // 4, H), grp8, True, 8),
        ("w1 (col, int8)", (inter, H), grp8, True, 8),
        ("o (row, int8)", (H, H), grp8, False, 8),
        ("w2 (row, int8)", (H, inter), grp8, False, 8),
        ("fc (row, int8)", (H, 2 * H), grp8, False, 8),
        ("w2 (row, int4)", (H, inter), g4, False, 4),
        ("q (col, int4)", (H, H), g4, True, 4),
        ("fc (row, q6)", (H, 2 * H), g4, False, 6),
        ("o (row, q6)", (H, H), g4, False, 6),
        ("w2 (row, q6)", (H, inter), g4, False, 6),
        ("q (col, q6)", (H, H), g4, True, 6),
    ]
    for name, (N, K), grp, is_col, bits in cases:
        if bits == 4:
            from exllamav2.weight_quant import quantize_int4
            w = torch.randn(N, K).half()
            w8, ws = quantize_int4(w, grp)
        elif bits == 6:
            from exllamav2.weight_quant import quantize_q6
            w = torch.randn(N, K).half()
            w8, ws = quantize_q6(w, grp)
        else:
            w = torch.randn(N, K).half()
            ng = K // grp
            blk = w.float().view(N, ng, grp)
            s = blk.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127.0
            w8 = torch.round(blk / s).clamp(-127, 127).to(torch.int8).view(N, K)
            ws = s.squeeze(-1).half()
        x = torch.randn(B, K).half()
        ref = (x.float() @ dequant(w8, ws, grp, bits).float().t())
        shards = shard_weights(w8, ws, grp, is_col, bits, WORLD)
        if is_col:
            parts = [x.float() @ dequant(sw, ss, g, bits).float().t() for sw, ss, g in shards]
            y = torch.cat(parts, dim=-1)
        else:
            kw = K // WORLD
            parts = [x[:, r * kw:(r + 1) * kw].float() @ dequant(shards[r][0], shards[r][1], shards[r][2], bits).float().t()
                     for r in range(WORLD)]
            y = torch.stack(parts, 0).sum(0)
        rel = (y - ref).norm() / ref.norm().clamp_min(1e-9)
        check(f"shard {name}", rel < 0.02, f"rel_l2={rel:.5f}")


def _gather_worker(rank, vocab, widths, results):
    os.environ["MASTER_ADDR"] = "127.0.0.1"; os.environ["MASTER_PORT"] = "29591"
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    from exllamav2.eagle_drafter import _eagle_tp_head_gather
    split = []
    a = 0
    for r, w in enumerate(widths):
        split.append((r, a, a + w)); a += w
    torch.manual_seed(100 + rank)
    B = 2
    hl = torch.randn(B, widths[rank]).half()
    full = _eagle_tp_head_gather(hl, dist.group.WORLD, split, vocab, hl.device)
    # reference: place each rank's rows at its range
    ref = torch.zeros(B, vocab).half()
    torch.manual_seed(100 + rank)
    mine = torch.randn(B, widths[rank]).half()
    r, aa, bb = split[rank]
    be = min(bb, vocab)
    ref[:, aa:be] = mine[:, :be - aa]
    # gather all ranks' refs via simple allgather of padded for comparison
    pad = max(widths)
    buf = torch.zeros(B, pad).half(); buf[:, :widths[rank]] = mine
    gs = [torch.zeros_like(buf) for _ in widths]
    dist.all_gather(gs, buf)
    ref2 = torch.zeros(B, vocab).half()
    for (rr, aa2, bb2), g in zip(split, gs):
        be2 = min(bb2, vocab)
        if aa2 < be2:
            ref2[:, aa2:be2] = g[:, :be2 - aa2]
    ok = torch.equal(full, ref2)
    results[rank] = ok
    dist.barrier()
    dist.destroy_process_group()


def test_head_gather():
    for vocab, widths in [(100, [25, 25, 25, 25]), (100, [30, 25, 25, 20]), (97, [25, 25, 25, 22])]:
        mgr = mp.Manager(); results = mgr.dict()
        mp.spawn(_gather_worker, args=(vocab, widths, results), nprocs=WORLD, join=True)
        ok = all(results.get(r, False) for r in range(WORLD))
        check(f"head_gather vocab={vocab} widths={widths}", ok)


def _embed_worker(rank, vocab, widths, results):
    os.environ["MASTER_ADDR"] = "127.0.0.1"; os.environ["MASTER_PORT"] = "29593"
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    from exllamav2.eagle_drafter import _eagle_tp_embed
    import types
    split = []; a = 0
    for r, w in enumerate(widths):
        split.append((r, a, a + w)); a += w
    torch.manual_seed(7)
    full = torch.randn(vocab, 32).half()
    _, aa, bb = split[rank]
    emb_mod = types.SimpleNamespace(_tp_vocab_shard=(aa, bb),
                                    get_weight=lambda: full[aa:bb])
    ids = torch.randint(0, vocab, (2, 1))
    part = _eagle_tp_embed(ids, emb_mod, dist.group.WORLD, ids.device)
    ref = F.embedding(ids, full)
    results[rank] = torch.equal(part, ref)
    dist.barrier(); dist.destroy_process_group()


def test_embed_shard():
    # one-hot vocab-shard SUM-reduce must reconstruct the EXACT full embed rows
    for vocab, widths in [(100, [25, 25, 25, 25]), (100, [30, 25, 25, 20]), (97, [25, 25, 25, 22])]:
        mgr = mp.Manager(); results = mgr.dict()
        mp.spawn(_embed_worker, args=(vocab, widths, results), nprocs=WORLD, join=True)
        ok = all(results.get(r, False) for r in range(WORLD))
        check(f"embed_shard vocab={vocab} widths={widths}", ok)


if __name__ == "__main__":
    test_sharding()
    test_head_gather()
    test_embed_shard()
    print(f"\n[tp-cpu] {'ALL PASS' if not FAIL else 'FAILURES: ' + str(FAIL)}", flush=True)
    sys.exit(1 if FAIL else 0)