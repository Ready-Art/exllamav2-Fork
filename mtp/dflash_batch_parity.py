"""B>=2 DFlash TP batched-draft parity + perf harness.

Arm control: EXL2_DFLASH_TP_BATCH=1 (batched lockstep, default) vs =0 (per-row).
With a fixed seed the two arms must emit IDENTICAL token sequences (the batched
draft/feed is the same math, same per-row rng draw order). Also does a direct
static-frontier draft parity check (greedy + sampled) before driving the driver.

Usage (from ~/exl2work):
  NCCL_P2P_LEVEL=PXB EXL2_MTP_BATCH_LOG=1 DFLASH_SEED=1234 \
  venv/bin/python exllamav2-Fork/mtp/dflash_batch_parity.py
"""
import os
import sys

os.environ.setdefault("EXL2_KV_POOL", "1")
os.environ.setdefault("EXL2_KV_K", "int8")
os.environ.setdefault("EXL2_KV_V", "int8")
os.environ.setdefault("EXL2_KV_SWA", "fp16")
os.environ.setdefault("EXL2_MTP_WEIGHTS", "q6")
os.environ.setdefault("EXL2_EAGLE_KV", "int8")
os.environ.setdefault("EXL2_HEAD_WEIGHTS", "int8")
os.environ.setdefault("EXL2_SPARSE_WEIGHTS", "q6")

import torch

MD = os.environ.get("DFLASH_MODEL_DIR", "models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16")
DRAFT = os.environ.get("DFLASH_DRAFT_DIR", "weights/Muse-Glimmer-1.5-30B-assistant")
MAXSEQ = int(os.environ.get("DFLASH_MAXSEQ", "4096"))
W = int(os.environ.get("DFLASH_NUM_TOKENS", "3"))
ROUNDS = int(os.environ.get("DFLASH_ROUNDS", "100"))
SPLIT = [float(x) for x in os.environ.get("DFLASH_SPLIT", "18,22,22,22").split(",")]
SEED = int(os.environ.get("DFLASH_SEED", "1234"))
B = int(os.environ.get("DFLASH_B", "3"))

PROMPTS = [
    "Describe the harbour at dawn in a few sentences.",
    "Write a short paragraph about a blacksmith forging a sword.",
    "Explain why the sky appears blue, briefly.",
    "Tell me about a library at midnight.",
][:B]


def main():
    import random
    import time as _time
    from exllamav2 import ExLlamaV2Config, ExLlamaV2Tokenizer
    from exllamav2.tp_mp import TPProcessGroup
    from exllamav2.dflash_drafter import DFlashDrafter
    from exllamav2.mtp_mp import MTPMPBatchDriver
    from exllamav2.generator import ExLlamaV2Sampler
    c = ExLlamaV2Config()
    c.model_dir = MD
    c.prepare()
    c.arch_compat_overrides()
    c.max_seq_len = MAXSEQ
    tok = ExLlamaV2Tokenizer(c)
    pg = TPProcessGroup(MD, SPLIT, MAXSEQ, MAXSEQ, "ExLlamaV2Cache_SWA", max_batch=4)
    pg.start()
    drafter = DFlashDrafter(pg, DRAFT, device=0, num_draft_tokens=W)
    pg.enable_mtp(drafter, drafter.num_draft_tokens)
    drv = MTPMPBatchDriver(pg, drafter, window=drafter.num_draft_tokens, heal=False)
    print(f"[parity] loaded B={B} W={W} batch={os.environ.get('EXL2_DFLASH_TP_BATCH', '1')}",
          flush=True)

    settings = ExLlamaV2Sampler.Settings()
    settings.temperature = 1.0
    settings.top_p = 0.95
    settings.top_k = 64
    settings.min_p = 0.05
    settings.token_repetition_penalty = 1.0
    settings.token_frequency_penalty = 0.0
    settings.token_presence_penalty = 0.0
    settings.seed = SEED
    torch.manual_seed(SEED)
    random.seed(SEED)

    rows = list(range(B))
    seq_map = {}
    for r in rows:
        enc = tok.encode(PROMPTS[r])
        if hasattr(enc, "tolist"):
            enc = enc.view(-1).tolist()
        ids = torch.tensor([[200000] + list(enc)], dtype=torch.long)
        n = ids.shape[-1]
        pg.prefill_staging_begin(r, pg.cache.seq_lens[r] + n)
        logits, state, aux = pg.forward_state_row(r, ids, last_id_only=True,
                                                  return_row_aux=True)
        pg.prefill_staging_end(r)
        drv.begin_row(r, ids, logits, state, settings=settings, tokenizer=tok,
                      seq_ids=ids.clone(), aux=aux, aux_p0=0)
        seq_map[r] = ids.clone()
    print("[parity] begin_row done ctx_lens=%s" % drafter._ctx_len[:B], flush=True)

    # ---- static-frontier draft parity: batched vs per-row, greedy + sampled ----
    base_tok = torch.tensor([[drv.rows[r]["pending_bonus"]] for r in rows],
                            dtype=torch.long)
    pos = [pg.cache.seq_lens[r] for r in rows]
    ok = True
    for temp in (0.0, 1.0):
        temps = [temp] * B
        rngs_a = [(lambda r=r: random.Random(SEED + 1000 + r).random()) for r in rows]
        # fresh per-call generators with identical per-row sequences
        gens_a = [random.Random(SEED + 1000 + r) for r in rows]
        rngs_a = [(lambda g=g: g.random()) for g in gens_a]
        db, qb = drafter.draft_window_batch_tp(
            base_tok, None, pos, W, temps=temps, rngs=rngs_a, return_qinfo=True)
        gens_b = [random.Random(SEED + 1000 + r) for r in rows]
        per = []
        for bi, r in enumerate(rows):
            drafter._set_row(r)
            d, q = drafter.draft_window_tp(
                base_tok[bi:bi + 1], pos[bi], W, draft_temp=temp,
                rng=(lambda g=gens_b[bi]: g.random()), return_qinfo=True)
            per.append((d, q))
        drafter._set_row(0)
        for bi, r in enumerate(rows):
            d_per, q_per = per[bi]
            same_ids = torch.equal(db[bi], d_per[0])
            same_q = True
            max_qd = max_pc = 0.0
            cand_same = True
            if temp > 0.0:
                if (qb[bi] is None) != (q_per is None):
                    same_q = False
                elif qb[bi] is not None:
                    for (c1, q1, p1), (c2, q2, p2) in zip(qb[bi], q_per):
                        # candidate ORDER can flip on near-ties under fp16 GEMM
                        # noise; compare as sets + aligned-by-id distributions.
                        if not torch.equal(torch.sort(c1).values, torch.sort(c2).values):
                            cand_same = False
                        m1 = {int(c): float(q) for c, q in zip(c1, q1)}
                        m2 = {int(c): float(q) for c, q in zip(c2, q2)}
                        for c in m1:
                            if c in m2:
                                max_qd = max(max_qd, abs(m1[c] - m2[c]))
                        max_pc = max(max_pc, abs(p1 - p2))
                    # fp16 head/selector GEMMs run at m=B*W (batched) vs m=W
                    # (per-row): different tiling -> ~1e-3 logit noise -> q noise.
                    same_q = cand_same and max_qd < 2e-2 and max_pc < 2e-2
            print(f"[parity] temp={temp} row{r}: ids_match={same_ids} qinfo_ok={same_q} "
                  f"cand_same={cand_same} max_qdist_diff={max_qd:.2e} max_qchosen_diff={max_pc:.2e} "
                  f"batch={db[bi].tolist()} perrow={d_per[0].tolist()}", flush=True)
            ok = ok and same_ids and same_q
    print(f"[parity] DRAFT_PARITY {'PASS' if ok else 'FAIL'}", flush=True)

    # ---- drive the real batch driver ----
    out = {r: [] for r in rows}
    _t0 = _time.perf_counter()
    for _ in range(ROUNDS):
        bursts = drv.step_batch(rows, {r: settings for r in rows}, tok, seq_map)
        if not bursts:
            break
        for r in rows:
            ts = bursts.get(r, [])
            out[r].extend(ts)
            if ts:
                seq_map[r] = torch.cat(
                    [seq_map[r], torch.tensor([ts], dtype=torch.long)], dim=-1)
    _elapsed = _time.perf_counter() - _t0
    _r = getattr(drv, "mtp_rounds", 0) or 0
    n_out = sum(len(v) for v in out.values())
    print("[parity] TIMING rounds=%d elapsed=%.2fs ms/round=%.2f agg_t/s=%.2f"
          % (_r, _elapsed, _elapsed / _r * 1000 if _r else 0,
             n_out / _elapsed if _elapsed > 0 else 0), flush=True)
    _agree = (drv.draft_agree_sum / drv.draft_agree_n
              if getattr(drv, "draft_agree_n", 0) else 0.0)
    print("[parity] acc/round=%.3f emit/round=%.3f agree=%.3f"
          % ((getattr(drv, "mtp_acc", 0) / _r) if _r else 0,
             n_out / _r if _r else 0, _agree), flush=True)
    import hashlib
    for r in rows:
        h = hashlib.sha256(torch.tensor(out[r], dtype=torch.long).numpy().tobytes()).hexdigest()[:16]
        print(f"[parity] row{r} n={len(out[r])} sha={h} TEXT: "
              f"{tok.decode(torch.tensor([out[r][:120]]))[0][:200]!r}", flush=True)
    pg.close()
    print("[parity] CLOSED", flush=True)
    os._exit(0 if ok else 1)


if __name__ == "__main__":
    main()