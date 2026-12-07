"""TP-sharded EAGLE drafter parity + acceptance A/B (real Behemoth + MTPMPBatchDriver).

Gates the EXL2_EAGLE_TP sharding against the master-only drafter on the SAME loaded
target:
  (1) direct draft-id agreement on the round-1 seed (TP eager vs master-only eager),
  (2) real greedy rounds in each mode -> acc/round, draft_agree, coherence, tok/s.

TP draft logits use the target head's exact local shard math + a draft_group
allgather; the row-parallel partials are summed in fp32. Tiny near-tie argmax flips
vs master-only are expected (Megatron partial rounding); the bar is HEALTHY
acceptance (acc/round ~1.5-2.5, real-word drafts), NOT collapse (acc~0, whitespace).

Usage: venv/bin/python mtp/eagle_tp_parity.py [ROUNDS]
"""
import os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
BEHEMOTH = "/home/westfox35/exl2work/models/Mistral-Medium-3.5-128B-BF16-Text-Only-EXL25-4U-HAD-AWQ-HB16"
EAGLE = "/home/westfox35/exl2work/models/Mistral-Medium-3.5-128B-EAGLE"
TEXT = "/home/westfox35/exl2work/behemoth_sample.txt"
T = 512
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
DEPTH = T + 8 + ROUNDS * 4 + 64


def run_rounds(driver, drafter, pg, tok, prompt, rows, label, tp):
    drafter._tp_enabled = tp
    print(f"[tp-parity] ===== BEGIN {label} (tp={tp}) =====", flush=True)
    emitted = {r: [] for r in rows}
    t0 = time.perf_counter()
    ntok = 0
    for i in range(ROUNDS):
        driver._round(rows, {r: None for r in rows}, tok,
                      {r: prompt[r] for r in rows}, {r: None for r in rows})
        for r in rows:
            ts = driver.rows[r]["pending"]
            emitted[r].extend(ts)
            ntok += len(ts)
    dt = time.perf_counter() - t0
    acc = driver.mtp_acc / max(1, driver.mtp_rounds * 3)
    agree = driver.draft_agree_sum / max(1, driver.draft_agree_n)
    ws = {1032, 1319, 1044, 1045, 1049, 1058, 1109, 1110}
    nws = sum(t in ws for r in rows for t in emitted[r])
    nall = sum(len(emitted[r]) for r in rows)
    text0 = tok.decode(torch.tensor([emitted[rows[0]]], dtype=torch.long))[0]
    print(f"[tp-parity] {label}: acc/round={acc:.3f} draft_agree={agree:.3f} "
          f"tok/s={ntok / max(1e-9, dt):.1f} whitespace={nws}/{nall} "
          f"text={text0[:160]!r}", flush=True)
    return acc, agree, emitted


def main():
    # USER'S EXACT drafter config: mtp_weights int4, mtp_kv_cache int8, mtp_tp true,
    # target KV int8/int8, true-base model. Tests the INT4-weight + INT8-own-KV TP branches.
    os.environ["EXL2_MTP_WEIGHTS"] = "int4"
    os.environ["EXL2_KV_INT8"] = "1"; os.environ["EXL2_KV_INT8_GROUP"] = "32"
    os.environ["EXL2_MTP_TP"] = "1"
    os.environ["EXL2_EAGLE_TP"] = "1"
    os.environ["EXL2_EAGLE_KV"] = "int8"          # user mtp_kv_cache: int8
    os.environ["EXL2_MTP_DRAFT_GRAPH"] = "0"      # CONTROL: both modes eager (isolate TP from graph numerics)
    os.environ["EXL2_EAGLE_DEBUG_TOKENS"] = "1"
    from exllamav2.tp_mp import TPProcessGroup
    from exllamav2 import ExLlamaV2Config, ExLlamaV2Tokenizer
    from exllamav2.eagle_drafter import EagleMistralDrafter
    from exllamav2.mtp_builtin_mp import BuiltinMTPMPAdapter
    from exllamav2.mtp_mp import MTPMPBatchDriver
    cfg = ExLlamaV2Config(BEHEMOTH); cfg.max_seq_len = DEPTH
    tok = ExLlamaV2Tokenizer(cfg)
    text = open(TEXT).read()
    enc = tok.encode(text).tolist()
    if isinstance(enc[0], list): enc = enc[0]
    ids0 = torch.tensor(enc[:T], dtype=torch.long).unsqueeze(0)
    pg = TPProcessGroup(BEHEMOTH, [16.0, 22.0, 22.0, 22.0],
                        max_seq_len=DEPTH, cache_tokens=DEPTH,
                        cache_base_name="ExLlamaV2Cache",
                        max_batch=1, max_input_len=T + 8)
    pg.start()
    drafter = EagleMistralDrafter(pg.model, EAGLE, device=0, num_draft_tokens=3,
                                  max_seq_len=DEPTH, max_batch=1)
    adapter = BuiltinMTPMPAdapter(drafter, pg)
    pg.enable_mtp(adapter, num_draft_tokens=3)
    driver = MTPMPBatchDriver(pg, adapter, window=3, heal=False)
    rows = [0]
    prompt = {0: ids0}

    def prefill():
        pg.mtp_reset_cache()
        drafter.reset_row(0)
        pg.mtp_set_seq_len_row(0, 0)
        lg, rs = pg.forward_row_states(0, ids0)
        driver.begin_row(0, ids0, lg, rs[:, -1:, :], tokenizer=tok, full_states=rs)
        return lg, rs

    with torch.inference_mode():
        # ---- (1) direct draft-id A/B on the round-1 seed (both EAGER) ----
        prefill()
        pos = [pg.cache.seq_lens[0]]
        base_tok = torch.tensor([[driver.rows[0]["pending_bonus"]]], dtype=torch.long)
        base_state = driver.rows[0]["last_state"]
        drafter._tp_enabled = False
        d_master = drafter.draft_window_batch(base_tok, base_state, pos, 3).clone()
        drafter._tp_enabled = True
        d_tp = drafter.draft_window_batch(base_tok, base_state, pos, 3).clone()
        match = int((d_master == d_tp).sum())
        print(f"[tp-parity] round-1 draft master={d_master[0].tolist()} "
              f"tp={d_tp[0].tolist()} match={match}/3", flush=True)

        # ---- (2) real rounds: TP eager ----
        prefill()
        driver.mtp_acc = 0; driver.mtp_rounds = 0
        driver.draft_agree_sum = 0; driver.draft_agree_n = 0
        acc_tp, agree_tp, _ = run_rounds(driver, drafter, pg, tok, prompt, rows,
                                         "TP-sharded (eager)", True)

        # ---- (3) real rounds: master-only (serving graph path) ----
        prefill()
        driver.mtp_acc = 0; driver.mtp_rounds = 0
        driver.draft_agree_sum = 0; driver.draft_agree_n = 0
        acc_mo, agree_mo, _ = run_rounds(driver, drafter, pg, tok, prompt, rows,
                                         "master-only (eager)", False)

    print(f"[tp-parity] SUMMARY acc TP={acc_tp:.3f} master={acc_mo:.3f} | "
          f"draft_agree TP={agree_tp:.3f} master={agree_mo:.3f}", flush=True)
    if acc_tp < 0.5:
        print("[tp-parity] VERDICT: TP draft COLLAPSED (acc~0) -- sharding bug", flush=True)
    elif acc_tp >= 0.8 * max(0.1, acc_mo):
        print("[tp-parity] VERDICT: TP acceptance HEALTHY (>=80% of master-only) -- PASS",
              flush=True)
    else:
        print("[tp-parity] VERDICT: TP acceptance DEGRADED vs master-only -- investigate",
              flush=True)
    pg.close()


if __name__ == "__main__":
    main()