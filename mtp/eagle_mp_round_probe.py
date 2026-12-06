"""MP EAGLE ROUND-PROTOCOL probe (real Behemoth + real MTPMPBatchDriver).

The delivery probe proved MP prefill state delivery is CLEAN (drafts match the
naive ground truth exactly). Serving (max_batch=2, batch driver) still collapses,
so the bug is in the batch round protocol: draft_window_batch -> graphed
forward_batch verify (vstates) -> commit_batch -> next-round reseed. This probe
drives the REAL MTPMPBatchDriver through greedy rounds with serving flags and
prints per-round draft-vs-target ([eagle-dbg]) + acc.

ROWS=1 (default) reproduces run4's B=1 rounds under a max_batch=2 group;
ROWS=2 runs two concurrent rows (distinct prompts).

Collapse here (whitespace attractor, p_tgt~0, acc 0) => round-protocol bug
reproduced in isolation; clean here => serving-specific condition (prompt-cache
restore, longer prompt, config flag, sampling settings).

Usage: venv/bin/python mtp/eagle_mp_round_probe.py [ROUNDS]
"""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
BEHEMOTH = "/home/westfox35/exl2work/models/Behemoth-128B-v3-EXL25-4U-HAD-AWQ-HB16"
EAGLE = "/home/westfox35/exl2work/models/Mistral-Medium-3.5-128B-EAGLE"
TEXT = "/home/westfox35/exl2work/behemoth_sample.txt"
T = 512
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
ROWS = int(os.environ.get("ROWS", "1"))
DEPTH = T + 8 + ROUNDS * 4 + 64


def main():
    # Serving flags (user-ordered defaults + EAGLE INT8 serving config).
    os.environ["EXL2_MTP_INT8_W"] = "1"; os.environ["EXL2_MTP_INT8_KV"] = "1"
    os.environ["EXL2_KV_INT8"] = "1"; os.environ["EXL2_KV_INT8_GROUP"] = "32"
    os.environ["EXL2_MTP_DRAFT_GRAPH"] = "1"
    os.environ["EXL2_MTP_TP"] = "1"; os.environ["EXL2_EAGLE_DEBUG_TOKENS"] = "1"
    os.environ["EXL2_EAGLE_KV_GROUP"] = "32"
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
    ids1 = torch.tensor(enc[T:2 * T], dtype=torch.long).unsqueeze(0)
    pg = TPProcessGroup(BEHEMOTH, [16.0, 22.0, 22.0, 22.0],
                        max_seq_len=DEPTH, cache_tokens=DEPTH * 2,
                        cache_base_name="ExLlamaV2Cache",
                        max_batch=2, max_input_len=T + 8)
    pg.start()
    drafter = EagleMistralDrafter(pg.model, EAGLE, device=0, num_draft_tokens=3,
                                  max_seq_len=DEPTH, max_batch=2)
    adapter = BuiltinMTPMPAdapter(drafter, pg)
    pg.enable_mtp(adapter, num_draft_tokens=3)
    driver = MTPMPBatchDriver(pg, adapter, window=3, heal=False)
    prompt = {0: ids0, 1: ids1}
    emitted = {r: [] for r in range(ROWS)}
    with torch.inference_mode():
        pg.mtp_reset_cache()
        for r in range(ROWS):
            drafter.reset_row(r)
            pg.mtp_set_seq_len_row(r, 0)
            lg, rs = pg.forward_row_states(r, prompt[r])
            print(f"[round-probe] row {r} prefill rs rms="
                  f"{rs.float().pow(2).mean().sqrt().item():.4f} "
                  f"sum={rs.float().sum().item():.3f}", flush=True)
            driver.begin_row(r, prompt[r], lg, rs[:, -1:, :],
                             tokenizer=tok, full_states=rs)
        rows = list(range(ROWS))
        for i in range(ROUNDS):
            driver._round(rows, {r: None for r in rows}, tok,
                          {r: prompt[r] for r in rows}, {r: None for r in rows})
            for r in rows:
                emitted[r].extend(driver.rows[r]["pending"])
            if (i + 1) % 10 == 0:
                acc = driver.mtp_acc / max(1, driver.mtp_rounds * 3)
                _ls = {r: (round(driver.rows[r]["last_state"].pow(2).mean().sqrt().item(), 4),
                           round(driver.rows[r]["last_state"].sum().item(), 2))
                       for r in rows}
                print(f"[round-probe] round {i + 1}: acc/round={acc:.3f} "
                      f"last_state(rms,sum)={_ls} "
                      + " ".join(f"r{r}={emitted[r][-6:]}" for r in rows), flush=True)
        acc = driver.mtp_acc / max(1, driver.mtp_rounds * 3)
        print(f"[round-probe] FINAL acc/round={acc:.3f} rounds={driver.mtp_rounds} "
              f"draft_agree={driver.draft_agree_sum / max(1, driver.draft_agree_n):.3f}",
              flush=True)
        ws = {1032, 1319, 1044, 1045, 1049, 1058, 1109, 1110}
        for r in rows:
            text_r = tok.decode(torch.tensor([emitted[r]], dtype=torch.long))[0]
            nws = sum(t in ws for t in emitted[r])
            print(f"[round-probe] row {r}: whitespace/punct={nws}/{len(emitted[r])} "
                  f"text={text_r[:200]!r}", flush=True)
        nws_all = sum(t in ws for r in rows for t in emitted[r])
        n_all = sum(len(emitted[r]) for r in rows)
        if acc < 0.1 or nws_all > n_all * 0.5:
            print("[round-probe] VERDICT: COLLAPSE reproduced in the batch round protocol "
                  "-> bug is batch-draft / verify-states / commit_batch, NOT prefill delivery",
                  flush=True)
        else:
            print("[round-probe] VERDICT: rounds CLEAN -> collapse needs a serving-specific "
                  "condition (prompt-cache / longer prompt / config flag / sampling)", flush=True)
    pg.close()


if __name__ == "__main__":
    main()
