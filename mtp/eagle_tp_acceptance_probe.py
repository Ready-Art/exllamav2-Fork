"""EAGLE acceptance probe: fresh vs continuation, TP vs master-only (same load).
Localizes whether the acc~0 is (a) TP-specific, (b) continuation-restore-specific,
or (c) prompt-specific. Uses a normal chat prompt (not the degenerate prose sample).
Usage: venv/bin/python mtp/eagle_tp_acceptance_probe.py [ROUNDS]
"""
import os, sys, time, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
BEHEMOTH = "/home/westfox35/exl2work/models/Behemoth-128B-v3-EXL25-4U-HAD-AWQ-HB16"
EAGLE = "/home/westfox35/exl2work/models/Mistral-Medium-3.5-128B-EAGLE"
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
CHAT = ("User: Explain in detail how a transformer neural network processes language, "
        "covering tokenization, embeddings, attention, and feed-forward layers.\nAssistant: ")
T = 200
DEPTH = 4096


def rounds(driver, drafter, pg, tok, ids, label, tp):
    drafter._tp_enabled = tp
    pg.mtp_reset_cache(); drafter.reset_row(0); pg.mtp_set_seq_len_row(0, 0)
    lg, rs = pg.forward_row_states(0, ids)
    driver.begin_row(0, ids, lg, rs[:, -1:, :], tokenizer=tok, full_states=rs)
    driver.mtp_acc = 0; driver.mtp_rounds = 0
    driver.draft_agree_sum = 0; driver.draft_agree_n = 0
    emitted = []; t0 = time.perf_counter()
    for i in range(ROUNDS):
        driver._round([0], {0: None}, tok, {0: ids}, {0: None})
        emitted.extend(driver.rows[0]["pending"])
    dt = time.perf_counter() - t0
    acc = driver.mtp_acc / max(1, driver.mtp_rounds * 3)
    agree = driver.draft_agree_sum / max(1, driver.draft_agree_n)
    txt = tok.decode(torch.tensor([emitted], dtype=torch.long))[0]
    print(f"[acc] {label} tp={tp}: acc/round={acc:.3f} agree={agree:.3f} "
          f"tok/s={len(emitted)/max(1e-9,dt):.1f} text={txt[:120]!r}", flush=True)
    return acc


def continuation(driver, drafter, pg, tok, ids, label, tp):
    """Prefill first half, export, reset, import, prefill second half, run rounds."""
    drafter._tp_enabled = tp
    pg.mtp_reset_cache(); drafter.reset_row(0); pg.mtp_set_seq_len_row(0, 0)
    half = ids.shape[1] // 2
    lg, rs = pg.forward_row_states(0, ids[:, :half])
    driver.begin_row(0, ids[:, :half], lg, rs[:, -1:, :], tokenizer=tok, full_states=rs)
    # run a few rounds to advance frontier + commit KV
    for i in range(5):
        driver._round([0], {0: None}, tok, {0: ids[:, :half]}, {0: None})
    bundle = drafter.export_row(0)
    n_cached = pg.cache.seq_lens[0]
    # restore into a fresh cache state
    pg.mtp_reset_cache(); drafter.reset_row(0); pg.mtp_set_seq_len_row(0, 0)
    pg.mtp_set_seq_len_row(0, n_cached)
    drafter.import_row(0, bundle, n_cached)
    # prefill the second half as a continuation
    lg2, rs2 = pg.forward_row_states(0, ids[:, half:])
    driver.begin_row(0, ids[:, half:], lg2, rs2[:, -1:, :], tokenizer=tok, full_states=rs2)
    driver.mtp_acc = 0; driver.mtp_rounds = 0
    driver.draft_agree_sum = 0; driver.draft_agree_n = 0
    emitted = []; t0 = time.perf_counter()
    for i in range(ROUNDS):
        driver._round([0], {0: None}, tok, {0: ids[:, half:]}, {0: None})
        emitted.extend(driver.rows[0]["pending"])
    dt = time.perf_counter() - t0
    acc = driver.mtp_acc / max(1, driver.mtp_rounds * 3)
    agree = driver.draft_agree_sum / max(1, driver.draft_agree_n)
    txt = tok.decode(torch.tensor([emitted], dtype=torch.long))[0]
    print(f"[acc] {label} tp={tp}: acc/round={acc:.3f} agree={agree:.3f} "
          f"tok/s={len(emitted)/max(1e-9,dt):.1f} text={txt[:120]!r}", flush=True)
    return acc


def main():
    os.environ["EXL2_MTP_INT8_W"] = "1"
    os.environ["EXL2_KV_INT8"] = "1"; os.environ["EXL2_KV_INT8_GROUP"] = "32"
    os.environ["EXL2_MTP_TP"] = "1"; os.environ["EXL2_EAGLE_TP"] = "1"
    os.environ["EXL2_EAGLE_KV"] = "fp16"; os.environ["EXL2_MTP_DRAFT_GRAPH"] = "1"
    from exllamav2.tp_mp import TPProcessGroup
    from exllamav2 import ExLlamaV2Config, ExLlamaV2Tokenizer
    from exllamav2.eagle_drafter import EagleMistralDrafter
    from exllamav2.mtp_builtin_mp import BuiltinMTPMPAdapter
    from exllamav2.mtp_mp import MTPMPBatchDriver
    cfg = ExLlamaV2Config(BEHEMOTH); cfg.max_seq_len = DEPTH
    tok = ExLlamaV2Tokenizer(cfg)
    ids = tok.encode(CHAT)
    if isinstance(ids, list): ids = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
    ids = ids[:, :T]
    pg = TPProcessGroup(BEHEMOTH, [16.0, 22.0, 22.0, 22.0], max_seq_len=DEPTH,
                        cache_tokens=DEPTH, cache_base_name="ExLlamaV2Cache",
                        max_batch=1, max_input_len=T + 8)
    pg.start()
    drafter = EagleMistralDrafter(pg.model, EAGLE, device=0, num_draft_tokens=3,
                                  max_seq_len=DEPTH, max_batch=1)
    adapter = BuiltinMTPMPAdapter(drafter, pg)
    pg.enable_mtp(adapter, num_draft_tokens=3)
    driver = MTPMPBatchDriver(pg, adapter, window=3, heal=False)
    with torch.inference_mode():
        print("=== FRESH ===", flush=True)
        rounds(driver, drafter, pg, tok, ids, "fresh", False)
        rounds(driver, drafter, pg, tok, ids, "fresh", True)
        print("=== CONTINUATION (export/import restore) ===", flush=True)
        continuation(driver, drafter, pg, tok, ids, "cont", False)
        continuation(driver, drafter, pg, tok, ids, "cont", True)
    pg.close()


if __name__ == "__main__":
    main()