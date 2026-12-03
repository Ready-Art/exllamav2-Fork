"""Isolate the cache-restore divergence: target-side heal sequence vs drafter.

A: clean prefill of seq -> greedy 12 (reference).
B: prefill prompt+gen, export, reset, re-prefill seq, heal (set_seq_len 41 +
   forward_state_row last token) -> greedy 12 with NO drafter involved.
If B != A the heal/re-prefill sequence itself corrupts the target cache.
C: same as B but with the EAGLE drafter lineage imported (no speculation,
   just the import + heal) -> greedy 12.
"""
import os, sys, torch
sys.path.insert(0, "/home/westfox35/exl2work/exllamav2-Fork")


def main():
    os.environ["EXL2_MTP_INT8_W"] = "0"
    os.environ["EXL2_MTP_INT8_KV"] = "0"
    os.environ["EXL2_MTP_DRAFT_GRAPH"] = "0"
    os.environ["EXL2_MTP_TP"] = "1"
    from mtp.synth_mistral_eagle_test import WORK, SEED, _setup_pg, _greedy_ref_pg
    from exllamav2.eagle_drafter import EagleMistralDrafter
    from exllamav2.mtp_builtin_mp import BuiltinMTPMPAdapter

    torch.manual_seed(SEED)
    ids = torch.randint(2, 256, (1, 30))
    pg = _setup_pg(os.path.join(WORK, "mistral_quant"), 4, 2, "ExLlamaV2Cache")
    drafter = EagleMistralDrafter(pg.model, os.path.join(WORK, "eagle"), device=0,
                                  num_draft_tokens=3, max_seq_len=4096, max_batch=2)
    adapter = BuiltinMTPMPAdapter(drafter, pg)
    pg.enable_mtp(adapter, num_draft_tokens=3)
    with torch.inference_mode():
        # phase 1: generate 12 via plain greedy to build a real lineage
        lg, rs = pg.forward_row_states(0, ids)
        from exllamav2.mtp_mp import MTPMPBatchDriver
        drv = MTPMPBatchDriver(pg, adapter, window=3)
        drv.begin_row(0, ids, lg, rs[:, -1:, :], full_states=rs, prefill_start=0)
        got1 = []
        while len(got1) < 12:
            out = drv.step_batch([0], {}, None, {})
            got1.extend(out.get(0, []))
        got1 = got1[:12]
        frontier = 42
        bundle = adapter.export_row(0)
        seq = torch.cat([ids, torch.tensor([got1])], dim=-1)

        # A: clean reference
        pg.mtp_reset_cache(); drafter.reset_row(0)
        refA = _greedy_ref_pg(pg, 0, seq, 12)

        # B: re-prefill + heal, NO drafter import
        pg.mtp_reset_cache(); drafter.reset_row(0)
        lg2, rs2 = pg.forward_row_states(0, seq)
        pg.mtp_set_seq_len_row(0, frontier - 1)
        lgH, stH = pg.forward_state_row(0, seq[:, -1:], last_id_only=True)
        refB = [int(lgH.argmax(-1).item())]
        cur = lgH.argmax(-1).cpu()
        for _ in range(11):
            lg2, _ = pg.forward_state_row(0, cur, last_id_only=True)
            cur = lg2.argmax(-1).cpu()
            refB.append(int(cur.item()))

        # C: re-prefill + import + heal
        pg.mtp_reset_cache(); drafter.reset_row(0)
        lg3, rs3 = pg.forward_row_states(0, seq)
        adapter.import_row(0, bundle, frontier)
        pg.mtp_set_seq_len_row(0, frontier - 1)
        lgH3, stH3 = pg.forward_state_row(0, seq[:, -1:], last_id_only=True)
        refC = [int(lgH3.argmax(-1).item())]
        cur = lgH3.argmax(-1).cpu()
        for _ in range(11):
            lg3, _ = pg.forward_state_row(0, cur, last_id_only=True)
            cur = lg3.argmax(-1).cpu()
            refC.append(int(cur.item()))

        # D: forward_row_states prefill, NO heal -- isolates the prefill function
        pg.mtp_reset_cache(); drafter.reset_row(0)
        lgD, rsD = pg.forward_row_states(0, seq)
        refD = [int(lgD[0, -1].argmax().item())]
        cur = lgD[:, -1:].argmax(-1).cpu()
        for _ in range(11):
            lgD, _ = pg.forward_state_row(0, cur, last_id_only=True)
            cur = lgD.argmax(-1).cpu()
            refD.append(int(cur.item()))

        # E: forward_state_row prefill (like A) + heal -- isolates the heal
        pg.mtp_reset_cache(); drafter.reset_row(0)
        lgE, stE = pg.forward_state_row(0, seq, last_id_only=True)
        pg.mtp_set_seq_len_row(0, frontier - 1)
        lgH5, stH5 = pg.forward_state_row(0, seq[:, -1:], last_id_only=True)
        refE = [int(lgH5.argmax(-1).item())]
        cur = lgH5.argmax(-1).cpu()
        for _ in range(11):
            lgE, _ = pg.forward_state_row(0, cur, last_id_only=True)
            cur = lgE.argmax(-1).cpu()
            refE.append(int(cur.item()))
    pg.close()
    print("A clean :", refA)
    print("B heal  :", refB, "MATCH" if refB == refA else "MISMATCH")
    print("C import:", refC, "MATCH" if refC == refA else "MISMATCH")
    print("D rowst :", refD, "MATCH" if refD == refA else "MISMATCH")
    print("E stheal:", refE, "MATCH" if refE == refA else "MISMATCH")


if __name__ == "__main__":
    main()