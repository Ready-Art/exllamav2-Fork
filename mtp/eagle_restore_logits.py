"""Logits-level comparison of the restore arms (argmax sequences chaotically
diverge on near-ties with random weights; logits tell the truth)."""
import os, sys, torch
sys.path.insert(0, "/home/westfox35/exl2work/exllamav2-Fork")


def main():
    os.environ["EXL2_MTP_INT8_W"] = "0"
    os.environ["EXL2_MTP_INT8_KV"] = "0"
    os.environ["EXL2_MTP_DRAFT_GRAPH"] = "0"
    os.environ["EXL2_MTP_TP"] = "1"
    from mtp.synth_mistral_eagle_test import WORK, SEED, _setup_pg
    from exllamav2.eagle_drafter import EagleMistralDrafter
    from exllamav2.mtp_builtin_mp import BuiltinMTPMPAdapter
    import torch.nn.functional as F

    torch.manual_seed(SEED)
    ids = torch.randint(2, 256, (1, 30))
    pg = _setup_pg(os.path.join(WORK, "mistral_quant"), 4, 2, "ExLlamaV2Cache")
    drafter = EagleMistralDrafter(pg.model, os.path.join(WORK, "eagle"), device=0,
                                  num_draft_tokens=3, max_seq_len=4096, max_batch=2)
    adapter = BuiltinMTPMPAdapter(drafter, pg)
    pg.enable_mtp(adapter, num_draft_tokens=3)
    with torch.inference_mode():
        lg, rs = pg.forward_row_states(0, ids)
        from exllamav2.mtp_mp import MTPMPBatchDriver
        drv = MTPMPBatchDriver(pg, adapter, window=3)
        drv.begin_row(0, ids, lg, rs[:, -1:, :], full_states=rs, prefill_start=0)
        got1 = []
        while len(got1) < 12:
            out = drv.step_batch([0], {}, None, {})
            got1.extend(out.get(0, []))
        seq = torch.cat([ids, torch.tensor([got1[:12]])], dim=-1)

        def cmp(name, a, b):
            a = a.float().flatten(); b = b.float().flatten()
            cos = F.cosine_similarity(a, b, dim=0).item()
            md = (a - b).abs().max().item()
            top = (a.argmax() == b.argmax()).item()
            gap = (a.sort(descending=True).values[0] - a.sort(descending=True).values[1]).item()
            print(f"{name}: cos={cos:.8f} maxdiff={md:.5f} argmax_eq={top} top1gap={gap:.5f}")

        # A2: clean forward_state_row prefill -> logits at 42
        pg.mtp_reset_cache(); drafter.reset_row(0)
        lgA, _ = pg.forward_state_row(0, seq, last_id_only=True)
        # B2: forward_row_states prefill + heal -> logits at 42
        pg.mtp_reset_cache(); drafter.reset_row(0)
        pg.forward_row_states(0, seq)
        pg.mtp_set_seq_len_row(0, 41)
        lgB, _ = pg.forward_state_row(0, seq[:, -1:], last_id_only=True)
        # D2: forward_row_states prefill, no heal -> logits at 42
        pg.mtp_reset_cache(); drafter.reset_row(0)
        lgD, _ = pg.forward_row_states(0, seq)
        cmp("A2 vs B2 (heal)", lgA, lgB)
        cmp("A2 vs D2 (rowst)", lgA, lgD)
        cmp("B2 vs D2", lgB, lgD)
    pg.close()


if __name__ == "__main__":
    main()