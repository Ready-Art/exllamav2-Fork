"""MP multiprocess EAGLE prefill-state delivery probe (real Behemoth).

Replicates the SERVING prefill path: TPProcessGroup workers +
pg.forward_row_states -> drafter.prefill_row -> draft_window, then judges the
drafts against the TARGET'S OWN greedy continuation (draft quality, not mere
diversity). PROBE_T varies the prompt length to A/B the EXL2.5 shared-input
transform gate in mlp.forward_tp_old (applied only for rows <= 256; longer
prefills fall back to the GEMM's internal per-GEMM transform).

Usage: PROBE_T=512 venv/bin/python mtp/eagle_mp_delivery_probe.py
"""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
BEHEMOTH = "/home/westfox35/exl2work/models/Behemoth-128B-v3-EXL25-4U-HAD-AWQ-HB16"
EAGLE = "/home/westfox35/exl2work/models/Mistral-Medium-3.5-128B-EAGLE"
TEXT = "/home/westfox35/exl2work/behemoth_sample.txt"
T = int(os.environ.get("PROBE_T", "512"))


def main():
    os.environ["EXL2_MTP_INT8_W"] = "1"; os.environ["EXL2_MTP_INT8_KV"] = "1"
    os.environ["EXL2_KV_INT8"] = "1"; os.environ["EXL2_MTP_DRAFT_GRAPH"] = "0"
    os.environ["EXL2_MTP_TP"] = "1"; os.environ["EXL2_EAGLE_DEBUG_TOKENS"] = "1"
    os.environ["EXL2_EAGLE_KV_GROUP"] = "32"
    from exllamav2.tp_mp import TPProcessGroup
    from exllamav2 import ExLlamaV2Config, ExLlamaV2Tokenizer
    from exllamav2.eagle_drafter import EagleMistralDrafter
    from exllamav2.mtp_builtin_mp import BuiltinMTPMPAdapter
    cfg = ExLlamaV2Config(BEHEMOTH); cfg.max_seq_len = T + 8
    tok = ExLlamaV2Tokenizer(cfg)
    ids = tok.encode(open(TEXT).read()).tolist()
    if isinstance(ids[0], list): ids = ids[0]
    ids = torch.tensor(ids[:T], dtype=torch.long).unsqueeze(0)
    pg = TPProcessGroup(BEHEMOTH, [16.0, 22.0, 22.0, 22.0], max_seq_len=T + 8,
                        cache_tokens=T + 8, cache_base_name="ExLlamaV2Cache",
                        max_batch=1, max_input_len=T + 8)
    pg.start()
    drafter = EagleMistralDrafter(pg.model, EAGLE, device=0, num_draft_tokens=3,
                                  max_seq_len=T + 8, max_batch=1)
    adapter = BuiltinMTPMPAdapter(drafter, pg)
    pg.enable_mtp(adapter, num_draft_tokens=3)
    with torch.inference_mode():
        pg.mtp_reset_cache()
        drafter.reset_row(0)
        pg.mtp_set_seq_len_row(0, 0)
        lg, rs = pg.forward_row_states(0, ids)
        rsf = rs.float().cpu()
        torch.save(rsf, f"/tmp/mp_states_{T}.pt")
        print(f"[mp-delivery] T={T} rs shape={tuple(rs.shape)} "
              f"rms={rsf.pow(2).mean().sqrt().item():.4f} "
              f"sum={rsf.sum().item():.3f}", flush=True)
        bonus = lg[:, -1:].argmax(-1).view(1, 1)
        drafter.prefill_row(0, ids, rsf, 0)
        ft = drafter.draft_window(bonus, rsf[:, -1:], T, 3)
        if isinstance(ft, tuple):
            ft = ft[0]
        drafts = ft[0].tolist()
        # Target's OWN greedy continuation = the correctness reference for drafts.
        cur = bonus
        tgt = []
        for _ in range(3):
            lg2, _st = pg.forward_state_row(0, cur, last_id_only=True)
            nxt = int(lg2.float().argmax(-1).item())
            tgt.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long)
        match = [d == t for d, t in zip(drafts, tgt)]
        print(f"[mp-delivery] T={T} bonus={int(bonus[0,0])} drafts={drafts} "
              f"target_cont={tgt} match={match}", flush=True)
        if match[0]:
            print(f"[mp-delivery] T={T} VERDICT: first draft CORRECT "
                  f"(rows={'<=256 shared-transform' if T <= 256 else '>256 per-GEMM transform'})",
                  flush=True)
        else:
            print(f"[mp-delivery] T={T} VERDICT: first draft WRONG "
                  f"(rows={'<=256 shared-transform' if T <= 256 else '>256 per-GEMM transform'})",
                  flush=True)
    pg.close()


if __name__ == "__main__":
    main()
