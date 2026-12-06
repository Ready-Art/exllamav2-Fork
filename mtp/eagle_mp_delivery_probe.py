"""MP multiprocess EAGLE prefill-state delivery probe (real Behemoth).

Replicates the SERVING prefill path exactly: TPProcessGroup workers +
pg.forward_row_states -> drafter.prefill_target_row -> draft_window. The
single-process TP probe (eagle_real_features_probe PROBE_TP=1) is CLEAN
(states rms 0.7432, own-KV [2.22,2.20], drafts [1317,1058,1095], first token
matches target). If THIS multiprocess run collapses / differs, the corruption
is in the MP worker/pipe state delivery, not the TP compute.

Usage: venv/bin/python mtp/eagle_mp_delivery_probe.py
"""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
BEHEMOTH = "/home/westfox35/exl2work/models/Behemoth-128B-v3-EXL25-4U-HAD-AWQ-HB16"
EAGLE = "/home/westfox35/exl2work/models/Mistral-Medium-3.5-128B-EAGLE"
TEXT = "/home/westfox35/exl2work/behemoth_sample.txt"
T = 512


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
        rsf = rs.float()
        print(f"[mp-delivery] forward_row_states rs shape={tuple(rs.shape)} "
              f"rms={rsf.pow(2).mean().sqrt().item():.4f} sum={rsf.sum().item():.3f} "
              f"(single-process TP ref: rms 0.7432 sum -27858.6)", flush=True)
        bonus = lg[:, -1:].argmax(-1).view(1, 1)
        print(f"[mp-delivery] target greedy bonus={int(bonus[0,0])} (ref 6370)", flush=True)
        drafter.prefill_row(0, ids, rs.float().cpu(), 0)
        ft = drafter.draft_window(bonus, rs[:, -1:].float().cpu(), T, 3)
        drafts = ft[0].tolist() if isinstance(ft, tuple) else ft[0].tolist()
        print(f"[mp-delivery] EAGLE drafts={drafts} (single-process TP ref [1317,1058,1095])", flush=True)
        ws = {1032, 1319, 1044, 1045, 1049, 1058, 1109, 1110}
        nws = sum(t in ws for t in drafts)
        if nws >= 2 or drafts[0] != 1317:
            print("[mp-delivery] VERDICT: MP delivery DIFFERS from clean single-process TP "
                  "-> corruption in MP worker/pipe state delivery", flush=True)
        else:
            print("[mp-delivery] VERDICT: MP delivery MATCHES clean single-process TP "
                  "-> collapse is elsewhere in the serving round protocol", flush=True)
    pg.close()


if __name__ == "__main__":
    main()
