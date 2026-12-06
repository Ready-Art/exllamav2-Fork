"""Definitive transfer test: EAGLE drafter on REAL Behemoth features.

Loads Behemoth EXL2.5 (real embed/head/norm), forwards the sample text to get
pre-final-norm row states exactly as MP serving taps them, then runs the EAGLE
drafter in the SERVING INT8 config (ablation-proven faithful) over those real
states. If drafts collapse to the whitespace/punctuation attractor here -- while
random features at the same magnitude/depth draft varied (eagle_int8_ablation) --
the collapse is feature-driven (base-trained EAGLE vs Behemoth finetune), i.e.
transfer, NOT quant/numerics/kernel/graph.

Usage: venv/bin/python mtp/eagle_real_features_probe.py
"""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
MODEL = "/home/westfox35/exl2work/models/Behemoth-128B-v3-EXL25-4U-HAD-AWQ-HB16"
EAGLE = "/home/westfox35/exl2work/models/Mistral-Medium-3.5-128B-EAGLE"
TEXT = "/home/westfox35/exl2work/behemoth_sample.txt"
T = 512


def main():
    os.environ["EXL2_MTP_INT8_W"] = "1"; os.environ["EXL2_MTP_INT8_KV"] = "1"
    os.environ["EXL2_MTP_DRAFT_GRAPH"] = "0"; os.environ["EXL2_MTP_TP"] = "0"
    os.environ["EXL2_EAGLE_KV_GROUP"] = "32"
    from exllamav2 import ExLlamaV2, ExLlamaV2Config, ExLlamaV2Tokenizer
    from exllamav2.eagle_drafter import EagleMistralDrafter
    cfg = ExLlamaV2Config(MODEL); cfg.max_seq_len = T + 8; cfg.no_graphs = True
    model = ExLlamaV2(cfg)
    if os.environ.get("PROBE_TP", "0") != "0":
        model.load_tp(gpu_split=[16, 22, 22, 22])
        print("[real] loaded via load_tp (TPContext collective forward)", flush=True)
    else:
        model.load(gpu_split=[16, 22, 22, 22])
        print("[real] loaded via load (naive device-map, plain forward)", flush=True)
    tok = ExLlamaV2Tokenizer(cfg)
    ids = tok.encode(open(TEXT).read()).tolist()
    if isinstance(ids[0], list): ids = ids[0]
    ids = ids[:T]
    x = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
    with torch.inference_mode():
        out = model.forward(x, return_row_states=True, last_id_only=True)
        logits, states = out[0], out[1]
        states = states.float().cpu()
        base_lg = logits[0, -1].float()
    _tag = "tp" if os.environ.get("PROBE_TP", "0") != "0" else "naive"
    torch.save(states, f"/tmp/ref_states_{_tag}.pt")
    print(f"[real] states rms={states.pow(2).mean().sqrt().item():.4f} "
          f"sum={states.sum().item():.3f} (pre-norm); "
          f"target greedy top5={base_lg.topk(5).indices.tolist()}", flush=True)
    d = EagleMistralDrafter(model, EAGLE, device=0, num_draft_tokens=3,
                            max_seq_len=T + 8, max_batch=1)
    bonus = torch.tensor([[int(base_lg.argmax())]])
    ws = {1032, 1319, 1044, 1045, 1049, 1058, 1109, 1110}
    with torch.inference_mode():
        d.prefill(x, states)
        ft, _ = d.draft_window(bonus, states[:, -1:], T, 3)
        drafts = ft[0].tolist()
        nws = sum(t in ws for t in drafts)
        print(f"[real] bonus={int(bonus[0,0])} EAGLE drafts={drafts} whitespace/punct={nws}/3", flush=True)
        # commit the target's greedy continuation with its REAL states, then re-draft
        # (exercises the serving commit + heal_refill path, not just fresh prefill)
        cont = torch.tensor([[6370, 1317, 7418]])
        xc = torch.cat([x, cont], dim=-1)
        oc = model.forward(xc, return_row_states=True, last_id_only=True)
        sc = oc[1].float().cpu()[:, T:T + 3]
        d.commit(cont, sc, T)
        ft2, _ = d.draft_window(torch.tensor([[7418]]), sc[:, -1:], T + 3, 3)
        print(f"[real] post-commit drafts={ft2[0].tolist()} (serving commit/heal path)", flush=True)
    # target greedy continuation for reference
    tgt = []
    cur = x
    with torch.inference_mode():
        for _ in range(3):
            o = model.forward(cur, last_id_only=True)
            lg = o[0] if isinstance(o, tuple) else o
            nt = int(lg[0, -1].argmax())
            tgt.append(nt)
            cur = torch.cat([cur, torch.tensor([[nt]])], dim=-1)
    print(f"[real] target greedy continuation={tgt}", flush=True)
    if nws >= 2:
        print("[real] VERDICT: COLLAPSE on real Behemoth features (serving INT8, ablation-faithful) "
              "-> FEATURE-DRIVEN (transfer). Quant/numerics/kernel/graph exonerated.", flush=True)
    else:
        print("[real] VERDICT: NO collapse on real features in single-process -> MP-serving-specific "
              "(state delivery / pairing / TP), NOT pure transfer.", flush=True)


if __name__ == "__main__":
    main()
