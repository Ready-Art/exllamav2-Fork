"""Reproduce the Behemoth EAGLE serving collapse OFFLINE with real weights.

eagle_real_test.py validated INT8_W=0 (fp16 weights), states*0.5, T=24 -- it never
exercised the serving INT8-WEIGHT path at real activation magnitude (h_rms~4.3) and
serving depth (~1042). This probe closes that gap: real EAGLE fp8 weights, INT8_W=1
+ INT8_KV=1 (serving flags), sweep magnitude x depth, compare the fork INT8 drafter
against the fp32 dequantized-weight reference (Ref). Localizes GEMV vs KV-quant vs
attention as the collapse source. Single GPU, no TP, no server.
"""
import os, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from eagle_real_test import build_target, Ref, rms, H, V, EAGLE, WORK, EL

os.environ["EXL2_MTP_INT8_W"] = "1"      # SERVING weight path
os.environ["EXL2_MTP_INT8_KV"] = "1"
os.environ["EXL2_MTP_DRAFT_GRAPH"] = "0"
os.environ["EXL2_MTP_TP"] = "0"
os.environ["EXL2_EAGLE_TORCH_ATTN"] = "0"  # serving kernel


def cos(a, b):
    return F.cosine_similarity(a.flatten().float(), b.flatten().float(), 0).item()


def trial(T, mag, seed=3):
    from exllamav2 import ExLlamaV2, ExLlamaV2Config
    from exllamav2.eagle_drafter import EagleMistralDrafter
    depth = ((T + 128 + 127) // 128) * 128
    cfg = ExLlamaV2Config(WORK); cfg.max_seq_len = depth; cfg.no_graphs = True
    model = ExLlamaV2(cfg); model.load()
    d = EagleMistralDrafter(model, EAGLE, device=0, num_draft_tokens=3,
                            max_seq_len=depth, max_batch=1)
    ref = Ref()
    torch.manual_seed(seed)
    ids = torch.randint(2, V, (1, T))
    states = torch.randn(1, T, H)
    states = (states / states.float().pow(2).mean().sqrt() * mag).half()  # exact rms=mag
    with torch.inference_mode():
        d.prefill(ids, states)
        h_all = rms(states[0].float(), ref.tnorm)
        for j in range(T - 1):
            ref.step(ids[0, j + 1], h_all[j], j)
        kvworst = 1.0
        for li in range(EL):
            # Per-group(32) scales (serving default): expand to per-element before
            # dequant, matching the drafter's own KV read path.
            ksl = d.ks[li][0, :T - 1].float()
            if getattr(d, "_kv_group", 0):
                ksl = ksl.repeat_interleave(d._kv_group, dim=-1)
            fk = (d.k8[li][0, :T - 1].float() * ksl).cpu()
            rk = torch.stack(ref.kv[li][0][:T - 1])
            kvworst = min(kvworst, cos(fk, rk))
        bonus = torch.tensor([[int(ids[0, -1]) + 1]])
        ft, _ = d.draft_window(bonus, states[:, -1:], T, 3)
        h = rms(states[0, -1].float(), ref.tnorm)
        tok = bonus[0, 0]; rt = []; rlg = []
        for k in range(3):
            lg, h = ref.step(tok, h, T - 1 + k)
            tok = lg.argmax(-1); rt.append(int(tok)); rlg.append(lg)
        # draft-logit cosine (first step) fork INT8 vs ref fp32
        fork_lg = d._head_logits(d._target_hidden(states[:, -1:].to(d.device))).float().cpu()
        lgcos = cos(fork_lg[0, 0], rlg[0].float().cpu()) if fork_lg.numel() == rlg[0].numel() else float("nan")
        match = ft[0].tolist() == rt
        print(f"T={T:>5} mag={mag:>4.1f} | KVcos={kvworst:.5f} | "
              f"fork={ft[0].tolist()} ref={rt} match={match} | seedlg_cos={lgcos:.5f}")
    del model, d, ref
    torch.cuda.empty_cache()
    return kvworst, match


def main():
    build_target()
    print("real EAGLE, INT8_W=1 INT8_KV=1 (serving), kernel attn; magnitude x depth sweep")
    for mag in (0.5, 2.0, 4.3):
        for T in (24, 512, 1042):
            trial(T, mag)
    print("[probe] done")


if __name__ == "__main__":
    main()
