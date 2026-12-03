"""Decisive INT8-WEIGHT localizer (single GPU, tiny random target -- FITS VRAM).

The prior eagle_real_test.py set EXL2_MTP_INT8_W=0 (fp16 weights), so the serving
INT8 weight path (_quantize_weights + mtp_int8_gemm GEMV + W8A8 _int_mm prefill +
INT8 embed) was NEVER executed. This runs the REAL fp8 EAGLE checkpoint with
INT8_W=1 (the serving weight path) and compares per-step draft logits against the
pure-torch fp32 reference built from the SAME dequantized weights. Also runs
INT8_W=0 as the validated baseline.

Gate: logit cosine + top-5 overlap + argmax agreement (INT8 has legitimate quant
noise, so exact argmax is not required -- but a BROKEN conversion gives cos<<0.99
and ~0 top-5 overlap, i.e. garbage, matching the serving acc/round=0.000 symptom).

Usage: python mtp/eagle_int8_test.py   (needs ~7 GB on GPU0; NOT beside a live server)
"""
import os, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from eagle_real_test import build_target, Ref, rms, H, V, EAGLE, WORK

from exllamav2 import ExLlamaV2, ExLlamaV2Config
from exllamav2.eagle_drafter import EagleMistralDrafter

T = 24


def drafter_logits(int8_w, model, ids, states):
    os.environ["EXL2_MTP_INT8_W"] = "1" if int8_w else "0"
    os.environ["EXL2_MTP_INT8_KV"] = "1"
    os.environ["EXL2_MTP_DRAFT_GRAPH"] = "0"
    os.environ["EXL2_MTP_TP"] = "0"
    d = EagleMistralDrafter(model, EAGLE, device=0, num_draft_tokens=3,
                            max_seq_len=512, max_batch=1)
    with torch.inference_mode():
        d.prefill(ids, states)
        bonus = torch.tensor([[int(ids[0, -1]) + 1]])
        h = d._target_hidden(states[:, -1:].to(d.device))
        tok = bonus.to(d.device)
        out = []
        for k in range(3):
            lg, h = d._step(tok, h, T - 1 + k)
            out.append(lg[0, 0].float().cpu())
            tok = lg.argmax(-1)
    del d
    torch.cuda.empty_cache()
    return out


def main():
    build_target()
    cfg = ExLlamaV2Config(WORK); cfg.max_seq_len = 512; cfg.no_graphs = True
    model = ExLlamaV2(cfg); model.load()
    ref = Ref()
    torch.manual_seed(3)
    ids = torch.randint(2, V, (1, T))
    states = torch.randn(1, T, H) * 0.5

    # fp32 reference: prefill the KV over the shifted pairing first (slots 0..T-2),
    # exactly as eagle_real_test does, then draft from slot T-1.
    h_all = rms(states[0].float(), ref.tnorm)
    for j in range(T - 1):
        ref.step(ids[0, j + 1], h_all[j], j)
    h = rms(states[0, -1].float(), ref.tnorm)
    tok = int(ids[0, -1]) + 1
    rlogits = []
    for k in range(3):
        lg, h = ref.step(tok, h, T - 1 + k)
        rlogits.append(lg.float().cpu())
        tok = int(lg.argmax(-1))

    for int8 in (False, True):
        logits = drafter_logits(int8, model, ids, states)
        print(f"--- EXL2_MTP_INT8_W={'1' if int8 else '0'} ---")
        for k in range(3):
            a, b = logits[k], rlogits[k]
            cos = F.cosine_similarity(a, b, 0).item()
            ta = set(a.topk(5).indices.tolist())
            tb = set(b.topk(5).indices.tolist())
            ov = len(ta & tb)
            am = int(a.argmax()) == int(b.argmax())
            rel = ((a - b).norm() / b.norm().clamp_min(1e-9)).item()
            print(f"  step{k} cos={cos:.5f} rel_l2={rel:.4f} "
                  f"top5={ov}/5 argmax_match={am} "
                  f"fork={int(a.argmax())} ref={int(b.argmax())}")
    print("[int8-localizer] done")


if __name__ == "__main__":
    main()
