"""Isolate WHICH INT8 stage diverges: quantization, GEMV (m<=16), or W8A8 (m>16).

Loads the real fp8 EAGLE with INT8_W=1, then for each weight matrix compares:
  (a) INT8 kernel output  vs  F.linear(x, dequant(w8,scale))   -> kernel correctness
  (b) dequant(w8,scale)   vs  the original fp16 weight         -> quantization error
If (a) diverges -> kernel bug. If (a) matches but (b) is large -> quantization bug.
Also reports prefill KV cosine vs the fp32 reference.
"""
import os, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from eagle_real_test import build_target, Ref, rms, H, V, EAGLE, WORK

from exllamav2 import ExLlamaV2, ExLlamaV2Config
from exllamav2.eagle_drafter import EagleMistralDrafter
from exllamav2.ext import exllamav2_ext as ext_c

T = 24


def cos(a, b):
    return F.cosine_similarity(a.flatten().float(), b.flatten().float(), 0).item()


def rel(a, b):
    return ((a - b).float().norm() / b.float().norm().clamp_min(1e-9)).item()


def main():
    build_target()
    cfg = ExLlamaV2Config(WORK); cfg.max_seq_len = 512; cfg.no_graphs = True
    model = ExLlamaV2(cfg); model.load()
    os.environ["EXL2_MTP_INT8_W"] = "1"
    os.environ["EXL2_MTP_INT8_KV"] = "1"
    os.environ["EXL2_MTP_DRAFT_GRAPH"] = "0"
    os.environ["EXL2_MTP_TP"] = "0"
    d = EagleMistralDrafter(model, EAGLE, device=0, num_draft_tokens=3,
                            max_seq_len=512, max_batch=1)
    torch.manual_seed(5)
    with torch.inference_mode():
        for key in ["fc", "0.q", "0.o", "0.w1", "0.w2", "1.q"]:
            w8, ws = d._w8k[key]
            deq = (w8.float() * ws.float().unsqueeze(-1)).half()   # (N,K)
            N, K = deq.shape
            for m in (1, 32):
                x = (torch.randn(m, K, device=d.device) * 0.5).half()
                if m <= 16:
                    got = ext_c.mtp_int8_gemm(x.contiguous(), w8, ws)
                else:
                    got = d._w8a8_mm(x, w8, ws)
                ref = F.linear(x, deq)
                print(f"[{key}] m={m:2d} N={N} K={K} "
                      f"kernel_vs_dequant cos={cos(got, ref):.5f} rel={rel(got, ref):.4f}")
            # quantization error: dequant vs a fresh fp16 quant of the SAME weight is
            # not available (originals dropped); report scale stats + int8 saturation
            sat = (w8.abs() == 127).float().mean().item()
            print(f"    scale min={ws.min().item():.3e} max={ws.max().item():.3e} "
                  f"int8_sat_frac={sat:.4f}")
        # prefill KV cosine vs fp32 reference
        # INT8 embed vs the target fp16 embed (feeds fc_in -> every layer)
        emb_mod = model.modules[0]
        w = emb_mod.get_weight() if hasattr(emb_mod, "get_weight") else emb_mod.weight
        if isinstance(w, tuple):
            w = w[0]
        idt = torch.randint(0, V, (16,), device=d.device)
        e_int8 = d._embed(idt)
        e_fp16 = F.embedding(idt.to(w.device), w).to(d.device)
        print(f"[embed] INT8 vs fp16 cos={cos(e_int8, e_fp16):.6f} rel={rel(e_int8, e_fp16):.4f}")
        # fc_in: INT8 path vs F.linear on the dequantized fc weight + fp16 embed
        fc8, fcs = d._w8k["fc"]
        fc_deq = (fc8.float() * fcs.float().unsqueeze(-1)).half()
        tok = torch.randint(0, V, (1, 5), device=d.device)
        hh = (torch.randn(1, 5, H, device=d.device) * 0.5).half()
        fc_int8 = d._fc_in(tok, hh)
        emb_ref = F.embedding(tok.to(w.device), w).to(d.device)
        fc_ref = F.linear(torch.cat([emb_ref, hh], -1), fc_deq)
        print(f"[fc_in] INT8 vs dequant-fp16 cos={cos(fc_int8, fc_ref):.6f} rel={rel(fc_int8, fc_ref):.4f}")

        ids = torch.randint(2, V, (1, T))
        states = torch.randn(1, T, H) * 0.5
        d.prefill(ids, states)
        ref = Ref()
        h_all = rms(states[0].float(), ref.tnorm)
        for j in range(T - 1):
            ref.step(ids[0, j + 1], h_all[j], j)
        worst = 1.0
        for li in range(d.num_layers):
            fk = (d.k8[li][0, :T - 1].float() * d.ks[li][0, :T - 1].float().unsqueeze(-1)).cpu()
            rk = torch.stack(ref.kv[li][0][:T - 1])
            worst = min(worst, cos(fk, rk))
        print(f"[prefill] INT8 KV cos worst vs fp32 ref = {worst:.6f}")
    print("[isolate] done")


if __name__ == "__main__":
    main()
