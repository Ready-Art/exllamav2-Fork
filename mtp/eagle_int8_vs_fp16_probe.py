"""FAST GPU localization: real EAGLE weights at serving magnitude/depth.

vLLM confirmed the fork's EAGLE algorithm is correct. Remaining suspect: the
fork-specific INT8 numerics. fp16-KV can't be used as a reference (FI fp16 decode
crashes at GQA ratio 12), so all modes use INT8 KV (quant error proven ~1e-4) and
we isolate the WEIGHT path and the ATTENTION KERNEL via the torch-dequant reference:

  serving   : INT8_W=1, INT8_KV=1, TORCH_ATTN=0   (full serving path)
  int8_torch: INT8_W=1, INT8_KV=1, TORCH_ATTN=1   (INT8 weights, exact torch attn)
  fp16_ref  : INT8_W=0, INT8_KV=1, TORCH_ATTN=1   (fp16 weights, exact torch attn)

  serving vs int8_torch  -> isolates the int8_decode KERNEL
  int8_torch vs fp16_ref -> isolates the INT8 WEIGHT quant
  serving vs fp16_ref    -> total INT8 effect
Regimes: (mag 4.3, T 1042) serving, (mag 0.5, T 1042) low-magnitude control.
Single GPU, tiny synthetic target (geometry == Behemoth), no server, no OOM.
"""
import os, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from eagle_real_test import build_target, H, V, EAGLE, WORK, EL

os.environ["EXL2_MTP_DRAFT_GRAPH"] = "0"
os.environ["EXL2_MTP_TP"] = "0"
os.environ["EXL2_MTP_INT8_KV"] = "1"   # all modes INT8 KV (avoids FI group-12 crash)


def cos(a, b):
    return F.cosine_similarity(a.flatten().float(), b.flatten().float(), 0).item()


def run_mode(int8_w, torch_attn, ids, states, depth, T):
    os.environ["EXL2_MTP_INT8_W"] = "1" if int8_w else "0"
    os.environ["EXL2_EAGLE_TORCH_ATTN"] = "1" if torch_attn else "0"
    from exllamav2 import ExLlamaV2, ExLlamaV2Config
    from exllamav2.eagle_drafter import EagleMistralDrafter
    cfg = ExLlamaV2Config(WORK); cfg.max_seq_len = depth; cfg.no_graphs = True
    model = ExLlamaV2(cfg); model.load()
    d = EagleMistralDrafter(model, EAGLE, device=0, num_draft_tokens=3,
                            max_seq_len=depth, max_batch=1)
    out = {}
    with torch.inference_mode():
        d.prefill(ids, states)
        kv = []
        for l in range(EL):
            ksl = d.ks[l][0, :T - 1].float()
            if getattr(d, "_kv_group", 0):
                ksl = ksl.repeat_interleave(d._kv_group, dim=-1)
            kv.append((d.k8[l][0, :T - 1].float() * ksl).cpu())
        out["kv"] = kv
        pos = d.kv_len
        slot = pos - 1
        h = d._target_hidden(states[:, -1:].to(d.device))
        tok = torch.tensor([[int(ids[0, -1]) + 1]], device=d.device)
        steps = []
        for k in range(3):
            logits, h = d._step(tok, h, slot)
            steps.append((logits[0, 0].float().cpu(), h[0, 0].float().cpu(),
                          int(logits[0, 0].argmax())))
            tok = logits.argmax(-1)
            slot += 1
        out["steps"] = steps
    del model, d
    torch.cuda.empty_cache()
    return out


def regime(mag, T):
    depth = ((T + 128 + 127) // 128) * 128
    torch.manual_seed(3)
    ids = torch.randint(2, V, (1, T))
    states = torch.randn(1, T, H)
    states = (states / states.float().pow(2).mean().sqrt() * mag).half()
    serv = run_mode(True, False, ids, states, depth, T)
    i8t = run_mode(True, True, ids, states, depth, T)
    ref = run_mode(False, True, ids, states, depth, T)
    print(f"=== mag={mag} T={T} (depth {depth}) ===", flush=True)
    for l in range(EL):
        print(f"  KV L{l}: serv_vs_ref={cos(serv['kv'][l], ref['kv'][l]):.5f} "
              f"i8torch_vs_ref={cos(i8t['kv'][l], ref['kv'][l]):.5f}", flush=True)
    for k in range(3):
        sl, sh, st = serv["steps"][k]
        il, ih, it = i8t["steps"][k]
        rl, rh, rt = ref["steps"][k]
        print(f"  step{k} tok serv={st} i8torch={it} ref={rt} | "
              f"hid serv/ref={cos(sh, rh):.4f} i8t/ref={cos(ih, rh):.4f} serv/i8t={cos(sh, ih):.4f} | "
              f"lg serv/ref={cos(sl, rl):.4f} i8t/ref={cos(il, rl):.4f}", flush=True)


def main():
    build_target()
    print("FAST GPU INT8 localization, real EAGLE weights", flush=True)
    regime(4.3, 1042)
    regime(0.5, 1042)
    print("[probe] done", flush=True)


if __name__ == "__main__":
    main()
