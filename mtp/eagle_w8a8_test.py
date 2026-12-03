"""Pin the W8A8 padding bug: test _lin dispatch at m=1,16,17,23,32,100,580,1024.
m>16 uses _w8a8_mm which pads m to a multiple of 16 for torch._int_mm. The prior
isolate only tested m=32 (no padding). Prefill runs at arbitrary m (e.g. 23, 580).
Compares INT8 _lin output vs F.linear(x, dequant(w8,scale)) -- the SAME quantized
weights -- so any divergence is a kernel/padding bug, not quantization noise.
"""
import os, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from eagle_real_test import build_target, H, V, EAGLE, WORK
from exllamav2 import ExLlamaV2, ExLlamaV2Config
from exllamav2.eagle_drafter import EagleMistralDrafter


def cos(a, b):
    return F.cosine_similarity(a.flatten().float(), b.flatten().float(), 0).item()


def rel(a, b):
    return ((a - b).float().norm() / b.float().norm().clamp_min(1e-9)).item()


def main():
    build_target()
    cfg = ExLlamaV2Config(WORK); cfg.max_seq_len = 2048; cfg.no_graphs = True
    model = ExLlamaV2(cfg); model.load()
    os.environ["EXL2_MTP_INT8_W"] = "1"
    os.environ["EXL2_MTP_INT8_KV"] = "1"
    os.environ["EXL2_MTP_DRAFT_GRAPH"] = "0"
    os.environ["EXL2_MTP_TP"] = "0"
    d = EagleMistralDrafter(model, EAGLE, device=0, num_draft_tokens=3,
                            max_seq_len=2048, max_batch=1)
    torch.manual_seed(5)
    with torch.inference_mode():
        for key in ["fc", "0.q", "0.w2"]:
            w8, ws = d._w8k[key]
            deq = (w8.float() * ws.float().unsqueeze(-1)).half()
            K = deq.shape[1]
            for m in (1, 16, 17, 23, 32, 100, 580, 1024):
                x = (torch.randn(1, m, K, device=d.device) * 0.5).half()
                got = d._lin(x, None, key=key)
                ref = F.linear(x[0], deq)
                print(f"[{key}] m={m:4d} pad={(-m)%16:2d} "
                      f"cos={cos(got, ref):.6f} rel={rel(got, ref):.4f}", flush=True)
    print("[w8a8] done", flush=True)


if __name__ == "__main__":
    main()
