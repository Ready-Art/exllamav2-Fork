"""Separate INT8 COMPUTE from QUANTIZED WEIGHTS in prefill.

Load INT8 drafter. Prefill the same ids/states twice:
  A) normal INT8 _lin (GEMV/W8A8 kernels)
  B) monkeypatched _lin = F.linear(x, dequant(w8,scale))  [fp16 compute, SAME weights]
Compare per-layer KV: A-vs-B isolates the kernel-in-context; B-vs-ref isolates the
quantized weights themselves. Also reports per-layer A-vs-ref to see WHERE it breaks.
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


def cos(a, b):
    return F.cosine_similarity(a.flatten().float(), b.flatten().float(), 0).item()


def kv_deq(d, li, n):
    return (d.k8[li][0, :n].float() * d.ks[li][0, :n].float().unsqueeze(-1)).cpu()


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
    deq = {k: (w8.float() * ws.float().unsqueeze(-1)).half()
           for k, (w8, ws) in d._w8k.items()}
    torch.manual_seed(3)
    ids = torch.randint(2, V, (1, T))
    states = torch.randn(1, T, H) * 0.5

    ref = Ref()
    h_all = rms(states[0].float(), ref.tnorm)
    for j in range(T - 1):
        ref.step(ids[0, j + 1], h_all[j], j)
    rk = [torch.stack(ref.kv[li][0][:T - 1]) for li in range(d.num_layers)]

    with torch.inference_mode():
        # A: INT8 compute
        d.prefill(ids, states)
        ka = [kv_deq(d, li, T - 1) for li in range(d.num_layers)]
        # B: fp16 compute on the SAME dequantized INT8 weights
        orig_lin = d._lin
        def lin_fp16(x, w, key=None):
            return F.linear(x, deq[key])
        d._lin = lin_fp16
        d.reset()
        d.prefill(ids, states)
        kb = [kv_deq(d, li, T - 1) for li in range(d.num_layers)]
        d._lin = orig_lin

    for li in range(d.num_layers):
        print(f"layer{li}: A(INT8)-vs-B(fp16deq) cos={cos(ka[li], kb[li]):.6f} | "
              f"A-vs-ref cos={cos(ka[li], rk[li]):.6f} | "
              f"B-vs-ref cos={cos(kb[li], rk[li]):.6f}", flush=True)
    print("[prefill-isolate] done", flush=True)


if __name__ == "__main__":
    main()
