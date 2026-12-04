"""Pin the BATCH draft path: serving uses draft_window_batch/_step_batch/
_layer_batch_decode; every prior localizer used the SCALAR draft_window/_step/_layer.
head.forward fanout == manual fanout (both 0.000 in serving) -> head logits already
correct -> suspect the batch layer compute. Compare _step (scalar) vs _step_batch
(B=1) logits over 3 steps on the SAME seed, TP=0, real fp8 EAGLE, INT8_W=1 + W8A16 fix.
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
    torch.manual_seed(3)
    ids = torch.randint(2, V, (1, T))
    states = torch.randn(1, T, H) * 0.5
    ref = Ref()
    h_all = rms(states[0].float(), ref.tnorm)
    for j in range(T - 1):
        ref.step(ids[0, j + 1], h_all[j], j)

    with torch.inference_mode():
        d.prefill(ids, states)
        bonus = torch.tensor([[int(ids[0, -1]) + 1]])
        # reference draft chain
        h = rms(states[0, -1].float(), ref.tnorm)
        tok = int(ids[0, -1]) + 1
        rlog = []
        for k in range(3):
            lg, h = ref.step(tok, h, T - 1 + k)
            rlog.append(lg.float().cpu()); tok = int(lg.argmax(-1))
        # SCALAR _step chain
        d.reset(); d.prefill(ids, states)
        hs = d._target_hidden(states[:, -1:].to(d.device)); ts = bonus.to(d.device)
        slog = []
        for k in range(3):
            lg, hs = d._step(ts, hs, T - 1 + k)
            slog.append(lg[0, 0].float().cpu()); ts = lg.argmax(-1)
        # BATCH _step_batch chain (B=1)
        d.reset(); d.prefill(ids, states)
        hb = d._target_hidden(states[:, -1:].to(d.device)); tb = bonus.to(d.device)
        blog = []
        for k in range(3):
            lg, hb = d._step_batch(tb, hb, [T - 1 + k])
            blog.append(lg[0, 0].float().cpu()); tb = lg.argmax(-1)

    for k in range(3):
        print(f"step{k}: scalar-vs-ref cos={cos(slog[k], rlog[k]):.5f} "
              f"argmax={int(slog[k].argmax())}/{int(rlog[k].argmax())} | "
              f"BATCH-vs-ref cos={cos(blog[k], rlog[k]):.5f} "
              f"argmax={int(blog[k].argmax())}/{int(rlog[k].argmax())} | "
              f"batch-vs-scalar cos={cos(blog[k], slog[k]):.5f}", flush=True)
    print("[batch-test] done", flush=True)


if __name__ == "__main__":
    main()
