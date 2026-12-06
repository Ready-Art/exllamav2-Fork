"""INT8 ablation at serving regime: which quantized component diverges from fp16?

Runs the REAL EAGLE weights through the fork drafter at h_rms~4 / depth 1021 in
four modes and compares first-step logits + 3-step drafts against the fp16 mode:
  fp16   : INT8_W=0 INT8_KV=0   (baseline)
  w8     : INT8_W=1 INT8_KV=0   (weights only)
  kv8    : INT8_W=0 INT8_KV=1   (KV only)
  both   : INT8_W=1 INT8_KV=1   (serving)
Usage: venv/bin/python mtp/eagle_int8_ablation.py
"""
import os, sys, json
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
WORK = "/home/westfox35/exl2work/eagle_regime"
EAGLE = "/home/westfox35/exl2work/models/Mistral-Medium-3.5-128B-EAGLE"
H, V, DEPTH = 12288, 131072, 1021


def run_mode(w8, kv8, ids, states):
    os.environ["EXL2_MTP_INT8_W"] = "1" if w8 else "0"
    os.environ["EXL2_MTP_INT8_KV"] = "1" if kv8 else "0"
    os.environ["EXL2_MTP_DRAFT_GRAPH"] = "0"; os.environ["EXL2_MTP_TP"] = "0"
    os.environ["EXL2_EAGLE_KV_GROUP"] = "32"
    # fresh import state per mode: reload the drafter module so env-gated init reruns
    import importlib
    import exllamav2.eagle_drafter as ed
    importlib.reload(ed)
    from exllamav2 import ExLlamaV2, ExLlamaV2Config
    cfg = ExLlamaV2Config(WORK); cfg.max_seq_len = DEPTH + 8; cfg.no_graphs = True
    model = ExLlamaV2(cfg); model.load()
    d = ed.EagleMistralDrafter(model, EAGLE, device=0, num_draft_tokens=3,
                               max_seq_len=DEPTH + 8, max_batch=1)
    with torch.inference_mode():
        d.prefill(ids, states)
        bonus = torch.tensor([[int(ids[0, -1]) + 1]])
        hn = d._target_hidden(states[:, -1:].to(d.device))
        x = d._fc_in(bonus.to(d.device), hn)
        stages = [float(x.float().pow(2).mean().sqrt())]
        for l in range(d.num_layers):
            x = d._layer(l, x, DEPTH - 1)
            stages.append(float(x.float().pow(2).mean().sqrt()))
        out = d._norm_out(x)
        lg = d._draft_logits(out)[0, 0].float()
        ft, _ = d.draft_window(bonus, states[:, -1:], DEPTH, 3)
    del d, model
    torch.cuda.empty_cache()
    return dict(top5=lg.topk(5).indices.tolist(), lmax=float(lg.max()),
                drafts=ft[0].tolist(), stages=[round(s, 3) for s in stages])


def main():
    from safetensors.torch import load_file
    if not os.path.exists(WORK + "/target.safetensors"):
        import eagle_serving_regime_probe as p
        p.build_target()
    torch.manual_seed(3)
    ids = torch.randint(2, V, (1, DEPTH))
    states = torch.randn(1, DEPTH, H)
    base = None
    for name, w8, kv8 in [("fp16", 0, 0), ("w8", 1, 0), ("kv8", 0, 1), ("both", 1, 1)]:
        r = run_mode(w8, kv8, ids, states)
        if base is None:
            base = r
            print(f"[{name}] BASELINE top5={r['top5']} lmax={r['lmax']:.3f} drafts={r['drafts']} stages={r['stages']}")
        else:
            cos = F.cosine_similarity(torch.tensor(r['stages']), torch.tensor(base['stages']), 0).item()
            print(f"[{name}] top5={r['top5']} lmax={r['lmax']:.3f} drafts={r['drafts']} "
                  f"stages={r['stages']} top5_match={r['top5'] == base['top5']} drafts_match={r['drafts'] == base['drafts']}")


if __name__ == "__main__":
    main()
