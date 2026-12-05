"""Validate the SERVING prefill state plumbing (the gap random-state probes miss).

Behemoth is MistralForCausalLM -> tp_no_seqpar=True -> replicated-residual prefill,
so the serving extraction (forward_row_states -> model.forward(return_row_states))
is the SAME full-width pre-norm path as a single-GPU forward. This probe runs that
exact extraction on a geometry-matched target and checks:

  drafter._head_logits(drafter._target_hidden(row_states[j]))  ==  target logits[j]

per position. If cosine ~1 / argmax matches, the piped row_states ARE the true
pre-final-norm features and the drafter's norm+head reproduce the target -> the
prefill state plumbing is correct. Then it prefills the drafter from those states
(the serving path) and measures draft acceptance vs the target's greedy tokens.
Single GPU, tiny geometry-matched target, real EAGLE weights, no server, no OOM.
"""
import os, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from eagle_real_test import build_target, H, V, EAGLE, WORK, EL

os.environ["EXL2_MTP_INT8_W"] = "1"
os.environ["EXL2_MTP_INT8_KV"] = "1"
os.environ["EXL2_MTP_DRAFT_GRAPH"] = "0"
os.environ["EXL2_MTP_TP"] = "0"


def cos(a, b):
    return F.cosine_similarity(a.flatten().float(), b.flatten().float(), 0).item()


def main():
    build_target()
    from exllamav2 import ExLlamaV2, ExLlamaV2Config
    from exllamav2.cache import ExLlamaV2Cache
    from exllamav2.eagle_drafter import EagleMistralDrafter
    T = 256
    depth = 512
    cfg = ExLlamaV2Config(WORK); cfg.max_seq_len = depth; cfg.no_graphs = True
    model = ExLlamaV2(cfg); model.load()
    cache = ExLlamaV2Cache(model, max_seq_len=depth)
    d = EagleMistralDrafter(model, EAGLE, device=0, num_draft_tokens=3,
                            max_seq_len=depth, max_batch=1)
    torch.manual_seed(3)
    ids = torch.randint(2, V, (1, T))
    with torch.inference_mode():
        # EXACT serving extraction: per-position pre-final-norm row_states + logits
        out = model.forward(ids, cache=cache, return_row_states=True,
                            last_id_only=False, use_graphs=False)
        logits, row_states = out[0], out[1]
        logits = logits.float().cpu()
        rs = row_states.float().cpu()
        print(f"row_states shape={tuple(rs.shape)} logits shape={tuple(logits.shape)}",
              flush=True)
        # Validate: drafter head(normed(row_states[j])) reproduces target logits[j]
        rs_dev = row_states.to(d.device)
        normed = d._target_hidden(rs_dev)
        # head over all positions at once (m>16 -> W8A16 path, same as serving prefill)
        recon = d._head_logits(normed).float().cpu()
        n = min(T, logits.shape[1], recon.shape[1])
        cos_all = cos(recon[:, :n], logits[:, :n])
        am_match = (recon[:, :n].argmax(-1) == logits[:, :n].argmax(-1)).float().mean().item()
        # per-position cosine spread
        pc = [cos(recon[0, j], logits[0, j]) for j in range(0, n, max(1, n // 8))]
        print(f"[plumbing] head(normed(row_states)) vs target logits: "
              f"cos={cos_all:.5f} argmax_match={am_match:.3f}", flush=True)
        print(f"[plumbing] per-position cos samples: {[round(c,4) for c in pc]}", flush=True)
        # Now prefill the drafter from the piped states (serving path) and draft
        d.prefill(ids, row_states)
        pos = d.kv_len
        h = d._target_hidden(row_states[:, -1:].to(d.device))
        tok = torch.tensor([[int(ids[0, -1])]], device=d.device)
        # target greedy continuation from the last position
        tgt_next = int(logits[0, -1].argmax())
        slot = pos - 1
        drafts = []
        for k in range(3):
            lg, h = d._step(tok, h, slot)
            drafts.append(int(lg[0, 0].argmax()))
            tok = lg.argmax(-1)
            slot += 1
        print(f"[plumbing] target greedy next={tgt_next} drafter drafts={drafts} "
              f"(drafter predicts the token AFTER next; acceptance needs the verify loop)",
              flush=True)
    print("[probe] done", flush=True)


if __name__ == "__main__":
    main()
