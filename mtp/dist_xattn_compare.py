"""Isolate the dist cross-attn graph parity bug: run the SAME cross-attn (fixed q, real
gathered KV) through eager-dist (draft_cross_attn_dist) and graph-dist (capture+replay
draft_cross_attn_dist_graph with matching worker graph), compare outputs elementwise.
Run: EXL2_KV_INT8=1 EXL2_MTP_DIST_XATTN=1 venv/bin/python exllamav2-Fork/mtp/dist_xattn_compare.py
"""
import os, torch
MD = os.environ.get("PARITY_MD", "models/Gemma-4-31B-IT-EXL2-6.0BPW-HB16")
DRAFT_DIR = os.path.expanduser(
    "~/.cache/huggingface/hub/models--google--gemma-4-31B-it-assistant"
    "/snapshots/627c5ec1458b9086b841a91e0512fd31fd2fbbf1")
MAXSEQ = 4096
from exllamav2 import ExLlamaV2Config, ExLlamaV2Tokenizer
from exllamav2.tp_mp import TPProcessGroup
from exllamav2.mtp_drafter import Gemma4AssistantDrafter
from exllamav2 import attn_backend


def main():
    c = ExLlamaV2Config(); c.model_dir = MD; c.prepare(); c.arch_compat_overrides()
    c.max_seq_len = MAXSEQ
    tok = ExLlamaV2Tokenizer(c)
    pg = TPProcessGroup(MD, [20.0] * 4, MAXSEQ, MAXSEQ, "ExLlamaV2Cache_SWA")
    pg.start()
    drafter = Gemma4AssistantDrafter(pg, DRAFT_DIR, device=0, num_draft_tokens=1)
    pg.enable_mtp(drafter, 1)
    ids = tok.encode("<bos><|turn>user\nExplain what a hash map is.<turn|>\n<|turn>model\n",
                     encode_special_tokens=True)
    lg, st = pg.forward_state(ids, last_id_only=True, cpu_logits=True)
    drafter.gather_target(pg)
    dev = pg.master_ctx["device"]
    workspace = attn_backend.FlashInferPaged._get_workspace(dev)
    torch.manual_seed(0)

    W = 3
    for L in drafter.layers:
        nq, hd = L.num_q_heads, L.head_dim
        li = drafter.t_last_full if L.is_full else drafter.t_last_swa
        kl = drafter.kv_full_len if L.is_full else drafter.kv_swa_len
        wl = -1 if L.is_full else drafter.sliding_window - 1
        tk = drafter.num_global_kv_heads if L.is_full else drafter.num_kv_heads
        qs = [torch.randn(1, nq, hd, device=dev, dtype=torch.half) for _ in range(W)]
        out_e = [pg.draft_cross_attn_dist(qs[k], li, [kl], wl, nq, tk).clone() for k in range(W)]
        q_buf = torch.zeros(1, nq, hd, device=dev, dtype=torch.half)
        p_buf = torch.zeros(1, nq, hd, device=dev, dtype=torch.half)
        step_out = [torch.zeros(1, nq, hd, device=dev, dtype=torch.half) for _ in range(W)]
        kvl = torch.zeros(1, dtype=torch.int32, device=dev); kvl.fill_(max(1, kl))
        rmap = torch.zeros(1, dtype=torch.int32, device=dev)
        if not L.is_full:
            pg.build_dist_swa_wrap(li, nq, tk, dev, workspace, 1)
            pg.plan_dist_swa_wrap(li, [max(1, kl)], [0], wl)
        specs = [(li, L.is_full, hd, nq, wl, tk)]
        args = ("capture", specs, [max(1, kl)], [max(1, kl)], [0], W, 1, nq, tk)
        for d, w in sorted(pg.workers.items()):
            w.send("draft-xattn-graph", args)

        def step():
            for k in range(W):
                pg.draft_cross_attn_dist_graph(qs[k], li, q_buf, p_buf, kvl, rmap, nq, tk, 1, wl)
                step_out[k].copy_(p_buf)

        s = torch.cuda.Stream(dev); s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(3):
                step()
        torch.cuda.current_stream(dev).wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=torch.cuda.graph_pool_handle()):
            step()
        for d, w in sorted(pg.workers.items()):
            w.recv()
        rargs = ("replay", specs, [max(1, kl)], [max(1, kl)], [0], W, 1, nq, tk)
        for d, w in sorted(pg.workers.items()):
            w.send("draft-xattn-graph", rargs)
        g.replay()
        for d, w in sorted(pg.workers.items()):
            w.recv()
        diffs = [(out_e[k].float() - step_out[k].float()).abs().max().item() for k in range(W)]
        print(f"layer {L.layer_idx} full={L.is_full} li={li} kl={kl} W={W}: "
              f"per-step maxdiff={[f'{d:.6f}' for d in diffs]}", flush=True)
        # KV-UPDATE test: replay at a DIFFERENT kv length than capture (growing-kv path).
        kl2 = max(1, kl // 2)
        out_e2 = [pg.draft_cross_attn_dist(qs[k], li, [kl2], wl, nq, tk).clone() for k in range(W)]
        kvl.fill_(kl2)
        if not L.is_full:
            pg.plan_dist_swa_wrap(li, [kl2], [0], wl)
        rargs2 = ("replay", specs, [kl2], [kl2], [0], W, 1, nq, tk)
        for d, w in sorted(pg.workers.items()):
            w.send("draft-xattn-graph", rargs2)
        g.replay()
        for d, w in sorted(pg.workers.items()):
            w.recv()
        diffs2 = [(out_e2[k].float() - step_out[k].float()).abs().max().item() for k in range(W)]
        print(f"layer {L.layer_idx} KV-UPDATE kl {kl}->{kl2}: "
              f"per-step maxdiff={[f'{d:.6f}' for d in diffs2]}", flush=True)
    pg.close()


if __name__ == "__main__":
    main()
