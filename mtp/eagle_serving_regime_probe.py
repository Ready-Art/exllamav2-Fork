"""EAGLE serving-regime collapse localizer (single GPU, real weights).

The existing eagle_real_test.py passes at LOW magnitude (target norm~1 -> h_rms~1)
and shallow depth (T=24) with INT8_W=0 -- it never exercises the serving regime
where fc_in amplifies real post-norm outliers (h_rms~4.3) at depth ~1021. This
probe reproduces that regime with the REAL EAGLE fp8 weights and a full-geometry
target whose final norm has rms~4 + sparse outlier channels (like Behemoth), at
serving depth, and compares:

  * fork serving path (INT8 weights + INT8 KV, eager) vs
  * a pure fp16/fp32 torch reference of the SAME dequantized weights.

Decision:
  ref VARIED + fork whitespace  -> fork quant/numerics bug at serving regime.
  ref ALSO whitespace           -> inherent to weights+features (transfer/checkpoint).
  ref == fork (both varied)     -> regime not reproduced here; needs real Behemoth states.

Usage: venv/bin/python mtp/eagle_serving_regime_probe.py
"""
import json, os, sys, math
import torch
import torch.nn.functional as F
from safetensors.torch import save_file, load_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
WORK = "/home/westfox35/exl2work/eagle_regime"
EAGLE = "/home/westfox35/exl2work/models/Mistral-Medium-3.5-128B-EAGLE"
H, NQ, NKV, HD, V, I = 12288, 96, 8, 128, 131072, 1024
NL, EL = 2, 2
EPS = 1e-5
DEPTH = 1021
YARN = dict(rope_type="yarn", type="yarn", factor=64.0,
            original_max_position_embeddings=4096, beta_fast=4.0, beta_slow=1.0,
            mscale=1.0, mscale_all_dim=0.0, rope_theta=1e6)


def build_target():
    os.makedirs(WORK, exist_ok=True)
    g = torch.Generator().manual_seed(7)
    def r(*s): return (torch.randn(*s, generator=g) * 0.02).half()
    # Real-like final norm: rms~4 + sparse outlier channels (Behemoth post-norm h_rms~4.3).
    nw = (1 + torch.randn(H, generator=g) * 0.02) * 4.0
    out_idx = torch.randperm(H, generator=g)[:64]
    nw[out_idx] *= 2.5
    sd = {"model.embed_tokens.weight": r(V, H), "model.norm.weight": nw.half(),
          "lm_head.weight": r(V, H)}
    for i in range(NL):
        p = f"model.layers.{i}."
        sd[p + "input_layernorm.weight"] = (1 + torch.randn(H, generator=g) * 0.02).half()
        sd[p + "post_attention_layernorm.weight"] = (1 + torch.randn(H, generator=g) * 0.02).half()
        sd[p + "self_attn.q_proj.weight"] = r(NQ * HD, H)
        sd[p + "self_attn.k_proj.weight"] = r(NKV * HD, H)
        sd[p + "self_attn.v_proj.weight"] = r(NKV * HD, H)
        sd[p + "self_attn.o_proj.weight"] = r(H, NQ * HD)
        sd[p + "mlp.gate_proj.weight"] = r(I, H)
        sd[p + "mlp.up_proj.weight"] = r(I, H)
        sd[p + "mlp.down_proj.weight"] = r(H, I)
    save_file(sd, WORK + "/target.safetensors")
    cfg = dict(architectures=["MistralForCausalLM"], model_type="mistral", hidden_size=H,
               intermediate_size=I, num_hidden_layers=NL, num_attention_heads=NQ,
               num_key_value_heads=NKV, head_dim=HD, vocab_size=V, rms_norm_eps=EPS,
               sliding_window=None, max_position_embeddings=262144, rope_parameters=YARN,
               bos_token_id=1, eos_token_id=2, tie_word_embeddings=False)
    json.dump(cfg, open(WORK + "/config.json", "w"))


def yarn_inv():
    hd, theta, factor, orig = HD, 1e6, 64.0, 4096
    def cd(rot): return hd * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(theta))
    lo, hi = max(0, math.floor(cd(4.0))), min(hd - 1, math.ceil(cd(1.0)))
    if lo == hi: hi += 0.001
    ramp = torch.clamp((torch.arange(hd // 2, dtype=torch.float32) - lo) / (hi - lo), 0, 1)
    pf = theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd)
    inv = (1 / (factor * pf)) * ramp + (1 / pf) * (1 - ramp)
    return inv, 0.1 * math.log(factor) + 1.0


def rms(x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope(x, slot, inv, sf):
    T = x.shape[0]
    pos = torch.arange(slot, slot + T, dtype=torch.float32, device=x.device)
    fr = torch.einsum("i,j->ij", pos, inv)
    c, s = (fr.cos() * sf).unsqueeze(1), (fr.sin() * sf).unsqueeze(1)
    h = x.shape[-1] // 2
    return torch.cat([x[..., :h] * c - x[..., h:] * s, x[..., h:] * c + x[..., :h] * s], -1)


def rmsf(x): return float(x.float().pow(2).mean().sqrt().item())


class Ref:
    def __init__(self, dev):
        self.dev = dev
        # fp16-resident weights (fp32 per-op compute in step) to fit 24 GB: fp32
        # resident embed+head+layers ~21 GB OOMs beside the transient head GEMM.
        t = {k: v.to(dev).half() for k, v in load_file(WORK + "/target.safetensors").items()}
        e = load_file(EAGLE + "/consolidated.safetensors")
        def deq(k):
            wk = k if k.endswith(".weight") else k + ".weight"
            w = e[wk]
            if w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                return (w.float() * e[wk.replace(".weight", ".qscale_weight")].float()).to(dev).half()
            return w.to(dev).half()
        self.embed, self.head, self.tnorm = t["model.embed_tokens.weight"], t["lm_head.weight"], t["model.norm.weight"]
        self.fc, self.norm = deq("eagle_linear"), deq("norm")
        self.L = []
        for i in range(EL):
            p = f"layers.{i}."
            self.L.append({k: deq(p + k) for k in
                           ["attention_norm.weight", "ffn_norm.weight", "attention.wq.weight",
                            "attention.wk.weight", "attention.wv.weight", "attention.wo.weight",
                            "feed_forward.w1.weight", "feed_forward.w2.weight", "feed_forward.w3.weight"]})
        self.inv, self.sf = yarn_inv()
        self.inv = self.inv.to(dev); self.kv = [[[], []] for _ in self.L]

    def step(self, tok, h, slot, dump=False, need_logits=True):
        # weights resident fp16, cast fp32 per op (transient frees after each matmul)
        x = F.linear(torch.cat([self.embed[tok].float(), h], -1), self.fc.float()).unsqueeze(0)
        if dump: print(f"  [ref] fc_in rms={rmsf(x):.4f}")
        for li, L in enumerate(self.L):
            res = x
            xn = rms(x, L["attention_norm.weight"].float())
            q = rope(F.linear(xn, L["attention.wq.weight"].float()).view(1, NQ, HD), slot, self.inv, self.sf)[0].unsqueeze(0)
            k = rope(F.linear(xn, L["attention.wk.weight"].float()).view(1, NKV, HD), slot, self.inv, self.sf)[0].unsqueeze(0)
            v = F.linear(xn, L["attention.wv.weight"].float()).view(1, NKV, HD)
            for arr, val in ((self.kv[li][0], k[0]), (self.kv[li][1], v[0])):
                while len(arr) <= slot: arr.append(None)
                arr[slot] = val
            K = torch.stack(self.kv[li][0][:slot + 1]); Vv = torch.stack(self.kv[li][1][:slot + 1])
            g = NQ // NKV
            Kg, Vg = K.repeat_interleave(g, 1), Vv.repeat_interleave(g, 1)
            sc = torch.einsum("qd,sqd->qs", q[0], Kg) * HD ** -0.5
            ao = torch.einsum("qs,sqd->qd", torch.softmax(sc, -1), Vg).reshape(1, 1, -1)
            x = F.linear(ao, L["attention.wo.weight"].float()) + res
            if dump: print(f"  [ref] L{li} attn_out rms={rmsf(ao):.4f} hidden rms={rmsf(x):.4f}")
            res = x
            xn = rms(x, L["ffn_norm.weight"].float())
            x = F.linear(F.silu(F.linear(xn, L["feed_forward.w1.weight"].float())) * F.linear(xn, L["feed_forward.w3.weight"].float()),
                         L["feed_forward.w2.weight"].float()) + res
        out = rms(x, self.norm.float())
        if dump: print(f"  [ref] final out rms={rmsf(out):.4f}")
        lg = F.linear(out, self.head.float())[0, 0] if need_logits else None
        return lg, out[0, 0]


def main():
    build_target()
    from exllamav2 import ExLlamaV2, ExLlamaV2Config
    from exllamav2.eagle_drafter import EagleMistralDrafter
    # SERVING config: INT8 weights + INT8 KV, eager (isolate compute from graph).
    os.environ["EXL2_MTP_INT8_W"] = "1"; os.environ["EXL2_MTP_INT8_KV"] = "1"
    os.environ["EXL2_MTP_DRAFT_GRAPH"] = "0"; os.environ["EXL2_MTP_TP"] = "0"
    os.environ["EXL2_EAGLE_KV_GROUP"] = "32"
    cfg = ExLlamaV2Config(WORK); cfg.max_seq_len = DEPTH + 8; cfg.no_graphs = True
    model = ExLlamaV2(cfg); model.load()
    d = EagleMistralDrafter(model, EAGLE, device=0, num_draft_tokens=3,
                            max_seq_len=DEPTH + 8, max_batch=1)
    ref = Ref(torch.device("cuda:1"))
    torch.manual_seed(3)
    T = DEPTH
    ids = torch.randint(2, V, (1, T))
    states = torch.randn(1, T, H)
    with torch.inference_mode():
        d.prefill(ids, states)
        h_all = rms(states[0].float().to(ref.dev), ref.tnorm.float())
        print(f"[regime] target post-norm h_rms={rmsf(h_all):.4f} (serving ~4.3)")
        for j in range(T - 1):
            ref.step(ids[0, j + 1].to(ref.dev), h_all[j], j, need_logits=False)
        # KV parity at depth
        worst = 1.0
        for li in range(EL):
            fk = (d.k8[li][0, :T - 1].float() * d.ks[li][0, :T - 1].float().repeat_interleave(32, -1)).cpu()
            rk = torch.stack(ref.kv[li][0][:T - 1]).cpu()
            c = F.cosine_similarity(fk.flatten(), rk.flatten(), 0).item()
            worst = min(worst, c)
            print(f"[regime] L{li} prefill KV cos={c:.6f} fork_rms={rmsf(fk):.4f} ref_rms={rmsf(rk):.4f}")
        # first draft step stage dump
        bonus = torch.tensor([[int(ids[0, -1]) + 1]])
        hseed = states[:, -1:]
        print("[regime] --- first draft step stage dump ---")
        hn = d._target_hidden(hseed.to(d.device))
        print(f"  [fork] seed hidden rms={rmsf(hn):.4f}")
        x = d._fc_in(bonus.to(d.device), hn)
        print(f"  [fork] fc_in rms={rmsf(x):.4f}")
        for l in range(EL):
            x = d._layer(l, x, T - 1)
            print(f"  [fork] L{l} hidden rms={rmsf(x):.4f}")
        out = d._norm_out(x)
        lg = d._draft_logits(out)
        print(f"  [fork] final out rms={rmsf(out):.4f} logit_max={float(lg.max()):.3f} top5={lg[0,0].topk(5).indices.tolist()}")
        hr = rms(hseed[0, 0].float().to(ref.dev), ref.tnorm.float())
        rl, _ = ref.step(bonus[0, 0].to(ref.dev), hr, T - 1, dump=True)
        print(f"  [ref] logit_max={float(rl.max()):.3f} top5={rl.topk(5).indices.tolist()}")
        # 3-step drafts
        ft, _ = d.draft_window(bonus, hseed, T, 3)
        tok = bonus[0, 0].to(ref.dev); h = hr; rt = []
        for k in range(3):
            lgr, h = ref.step(tok, h, T - 1 + k)
            tok = lgr.argmax(-1); rt.append(int(tok))
        ftd = ft[0].tolist()
        print(f"[regime] fork drafts={ftd} ref drafts={rt} match={ftd == rt}")
        print(f"[regime] KV cos worst={worst:.6f}")
        if ftd == rt:
            print("[regime] VERDICT: fork == ref at serving regime (regime not reproduced; needs real Behemoth states)")
        elif len(set(rt)) > 1:
            print("[regime] VERDICT: ref VARIED, fork differs -> FORK quant/numerics bug at serving regime")
        else:
            print("[regime] VERDICT: ref ALSO collapsed -> inherent to weights+features (transfer/checkpoint)")


if __name__ == "__main__":
    main()
