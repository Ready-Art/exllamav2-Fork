"""Real EAGLE checkpoint draft-quality parity (single GPU).

Loads the REAL Mistral-Medium-3.5-128B-EAGLE fp8 checkpoint into the fork drafter
(fp16 mode) beside a full-geometry random fp16 target, and compares prefill KV +
draft logits against a pure-torch fp32 reference built from the SAME dequantized
weights. Isolates a real-weight load/orientation bug from the MP serving path.

Usage: python mtp/eagle_real_test.py
"""
import json, os, sys
import torch
import torch.nn.functional as F
from safetensors.torch import save_file, load_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
WORK = "/home/westfox35/exl2work/eagle_real"
EAGLE = "/home/westfox35/exl2work/models/Mistral-Medium-3.5-128B-EAGLE"
H, NQ, NKV, HD, V, I = 12288, 96, 8, 128, 131072, 1024
NL, EL = 2, 2
EPS = 1e-5
YARN = dict(rope_type="yarn", type="yarn", factor=64.0,
            original_max_position_embeddings=4096, beta_fast=4.0, beta_slow=1.0,
            mscale=1.0, mscale_all_dim=0.0, rope_theta=1e6)


def build_target():
    os.makedirs(WORK, exist_ok=True)
    g = torch.Generator().manual_seed(7)
    def r(*s): return (torch.randn(*s, generator=g) * 0.02).half()
    sd = {"model.embed_tokens.weight": r(V, H), "model.norm.weight": (1 + torch.randn(H, generator=g) * 0.02).half(),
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
    import math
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
    pos = torch.arange(slot, slot + T, dtype=torch.float32)
    fr = torch.einsum("i,j->ij", pos, inv)
    c, s = (fr.cos() * sf).unsqueeze(1), (fr.sin() * sf).unsqueeze(1)
    h = x.shape[-1] // 2
    return torch.cat([x[..., :h] * c - x[..., h:] * s, x[..., h:] * c + x[..., :h] * s], -1)


class Ref:
    def __init__(self):
        t = {k: v.float() for k, v in load_file(WORK + "/target.safetensors").items()}
        e = load_file(EAGLE + "/consolidated.safetensors")
        def deq(k):
            wk = k if k.endswith(".weight") else k + ".weight"
            w = e[wk]
            if w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                return (w.float() * e[wk.replace(".weight", ".qscale_weight")].float()).half().float()
            return w.float()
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
        self.kv = [[[], []] for _ in self.L]

    def step(self, tok, h, slot):
        x = F.linear(torch.cat([self.embed[tok], h], -1), self.fc).unsqueeze(0)
        for li, L in enumerate(self.L):
            res = x
            xn = rms(x, L["attention_norm.weight"])
            q = rope(F.linear(xn, L["attention.wq.weight"]).view(1, NQ, HD), slot, self.inv, self.sf)[0].unsqueeze(0)
            k = rope(F.linear(xn, L["attention.wk.weight"]).view(1, NKV, HD), slot, self.inv, self.sf)[0].unsqueeze(0)
            v = F.linear(xn, L["attention.wv.weight"]).view(1, NKV, HD)
            for arr, val in ((self.kv[li][0], k[0]), (self.kv[li][1], v[0])):
                while len(arr) <= slot: arr.append(None)
                arr[slot] = val
            K = torch.stack(self.kv[li][0][:slot + 1]); V = torch.stack(self.kv[li][1][:slot + 1])
            g = NQ // NKV
            Kg, Vg = K.repeat_interleave(g, 1), V.repeat_interleave(g, 1)
            sc = torch.einsum("qd,sqd->qs", q[0], Kg) * HD ** -0.5
            ao = torch.einsum("qs,sqd->qd", torch.softmax(sc, -1), Vg).reshape(1, 1, -1)
            x = F.linear(ao, L["attention.wo.weight"]) + res
            res = x
            xn = rms(x, L["ffn_norm.weight"])
            x = F.linear(F.silu(F.linear(xn, L["feed_forward.w1.weight"])) * F.linear(xn, L["feed_forward.w3.weight"]),
                         L["feed_forward.w2.weight"]) + res
        out = rms(x, self.norm)
        return F.linear(out, self.head)[0, 0], out[0, 0]


def main():
    build_target()
    from exllamav2 import ExLlamaV2, ExLlamaV2Config
    from exllamav2.eagle_drafter import EagleMistralDrafter
    os.environ["EXL2_MTP_INT8_W"] = "0"; os.environ["EXL2_MTP_INT8_KV"] = "1"
    os.environ["EXL2_MTP_DRAFT_GRAPH"] = "0"; os.environ["EXL2_MTP_TP"] = "0"
    cfg = ExLlamaV2Config(WORK); cfg.max_seq_len = 512; cfg.no_graphs = True
    model = ExLlamaV2(cfg); model.load()
    d = EagleMistralDrafter(model, EAGLE, device=0, num_draft_tokens=3, max_seq_len=512, max_batch=1)
    ref = Ref()
    torch.manual_seed(3)
    T = 24
    ids = torch.randint(2, V, (1, T))
    states = torch.randn(1, T, H) * 0.5
    with torch.inference_mode():
        d.prefill(ids, states)
        # reference prefill (shifted pairing)
        h_all = rms(states[0].float(), ref.tnorm)
        for j in range(T - 1):
            ref.step(ids[0, j + 1], h_all[j], j)
        # KV parity
        worst = 1.0
        for li in range(EL):
            if d._int8_kv:
                fk = (d.k8[li][0, :T - 1].float() * d.ks[li][0, :T - 1].float().unsqueeze(-1)).cpu()
            else:
                fk = d.k_cache[li][0, :T - 1].float().cpu()
            rk = torch.stack(ref.kv[li][0][:T - 1])
            worst = min(worst, F.cosine_similarity(fk.flatten(), rk.flatten(), 0).item())
        print(f"[real] prefill KV cos worst={worst:.6f}")
        # draft parity
        bonus = torch.tensor([[int(ids[0, -1]) + 1]])
        ft, _ = d.draft_window(bonus, states[:, -1:], T, 3)
        h = rms(states[0, -1].float(), ref.tnorm)
        tok = bonus[0, 0]; rt = []; rlogits = []
        for k in range(3):
            lg, h = ref.step(tok, h, T - 1 + k)
            tok = lg.argmax(-1); rt.append(int(tok)); rlogits.append(lg)
        print(f"[real] fork drafts={ft[0].tolist()} ref={rt} match={ft[0].tolist() == rt}")
        assert worst > 0.99, f"real EAGLE prefill KV mismatch cos={worst}"
        assert ft[0].tolist() == rt, f"real EAGLE draft mismatch fork={ft[0].tolist()} ref={rt}"
    print("[real] REAL EAGLE LOAD PARITY PASS")


if __name__ == "__main__":
    main()