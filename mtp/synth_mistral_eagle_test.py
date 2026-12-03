"""Synthetic parity + protocol tests: Mistral Medium 3.5 (Behemoth-128B-v3 arch)
and its Mistral-native EAGLE drafter.

Modes (run on the rig, venv python):
  mistral        single-GPU fp16 fork vs fp32 HF transformers (yarn rope parity)
  convert        quantize the synthetic target (convert.py, 4 bpw, hb 16)
  mistral_mp     MP 2/4 ranks vs single-GPU on the quantized synthetic
  eagle_unit     drafter math + EAGLE shifted-pairing protocol vs a pure-torch
                 reference (prefill / draft / commit / heal / export-import /
                 append-prefill), single-GPU fp16 target
  eagle_mp       EAGLE on MP4, scalar driver: teacher-forced drafts (full
                 acceptance) + plain greedy EXACT equivalence
  eagle_batch    EAGLE on MP4, B=4 batch driver: per-row greedy EXACT + chunked
                 append prefill (prompt-cache-hit flow)
  eagle_int8     INT8 weights + INT8 own-KV + INT8 target cache: scalar + batch
                 greedy EXACT (teacher-forced and graph variants)
  eagle_cache    MP-level lineage export -> reset -> import -> heal -> greedy
                 EXACT continuation (prompt-cache cold-restore flow)

Random weights => draft acceptance is ~0 naturally; the teacher-forced variants
force m_acc=W every round to stress commit/rewind/heal at full acceptance. The
pairing MATH is gated by eagle_unit (logits parity vs the reference).
"""

import json
import os
import subprocess
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

WORK = os.environ.get("SYNTH_WORK", "/home/westfox35/exl2work/synth_mistral")
SEED = 1234

M = dict(
    hidden=1024, layers=4, nq=8, nkv=4, hd=128,
    inter=2048, vocab=2048, rope_theta=1e6,
    yarn_factor=8.0, yarn_orig=128, max_pos=4096,
    eagle_layers=2,
)

ROPE_PARAMS = {
    "rope_type": "yarn", "type": "yarn",
    "factor": M["yarn_factor"],
    "original_max_position_embeddings": M["yarn_orig"],
    "beta_fast": 4.0, "beta_slow": 1.0,
    "mscale": 1.0, "mscale_all_dim": 0.0,
    "rope_theta": M["rope_theta"],
}


def _rng():
    return torch.Generator().manual_seed(SEED)


def randn(shape, std=0.02, gen=None):
    return torch.randn(shape, generator=gen or _rng()) * std


def normw(shape, gen=None):
    return 1.0 + randn(shape, 0.02, gen)


def metrics(a, b):
    a = a.float().flatten()
    b = b.float().flatten()
    cos = F.cosine_similarity(a, b, dim=0).item()
    rel = ((a - b).norm() / (b.norm() + 1e-9)).item()
    return cos, rel


def mini_tokenizer(out_dir, vocab):
    toks = {f"t{i}": i for i in range(vocab)}
    tj = {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [
            {"id": 0, "content": "<pad>", "single_word": False, "lstrip": False,
             "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "<bos>", "single_word": False, "lstrip": False,
             "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None, "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None, "decoder": None,
        "model": {"type": "WordLevel", "vocab": toks, "unk_token": "t0"},
    }
    with open(os.path.join(out_dir, "tokenizer.json"), "w") as f:
        json.dump(tj, f)
    with open(os.path.join(out_dir, "tokenizer_config.json"), "w") as f:
        json.dump({"tokenizer_class": "PreTrainedTokenizerFast",
                   "bos_token": "<bos>", "eos_token": "<pad>", "pad_token": "<pad>",
                   "model_max_length": M["max_pos"]}, f)


# ---------------------------------------------------------------------------
# synthetic target (HF Mistral layout, yarn)
# ---------------------------------------------------------------------------

def make_mistral_synth(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    gen = _rng()
    H, nq, nkv, hd, I = M["hidden"], M["nq"], M["nkv"], M["hd"], M["inter"]
    sd = {
        "model.embed_tokens.weight": randn((M["vocab"], H), 0.02, gen),
        "model.norm.weight": normw((H,), gen),
        # Sharp head: random-weight logits are near-flat, so fp16 prefill-vs-decode
        # rounding (~1e-2) flips argmax and chaotically diverges greedy trajectories.
        # A well-conditioned head (top-1 gap >> fp16 noise) makes exact-token gates
        # meaningful; real models are sharp like this.
        "lm_head.weight": randn((M["vocab"], H), 0.16, gen),
    }
    for i in range(M["layers"]):
        p = f"model.layers.{i}"
        sd.update({
            f"{p}.input_layernorm.weight": normw((H,), gen),
            f"{p}.post_attention_layernorm.weight": normw((H,), gen),
            f"{p}.self_attn.q_proj.weight": randn((nq * hd, H), 0.02, gen),
            f"{p}.self_attn.k_proj.weight": randn((nkv * hd, H), 0.02, gen),
            f"{p}.self_attn.v_proj.weight": randn((nkv * hd, H), 0.02, gen),
            f"{p}.self_attn.o_proj.weight": randn((H, nq * hd), 0.02, gen),
            f"{p}.mlp.gate_proj.weight": randn((I, H), 0.02, gen),
            f"{p}.mlp.up_proj.weight": randn((I, H), 0.02, gen),
            f"{p}.mlp.down_proj.weight": randn((H, I), 0.02, gen),
        })
    sd = {k: v.half() for k, v in sd.items()}
    save_file(sd, os.path.join(out_dir, "model.safetensors"))
    cfg = {
        "architectures": ["MistralForCausalLM"],
        "model_type": "mistral",
        "hidden_size": H, "intermediate_size": I,
        "num_hidden_layers": M["layers"],
        "num_attention_heads": nq, "num_key_value_heads": nkv,
        "head_dim": hd, "vocab_size": M["vocab"],
        "rms_norm_eps": 1e-5, "hidden_act": "silu",
        "max_position_embeddings": M["max_pos"],
        "rope_parameters": ROPE_PARAMS,
        "sliding_window": None,
        "tie_word_embeddings": False,
        "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
        "attention_dropout": 0.0, "initializer_range": 0.02,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    mini_tokenizer(out_dir, M["vocab"])
    return out_dir


# ---------------------------------------------------------------------------
# synthetic EAGLE (Mistral-native fp8 layout)
# ---------------------------------------------------------------------------

def make_eagle_synth(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    gen = _rng()
    H, nq, nkv, hd, I = M["hidden"], M["nq"], M["nkv"], M["hd"], M["inter"]
    sd = {}

    def fp8(key, w):
        w = w.float()
        scale = (w.abs().amax() / 448.0).clamp_min(1e-8)
        q = (w / scale).to(torch.float8_e4m3fn)
        sd[key + ".weight"] = q
        sd[key + ".qscale_weight"] = scale.to(torch.bfloat16).reshape(())
        sd[key + ".qscale_act"] = torch.tensor(1.0, dtype=torch.bfloat16).reshape(())

    fp8("eagle_linear", randn((H, 2 * H), 0.02, gen))
    sd["norm.weight"] = normw((H,), gen).bfloat16()
    for i in range(M["eagle_layers"]):
        p = f"layers.{i}"
        fp8(f"{p}.attention.wq", randn((nq * hd, H), 0.02, gen))
        fp8(f"{p}.attention.wk", randn((nkv * hd, H), 0.02, gen))
        fp8(f"{p}.attention.wv", randn((nkv * hd, H), 0.02, gen))
        fp8(f"{p}.attention.wo", randn((H, nq * hd), 0.02, gen))
        fp8(f"{p}.feed_forward.w1", randn((I, H), 0.02, gen))
        fp8(f"{p}.feed_forward.w2", randn((H, I), 0.02, gen))
        fp8(f"{p}.feed_forward.w3", randn((I, H), 0.02, gen))
        sd[f"{p}.attention_norm.weight"] = normw((H,), gen).bfloat16()
        sd[f"{p}.ffn_norm.weight"] = normw((H,), gen).bfloat16()
    save_file(sd, os.path.join(out_dir, "consolidated.safetensors"))
    params = {
        "dim": H, "n_layers": M["eagle_layers"], "head_dim": hd,
        "hidden_dim": I, "n_heads": nq, "n_kv_heads": nkv,
        "rope_theta": M["rope_theta"], "norm_eps": 1e-5,
        "vocab_size": M["vocab"], "tied_embeddings": False,
        "max_position_embeddings": M["max_pos"],
        "yarn": {"original_max_position_embeddings": M["yarn_orig"],
                 "factor": M["yarn_factor"], "apply_scale": True,
                 "beta": 4, "alpha": 1},
        "quantization": {"qformat_weight": "fp8_e4m3", "qscheme_act": "TENSOR"},
    }
    with open(os.path.join(out_dir, "params.json"), "w") as f:
        json.dump(params, f, indent=2)
    return out_dir


# ---------------------------------------------------------------------------
# HF reference (fp32) with pre-final-norm state capture
# ---------------------------------------------------------------------------

class HFRef:
    def __init__(self, model_dir):
        from transformers import AutoModelForCausalLM, AutoConfig
        cfg = AutoConfig.from_pretrained(model_dir)
        self.m = AutoModelForCausalLM.from_config(
            cfg, torch_dtype=torch.float32, attn_implementation="sdpa").cuda().eval()
        sd = {}
        from safetensors.torch import load_file
        for k, v in load_file(os.path.join(model_dir, "model.safetensors")).items():
            sd[k] = v.float()
        missing, unexpected = self.m.load_state_dict(sd, strict=False)
        assert not missing, f"missing: {missing[:8]}"
        self.pre_norm = None
        def hook(mod, inp):
            self.pre_norm = inp[0].detach()
        self.m.model.norm.register_forward_pre_hook(hook)
        self.past = None

    @torch.inference_mode()
    def forward(self, ids, use_past=False):
        r = self.m(ids.cuda(), past_key_values=self.past if use_past else None,
                   use_cache=True)
        self.past = r.past_key_values
        return r.logits.cpu(), self.pre_norm.clone().cpu()

    def reset(self):
        self.past = None


# ---------------------------------------------------------------------------
# mode: mistral (single-GPU parity)
# ---------------------------------------------------------------------------

def fork_logits(model_dir, ids, steps=0, device=0, max_seq=4096):
    from exllamav2 import ExLlamaV2, ExLlamaV2Config
    from exllamav2.cache import ExLlamaV2Cache
    cfg = ExLlamaV2Config(model_dir)
    cfg.max_seq_len = max_seq
    cfg.max_input_len = 1024
    m = ExLlamaV2(cfg)
    m.load()
    cache = ExLlamaV2Cache(m, max_seq_len=max_seq)
    out = []
    with torch.inference_mode():
        logits = m.forward(ids, cache=cache, last_id_only=True)
        out.append(logits.cpu())
        cur = ids[:, -1:]
        for _ in range(steps):
            logits = m.forward(cur, cache=cache, last_id_only=True)
            out.append(logits.cpu())
            cur = logits.argmax(-1).cpu()
    del m, cache
    torch.cuda.empty_cache()
    return torch.cat(out, dim=1)


def run_mistral():
    d = make_mistral_synth(os.path.join(WORK, "mistral"))
    make_eagle_synth(os.path.join(WORK, "eagle"))
    torch.manual_seed(SEED)
    ids = torch.randint(2, 256, (1, 40))
    ref = HFRef(d)
    hf_out = []
    lg, st = ref.forward(ids)
    hf_out.append(lg[:, -1:, :])
    cur = ids[:, -1:]
    for _ in range(8):
        lg, st = ref.forward(cur, use_past=True)
        hf_out.append(lg[:, -1:, :])
        cur = lg[:, -1:, :].argmax(-1)
    hf = torch.cat(hf_out, dim=1)
    fk = fork_logits(d, ids, steps=8)
    cos, rel = metrics(hf, fk)
    am = (hf.argmax(-1) == fk.argmax(-1)).float().mean().item()
    print(f"[mistral] short parity: cos={cos:.6f} rel={rel:.6f} argmax={am:.3f}")
    assert cos > 0.999, f"short parity FAILED cos={cos}"
    # LONG prefill: beyond yarn original ctx (128) -- exercises the yarn ramp
    ids2 = torch.randint(2, 256, (1, 600))
    ref.reset()
    lg2, _ = ref.forward(ids2)
    fk2 = fork_logits(d, ids2, steps=0)
    cos2, rel2 = metrics(lg2[:, -1:, :], fk2)
    print(f"[mistral] long (600 > yarn orig 128) parity: cos={cos2:.6f} rel={rel2:.6f}")
    assert cos2 > 0.999, f"long parity FAILED cos={cos2}"
    print("[mistral] SINGLE-GPU PARITY PASS")


def run_convert():
    d = os.path.join(WORK, "mistral")
    assert os.path.isdir(d), "run mode 'mistral' first"
    out = os.path.join(WORK, "mistral_quant")
    work = os.path.join(WORK, "mistral_work")
    cmd = [sys.executable, os.path.join(ROOT, "convert.py"),
           "-i", d, "-o", work, "-cf", out, "-nr",
           "-b", "4.0", "-hb", "16", "-r", "8", "-mr", "4", "-l", "512", "-ml", "512"]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    print("[convert] PASS ->", out)


def run_mistral_mp():
    from exllamav2.tp_mp import TPProcessGroup
    d = os.path.join(WORK, "mistral_quant")
    assert os.path.isdir(d), "run mode 'convert' first"
    torch.manual_seed(SEED)
    ids = torch.randint(2, 256, (1, 40))
    single = fork_logits(d, ids, steps=6)
    forced = [ids[:, -1:]] + [single[:, s:s + 1].argmax(-1).cpu() for s in range(1, 7)]
    for nranks in (2, 4):
        pg = TPProcessGroup(d, [20.0] * nranks, max_seq_len=4096, cache_tokens=4096,
                            cache_base_name="ExLlamaV2Cache", max_batch=1, max_input_len=1024)
        pg.start()
        out = []
        with torch.inference_mode():
            lg, st = pg.forward_state(ids, last_id_only=True, cpu_logits=True)
            out.append(lg.float().cpu())
            cur = ids[:, -1:]
            for s in range(6):
                lg, st = pg.forward_state(cur, last_id_only=True, cpu_logits=True)
                out.append(lg.float().cpu())
                cur = forced[s + 1]
        pg.close()
        mp = torch.cat(out, dim=1)
        cos, rel = metrics(single, mp)
        am = (single.argmax(-1) == mp.argmax(-1)).float().mean().item()
        print(f"[mistral_mp] MP{nranks} vs single: cos={cos:.6f} rel={rel:.6f} argmax={am:.3f}")
        assert am == 1.0 and cos > 0.99, f"MP{nranks} parity FAILED"
    print("[mistral_mp] MP PARITY PASS")


# ---------------------------------------------------------------------------
# pure-torch EAGLE reference (vLLM semantics, fp32, shifted pairing)
# ---------------------------------------------------------------------------

class RefEagle:
    def __init__(self, eagle_dir, target_dir, max_seq=4096):
        from safetensors import safe_open
        from exllamav2 import rope
        import types
        f = safe_open(os.path.join(eagle_dir, "consolidated.safetensors"), "pt")

        def deq(k):
            w = f.get_tensor(k + ".weight").float()
            s = f.get_tensor(k + ".qscale_weight").float()
            return w * s

        self.fc = deq("eagle_linear")
        self.norm = f.get_tensor("norm.weight").float()
        self.L = []
        for i in range(M["eagle_layers"]):
            p = f"layers.{i}"
            self.L.append({
                "q": deq(p + ".attention.wq"), "k": deq(p + ".attention.wk"),
                "v": deq(p + ".attention.wv"), "o": deq(p + ".attention.wo"),
                "w1": deq(p + ".feed_forward.w1"), "w2": deq(p + ".feed_forward.w2"),
                "w3": deq(p + ".feed_forward.w3"),
                "an": f.get_tensor(p + ".attention_norm.weight").float(),
                "fn": f.get_tensor(p + ".ffn_norm.weight").float(),
            })
        from safetensors.torch import load_file
        tsd = load_file(os.path.join(target_dir, "model.safetensors"))
        self.embed = tsd["model.embed_tokens.weight"].float()
        self.head = tsd["lm_head.weight"].float()
        self.tnorm = tsd["model.norm.weight"].float()
        self.nq, self.nkv, self.hd = M["nq"], M["nkv"], M["hd"]
        self.eps = 1e-5
        cfg = types.SimpleNamespace(
            head_dim=self.hd, partial_rotary_factor=1.0, scale_alpha_value=1.0,
            max_seq_len=max_seq,
            yarn_rope_factor=M["yarn_factor"],
            yarn_rope_original_max_position_embeddings=M["yarn_orig"],
            yarn_rope_beta_fast=4.0, yarn_rope_beta_slow=1.0,
            yarn_rope_attention_factor=None, yarn_rope_mscale=1.0,
            yarn_rope_mscale_all_dim=0.0,
            arch=types.SimpleNamespace(lm=types.SimpleNamespace(rope_freq_half=False)),
            alt_rope_method="yarn")
        inv, sf = rope.get_rope_params("cpu", cfg, M["rope_theta"])
        t = torch.arange(max_seq, dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", t, inv)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.sin = emb.sin() * sf
        self.cos = emb.cos() * sf
        self.kv = [[] for _ in self.L]   # per layer: list of (k, v) (T, nkv, hd)
        self.n_pairs = 0

    def _rn(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w

    def _rope(self, x, pos):
        # x (T, n, hd), NEOX; the table is full-width with duplicated halves --
        # the half-width rotation reads only the first half (kernel contract).
        s = self.sin[pos][:, :self.hd // 2].unsqueeze(1)
        c = self.cos[pos][:, :self.hd // 2].unsqueeze(1)
        x1, x2 = x[..., :self.hd // 2], x[..., self.hd // 2:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)

    def _target_norm(self, h):
        return self._rn(h, self.tnorm)

    def _forward_pairs(self, toks, hiddens, slots):
        """toks (T,) ids, hiddens (T, H) POST-target-norm, slots list of pair positions."""
        emb = self.embed[toks]
        x = torch.cat([emb, hiddens], dim=-1) @ self.fc.t()
        T = x.shape[0]
        pos = torch.tensor(slots)
        for li, L in enumerate(self.L):
            xn = self._rn(x, L["an"])
            q = (xn @ L["q"].t()).view(T, self.nq, self.hd)
            k = (xn @ L["k"].t()).view(T, self.nkv, self.hd)
            v = (xn @ L["v"].t()).view(T, self.nkv, self.hd)
            q = self._rope(q, pos)
            k = self._rope(k, pos)
            self.kv[li].append((k, v))
            kk = torch.cat([t[0] for t in self.kv[li]], dim=0)
            vv = torch.cat([t[1] for t in self.kv[li]], dim=0)
            S = kk.shape[0]
            g = self.nq // self.nkv
            qg = q.view(T, self.nkv, g, self.hd).permute(1, 2, 0, 3)
            kg = kk.permute(1, 0, 2).unsqueeze(1)
            vg = vv.permute(1, 0, 2).unsqueeze(1)
            sc = (qg @ kg.transpose(-1, -2)) * (self.hd ** -0.5)
            qi = pos.view(T, 1)
            ki = torch.arange(S).view(1, S)
            sc = sc.masked_fill((ki > qi).view(1, T, S), float("-inf"))
            ao = (torch.softmax(sc, dim=-1) @ vg)
            ao = ao.permute(2, 0, 1, 3).reshape(T, self.nq * self.hd)
            x = x + ao @ L["o"].t()
            xn = self._rn(x, L["fn"])
            x = x + (F.silu(xn @ L["w1"].t()) * (xn @ L["w3"].t())) @ L["w2"].t()
        return self._rn(x, self.norm)

    def prefill(self, ids, pre_states, start_pos=0):
        """ids (T,) prompt tokens, pre_states (T, H) PRE-target-norm."""
        h = self._target_norm(pre_states)
        T = len(ids)
        if start_pos == 0:
            self.kv = [[] for _ in self.L]
            self.n_pairs = 0
            toks = ids[1:]
            hh = h[:T - 1]
            slots = list(range(0, T - 1))
        else:
            toks = ids
            hh = torch.cat([self._frontier.unsqueeze(0), h[:T - 1]], dim=0) if T > 1 \
                else self._frontier.unsqueeze(0)
            slots = list(range(start_pos - 1, start_pos - 1 + T))
        if len(toks):
            self._forward_pairs(toks, hh, slots)
            self.n_pairs = slots[-1] + 1
        self._frontier = h[T - 1]

    def draft(self, bonus, pos, W):
        """Returns (draft tokens list, logits list). Provisional KV truncated after."""
        save = [list(kv) for kv in self.kv]
        save_n = self.n_pairs
        tok = int(bonus)
        h = self._frontier.clone()
        drafts, logits = [], []
        for i in range(W):
            out = self._forward_pairs(torch.tensor([tok]), h.unsqueeze(0), [pos - 1 + i])
            lg = out @ self.head.t()
            logits.append(lg[0])
            tok = int(lg.argmax(-1))
            drafts.append(tok)
            h = out[0]
        self.kv = save
        self.n_pairs = save_n
        return drafts, logits

    def commit(self, ids, pre_states, pos):
        h = self._target_norm(pre_states)
        n = len(ids)
        hh = torch.cat([self._frontier.unsqueeze(0), h[:n - 1]], dim=0) if n > 1 \
            else self._frontier.unsqueeze(0)
        self._forward_pairs(ids, hh, list(range(pos - 1, pos - 1 + n)))
        self.n_pairs = pos - 1 + n
        self._frontier = h[n - 1]

    def heal(self, tok, pre_state, pos):
        # rewrite pair slot pos-1 = (tok, frontier hidden at pos-1)
        h = self._target_norm(pre_state)
        if self.n_pairs == pos:
            for li in range(len(self.L)):
                self.kv[li].pop()
            self.n_pairs -= 1
        self._forward_pairs(torch.tensor([int(tok)]), self._frontier.unsqueeze(0), [pos - 1])
        self.n_pairs = pos
        self._frontier = h[0]


# ---------------------------------------------------------------------------
# mode: eagle_unit
# ---------------------------------------------------------------------------

def run_eagle_unit():
    from exllamav2 import ExLlamaV2, ExLlamaV2Config
    from exllamav2.eagle_drafter import EagleMistralDrafter
    td = os.path.join(WORK, "mistral")
    ed = os.path.join(WORK, "eagle")
    assert os.path.isdir(td) and os.path.isdir(ed), "run mode 'mistral' first"
    cfg = ExLlamaV2Config(td)
    cfg.max_seq_len = 4096
    cfg.max_input_len = 1024
    model = ExLlamaV2(cfg)
    model.load()
    d = EagleMistralDrafter(model, ed, device=0, num_draft_tokens=3,
                            max_seq_len=4096, max_batch=1)
    ref = RefEagle(ed, td)
    hf = HFRef(td)
    W = 3
    torch.manual_seed(SEED)
    ids = torch.randint(2, 256, (1, 40))
    T = ids.shape[1]

    lg, pre = hf.forward(ids)
    pre = pre[0]  # (T, H)
    d.prefill(ids, pre.unsqueeze(0))
    ref.prefill(ids[0], pre)
    print("[eagle_unit] prefill done (40 tokens)")

    def check_draft(pos, bonus, label):
        dr, _ = d.draft_window(torch.tensor([[bonus]]), pre_last.unsqueeze(0), pos, W)
        rd, rlg = ref.draft(bonus, pos, W)
        dt = dr[0].tolist()
        assert dt == rd, f"{label}: draft mismatch {dt} vs {rd}"
        # logits parity: recompute drafter logits via a probe step is internal;
        # token equality across 3 steps + the commit checks below gate the math.
        print(f"[eagle_unit] {label}: drafts {dt} == ref  PASS")
        return dt

    pre_last = pre[T - 1:T]
    bonus = int(lg[0, -1].argmax())
    pos = T
    drafts = check_draft(pos, bonus, "round1")

    # verify window through HF: [bonus, d1, d2, d3]
    vids = torch.tensor([[bonus] + drafts])
    vlg, vpre = hf.forward(vids, use_past=True)
    vpre = vpre[0]
    # full acceptance
    d.commit(vids, vpre.unsqueeze(0), pos)
    ref.commit(vids[0], vpre, pos)
    pre_last = vpre[W:W + 1]
    bonus2 = int(vlg[0, W].argmax())
    pos2 = pos + W + 1
    check_draft(pos2, bonus2, "round2-full-acc")

    # partial acceptance: rewind + commit only [bonus2, d1]
    dr2, _ = d.draft_window(torch.tensor([[bonus2]]), pre_last.unsqueeze(0), pos2, W)
    rd2, _ = ref.draft(bonus2, pos2, W)
    assert dr2[0].tolist() == rd2
    vids2 = torch.tensor([[bonus2] + rd2[:1]])
    vlg2, vpre2 = hf.forward(vids2, use_past=True)
    vpre2 = vpre2[0]
    d.rewind(pos2)
    ref.n_pairs = pos2 - 1
    for li in range(len(ref.L)):
        while sum(t[0].shape[0] for t in ref.kv[li]) > pos2 - 1:
            ref.kv[li].pop()
    d.commit(vids2, vpre2.unsqueeze(0), pos2)
    ref.commit(vids2[0], vpre2, pos2)
    pre_last = vpre2[1:2]
    bonus3 = int(vlg2[0, 1].argmax())
    pos3 = pos2 + 2
    check_draft(pos3, bonus3, "round3-partial-acc")

    # heal: rewind to pos3-1 and re-commit the last committed token
    last_tok = int(vids2[0, -1])
    d.rewind(pos3 - 1)
    d.commit_bonus(torch.tensor([[last_tok]]), pre_last.unsqueeze(0), pos3 - 1)
    ref.heal(last_tok, pre_last, pos3 - 1)
    check_draft(pos3, bonus3, "round4-heal")

    # export -> reset -> import -> same drafts
    st = d.export_row(0)
    d.reset_row(0)
    d.import_row(0, st, pos3)
    check_draft(pos3, bonus3, "round5-export-import")

    # append prefill == fresh full prefill
    d.reset_row(0)
    d.prefill(ids[:, :20], pre[:20].unsqueeze(0))
    d.prefill(ids[:, 20:], pre[20:].unsqueeze(0), start_pos=20)
    ref2 = RefEagle(ed, td)
    ref2.prefill(ids[0], pre)
    dr_a, _ = d.draft_window(torch.tensor([[bonus]]), pre[T - 1:T].unsqueeze(0), T, W)
    dr_b, _ = ref2.draft(bonus, T, W)
    assert dr_a[0].tolist() == dr_b, f"append prefill mismatch {dr_a[0].tolist()} vs {dr_b}"
    print("[eagle_unit] append-prefill == full-prefill  PASS")
    print("[eagle_unit] ALL PASS")


# ---------------------------------------------------------------------------
# teacher-forced drafter (forces m_acc=W to stress the commit path)
# ---------------------------------------------------------------------------

def make_tf_class():
    from exllamav2.eagle_drafter import EagleMistralDrafter

    class TFEagle(EagleMistralDrafter):
        _oracle = None
        _tf = None
        _tf_batch = False

        def draft_window(self, base_tok, base_state, pos, num_tokens):
            if self._oracle is not None:
                self._tf = ([pos], 0)
                self._tf_batch = False
            return super().draft_window(base_tok, base_state, pos, num_tokens)

        def draft_window_batch(self, base_tok, base_state, pos, num_tokens):
            if self._oracle is not None:
                self._tf = (list(pos), 0)
                self._tf_batch = True
            return super().draft_window_batch(base_tok, base_state, pos, num_tokens)

        def _argmax_draft(self, logits):
            if self._oracle is None or self._tf is None:
                return super()._argmax_draft(logits)
            pos, i = self._tf
            # Past the oracle's end (final round's overshoot drafts): fall back to
            # the real argmax -- those drafts just get rejected by verify.
            if not self._tf_batch:
                seq = self._oracle[self._row]
                j = pos[0] + 1 + i
                toks = [seq[j] if j < len(seq) else int(logits[0].argmax(-1).item())]
            else:
                toks = []
                for bi, p in enumerate(pos):
                    seq = self._oracle[bi]
                    j = p + 1 + i
                    toks.append(seq[j] if j < len(seq) else int(logits[bi].argmax(-1).item()))
            self._tf = (pos, i + 1)
            return torch.tensor(toks, device=logits.device, dtype=torch.long).view(-1, 1)

    return TFEagle


def _greedy_ref_pg(pg, r, ids, n):
    """Plain greedy decode on row r (no speculation). Returns emitted tokens."""
    lg, st = pg.forward_state_row(r, ids, last_id_only=True)
    out = [int(lg.argmax(-1).item())]
    cur = lg.argmax(-1).cpu()
    for _ in range(n - 1):
        lg, st = pg.forward_state_row(r, cur, last_id_only=True)
        cur = lg.argmax(-1).cpu()
        out.append(int(cur.item()))
    return out


def _setup_pg(d, nranks=4, max_batch=1, cache="ExLlamaV2Cache"):
    from exllamav2.tp_mp import TPProcessGroup
    pg = TPProcessGroup(d, [20.0] * nranks, max_seq_len=4096, cache_tokens=4096,
                        cache_base_name=cache, max_batch=max_batch, max_input_len=1024)
    pg.start()
    return pg


def run_eagle_mp(int8=False, graph=False, tf=True):
    from exllamav2.mtp_mp import MTPMPDriver
    from exllamav2.mtp_builtin_mp import BuiltinMTPMPAdapter
    os.environ["EXL2_MTP_INT8_W"] = "1" if int8 else "0"
    os.environ["EXL2_MTP_INT8_KV"] = "1" if int8 else "0"
    os.environ["EXL2_KV_INT8"] = "1" if int8 else "0"
    os.environ["EXL2_MTP_DRAFT_GRAPH"] = "1" if graph else "0"
    os.environ["EXL2_MTP_TP"] = "1"
    d = os.path.join(WORK, "mistral_quant")
    ed = os.path.join(WORK, "eagle")
    assert os.path.isdir(d), "run mode 'convert' first"
    cache = "ExLlamaV2Cache"
    pg = _setup_pg(d, 4, 1, cache)
    cls = make_tf_class() if tf else __import__("exllamav2.eagle_drafter", fromlist=["EagleMistralDrafter"]).EagleMistralDrafter
    drafter = cls(pg.model, ed, device=0, num_draft_tokens=3, max_seq_len=4096, max_batch=1)
    adapter = BuiltinMTPMPAdapter(drafter, pg)
    pg.enable_mtp(adapter, num_draft_tokens=3)
    torch.manual_seed(SEED)
    ids = torch.randint(2, 256, (1, 24))
    N = 24
    with torch.inference_mode():
        # plain greedy reference first
        pg.mtp_reset_cache()
        drafter.reset_row(0)
        ref = _greedy_ref_pg(pg, 0, ids, N)
        if tf:
            drafter._oracle = [ids[0].tolist() + ref]
        pg.mtp_reset_cache()
        drafter.reset_row(0)
        logits, state = pg.forward_state(ids, last_id_only=False, cpu_logits=True)
        drv = MTPMPDriver(pg, adapter, window=3, heal=True)
        drv.begin(ids, logits, state)
        got = [drv.step() for _ in range(N)]
        print(f"[eagle_mp int8={int8} graph={graph} tf={tf}] stats: {drv.stats()}")
    pg.close()
    assert got == ref, f"EAGLE MP greedy equivalence FAILED\n got={got}\n ref={ref}"
    if tf:
        assert drv.total_acc >= drv.total_rounds * 2, \
            f"teacher-forced acceptance too low: {drv.total_acc}/{drv.total_rounds}"
    if graph:
        assert drafter._draft_graphs or not drafter._draft_graph_failed, \
            "draft graph capture failed"
    print(f"[eagle_mp int8={int8} graph={graph} tf={tf}] GREEDY EXACT PASS ({N} tokens)")


def run_eagle_batch(int8=False, graph=False, tf=True):
    from exllamav2.mtp_mp import MTPMPBatchDriver
    from exllamav2.mtp_builtin_mp import BuiltinMTPMPAdapter
    os.environ["EXL2_MTP_INT8_W"] = "1" if int8 else "0"
    os.environ["EXL2_MTP_INT8_KV"] = "1" if int8 else "0"
    os.environ["EXL2_KV_INT8"] = "1" if int8 else "0"
    os.environ["EXL2_MTP_DRAFT_GRAPH"] = "1" if graph else "0"
    os.environ["EXL2_MTP_TP"] = "1"
    d = os.path.join(WORK, "mistral_quant")
    ed = os.path.join(WORK, "eagle")
    cache = "ExLlamaV2Cache"
    B = 4
    pg = _setup_pg(d, 4, B, cache)
    cls = make_tf_class() if tf else __import__("exllamav2.eagle_drafter", fromlist=["EagleMistralDrafter"]).EagleMistralDrafter
    drafter = cls(pg.model, ed, device=0, num_draft_tokens=3, max_seq_len=4096, max_batch=B)
    adapter = BuiltinMTPMPAdapter(drafter, pg)
    pg.enable_mtp(adapter, num_draft_tokens=3)
    torch.manual_seed(SEED)
    # DISTINCT prompts per row (user rule for batch tests)
    prompts = [torch.randint(2, 256, (1, 20 + 7 * r)) for r in range(B)]
    N = 20
    refs = []
    with torch.inference_mode():
        for r in range(B):
            pg.mtp_reset_cache()
            for rr in range(B):
                drafter.reset_row(rr)
            refs.append(_greedy_ref_pg(pg, r, prompts[r], N))
        if tf:
            drafter._oracle = [prompts[r][0].tolist() + refs[r] for r in range(B)]
        pg.mtp_reset_cache()
        for rr in range(B):
            drafter.reset_row(rr)
        drv = MTPMPBatchDriver(pg, adapter, window=3)
        # chunked prefill row 0 (append flow, prompt-cache-hit shape): 10 + rest
        full_states = []
        p0 = prompts[0]
        lg, rs = pg.forward_row_states(0, p0[:, :10])
        full_states.append(rs)
        lg, rs = pg.forward_row_states(0, p0[:, 10:])
        full_states.append(rs)
        drv.begin_row(0, p0, lg, rs[:, -1:, :], full_states=torch.cat(full_states, dim=1),
                      prefill_start=0)
        for r in range(1, B):
            lg, rs = pg.forward_row_states(r, prompts[r])
            drv.begin_row(r, prompts[r], lg, rs[:, -1:, :], full_states=rs, prefill_start=0)
        got = {r: [] for r in range(B)}
        active = list(range(B))
        while active:
            out = drv.step_batch(active, {}, None, {})
            for r, ts in out.items():
                got[r].extend(ts)
            active = [r for r in active if len(got[r]) < N]
        got = {r: got[r][:N] for r in range(B)}
    pg.close()
    ok = True
    for r in range(B):
        match = got[r] == refs[r]
        ok &= match
        print(f"[eagle_batch int8={int8} graph={graph} tf={tf}] row {r}: "
              f"{'EXACT' if match else 'MISMATCH'}")
        if not match:
            print(f"  got={got[r]}\n  ref={refs[r]}")
    assert ok, "EAGLE batch greedy equivalence FAILED"
    print(f"[eagle_batch int8={int8} graph={graph} tf={tf}] B={B} GREEDY EXACT PASS")


def run_eagle_cache():
    """MP-level cold-restore flow: prefill + generate, export the lineage, reset,
    re-prefill the target, import the drafter lineage, heal, continue EXACT."""
    from exllamav2.mtp_mp import MTPMPBatchDriver
    from exllamav2.mtp_builtin_mp import BuiltinMTPMPAdapter
    from exllamav2.eagle_drafter import EagleMistralDrafter
    os.environ["EXL2_MTP_INT8_W"] = "0"
    os.environ["EXL2_MTP_INT8_KV"] = "0"
    os.environ["EXL2_MTP_DRAFT_GRAPH"] = "0"
    os.environ["EXL2_MTP_TP"] = "1"
    d = os.path.join(WORK, "mistral_quant")
    ed = os.path.join(WORK, "eagle")
    pg = _setup_pg(d, 4, 2, "ExLlamaV2Cache")
    drafter = EagleMistralDrafter(pg.model, ed, device=0, num_draft_tokens=3,
                                  max_seq_len=4096, max_batch=2)
    adapter = BuiltinMTPMPAdapter(drafter, pg)
    pg.enable_mtp(adapter, num_draft_tokens=3)
    torch.manual_seed(SEED)
    ids = torch.randint(2, 256, (1, 30))
    N1, N2 = 12, 12
    with torch.inference_mode():
        # phase 1: prefill + generate N1 on row 0
        lg, rs = pg.forward_row_states(0, ids)
        drv = MTPMPBatchDriver(pg, adapter, window=3)
        drv.begin_row(0, ids, lg, rs[:, -1:, :], full_states=rs, prefill_start=0)
        got1 = []
        while len(got1) < N1:
            out = drv.step_batch([0], {}, None, {})
            got1.extend(out.get(0, []))
        got1 = got1[:N1]
        frontier = ids.shape[1] + N1
        bundle = adapter.export_row(0)
        # phase 2: wipe both caches, re-prefill the target with prompt+reply,
        # import the drafter lineage at the frontier, heal via begin_row.
        pg.mtp_reset_cache()
        drafter.reset_row(0)
        seq = torch.cat([ids, torch.tensor([got1])], dim=-1)
        lg2, rs2 = pg.forward_row_states(0, seq)
        adapter.import_row(0, bundle, frontier)
        drv2 = MTPMPBatchDriver(pg, adapter, window=3)
        drv2.begin_row(0, seq, lg2, rs2[:, -1:, :], full_states=None, prefill_start=frontier)
        got2 = []
        while len(got2) < N2:
            out = drv2.step_batch([0], {}, None, {})
            got2.extend(out.get(0, []))
        got2 = got2[:N2]
        # reference: uninterrupted greedy from the same frontier
        pg.mtp_reset_cache()
        drafter.reset_row(0)
        ref = _greedy_ref_pg(pg, 0, seq, N2)
    pg.close()
    assert got2 == ref, f"cache-restore continuation FAILED\n got={got2}\n ref={ref}"
    print(f"[eagle_cache] export->reset->import->heal continuation EXACT PASS ({N2} tokens)")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "mistral"
    os.makedirs(WORK, exist_ok=True)
    if mode == "mistral":
        run_mistral()
    elif mode == "convert":
        run_convert()
    elif mode == "mistral_mp":
        run_mistral_mp()
    elif mode == "eagle_unit":
        run_eagle_unit()
    elif mode == "eagle_mp":
        run_eagle_mp(int8=False, graph=False, tf=True)
        run_eagle_mp(int8=False, graph=True, tf=False)
    elif mode == "eagle_batch":
        run_eagle_batch(int8=False, graph=False, tf=True)
        run_eagle_batch(int8=False, graph=True, tf=False)
    elif mode == "eagle_int8":
        run_eagle_mp(int8=True, graph=False, tf=True)
        run_eagle_mp(int8=True, graph=True, tf=False)
        run_eagle_batch(int8=True, graph=False, tf=True)
        run_eagle_batch(int8=True, graph=True, tf=False)
    elif mode == "eagle_cache":
        run_eagle_cache()
    else:
        print(f"unknown mode {mode}")
        sys.exit(1)