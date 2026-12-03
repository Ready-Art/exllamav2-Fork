"""
EAGLE drafter parity + MP/batch/cache tests (Mistral Medium 3.5 style).

Modes:
  build   -- write the synthetic fp16 target + fp8 EAGLE checkpoints
  single  -- fork drafter vs an independent fp32 torch EAGLE reference:
             prefill KV, draft window, commit, append-prefill, heal refill,
             batch rows, export/import; fp16 + INT8_W + INT8_KV modes
  mp      -- quantized synthetic target on 2 MP ranks, INT8 target KV +
             INT8 drafter KV: scalar + B=4 batch greedy EXACT equivalence
             vs plain decode, prompt-cache truncate+append and clone reuse
  real    -- load the REAL Mistral-Medium-3.5-128B-EAGLE checkpoint against a
             full-geometry synthetic target (fp8 dequant + one full cycle)

The reference implements the vLLM-verified EAGLE semantics independently:
fc(cat([embed, hidden])), shifted pairing (slot j = token_{j+1} + hidden_j,
RoPE at j), post-final-norm target hidden, own post-norm recurrence, shared
target embed/head. Yarn inv_freq computed inline from the HF formula.

Usage (rig): python mtp/eagle_test.py {build|single|mp|real}
"""

import json
import math
import os
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import save_file, load_file

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

WORK = os.environ.get("EAGLE_WORK", "/home/westfox35/exl2work/eagle_synth")
SEED = 1234

# Small geometry (same STRUCTURE as Mistral Medium 3.5 / the 128B EAGLE).
# hd=64: FlashInfer fa2 prefill rejects hd32; the real model uses hd128.
G = dict(hidden=512, layers=2, nq=8, nkv=2, hd=64, inter=512, vocab=512,
         eagle_layers=2, eagle_inter=512)
YARN = dict(rope_type="yarn", type="yarn", factor=4.0,
            original_max_position_embeddings=128, beta_fast=4.0, beta_slow=1.0,
            mscale=1.0, mscale_all_dim=0.0, rope_theta=1e6)
EPS = 1e-5
MAXPOS = 4096


def _rng():
    return torch.Generator().manual_seed(SEED)


def randn(shape, std=0.02, gen=None):
    return torch.randn(shape, generator=gen or _rng()) * std


def normw(shape, gen=None):
    return 1.0 + randn(shape, 0.02, gen)


# ---------------------------------------------------------------------------
# synthetic checkpoints
# ---------------------------------------------------------------------------

def build():
    os.makedirs(WORK, exist_ok=True)
    gen = _rng()
    H, L = G["hidden"], G["layers"]
    nq, nkv, hd, I, V = G["nq"], G["nkv"], G["hd"], G["inter"], G["vocab"]

    # ---- target (HF Mistral layout, fp16)
    t = {"model.embed_tokens.weight": randn((V, H), 0.02, gen),
         "model.norm.weight": normw((H,), gen),
         "lm_head.weight": randn((V, H), 0.1, gen)}
    for i in range(L):
        p = f"model.layers.{i}."
        t[p + "input_layernorm.weight"] = normw((H,), gen)
        t[p + "post_attention_layernorm.weight"] = normw((H,), gen)
        t[p + "self_attn.q_proj.weight"] = randn((nq * hd, H), 0.02, gen)
        t[p + "self_attn.k_proj.weight"] = randn((nkv * hd, H), 0.02, gen)
        t[p + "self_attn.v_proj.weight"] = randn((nkv * hd, H), 0.02, gen)
        t[p + "self_attn.o_proj.weight"] = randn((H, nq * hd), 0.02, gen)
        t[p + "mlp.gate_proj.weight"] = randn((I, H), 0.02, gen)
        t[p + "mlp.up_proj.weight"] = randn((I, H), 0.02, gen)
        t[p + "mlp.down_proj.weight"] = randn((H, I), 0.02, gen)
    t = {k: v.half() for k, v in t.items()}
    tdir = os.path.join(WORK, "target")
    os.makedirs(tdir, exist_ok=True)
    save_file(t, os.path.join(tdir, "model.safetensors"))
    cfg = dict(architectures=["MistralForCausalLM"], model_type="mistral",
               hidden_size=H, intermediate_size=I, num_hidden_layers=L,
               num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd,
               vocab_size=V, rms_norm_eps=EPS, sliding_window=None,
               max_position_embeddings=MAXPOS, rope_parameters=dict(YARN),
               bos_token_id=1, eos_token_id=2, tie_word_embeddings=False,
               attention_dropout=0.0, initializer_range=0.02)
    with open(os.path.join(tdir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    # ---- EAGLE (Mistral-native, fp8_e4m3 + per-tensor scale)
    EL, EI = G["eagle_layers"], G["eagle_inter"]
    e = {"eagle_linear.weight": randn((H, 2 * H), 0.02, gen),
         "norm.weight": normw((H,), gen)}
    for i in range(EL):
        p = f"layers.{i}."
        e[p + "attention_norm.weight"] = normw((H,), gen)
        e[p + "ffn_norm.weight"] = normw((H,), gen)
        e[p + "attention.wq.weight"] = randn((nq * hd, H), 0.02, gen)
        e[p + "attention.wk.weight"] = randn((nkv * hd, H), 0.02, gen)
        e[p + "attention.wv.weight"] = randn((nkv * hd, H), 0.02, gen)
        e[p + "attention.wo.weight"] = randn((H, nq * hd), 0.02, gen)
        e[p + "feed_forward.w1.weight"] = randn((EI, H), 0.02, gen)
        e[p + "feed_forward.w2.weight"] = randn((H, EI), 0.02, gen)
        e[p + "feed_forward.w3.weight"] = randn((EI, H), 0.02, gen)
    ed = {}
    for k, v in e.items():
        if k.endswith("norm.weight"):
            ed[k] = v.bfloat16()
        else:
            scale = (v.abs().amax() / 448.0).clamp_min(1e-8)
            ed[k] = (v / scale).to(torch.float8_e4m3fn)
            ed[k.replace(".weight", ".qscale_weight")] = scale.float().reshape(1)
    edir = os.path.join(WORK, "eagle")
    os.makedirs(edir, exist_ok=True)
    save_file(ed, os.path.join(edir, "consolidated.safetensors"))
    params = dict(dim=H, n_layers=EL, head_dim=hd, hidden_dim=EI, n_heads=nq,
                  n_kv_heads=nkv, rope_theta=1e6, norm_eps=EPS, vocab_size=V,
                  max_position_embeddings=MAXPOS, yarn=dict(YARN))
    with open(os.path.join(edir, "params.json"), "w") as f:
        json.dump(params, f, indent=2)
    print(f"built synthetic target + EAGLE under {WORK}")


# ---------------------------------------------------------------------------
# independent fp32 reference
# ---------------------------------------------------------------------------

def yarn_inv_freq(hd, theta, factor, orig, beta_fast, beta_slow, device="cpu"):
    def corr_dim(rot):
        return hd * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(theta))
    low = max(0, math.floor(corr_dim(beta_fast)))
    high = min(hd - 1, math.ceil(corr_dim(beta_slow)))
    if low == high:
        high += 0.001
    ramp = torch.clamp((torch.arange(hd // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
    pos_freqs = theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd)
    # HF: extrapolation_factor = 1 - ramp; inv = interp*ramp + extrap*(1-ramp)
    inv = (1.0 / (factor * pos_freqs)) * ramp + (1.0 / pos_freqs) * (1 - ramp)
    sf = 0.1 * math.log(factor) + 1.0
    return inv.to(device), sf


def rmsnorm(x, w, eps=EPS):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_neox(x, slot, inv, sf):
    # x (T, nh, hd); positions slot..slot+T-1
    T = x.shape[0]
    pos = torch.arange(slot, slot + T, dtype=torch.float32, device=x.device)
    freqs = torch.einsum("i,j->ij", pos, inv)
    cos = (freqs.cos() * sf).unsqueeze(1)
    sin = (freqs.sin() * sf).unsqueeze(1)
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class RefEagle:
    """fp32 torch EAGLE with explicit per-slot KV (vLLM semantics)."""

    def __init__(self, tdir, edir, device="cpu"):
        t = {k: v.float() for k, v in load_file(os.path.join(tdir, "model.safetensors")).items()}
        e_raw = load_file(os.path.join(edir, "consolidated.safetensors"))
        e = {}
        for k, v in e_raw.items():
            if k.endswith("qscale_weight"):
                continue
            qs = k.replace(".weight", ".qscale_weight")
            if qs in e_raw:
                # same fp16 rounding as the fork load path
                e[k] = (v.float() * e_raw[qs].float()).half().float()
            else:
                e[k] = v.float()
        self.embed = t["model.embed_tokens.weight"].to(device)
        self.head = t["lm_head.weight"].to(device)
        self.tnorm = t["model.norm.weight"].to(device)
        self.fc = e["eagle_linear.weight"].to(device)
        self.norm = e["norm.weight"].to(device)
        self.L = []
        i = 0
        while f"layers.{i}.attention.wq.weight" in e:
            p = f"layers.{i}."
            self.L.append({k2: e[p + k2].to(device) for k2 in
                           ("attention_norm.weight", "ffn_norm.weight",
                            "attention.wq.weight", "attention.wk.weight",
                            "attention.wv.weight", "attention.wo.weight",
                            "feed_forward.w1.weight", "feed_forward.w2.weight",
                            "feed_forward.w3.weight")})
            i += 1
        self.device = device
        self.inv, self.sf = yarn_inv_freq(G["hd"], 1e6, YARN["factor"],
                                          YARN["original_max_position_embeddings"],
                                          YARN["beta_fast"], YARN["beta_slow"], device)
        self.kv = [[[], []] for _ in self.L]  # per layer: K slots, V slots
        self.frontier_h = None                # hidden of last committed token
        self.kv_len = 0                       # TOKEN convention

    def target_hidden(self, h):
        return rmsnorm(h, self.tnorm)

    def _step(self, tok, h, slot):
        # tok (1,) long, h (1, H) post-target-norm; writes KV at slot
        emb = self.embed[tok.reshape(1)]
        x = F.linear(torch.cat([emb, h.unsqueeze(0)], dim=-1), self.fc).unsqueeze(0)
        for li, L in enumerate(self.L):
            res = x
            xn = rmsnorm(x, L["attention_norm.weight"])
            q = F.linear(xn, L["attention.wq.weight"]).view(1, G["nq"], G["hd"])
            k = F.linear(xn, L["attention.wk.weight"]).view(1, G["nkv"], G["hd"])
            v = F.linear(xn, L["attention.wv.weight"]).view(1, G["nkv"], G["hd"])
            q = rope_neox(q[0].unsqueeze(0), slot, self.inv, self.sf)[0]
            k = rope_neox(k[0].unsqueeze(0), slot, self.inv, self.sf)[0]
            # slot-indexed storage: provisional draft writes are OVERWRITTEN by
            # commit at the same slots (matches the fork's cache semantics)
            for arr, val in ((self.kv[li][0], k), (self.kv[li][1], v[0])):
                while len(arr) <= slot:
                    arr.append(None)
                arr[slot] = val
            K = torch.stack(self.kv[li][0][:slot + 1])
            V = torch.stack(self.kv[li][1][:slot + 1])
            g = G["nq"] // G["nkv"]
            Kg = K.repeat_interleave(g, dim=1)
            Vg = V.repeat_interleave(g, dim=1)
            scores = torch.einsum("qd,sqd->qs", q, Kg) * (G["hd"] ** -0.5)
            probs = torch.softmax(scores, dim=-1)
            ao = torch.einsum("qs,sqd->qd", probs, Vg).reshape(1, 1, -1)
            x = F.linear(ao, L["attention.wo.weight"]) + res
            res = x
            xn = rmsnorm(x, L["ffn_norm.weight"])
            x = F.linear(F.silu(F.linear(xn, L["feed_forward.w1.weight"]))
                         * F.linear(xn, L["feed_forward.w3.weight"]),
                         L["feed_forward.w2.weight"]) + res
        out = rmsnorm(x, self.norm)
        logits = F.linear(out, self.head)
        return logits[0, 0], out[0, 0]

    def prefill(self, ids, states, start_pos=0):
        h_all = self.target_hidden(states.float())
        T = ids.shape[1]
        if start_pos > 0:
            h_prev = self.frontier_h
            pairs_h = torch.cat([h_prev.unsqueeze(0), h_all[0, :T - 1]], dim=0) if T > 1 \
                else h_prev.unsqueeze(0)
            toks = ids[0]
            slot0 = start_pos - 1
        else:
            pairs_h = h_all[0, :T - 1]
            toks = ids[0, 1:]
            slot0 = 0
            self.kv = [[[], []] for _ in self.L]
        for j in range(toks.shape[0]):
            self._step(toks[j:j + 1], pairs_h[j], slot0 + j)
        self.frontier_h = h_all[0, T - 1]
        self.kv_len = start_pos + T

    def draft(self, bonus, base_state, pos, W):
        h = self.target_hidden(base_state.float())[0, 0]
        tok = bonus
        out_toks = []
        for k in range(W):
            logits, h = self._step(tok, h, pos - 1 + k)
            tok = logits.argmax(-1)
            out_toks.append(int(tok))
        return out_toks

    def commit(self, ids, states, pos):
        h_all = self.target_hidden(states.float())
        n = ids.shape[1]
        h_prev = self.frontier_h
        for k in range(n):
            h = h_prev if k == 0 else h_all[0, k - 1]
            self._step(ids[0, k:k + 1], h, pos - 1 + k)
        self.frontier_h = h_all[0, n - 1]
        self.kv_len = pos + n


# ---------------------------------------------------------------------------
# fork-side helpers
# ---------------------------------------------------------------------------

def load_fork_target():
    from exllamav2 import ExLlamaV2, ExLlamaV2Config
    cfg = ExLlamaV2Config(os.path.join(WORK, "target"))
    cfg.max_seq_len = 1024
    cfg.max_input_len = 512
    cfg.no_graphs = True
    model = ExLlamaV2(cfg)
    model.load()
    return model


def make_drafter(model, **kw):
    from exllamav2.eagle_drafter import EagleMistralDrafter
    return EagleMistralDrafter(model, os.path.join(WORK, "eagle"), device=0,
                               num_draft_tokens=3, max_seq_len=1024, **kw)


def cos(a, b):
    a = a.float().flatten().cpu()
    b = b.float().flatten().cpu()
    return F.cosine_similarity(a, b, dim=0).item()


def kv_of(d, li, row, n):
    if d._int8_kv:
        k = d.k8[li][row, :n].float() * d.ks[li][row, :n].float().unsqueeze(-1)
        v = d.v8[li][row, :n].float() * d.vs[li][row, :n].float().unsqueeze(-1)
        return k, v
    return d.k_cache[li][row, :n].float(), d.v_cache[li][row, :n].float()


def ref_kv(ref, li, n):
    return torch.stack(ref.kv[li][0][:n]), torch.stack(ref.kv[li][1][:n])


def check_kv(d, ref, row, n, label, tol=0.999):
    worst = 1.0
    for li in range(len(ref.L)):
        fk, fv = kv_of(d, li, row, n)
        rk, rv = ref_kv(ref, li, n)
        # int8 KV quantization lowers the floor
        t = 0.98 if d._int8_kv else tol
        ck, cv = cos(fk, rk), cos(fv, rv)
        worst = min(worst, ck, cv)
        assert ck > t and cv > t, f"{label} layer{li} KV cos k={ck:.5f} v={cv:.5f}"
    print(f"  [PASS] {label}: KV cos worst {worst:.6f} ({n} slots)")


# ---------------------------------------------------------------------------
# single-GPU parity suite
# ---------------------------------------------------------------------------

def run_single():
    torch.manual_seed(SEED)
    model = load_fork_target()
    dev = torch.device("cuda:0")
    ids = torch.randint(2, G["vocab"], (1, 32))
    states = torch.randn(1, 32, G["hidden"]) * 0.5
    ids2 = torch.randint(2, G["vocab"], (1, 3))
    states2 = torch.randn(1, 3, G["hidden"]) * 0.5
    ids3 = torch.randint(2, G["vocab"], (1, 10))
    states3 = torch.randn(1, 10, G["hidden"]) * 0.5
    bonus = torch.tensor([[int(ids[0, -1]) + 1]])

    modes = [("fp16", {}),
             ("int8w", {"EXL2_MTP_INT8_W": "1"}),
             ("int8kv", {"EXL2_MTP_INT8_KV": "1"}),
             ("int8both", {"EXL2_MTP_INT8_W": "1", "EXL2_MTP_INT8_KV": "1"})]
    for name, env in modes:
        for k in ("EXL2_MTP_INT8_W", "EXL2_MTP_INT8_KV"):
            os.environ.pop(k, None)
        os.environ.update(env)
        os.environ["EXL2_MTP_DRAFT_GRAPH"] = "0"
        print(f"== mode {name} ==")
        d = make_drafter(model, max_batch=2)
        ref = RefEagle(os.path.join(WORK, "target"), os.path.join(WORK, "eagle"), "cpu")

        # prefill
        d.prefill(ids, states)
        ref.prefill(ids, states)
        check_kv(d, ref, 0, 31, f"{name} prefill")
        assert d.kv_lens[0] == 32

        # draft window
        ft, _ = d.draft_window(bonus, states[:, -1:], 32, 3)
        rt = ref.draft(bonus[0, 0], states[:, -1:], 32, 3)
        ftl = ft[0].tolist()
        if name == "fp16":
            assert ftl == rt, f"{name} draft tokens {ftl} != ref {rt}"
        else:
            agree = sum(a == b for a, b in zip(ftl, rt))
            assert agree >= 2, f"{name} draft agreement {agree}/3 vs ref"
        print(f"  [PASS] {name} draft tokens {ftl} (ref {rt})")
        assert d.kv_lens[0] == 32, "draft must rewind to frontier"

        # commit
        d.commit(ids2, states2, 32)
        ref.commit(ids2, states2, 32)
        check_kv(d, ref, 0, 34, f"{name} commit")

        # append prefill
        d.prefill(ids3, states3, start_pos=35)
        ref.prefill(ids3, states3, start_pos=35)
        check_kv(d, ref, 0, 44, f"{name} append-prefill")
        assert d.kv_lens[0] == 45

        # heal refill: trim one token, draft again -> KV must be rebuilt exactly
        d.rewind_row(0, 44)
        ft2, _ = d.draft_window(torch.tensor([[int(ids3[0, -1]) + 1]]),
                                states3[:, -1:], 45, 3)
        rt2 = ref.draft(torch.tensor(int(ids3[0, -1]) + 1), states3[:, -1:], 45, 3)
        if name == "fp16":
            assert ft2[0].tolist() == rt2, f"{name} heal draft mismatch"
        check_kv(d, ref, 0, 44, f"{name} heal-refill")
        print(f"  [PASS] {name} heal refill + draft {ft2[0].tolist()} (ref {rt2})")

        # batch: row 1 gets a different prompt; both rows draft together
        ids_b = torch.randint(2, G["vocab"], (1, 20))
        states_b = torch.randn(1, 20, G["hidden"]) * 0.5
        d.prefill_row(1, ids_b, states_b)
        ref_b = RefEagle(os.path.join(WORK, "target"), os.path.join(WORK, "eagle"), "cpu")
        ref_b.prefill(ids_b, states_b)
        bt = torch.tensor([[int(ids[0, -1]) + 1], [int(ids_b[0, -1]) + 1]])
        bs = torch.cat([states3[:, -1:], states_b[:, -1:]], dim=0)
        fb = d.draft_window_batch(bt, bs, [45, 20], 3)
        r0 = ref.draft(bt[0, 0], states3[:, -1:], 45, 3)
        r1 = ref_b.draft(bt[1, 0], states_b[:, -1:], 20, 3)
        if name == "fp16":
            assert fb[0].tolist() == r0 and fb[1].tolist() == r1, \
                f"{name} batch draft {fb.tolist()} != [{r0}, {r1}]"
        print(f"  [PASS] {name} batch draft rows {fb.tolist()} (ref [{r0}, {r1}])")

        # export / import roundtrip into row 1, then draft from the restored lineage
        st = d.export_row(0)
        d.import_row(1, st, 45)
        assert d.kv_lens[1] == 45
        d._row = 1
        ft3, _ = d.draft_window(torch.tensor([[int(ids3[0, -1]) + 1]]),
                                states3[:, -1:], 45, 3)
        if name == "fp16":
            assert ft3[0].tolist() == rt2, f"{name} import draft mismatch"
        d._row = 0
        print(f"  [PASS] {name} export/import roundtrip draft {ft3[0].tolist()}")
        del d
        torch.cuda.empty_cache()
    print("SINGLE-GPU EAGLE PARITY PASS")


# ---------------------------------------------------------------------------
# MP + INT8 + batch + cache-reuse tests (quantized target)
# ---------------------------------------------------------------------------

def run_mp():
    from exllamav2.tp_mp import TPProcessGroup
    from exllamav2.mtp_mp import MTPMPDriver, MTPMPBatchDriver
    from exllamav2.mtp_builtin_mp import BuiltinMTPMPAdapter
    from exllamav2.eagle_drafter import EagleMistralDrafter

    qdir = os.path.join(WORK, "target_quant")
    assert os.path.isdir(qdir), f"run convert.py first -> {qdir}"
    os.environ["EXL2_KV_INT8"] = "1"
    os.environ["EXL2_MTP_INT8_KV"] = "1"
    os.environ["EXL2_MTP_DRAFT_GRAPH"] = "1"
    pg = TPProcessGroup(qdir, [20.0, 20.0], max_seq_len=1024, cache_tokens=1024,
                        cache_base_name="ExLlamaV2Cache", max_batch=4, max_input_len=512)
    pg.start()
    drafter = EagleMistralDrafter(pg.model, os.path.join(WORK, "eagle"), device=0,
                                  num_draft_tokens=3, max_seq_len=1024, max_batch=4)
    adapter = BuiltinMTPMPAdapter(drafter, pg)
    pg.enable_mtp(adapter, num_draft_tokens=3)
    torch.manual_seed(SEED)
    N = 24

    with torch.inference_mode():
        # ---- scalar greedy equivalence
        ids = torch.randint(2, G["vocab"], (1, 24))
        logits, state = pg.forward_state(ids, last_id_only=False, cpu_logits=True)
        drv = MTPMPDriver(pg, adapter, window=3, heal=True)
        drv.begin(ids, logits, state)
        mtp_tokens = [drv.step() for _ in range(N)]
        print(f"[eagle-mp] scalar stats: {drv.stats()}")
        pg.mtp_reset_cache()
        drafter.reset()
        logits, state = pg.forward_state(ids, last_id_only=True, cpu_logits=True)
        ref = [int(logits.argmax(-1).item())]
        cur = logits.argmax(-1).cpu()
        for _ in range(N - 1):
            logits, state = pg.forward_state(cur, last_id_only=True, cpu_logits=True)
            cur = logits.argmax(-1).cpu()
            ref.append(int(cur.item()))
        assert mtp_tokens == ref, f"scalar MTP greedy mismatch\n{mtp_tokens}\n{ref}"
        print(f"[eagle-mp] SCALAR GREEDY EQUIVALENCE PASS ({N} tokens)")

        # ---- B=4 batch greedy equivalence (distinct prompts per row)
        B = 4
        prompts = [torch.randint(2, G["vocab"], (1, 16 + 4 * r)) for r in range(B)]
        drv_b = MTPMPBatchDriver(pg, adapter, window=3)
        row_tokens = {}
        for r in range(B):
            lg, st = pg.forward_row_states(r, prompts[r])
            drv_b.begin_row(r, prompts[r], lg[:, -1:], st[:, -1:], full_states=st)
            row_tokens[r] = []
        active = list(range(B))
        while active:
            out = drv_b.step_batch(active, {r: None for r in active}, None, {})
            for r, ts in out.items():
                row_tokens[r].extend(ts)
            active = [r for r in range(B) if len(row_tokens[r]) < N]
        for r in range(B):
            row_tokens[r] = row_tokens[r][:N]
        print(f"[eagle-mp] batch stats: {drv_b.stats()}")

        # plain batched greedy reference
        pg.mtp_set_seq_lens([0] * 4)
        for r in range(B):
            drafter.reset_row(r)
        lens = []
        ref_b = {}
        for r in range(B):
            lg, st = pg.forward_row_states(r, prompts[r])
            lens.append(prompts[r].shape[1])
            ref_b[r] = [int(lg[0, -1].argmax().item())]
        while any(len(ref_b[r]) < N for r in range(B)):
            act = [r for r in range(B) if len(ref_b[r]) < N]
            cur = torch.tensor([[ref_b[r][-1]] for r in act], dtype=torch.long)
            lg = pg.forward_batch(cur, [lens[r] for r in act], act, last_id_only=True)
            if isinstance(lg, tuple):
                lg = lg[0]
            for bi, r in enumerate(act):
                tok = int(lg[bi, -1].argmax().item())
                ref_b[r].append(tok)
                lens[r] += 1
        for r in range(B):
            assert row_tokens[r] == ref_b[r][:N], \
                f"batch row {r} mismatch\n{row_tokens[r]}\n{ref_b[r][:N]}"
        print(f"[eagle-mp] B=4 BATCH GREEDY EQUIVALENCE PASS ({N} tokens/row)")

        # ---- prompt-cache reuse: truncate to the prompt boundary, append a
        # suffix, continue -- must equal a from-scratch run on the full prompt.
        r = 0
        p = prompts[0].shape[1]
        suffix = torch.randint(2, G["vocab"], (1, 12))
        full = torch.cat([prompts[0], suffix], dim=1)
        pg.truncate_row(0, p)
        lg_s, st_s = pg.forward_row_states(0, suffix)
        drv_b2 = MTPMPBatchDriver(pg, adapter, window=3)
        drv_b2.begin_row(0, full, lg_s[:, -1:], st_s[:, -1:],
                         full_states=st_s, prefill_start=p)
        cont = []
        while len(cont) < 16:
            out = drv_b2.step_batch([0], {0: None}, None, {})
            cont.extend(out.get(0, []))
        cont = cont[:16]
        # from-scratch reference on row 1
        pg.mtp_set_seq_len_row(1, 0)
        drafter.reset_row(1)
        lg_f, st_f = pg.forward_row_states(1, full)
        ref_c = [int(lg_f[0, -1].argmax().item())]
        cur = lg_f[:, -1:].argmax(-1).cpu()
        for _ in range(15):
            lg2, _ = pg.forward_state_row(1, cur, last_id_only=True)
            cur = lg2.argmax(-1).cpu()
            ref_c.append(int(cur.item()))
        assert cont == ref_c, f"reuse continuation mismatch\n{cont}\n{ref_c}"
        print("[eagle-mp] TRUNCATE+APPEND REUSE PASS (16 tokens)")

        # ---- cross-row clone at the prompt boundary, then the same suffix
        pg.truncate_row(0, p)
        pg.clone_row(0, 2, p)
        lg_s2, st_s2 = pg.forward_row_states(2, suffix)
        drv_b3 = MTPMPBatchDriver(pg, adapter, window=3)
        drv_b3.begin_row(2, full, lg_s2[:, -1:], st_s2[:, -1:],
                         full_states=st_s2, prefill_start=p)
        cont2 = []
        while len(cont2) < 16:
            out = drv_b3.step_batch([2], {2: None}, None, {})
            cont2.extend(out.get(2, []))
        cont2 = cont2[:16]
        assert cont2 == ref_c, f"clone continuation mismatch\n{cont2}\n{ref_c}"
        print("[eagle-mp] CLONE RESTORE PASS (16 tokens)")

    pg.close()
    print("MP EAGLE ALL PASS")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "single"
    os.makedirs(WORK, exist_ok=True)
    if mode == "build":
        build()
    elif mode == "single":
        run_single()
    elif mode == "mp":
        run_mp()
    else:
        print(f"unknown mode {mode}")
        sys.exit(1)