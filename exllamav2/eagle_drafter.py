from __future__ import annotations
import os
import json
import torch
import torch.nn.functional as F

from exllamav2.stloader import STFile
from exllamav2.capture_gate import capture_gate
from exllamav2.ext import exllamav2_ext as ext_c, none_tensor

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from exllamav2.model import ExLlamaV2


# ---------------------------------------------------------------------------
# EAGLE drafter for Mistral Medium 3.5 (e.g. mistralai/Mistral-Medium-3.5-128B-EAGLE,
# the drafter for Behemoth-128B-v3). EXPERIMENTAL.
#
# Checkpoint format is Mistral-native (params.json + consolidated.safetensors,
# fp8_e4m3 weights with per-tensor qscale_weight):
#
#   eagle_linear            : 2H -> H fc, consumes cat([embed(tok), hidden])
#   layers.{0..L-1}         : standard Mistral decoder layers (GQA, NEOX yarn
#                             rope, SwiGLU, plain RMSNorm) -- L=2 on the 128B EAGLE
#   norm                    : final RMSNorm
#
# embed_tokens and lm_head are SHARED with the target (never in the checkpoint).
# Semantics verified against vLLM (mistral_eagle.py EagleMistralForCausalLM +
# v1/spec_decode/eagle.py EagleProposer):
#
#   * fc input order: cat([inputs_embeds, hidden_states]) -- embed FIRST.
#   * the conditioning hidden is the target's POST-final-norm state (the lm_head
#     input). The MP driver taps PRE-final-norm states, so the target's final
#     norm is applied here (EXL2_MTP_TARGET_NORM=0 disables, same as built-in MTP).
#   * EAGLE's shifted pairing: KV slot j is computed from (token_{j+1}, hidden_j)
#     with RoPE at position j. The token processed at a slot is always ONE AHEAD
#     of the hidden it is paired with. Autoregressive draft steps reuse the
#     drafter's own post-norm output as the next hidden (EAGLE recurrence).
#
# Because of the shift, the drafter keeps a per-row history of the target hiddens
# it has consumed (host pinned fp16 ring): commit/heal/append-prefill need the
# hidden ONE POSITION BEFORE the first token they process. The ring is indexed by
# hidden position; kv_lens stay in the driver's TOKEN convention (kv_len tokens
# committed == kv_len-1 pair slots filled).
#
# Rides the built-in-MTP MP protocol unchanged (BuiltinMTPMPAdapter ->
# MTPMPDriver / MTPMPBatchDriver): own per-row KV, batched verify, draft graphs,
# INT8 own-KV (EXL2_MTP_INT8_KV), INT8 weight-only GEMVs (EXL2_MTP_INT8_W),
# sparse draft head, TP head fanout (EXL2_MTP_TP), prompt-cache export/import.
# Verification always uses the target's full head -- drafting only affects the
# acceptance rate, never the emitted distribution.
# ---------------------------------------------------------------------------


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Plain RMSNorm (x * w, no +1 bias -- Mistral stores final weights). fp32
    reduction in the fused ext kernel (BUG 38 pattern)."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    y = torch.empty_like(x2)
    ext_c.rms_norm(x2, weight, y, eps)
    return y.view(shape)


_LAYER_DBG = os.environ.get("EXL2_EAGLE_LAYER_DEBUG", "0") != "0"
# Routing + TP-step localizer (EXL2_EAGLE_TP_DEBUG=1): prints which draft branch
# actually runs each round (TP / GRAPH / EAGER) + the gate states, throttled
# per-step fc/out numerics, and warmup/capture provenance. Diagnoses the
# "TP enabled but DRAFT_GRAPH flag changes acceptance" contradiction.
_TP_DBG = os.environ.get("EXL2_EAGLE_TP_DEBUG", "0") != "0"
_TP_DBG_N = 0


def _eagle_tp_allreduce(x, group):
    import torch.distributed as dist
    dist.all_reduce(x, op=dist.ReduceOp.SUM, group=group)
    return x


def _eagle_tp_embed(ids, emb_mod, group, dev):
    """Replicated draft embed rows with ZERO extra VRAM: reuse the target's
    existing vocab-sharded embedding (EXL2_TP_EMBED=1) -- each rank looks up its
    own [a,b) shard (out-of-range rows zeroed) and SUM-reduces on the dedicated
    draft_group. Each id belongs to exactly one rank, so the sum is the exact
    full fp16 row (one nonzero addend, no precision loss). Symmetric on every
    rank. If the embed is replicated (not sharded), the full table already exists
    on each rank -- direct lookup, no collective. Never loads a second full table
    (that 3 GB per-worker copy was the OOM)."""
    shard = getattr(emb_mod, "_tp_vocab_shard", None)
    w = emb_mod.get_weight()
    if shard is None:
        return F.embedding(ids, w)
    a, b = shard
    local = (ids - a).clamp(0, b - a - 1)
    in_range = ((ids >= a) & (ids < b)).unsqueeze(-1)
    part = F.embedding(local, w)
    part = part * in_range.to(part.dtype)
    return _eagle_tp_allreduce(part, group)


def _eagle_tp_head_shard_logits(model, out2):
    """This rank's vocab-shard draft logits -- the EXACT local math the target
    lm_head forward runs before its BROADCAST_VC allgather (INT8/INT4/q6 head
    matmul or fp16 dq matmul, + bias + prescale). Replicating head.forward's
    pre-gather path keeps TP draft logits bit-identical to the mtp_tp fanout
    (a manual reimplementation diverged before -- see _worker_draft_head)."""
    head = model.modules[model.head_layer_idx]
    if getattr(head, "_head_int8", False):
        hl = head.head_int8_matmul(out2)
    else:
        hl = torch.matmul(out2, head.get_weight_tensor_dq())
    if head.has_bias:
        hl = hl + head.get_bias_tensor()
    if head.prescale != 1:
        hl = hl * head.prescale
    return hl


def _eagle_tp_head_gather(hl, group, split, vocab, dev):
    """Allgather the per-rank vocab-shard logits over the dedicated draft_group
    into full (B, vocab). VC shards may be uneven (largest-remainder), so pad to
    the max width for the collective, then place each rank's real rows at its
    [a, b) vocab range (padding is interleaved -- a flat slice would be wrong)."""
    import torch.distributed as dist
    widths = [b - a for _, a, b in split]
    pad = max(widths)
    B = hl.shape[0]
    buf = torch.zeros(B, pad, dtype=hl.dtype, device=dev)
    buf[:, :hl.shape[1]] = hl
    gathered = [torch.empty_like(buf) for _ in widths]
    dist.all_gather(gathered, buf, group=group)
    full = torch.empty(B, vocab, dtype=hl.dtype, device=dev)
    for (r, a, b), g in zip(split, gathered):
        be = min(b, vocab)
        if a < be:
            full[:, a:be] = g[:, :be - a]
    return full


def _eagle_tp_fp16_attn(kv, l, q, kv_lens, page_size, npages, max_batch,
                        nkv_loc, hd, fi_prefill, dev):
    """Head-local fp16 own-KV decode (B rows, q_len=1). FI paged-PREFILL serves
    any GQA ratio (Mistral nq96/nkv8 -> local 24/2, ratio 12, unsupported by the
    fa2 DECODE group-size dispatch); same kernel as the 8c833e6 collapse fix."""
    kc = kv["k"][l]
    vc = kv["v"][l]
    kp = kc.view(max_batch * npages, page_size, nkv_loc, hd)
    vp = vc.view(max_batch * npages, page_size, nkv_loc, hd)
    B = q.shape[0]
    nq_loc = q.shape[1]
    indptr = [0]
    indices = []
    lpl = []
    for bi in range(B):
        ln = max(1, kv_lens[bi])
        pv = (ln + page_size - 1) // page_size
        base = bi * npages
        indices.extend(range(base, base + pv))
        indptr.append(indptr[-1] + pv)
        lpl.append(ln - (pv - 1) * page_size)
    fi_prefill.plan(
        qo_indptr=torch.arange(B + 1, dtype=torch.int32, device=dev),
        paged_kv_indptr=torch.tensor(indptr, dtype=torch.int32, device=dev),
        paged_kv_indices=torch.tensor(indices, dtype=torch.int32, device=dev),
        paged_kv_last_page_len=torch.tensor(lpl, dtype=torch.int32, device=dev),
        num_qo_heads=nq_loc, num_kv_heads=nkv_loc,
        head_dim_qk=hd, head_dim_vo=hd,
        page_size=page_size, causal=True, pos_encoding_mode="NONE",
        logits_soft_cap=None, sm_scale=hd ** -0.5,
        q_data_type=torch.half, kv_data_type=torch.half)
    return fi_prefill.run(q.view(B, nq_loc, hd), (kp, vp))


def eagle_tp_step(W, kv, C, tok, h, slots, group):
    """One TP-sharded EAGLE drafter step, run in NCCL lockstep on every rank.
    W: this rank's INT8 weight shards {_w8k keys}. kv: local own-KV buffers
    (nkv_loc heads). C: config dict (nq_loc, nkv_loc, hd, nkg, eps, norm weights,
    sin/cos, embed/head_fn/head_gather/fp16_attn closures, world, rank). tok (B,1)
    long, h (B,1,H) fp16 replicated residual, slots: per-row pair slots (len B).
    Returns (logits (B,1,V) full via head allgather, out (B,1,H) replicated
    post-norm hidden). Megatron layout: q/k/v/gate/up column-parallel,
    o/down/fc_in row-parallel + allreduce; own-KV head-local. The collective
    sequence (fc AR, per-layer o AR + down AR, head AG) MUST match on every rank."""
    from exllamav2.ext import exllamav2_ext as ext_c, none_tensor
    B = tok.shape[0]
    H = C["H"]
    nq_loc, nkv_loc, hd = C["nq_loc"], C["nkv_loc"], C["hd"]
    rank, world = C["rank"], C["world"]
    dev = h.device

    def lin(x2, key):
        e = W[key]
        grp = e[2] if len(e) > 2 else 128
        x2 = x2.contiguous()
        # Row-parallel keys (fc/o/w2) emit fp32 partials so the cross-rank allreduce
        # accumulates without per-partial fp16 rounding (matches the full GEMM's
        # fp32-accumulate-then-round-once; fp16 partials drift the EAGLE recurrence).
        # Column-parallel keys (q/k/v/w1/w3) are per-row exact -> fp16 is fine.
        if key in row_keys:
            if C["w_bits"] == 4:
                return ext_c.mtp_int4_gemm_f32(x2, e[0], e[1], grp)
            if C["w_bits"] == 6:
                return ext_c.mtp_q6_gemm_f32(x2, e[0], e[1], grp)
            return ext_c.mtp_int8_gemm_f32(x2, e[0], e[1], grp)
        if C["w_bits"] == 4:
            return ext_c.mtp_int4_gemm(x2, e[0], e[1], grp)
        if C["w_bits"] == 6:
            return ext_c.mtp_q6_gemm(x2, e[0], e[1], grp)
        return ext_c.mtp_int8_gemm(x2, e[0], e[1], grp)

    row_keys = {"fc"}
    for l in range(C["num_layers"]):
        row_keys.add(f"{l}.o")
        row_keys.add(f"{l}.w2")

    emb = C["embed"](tok)                                   # (B,1,H) replicated
    x_in = torch.cat([emb, h], dim=-1).reshape(B, 2 * H)    # row-parallel fc_in
    kw = (2 * H) // world
    x = lin(x_in[:, rank * kw:(rank + 1) * kw], "fc")       # (B,H) partial
    x = _eagle_tp_allreduce(x.float(), group).half().view(B, 1, H)
    if _TP_DBG:
        global _TP_DBG_N
        _TP_DBG_N += 1
        if _TP_DBG_N <= 8 or _TP_DBG_N % 200 == 0:
            _xf = x.detach().float()
            print(f"[eagle-tp-fc] n={_TP_DBG_N} rank={rank} slot={slots} "
                  f"rms={_xf.pow(2).mean().sqrt().item():.3f} "
                  f"absmax={_xf.abs().max().item():.1f}", flush=True)
    pos_t = torch.tensor(slots, dtype=torch.int32, device=dev)
    kv_lens = [s + 1 for s in slots]
    for l in range(C["num_layers"]):
        residual = x
        xn = _rms_norm(x, C["attn_norm"][l], C["eps"])
        q = lin(xn.reshape(B, H), f"{l}.q").view(B, 1, nq_loc, hd)
        k = lin(xn.reshape(B, H), f"{l}.k").view(B, 1, nkv_loc, hd)
        v = lin(xn.reshape(B, H), f"{l}.v").view(B, 1, nkv_loc, hd)
        ext_c.rope_(q, C["sin"], C["cos"], -1, nq_loc, hd, pos_t, True)
        ext_c.rope_(k, C["sin"], C["cos"], -1, nkv_loc, hd, pos_t, True)
        # local own-KV write + attention (head-local, GQA nkg unchanged)
        if C["int8_kv"]:
            from exllamav2.cache import kvq_quant_new, kvq_decode
            kvq_quant_new(k, v, kv["k8"][l], kv["v8"][l], kv["ks"][l], kv["vs"][l],
                          pos_t, B, 1, nkv_loc, hd, none_tensor)
            kv["kvl"][:B].copy_(pos_t + 1)
            ao = torch.empty(B, nq_loc, hd, device=dev, dtype=torch.half)
            kvq_decode(q.view(B, nq_loc, hd).contiguous(), kv["k8"][l], kv["v8"][l],
                       kv["ks"][l], kv["vs"][l], ao, kv["po"][:B], kv["pl"][:B],
                       kv["kvl"][:B], B, nq_loc, nkv_loc, C["splits"],
                       hd ** -0.5, hd, none_tensor)
        else:
            for bi in range(B):
                kv["k"][l][bi, slots[bi]] = k[bi, 0]
                kv["v"][l][bi, slots[bi]] = v[bi, 0]
            ao = C["fp16_attn"](l, q.view(B, nq_loc, hd), kv_lens)
        x = lin(ao.reshape(B, nq_loc * hd), f"{l}.o")       # (B,H) partial
        x = _eagle_tp_allreduce(x.float(), group).half().view(B, 1, H) + residual
        residual = x
        xn = _rms_norm(x, C["ffn_norm"][l], C["eps"])
        g = lin(xn.reshape(B, H), f"{l}.w1")
        u = lin(xn.reshape(B, H), f"{l}.w3")
        inter = F.silu(g) * u
        d = lin(inter, f"{l}.w2")                            # (B,H) partial
        x = _eagle_tp_allreduce(d.float(), group).half().view(B, 1, H) + residual
    out = _rms_norm(x, C["norm_w"], C["eps"])
    # vocab-parallel head: local shard GEMV (target head math) + draft_group AG
    hl = C["head_fn"](out.reshape(B, H))                   # (B, vocab_loc)
    full = C["head_gather"](hl)                            # (B, V)
    if _LAYER_DBG:
        xf = out.detach().float().reshape(-1, out.shape[-1])
        print(f"[eldbg] TP norm_out rms={xf.pow(2).mean().sqrt().item():.4f} "
              f"sum={xf.sum().item():.1f} absmax={xf.abs().max().item():.1f}", flush=True)
        print(f"[eldbg] TP logits max={full.float().max().item():.4f} "
              f"argmax={full.argmax(-1).flatten().tolist()}", flush=True)
    if _TP_DBG and (_TP_DBG_N <= 8 or _TP_DBG_N % 200 == 0):
        _lf = full.detach().float()[0]
        _tv, _ti = _lf.topk(3)
        _hf = out.detach().float()
        print(f"[eagle-tp-out] n={_TP_DBG_N} rank={rank} "
              f"h_rms={_hf.pow(2).mean().sqrt().item():.3f} "
              f"draft={int(full.argmax(-1).flatten()[0].item())} "
              f"top3={[(int(i), round(float(v), 2)) for v, i in zip(_tv, _ti)]}", flush=True)
    return full.view(B, 1, -1), out


def _eagle_tp_kv_snapshot(kv, slots, W, int8_kv):
    """Snapshot the provisional draft-KV region [slot, slot+W) per row before a
    TP draft window, so speculative stripes can be restored after (the eager TP
    loop otherwise leaves them in the head-local primary, leaking across rounds
    -- the same state bug isolated in the master eager batch path). Each rank
    snapshots its OWN slice; no collective. Returns an opaque restore handle."""
    keys = ("k8", "v8", "ks", "vs") if int8_kv else ("k", "v")
    depth = kv[keys[0]][0].shape[1]
    snap = []
    for l in range(len(kv[keys[0]])):
        rs = []
        for bi, s in enumerate(slots):
            a = max(0, s)
            b = min(depth, s + W)
            if b <= a:
                continue
            t = tuple(kv[k][l][bi, a:b].clone() if kv[k][l] is not None else None
                      for k in keys)
            rs.append((bi, a, b, t))
        snap.append(rs)
    return (keys, snap)


def _eagle_tp_kv_restore(kv, iso):
    if iso is None:
        return
    keys, snap = iso
    for l in range(len(kv[keys[0]])):
        for (bi, a, b, t) in snap[l]:
            for k, tt in zip(keys, t):
                if tt is not None:
                    kv[k][l][bi, a:b].copy_(tt)


class EagleMistralDrafter:

    def __init__(
        self,
        model: ExLlamaV2,
        draft_dir: str,
        device: int | str = 0,
        num_draft_tokens: int = 3,
        max_seq_len: int | None = None,
        max_batch: int = 1,
        sparse_head_columns: int = 0,
    ):
        self.model = model
        self.cfg = model.config
        self.draft_dir = draft_dir
        self.device = torch.device(device if isinstance(device, str) else f"cuda:{device}")
        self.num_draft_tokens = num_draft_tokens
        self.max_batch = max_batch
        self._row = 0
        self.kv_lens = [0] * max_batch
        self.hidden_size = self.cfg.hidden_size
        self.backbone_hidden_size = self.hidden_size
        self.nq = self.cfg.num_attention_heads
        self.nkv = self.cfg.num_key_value_heads
        self.hd = self.cfg.head_dim
        self.nkg = self.nq // self.nkv
        self.eps = self.cfg.norm_eps
        self.max_seq_len = max_seq_len or self.cfg.max_seq_len

        self._vram_trace = os.environ.get("EXL2_VRAM_TRACE", "1") != "0"
        self._vram_stage("init start (target loaded, drafter empty)")

        # INT8/INT4 weight mode loads + quantizes on CPU and moves only the quantized
        # result to the GPU. Holding the fp16 originals (6.1 GB) + embed (3.2 GB) on
        # GPU0 alongside the 128B target shard (~16.6 GB) OOMs before quantization can
        # drop them; the INT8 steady state is only ~5 GB (INT4 less).
        from exllamav2.weight_quant import resolve_weight_mode
        self._w_mode = resolve_weight_mode("EXL2_MTP_WEIGHTS", "EXL2_MTP_INT8_W")
        self._w_bits = 4 if self._w_mode == "int4" else 6 if self._w_mode == "q6" else 8
        self._int8_w = self._w_mode != "fp16"
        self._load_device = torch.device("cpu") if self._int8_w else self.device

        # ---- checkpoint geometry + cross-check vs the target. Two formats:
        #   EAGLE-1  Mistral-native: params.json + consolidated.safetensors.
        #   EAGLE-3  config.json + model.safetensors (e.g. NVIDIA LlamaForCausalLMEagle3).
        # EAGLE-3 here is the SINGLE-final-hidden variant (eagle3_layers_to_capture=[-1]):
        # the target pipes its final POST-norm hidden exactly like EAGLE-1, and the
        # drafter's fc (3H->H) consumes it repeated 3x. No multi-layer aux taps needed.
        self.eagle3 = False
        self.params = None
        self.draft_vocab_size = self.cfg.vocab_size
        self.d2t = None
        _e3 = None
        _e3_cfg_path = os.path.join(draft_dir, "config.json")
        if os.path.exists(_e3_cfg_path):
            with open(_e3_cfg_path, encoding="utf8") as f:
                _e3c = json.load(f)
            if "Eagle3" in (_e3c.get("architectures") or [""])[0] or "eagle_config" in _e3c:
                _e3 = _e3c
        if _e3 is not None:
            self.eagle3 = True
            self.e3_cfg = _e3
            assert _e3["hidden_size"] == self.hidden_size, "EAGLE-3 hidden != target"
            assert _e3["num_attention_heads"] == self.nq and \
                _e3["num_key_value_heads"] == self.nkv, "EAGLE-3 head counts != target"
            assert int(_e3.get("head_dim", self.hd)) == self.hd, "EAGLE-3 head_dim != target"
            assert _e3["vocab_size"] == self.cfg.vocab_size, "EAGLE-3 vocab != target"
            self.num_layers = int(_e3["num_hidden_layers"])
            self.intermediate = int(_e3["intermediate_size"])
            self.eps = float(_e3.get("rms_norm_eps", self.eps))
            self.draft_vocab_size = int(_e3.get("draft_vocab_size", self.cfg.vocab_size))
        else:
            with open(os.path.join(draft_dir, "params.json"), encoding="utf8") as f:
                self.params = json.load(f)
            p = self.params
            assert p["dim"] == self.hidden_size, "EAGLE dim != target hidden_size"
            assert p["n_heads"] == self.nq and p["n_kv_heads"] == self.nkv, \
                "EAGLE head counts != target"
            assert p["head_dim"] == self.hd, "EAGLE head_dim != target"
            assert p["vocab_size"] == self.cfg.vocab_size, "EAGLE vocab != target"
            self.num_layers = int(p["n_layers"])
            self.intermediate = int(p["hidden_dim"])
            self.eps = float(p.get("norm_eps", self.eps))
        # Hidden-history ring width: EAGLE-3 stores the target hidden REPEATED 3x (the
        # fc input) so _fc_in can dispatch target (3H -> fc) vs recurrence (H -> pass).
        self._hist_width = self.hidden_size * (3 if self.eagle3 else 1)

        # ---- weights (fp8 -> fp16 dequant at load; norms bf16 -> fp16)
        self.layers: list[dict] = []
        self._load_weights()
        self._vram_stage("layer weights fp16")

        # Target final norm: the driver pipes PRE-final-norm states; EAGLE consumes
        # POST-norm (vLLM feeds the lm_head input). Plain Mistral RMSNorm (no +1).
        self.target_norm_w = None

        def _key(nk):
            # norm_key/embed_key may be ABSOLUTE ("model.norm", the arch default)
            # or RELATIVE to lm_prefix ("norm", Qwen3.5); lm_head is top-level.
            # Try lm_prefix+nk then nk alone and pick the one in the checkpoint
            # map -- prepending lm_prefix to an absolute key yields the bogus
            # "model.model.norm.weight" (target_norm_w=None -> pre-norm hidden fed
            # to the head -> garbage drafts).
            cands = [self.cfg.arch.lm_prefix + nk + ".weight", nk + ".weight"]
            return next((k for k in cands if k in self.cfg.tensor_file_map), cands[0])

        nk = getattr(self.cfg.arch.lm, "norm_key", "model.norm")
        tn_key = _key(nk)
        fn = self.cfg.tensor_file_map.get(tn_key)
        if fn is not None:
            st = STFile.open(fn, keymap=self.cfg.arch.keymap)
            self.target_norm_w = st.get_tensor(tn_key, device=self.device).half()

        # ---- shared embed / head (same schemes as the built-in MTP drafter).
        # EAGLE-3 reuses the target embed but has its OWN draft lm_head (loaded in
        # _load_weights_eagle3 into _full_head) -- never the target head, no TP head.
        self._tp_head = os.environ.get("EXL2_MTP_TP", "0") != "0" and not self.eagle3
        self._pg = None
        self._full_embed = None
        if not self.eagle3:
            self._full_head = None
        emb_mod = self.model.modules[0]
        if getattr(emb_mod, "_tp_vocab_shard", None) is not None:
            key = _key(getattr(self.cfg.arch.lm, "embed_key", "embed_tokens"))
            fn = self.cfg.tensor_file_map.get(key)
            if fn is not None:
                st = STFile.open(fn, keymap=self.cfg.arch.keymap)
                self._full_embed = st.get_tensor(key, device=self._load_device).half()
        head = self.model.modules[self.model.head_layer_idx]
        if getattr(head, "_tp_vocab_parallel", False) and not self._tp_head and not self.eagle3:
            key = _key("lm_head")
            fn = self.cfg.tensor_file_map.get(key)
            if fn is not None:
                st = STFile.open(fn, keymap=self.cfg.arch.keymap)
                self._full_head = st.get_tensor(key, device=self._load_device).half()
        self._vram_stage("full embed/head copies")

        # ---- weight-only quant opt-ins (same env flags as the other drafters)
        #   EXL2_MTP_WEIGHTS / legacy EXL2_MTP_INT8_W -- weight-only INT8/INT4 GEMVs
        #                       (m <= 16) + W8A16 block-dequant prefill (m > 16);
        #                       fp16 layer originals DROPPED (the 128B target leaves
        #                       no GPU room for both).
        #   EXL2_MTP_INT8_KV -- INT8-primary own KV (no fp16 shadow), transient
        #                       fp16 prefill staging only.
        self._w_mode = resolve_weight_mode("EXL2_MTP_WEIGHTS", "EXL2_MTP_INT8_W")
        self._w_bits = 4 if self._w_mode == "int4" else 6 if self._w_mode == "q6" else 8
        self._int8_w = self._w_mode != "fp16"
        self._int8_kv = os.environ.get("EXL2_MTP_INT8_KV", "0") != "0"
        # Per-group INT8 KV along head_dim (EXL2_EAGLE_KV_GROUP, default 32). EAGLE's
        # fc_in amplifies activation outliers (h_rms~4.3 serving), so a single
        # per-(token,head) scale over 128 dims quantizes the bulk of each K/V row
        # coarsely -> attention saturation -> constant-token drafts (acc~0) at serving
        # depth. Per-group keeps each slice accurate (the same fix as the per-group
        # weights/head). 0 -> legacy per-(token,head). Requires hd % group == 0.
        self._kv_group = int(os.environ.get("EXL2_EAGLE_KV_GROUP", "32"))
        if self._kv_group <= 0 or self._kv_group >= self.hd or self.hd % self._kv_group:
            self._kv_group = 0
        self._kv_ng = self.hd // self._kv_group if self._kv_group else 1
        # Per-side own-KV precision: EXL2_EAGLE_KV sets both, EXL2_EAGLE_KV_K /
        # EXL2_EAGLE_KV_V override one side (fp16 / int8 / q6 / int4). The legacy
        # EXL2_MTP_INT8_KV=1 still means int8/int8 when nothing explicit is set.
        from exllamav2.cache import kv_resolve_modes
        # EAGLE own-KV defaults to FP16 (not the legacy INT8 fallback). The drafter
        # free-runs its recurrence over the WHOLE prompt's own-KV (1292+ slots);
        # INT8 per-group quantization error compounds through that recurrence and
        # the head logits collapse to low-confidence byte tokens (layer-debug
        # 2026-12-06: norm_out half-scale, logits top5 all 0-255). The own-KV is
        # only 2 layers (a few MB), so fp16 is cheap. EXL2_EAGLE_KV still overrides.
        self._kv_bits, _ = kv_resolve_modes("EXL2_EAGLE_KV", "EXL2_EAGLE_KV_SWA",
                                            False)
        self._int8_kv = self._kv_bits != (16, 16)
        # q6/int4 sides get their own per-group granularity (default 32); int8
        # keeps EXL2_EAGLE_KV_GROUP above. A fp16 side has no scales.
        _gq = int(os.environ.get("EXL2_EAGLE_KV_Q_GROUP", "32"))
        _stripe = max(1, self.hd // 32)
        if _gq <= 0 or _gq >= self.hd or self.hd % _gq or _gq % _stripe:
            _gq = 0
        self._kv_group_q = _gq
        self._kvg = [self._kv_group if b == 8 else (_gq if b in (4, 6) else 0)
                     for b in self._kv_bits]
        self._kvng = [self.hd // g if g else 1 for g in self._kvg]
        if self._int8_kv and self._kv_bits != (8, 8):
            _nm = {16: "fp16", 8: "int8", 6: "q6", 4: "int4"}
            print(f"[eagle] own KV K={_nm[self._kv_bits[0]]} "
                  f"V={_nm[self._kv_bits[1]]}", flush=True)
        self._w8 = {}
        self._embed8 = None
        self._embeds = None

        # ---- sparse draft head (opt-in; verification keeps the target full head).
        # EAGLE-3 drafts through its OWN lm_head (not the target's), so the target-head
        # sparse subset does not apply -- keep the full draft head.
        self.sparse = None
        if sparse_head_columns > 0 and not self.eagle3:
            from exllamav2.sparse_head import SparseHead, stats_key_for
            from exllamav2.weight_quant import resolve_sparse_weight_mode
            _smode = resolve_sparse_weight_mode(self._w_mode)
            _skey = stats_key_for(getattr(self.cfg, "model_dir", "model"), self.cfg.vocab_size)
            if self._tp_head:
                self.sparse = SparseHead(
                    None, sparse_head_columns, _skey, self.cfg.vocab_size,
                    self.device, int8=(_smode == "int8"), int4=(_smode == "int4"),
                    q6=(_smode == "q6"),
                    full_logits_fn=self._tp_full_logits, full_rows_fn=self._tp_full_rows)
            else:
                if self._full_head is None:
                    key = _key("lm_head")
                    fn = self.cfg.tensor_file_map.get(key)
                    if fn is not None:
                        st = STFile.open(fn, keymap=self.cfg.arch.keymap)
                        self._full_head = st.get_tensor(key, device=self.device).half()
                if self._full_head is not None:
                    self.sparse = SparseHead(
                        self._full_head, sparse_head_columns,
                        stats_key_for(getattr(self.cfg, "model_dir", "model"),
                                      self._full_head.shape[0]),
                        self.cfg.vocab_size, self.device, int8=(_smode == "int8"),
                        int4=(_smode == "int4"), q6=(_smode == "q6"),
                        # Probe through the serving head path: _full_head may stay
                        # on CPU (quant-load mode), so the raw x @ full.t() probe
                        # would be a GPUxCPU matmul.
                        full_logits_fn=self._head_logits)
                else:
                    print("[eagle] sparse_draft_head needs an fp16 lm_head in the "
                          "checkpoint; staying full head", flush=True)
        self._vram_stage("sparse head")

        if self._int8_w:
            self._quantize_weights()
        self._vram_stage("int8 weight copies")

        # ---- own K/V cache, PER LAYER. Depth rounded to whole 128-token pages
        # (FlashInfer paged view). Allocated outside InferenceMode (job threads
        # mutate in place).
        self.page_size = 128
        self.max_seq_len = ((self.max_seq_len + self.page_size - 1) // self.page_size) * self.page_size
        self.npages = self.max_seq_len // self.page_size
        with torch.inference_mode(False):
            self.k8 = []; self.v8 = []; self.ks = []; self.vs = []
            self.k_cache = []; self.v_cache = []
            self._i8_kvl = None
            self._i8_po = self._i8_pl = None
            self._i8_ver_bufs = {}
            self._pf_k = [None] * self.num_layers
            self._pf_v = [None] * self.num_layers
            if self._int8_kv:
                from exllamav2.cache import kv_storage_shape, kv_storage_dtype
                for _ in range(self.num_layers):
                    self.k8.append(torch.zeros(
                        kv_storage_shape(max_batch, self.max_seq_len, self.nkv, self.hd, self._kv_bits[0]),
                        dtype=kv_storage_dtype(self._kv_bits[0]), device=self.device))
                    self.v8.append(torch.zeros(
                        kv_storage_shape(max_batch, self.max_seq_len, self.nkv, self.hd, self._kv_bits[1]),
                        dtype=kv_storage_dtype(self._kv_bits[1]), device=self.device))
                    self.ks.append(torch.zeros((max_batch, self.max_seq_len, self.nkv, self._kvng[0]),
                                                 dtype=torch.half, device=self.device)
                                   if self._kv_bits[0] != 16 else None)
                    self.vs.append(torch.zeros((max_batch, self.max_seq_len, self.nkv, self._kvng[1]),
                                                 dtype=torch.half, device=self.device)
                                   if self._kv_bits[1] != 16 else None)
                self._i8_kvl = torch.zeros((max_batch,), dtype=torch.int32, device=self.device)
                splits = max(8, min(256, self.max_seq_len // 512))
                self._i8_splits = splits
                self._i8_po = torch.empty((max_batch, splits, self.nq, self.hd), dtype=torch.float32, device=self.device)
                self._i8_pl = torch.empty((max_batch, splits, self.nq, 2), dtype=torch.float32, device=self.device)
            else:
                for _ in range(self.num_layers):
                    self.k_cache.append(torch.zeros((max_batch, self.max_seq_len, self.nkv, self.hd), dtype=torch.half, device=self.device))
                    self.v_cache.append(torch.zeros((max_batch, self.max_seq_len, self.nkv, self.hd), dtype=torch.half, device=self.device))
        self._vram_stage("own KV (per layer)")

        # ---- target-hidden history ring (host pinned fp16). EAGLE's shifted
        # pairing needs hidden_{pos-1} when processing the token at pos; commit /
        # heal / append-prefill read it back by position. Lazy-allocated on first
        # prefill; indexed [row, hidden_position]. Entries stay valid after a
        # rewind (only kv_lens shrink), which is what makes truncate+append reuse
        # exact. export_row carries the two frontier hiddens (see import_row).
        self._hist = None
        self._last_tok = [None] * max_batch
        self._hist_valid_from = [0] * max_batch

        self._fi_decode = None
        self._fi_prefill = None

        # Whole-window draft CUDA graph (EXL2_MTP_DRAFT_GRAPH, default on like the
        # built-in drafter; capture failure falls back to the eager batched chain).
        # EAGLE-3 is graphable: the state buffer stays H-wide, the 3x target-hidden
        # repeat is applied INSIDE captured step 0, and the recurrence feeds back the
        # H-wide pre-norm hidden (see step_fn / _draft_window_graph).
        self._draft_graph_enabled = os.environ.get("EXL2_MTP_DRAFT_GRAPH", "1") != "0"
        self._draft_graphs = {}
        self._draft_graph_failed = set()

        self._build_rope()
        self._vram_stage("init done (rope built)")

    def _vram_stage(self, label):
        if getattr(self, "_vram_trace", False):
            a = torch.cuda.memory_allocated(self.device) / 1024 ** 2
            r = torch.cuda.memory_reserved(self.device) / 1024 ** 2
            print(f"[eagle][vram] {label}: alloc {a:.0f} MiB "
                  f"reserved {r:.0f} MiB", flush=True)

    # ------------------------------------------------------------------ load

    def _load_weights(self):
        if self.eagle3:
            self._load_weights_eagle3()
            return
        st = STFile.open(os.path.join(self.draft_dir, "consolidated.safetensors"))

        def deq(key: str) -> torch.Tensor:
            w = st.get_tensor(key + ".weight", device=self._load_device)
            if w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                s = st.get_tensor(key + ".qscale_weight", device=self._load_device).float()
                w = (w.to(torch.float32) * s).half()
            else:
                w = w.half()
            return w.contiguous()

        self.fc_w = deq("eagle_linear")
        self.norm_w = st.get_tensor("norm.weight", device=self._load_device).half()
        for i in range(self.num_layers):
            pre = f"layers.{i}"
            self.layers.append({
                "q": deq(f"{pre}.attention.wq"),
                "k": deq(f"{pre}.attention.wk"),
                "v": deq(f"{pre}.attention.wv"),
                "o": deq(f"{pre}.attention.wo"),
                "w1": deq(f"{pre}.feed_forward.w1"),
                "w2": deq(f"{pre}.feed_forward.w2"),
                "w3": deq(f"{pre}.feed_forward.w3"),
                "attention_norm": st.get_tensor(f"{pre}.attention_norm.weight", device=self._load_device).half(),
                "ffn_norm": st.get_tensor(f"{pre}.ffn_norm.weight", device=self._load_device).half(),
            })

    def _load_weights_eagle3(self):
        """EAGLE-3 — based on nvidia/Llama-3.3-70B-Instruct-Eagle3 (the NVIDIA TensorRT
        Model Optimizer EAGLE-3 head for Llama-3.3-70B-Instruct), validated for that base
        and its finetunes (e.g. L3.3-70B-Animus-V18.0). LlamaForCausalLMEagle3 / SafeAILab
        cnets format: a single model.safetensors with `fc`, `midlayer.*`, `norm`, `lm_head`.
        Weights are F32 (lm_head BF16) -> fp16. NO embed_tokens (the target's embed is
        reused) and the draft lm_head is the drafter's OWN (full vocab here, no d2t remap).
        Single-final-hidden variant: fc fuses the target's final post-norm hidden repeated
        3x; recurrence is on the drafter's pre-norm output (fc skipped)."""
        st = STFile.open(os.path.join(self.draft_dir, "model.safetensors"))

        def g(key: str) -> torch.Tensor:
            return st.get_tensor(key, device=self._load_device).half().contiguous()

        self.fc_w = g("fc.weight")
        self.norm_w = g("norm.weight")
        pre = "midlayer" if "midlayer.self_attn.q_proj.weight" in st.get_dict() else "layers.0"
        self.layers.append({
            "q": g(f"{pre}.self_attn.q_proj.weight"),
            "k": g(f"{pre}.self_attn.k_proj.weight"),
            "v": g(f"{pre}.self_attn.v_proj.weight"),
            "o": g(f"{pre}.self_attn.o_proj.weight"),
            "w1": g(f"{pre}.mlp.gate_proj.weight"),
            "w2": g(f"{pre}.mlp.down_proj.weight"),
            "w3": g(f"{pre}.mlp.up_proj.weight"),
            "input_norm": g(f"{pre}.input_layernorm.weight"),
            "hidden_norm": g(f"{pre}.hidden_norm.weight"),
            "ffn_norm": g(f"{pre}.post_attention_layernorm.weight"),
        })
        # Own draft head (full vocab for this checkpoint). Kept as _full_head so the
        # existing head / quant paths serve it; NOT the target's lm_head.
        self._full_head = g("lm_head.weight")
        # Optional draft->target vocab remap (absent when draft_vocab == target vocab).
        if "d2t" in st.get_dict():
            self.d2t = st.get_tensor("d2t", device=self.device).long()
        print(f"[eagle3] loaded {self.draft_dir}: fc {tuple(self.fc_w.shape)}, "
              f"draft_vocab={self.draft_vocab_size}, layers={self.num_layers}", flush=True)

    def _build_rope(self):
        from exllamav2 import rope
        # The drafter's rope is the TARGET's rope (yarn on Mistral Medium 3.5, llama3
        # on Llama-3.3). params.json carries the same yarn block; prefer the parsed
        # target config (bit-matched to transformers) and cross-check the factor.
        py = self.params.get("yarn") if self.params else None
        if py is not None and self.cfg.alt_rope_method == "yarn":
            assert float(py["factor"]) == float(self.cfg.yarn_rope_factor), \
                "EAGLE yarn factor != target config"
        if self.eagle3:
            _rt = float(self.e3_cfg.get("rope_theta", self.cfg.rotary_embedding_base))
            assert _rt == float(self.cfg.rotary_embedding_base), \
                "EAGLE-3 rope_theta != target"
        inv_freq, sf = rope.get_rope_params(self.device, self.cfg, self.cfg.rotary_embedding_base)
        t = torch.arange(self.max_seq_len, device=self.device, dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.sin = (emb.sin() * sf)[None, None, :, :].half()
        self.cos = (emb.cos() * sf)[None, None, :, :].half()

    # ------------------------------------------------------------- embeddings

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        # GPU-resident INT8 embed FIRST: it is CUDA-graph-capturable (all device
        # tensors). The host fp16 table below does ids.to("cpu"), which is illegal
        # under capture and aborts the whole-window draft graph -> eager fallback.
        if self._embed8 is not None:
            e = F.embedding(ids.to(self._embed8.device), self._embed8)
            s = self._embeds[ids.to(self._embeds.device)]
            return (e.float() * s.unsqueeze(-1)).half().to(self.device)
        if getattr(self, "_embed_fp16", None) is not None:
            return F.embedding(ids.to("cpu"), self._embed_fp16).to(self.device, non_blocking=True)
        if getattr(self, "_full_embed", None) is not None:
            return F.embedding(ids.to(self._full_embed.device), self._full_embed).to(self.device)
        emb_mod = self.model.modules[0]
        w = emb_mod.get_weight() if hasattr(emb_mod, "get_weight") else emb_mod.weight
        if isinstance(w, tuple):
            w = w[0]
        return F.embedding(ids.to(w.device), w).to(self.device)

    def _ensure_gpu_embed(self):
        """Lazily build the GPU-resident INT8 embed the whole-window draft graph needs.
        The host fp16 table (_embed_fp16) forces ids.to("cpu") in _embed, which is
        illegal under CUDA-graph capture and aborts the window -> permanent eager
        draft. Called only when a graph is actually captured, so graph-off / gated-off
        runs never pay the ~1.6 GB. Per-row INT8 (embed rows are not outlier-dominated
        like the attention weights); _embed prefers this GPU copy once present."""
        if self._embed8 is not None or getattr(self, "_embed_fp16", None) is None:
            return
        from exllamav2.mtp_drafter import Gemma4AssistantDrafter
        with torch.inference_mode(False):
            q8, qs = Gemma4AssistantDrafter._quant_rows(self._embed_fp16)
            self._embed8 = q8.to(self.device)
            self._embeds = qs.to(self.device)

    def _tp_full_logits(self, h: torch.Tensor) -> torch.Tensor:
        shp = h.shape
        return self._pg.draft_head_logits(h.reshape(-1, shp[-1])).view(*shp[:-1], -1).to(self.device)

    def _tp_full_rows(self, ids: torch.Tensor) -> torch.Tensor:
        return self._pg.draft_head_rows(ids).to(self.device)

    def _head_logits(self, h: torch.Tensor) -> torch.Tensor:
        if self._tp_head:
            return self._tp_full_logits(h)
        # INT8/INT4 mode: the quantized head entry lives on the drafter device even
        # when the fp16 original is HOST-resident (CPU quant-load mode keeps it off
        # GPU0 for the sparse rebuild) or was dropped entirely (no sparse head).
        # Resolve it FIRST: keying off _full_head.device moved the activations to
        # CPU and fed the CUDA GEMM a CPU tensor (CUDAGuardImpl crash, mtp_tp:false),
        # and the dropped-head case fell through to the vocab-SHARDED target head
        # module below (partial-vocab draft logits).
        if self._int8_w:
            e = self._w8k.get("head")
            if e is not None:
                return self._lin(h.to(e[0].device), None, key="head").to(self.device)
        if getattr(self, "_full_head", None) is not None:
            return self._lin(h.to(self._full_head.device), self._full_head, key="head").to(self.device)
        head = self.model.modules[self.model.head_layer_idx]
        if head.q_handle is not None:
            from exllamav2.compat import safe_move_tensor
            hh = safe_move_tensor(h, head.device())
            return head.forward(hh).to(self.device)
        if getattr(head, "_head_int8", False):
            from exllamav2.compat import safe_move_tensor
            hh = safe_move_tensor(h, head.device()).reshape(-1, h.shape[-1])
            return head.head_int8_matmul(hh).view(*h.shape[:-1], -1).to(self.device)
        w = head.linear.weight if head.linear is not None else head.get_weight()
        return F.linear(h.to(w.device), w).to(self.device)

    # -------------------------------------------------------------- INT8 / sparse

    def _quantize_weights(self):
        """Per-group symmetric INT8 (group 128) or INT4 (group 32) + fp16 scales
        for every drafter weight. Unlike the built-in MTP drafter, the fp16 layer
        originals are DROPPED: a 128B target leaves no GPU room for both copies.
        m <= 16 runs the weight-only kernel; prefill (m > 16) runs W8A16
        (block-dequant to fp16 + cuBLAS GEMM; draft-quality only -- verification
        always uses the target). A local fp16 full head (non-TP-head mode) is
        kept for the sparse rebuild; the TP-head mode never holds one.

        _w8k uses STABLE STRING keys: the fp16 originals are dropped, so neither
        id() nor a .cpu() rebind can serve as the lookup key."""
        from exllamav2.mtp_drafter import Gemma4AssistantDrafter
        self._w8k = {}
        # Per-group quant (group along the input dim). Per-OUTPUT-ROW quant was too
        # coarse for the drafter's outlier-dominated weight rows: the bulk of each row
        # quantized coarsely and the error was amplified by real activation magnitudes
        # (h_rms~4.3) into attention saturation -> collapsed hidden -> constant-token
        # drafts (acc~0). Per-group scales keep each slice accurate at quantized
        # storage (no fp16 VRAM). INT8: group 128; INT4: group 32 (the 4-bit range is
        # 16x coarser per step, so it needs tighter outlier slices). The GEMV kernel
        # + W8A16 dequant consume (N, K/group); INT4 entries carry their group as a
        # third element (packed uint8 (N, K/2)).
        self._w8_group = 128 if self._w_bits == 8 else 32

        def q(w):
            q8, qs = Gemma4AssistantDrafter._quant_rows(w)
            return q8.to(self.device), qs.to(self.device)

        def qg(w):
            # Per-group symmetric quant on the weight's device (CPU in quant load mode).
            grp = self._w8_group
            N, K = w.shape
            if self._w_bits == 4:
                from exllamav2.weight_quant import quantize_int4, int4_group_for
                g4 = int4_group_for(K)
                q4, sc = quantize_int4(w, g4)
                return q4.to(self.device), sc.to(self.device), g4
            if self._w_bits == 6:
                from exllamav2.weight_quant import quantize_q6, q6_group_for
                g6 = q6_group_for(K)
                if g6 == 0:
                    raise ValueError(f"q6 weight K={K} not a multiple of 4")
                q6, sc = quantize_q6(w, g6)
                return q6.to(self.device), sc.to(self.device), g6
            ng = K // grp
            q8 = torch.empty((N, K), dtype=torch.int8, device=w.device)
            sc = torch.empty((N, ng), dtype=torch.half, device=w.device)
            for i in range(0, N, 4096):
                blk = w[i:i + 4096].float().view(-1, ng, grp)
                s = blk.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
                q8[i:i + blk.shape[0]] = torch.round(blk / s).clamp_(-127, 127).to(torch.int8).view(-1, K)
                sc[i:i + blk.shape[0]] = s.squeeze(-1).half()
            return q8.to(self.device), sc.to(self.device)

        # CPU quantization of ~3B (weights) + 1.6B (head) params is elementwise /
        # reduction-bound; use 8-12 cores instead of torch's default single thread
        # (EXL2_EAGLE_QUANT_THREADS overrides). Restored after the quant block.
        _prev_threads = torch.get_num_threads()
        _qthreads = int(os.environ.get("EXL2_EAGLE_QUANT_THREADS", "0")) or min(12, os.cpu_count() or 8)
        torch.set_num_threads(_qthreads)
        with torch.inference_mode(False):
            # All drafter matrices per-group INT8 (see _w8_group above). Accuracy of
            # fp16 at INT8 VRAM — no fp16 originals kept (full-fp16 drafter OOMs GPU0).
            self._w8k["fc"] = qg(self.fc_w)
            for l in range(self.num_layers):
                for dst in ("q", "k", "v", "o", "w1", "w2", "w3"):
                    self._w8k[f"{l}.{dst}"] = qg(self.layers[l][dst])
            if getattr(self, "_full_head", None) is not None:
                self._w8k["head"] = qg(self._full_head)
            # INT8 embed copy: quantize on CPU (the full fp16 table never sits on
            # the GPU alongside the target), keep only INT8 on the drafter device.
            emb = self._full_embed
            if emb is None:
                emb_mod = self.model.modules[0]
                w = emb_mod.get_weight() if hasattr(emb_mod, "get_weight") else emb_mod.weight
                if isinstance(w, tuple):
                    w = w[0]
                emb = w.half().cpu()
            if emb is not None:
                # Exact fp16 HOST table for eager paths (tiny per-step H2D). The
                # whole-window draft graph needs a GPU-resident embed (the host table
                # forces ids.to("cpu"), illegal under capture); that GPU INT8 copy
                # (~1.6 GB) is built LAZILY by _ensure_gpu_embed() only when a graph is
                # actually captured, so graph-off / gated-off runs keep the 3263aba
                # VRAM saving and never pay for an embed they won't use.
                self._embed_fp16 = emb.half().cpu().pin_memory()
            # fp16 norms were loaded on CPU in INT8 mode -> move to the GPU.
            self.norm_w = self.norm_w.to(self.device)
            for L in self.layers:
                for nk in ("attention_norm", "ffn_norm", "input_norm", "hidden_norm"):
                    if nk in L and L[nk] is not None:
                        L[nk] = L[nk].to(self.device)
        torch.set_num_threads(_prev_threads)
        # Drop the fp16 originals (_lin resolves them through the per-group _w8k).
        self.fc_w = None
        for L in self.layers:
            for k in ("q", "k", "v", "o", "w1", "w2", "w3"):
                L[k] = None
        if getattr(self, "_full_embed", None) is not None:
            self._full_embed = None
        # The local fp16 full head is only needed for the non-TP sparse rebuild;
        # without a sparse head, drop it (INT8 head lives in _w8k["head"]).
        if self.sparse is None and getattr(self, "_full_head", None) is not None:
            self._full_head = None
        torch.cuda.empty_cache()
        print(f"[eagle] INT{self._w_bits} weight-only GEMVs + W8A16 prefill enabled "
              f"({len(self._w8k)} matrices, fp16 originals dropped)", flush=True)

    def _lin(self, x: torch.Tensor, w: torch.Tensor, key: str | None = None) -> torch.Tensor:
        """x @ w.t(). Quantized mode: weight-only INT8/INT4 kernel at m <= 16,
        W8A16 block-dequant GEMM above. `key` resolves the quantized weight in
        _w8k (the fp16 original `w` is None after the drop); without a key,
        id-based lookup serves kept tensors."""
        shp = x.shape
        m = x.numel() // shp[-1]
        if self._int8_w:
            e = self._w8k.get(key) if key is not None else \
                (self._w8.get(id(w)) if w is not None else None)
            if e is not None:
                x2 = x.reshape(-1, shp[-1])
                grp = e[2] if len(e) > 2 else self._w8_group
                if m <= 16:
                    if self._w_bits == 4:
                        return ext_c.mtp_int4_gemm(x2.contiguous(), e[0], e[1], grp).view(*shp[:-1], e[0].shape[0])
                    if self._w_bits == 6:
                        return ext_c.mtp_q6_gemm(x2.contiguous(), e[0], e[1], grp).view(*shp[:-1], e[0].shape[0])
                    return ext_c.mtp_int8_gemm(x2.contiguous(), e[0], e[1], grp).view(*shp[:-1], e[0].shape[0])
                return self._w8a16_mm(x2, e[0], e[1], grp, self._w_bits).view(*shp[:-1], e[0].shape[0])
        return F.linear(x, w)

    @staticmethod
    def _w8a16_mm(x: torch.Tensor, w8: torch.Tensor, ws: torch.Tensor, group: int,
                  bits: int = 8) -> torch.Tensor:
        """Weight-only INT8/INT4 GEMM with FP16 ACTIVATIONS for prefill-sized m.

        W8A8 (per-token symmetric INT8 activations) is catastrophically lossy for
        EAGLE's outlier activations: prefill KV cos fell to ~0.68 and compounded
        across layers -> garbage drafts (acc/round~0). The m<=16 GEMV keeps fp16
        activations and is exact; this extends that accuracy to prefill by
        block-dequantizing the INT8 weight to fp16 and running a cuBLAS fp16 GEMM.
        The transient is bounded to one row-block (no resident fp16 copy -- the
        128B target leaves no GPU room for it). int8->fp16 is exact for -127..127,
        so the only error vs fp16 originals is the weight quantization (~0.4%)."""
        m, k = x.shape
        n = w8.shape[0]
        out = torch.empty((m, n), dtype=torch.half, device=x.device)
        # K-bounded block (<=8 MiB of fp16 dequantized weight), not a fixed
        # 2048 rows: a wide-K weight (e.g. the DFlash fc) otherwise built a
        # >100 MiB dequant transient on top of the resident model. All three
        # formats go through weight_quant's bounded, group-view dequants --
        # the INT8 branch previously repeat_interleave-expanded the scales.
        blk = max(32, min(2048, (8 * 1024 * 1024) // max(1, k * 2)))
        for i in range(0, n, blk):
            j = min(i + blk, n)
            if bits == 4:
                from exllamav2.weight_quant import dequant_int4
                wb = dequant_int4(w8[i:j], ws[i:j], group)
            elif bits == 6:
                from exllamav2.weight_quant import dequant_q6
                wb = dequant_q6(w8[i:j], ws[i:j], group)
            else:
                from exllamav2.weight_quant import dequant_int8
                wb = dequant_int8(w8[i:j], ws[i:j], group)
            out[:, i:j] = x @ wb.t()
            del wb
        return out

    def _draft_logits(self, h: torch.Tensor) -> torch.Tensor:
        sp = self.sparse
        if sp is not None and sp.active:
            return sp.logits(h)
        return self._head_logits(h)

    def _argmax_draft(self, logits: torch.Tensor) -> torch.Tensor:
        tok = logits.argmax(dim=-1)
        sp = self.sparse
        if sp is not None and sp.active:
            tok = sp.map_ids(tok)
        # EAGLE-3 with a reduced draft vocab remaps draft ids -> target ids via d2t
        # (absent / identity when draft_vocab == target vocab, as for this checkpoint).
        if self.eagle3 and self.d2t is not None:
            tok = tok + self.d2t[tok]
        return tok

    def observe_tokens(self, ids: torch.Tensor):
        if self.sparse is not None:
            self.sparse.observe(ids)
            if self.sparse.warmed:
                self.refresh_sparse_head()

    def refresh_sparse_head(self):
        if self.sparse is not None and (self.sparse.rebuild() or self.sparse.warmed):
            self.sparse.warmed = False
            self._sparse_warmed = True
            self._draft_graphs.clear()

    # ------------------------------------------------------- hidden history ring

    def _ensure_hist(self):
        if self._hist is None:
            with torch.inference_mode(False):
                self._hist = torch.empty(
                    (self.max_batch, self.max_seq_len, self._hist_width),
                    dtype=torch.half, device="cpu", pin_memory=True)

    def _hist_store(self, row: int, start: int, h: torch.Tensor):
        """h (1, n, H) fp16 on device -> ring[row, start:start+n] (D2H, pinned)."""
        self._ensure_hist()
        n = h.shape[1]
        self._hist[row, start:start + n].copy_(h[0].to("cpu", non_blocking=True))

    def _hist_load(self, row: int, pos: int) -> torch.Tensor:
        """ring[row, pos] -> (1, 1, H) fp16 on device. Guards the import invariant:
        after import_row only positions >= valid_from are readable (restore is
        always prefix-matched, so live flows never read below it)."""
        assert self._hist is not None and pos >= self._hist_valid_from[row], \
            f"[eagle] hidden history at {pos} unavailable (row {row}, " \
            f"valid from {self._hist_valid_from[row]})"
        return self._hist[row, pos:pos + 1].unsqueeze(0).to(self.device, non_blocking=True)

    # -------------------------------------------------------------- attention

    def _i8_attn_decode_torch(self, l: int, q: torch.Tensor, kv_lens: list, row: int = None) -> torch.Tensor:
        """Dequantized-fp16 torch GQA decode attention (the verified reference).
        The group-12 (nq96/nkv8) INT8 decode kernel collapses the drafter output at
        serving KV depth -- drafts stuck at a constant common token (1032), acc~0 --
        while the seed/head/KV magnitudes are correct and offline low-position compute
        is exact. This bypasses that kernel for the draft decode."""
        B = q.shape[0]
        g = self.nq // self.nkv
        outs = []
        for bi in range(B):
            r = bi if row is None else row
            n = int(kv_lens[bi])
            k, v = self._own_kv_fp16(l, r, n)
            k = k.float()
            v = v.float()
            kk = k.repeat_interleave(g, dim=1)
            vv = v.repeat_interleave(g, dim=1)
            sc = torch.einsum("qd,sqd->qs", q[bi].float(), kk) * (self.hd ** -0.5)
            ao = torch.einsum("qs,sqd->qd", torch.softmax(sc, dim=-1), vv)
            outs.append(ao.half())
        return torch.stack(outs, dim=0)

    def _own_kv_fp16(self, l: int, r: int, n: int):
        """fp16 view of this row's own KV rows [0, n) -- used by the torch-reference
        attention and the diagnostic fingerprints. Works at any per-side precision:
        the kernel unpacks q6/int4, dequantizes int8 and copies a fp16 side."""
        if not self._int8_kv:
            return self.k_cache[l][r, :n], self.v_cache[l][r, :n]
        from exllamav2.cache import kvq_dequant
        tk = torch.empty(n, self.nkv, self.hd, dtype=torch.half, device=self.device)
        tv = torch.empty(n, self.nkv, self.hd, dtype=torch.half, device=self.device)
        if n > 0:
            kvq_dequant(self.k8[l][r], self.v8[l][r],
                        self.ks[l][r] if self.ks[l] is not None else None,
                        self.vs[l][r] if self.vs[l] is not None else None,
                        tk, tv, 0, n, self.nkv, self.hd)
        return tk, tv

    def _i8_attn_decode(self, l: int, q: torch.Tensor, kv_lens: list, row: int = None) -> torch.Tensor:
        B = q.shape[0]
        if os.environ.get("EXL2_EAGLE_TORCH_ATTN", "0") != "0":
            return self._i8_attn_decode_torch(l, q, kv_lens, row)
        from exllamav2.cache import kvq_decode
        if row is not None:
            k8, v8 = self.k8[l][row:row + 1], self.v8[l][row:row + 1]
            ks = self.ks[l][row:row + 1] if self.ks[l] is not None else None
            vs = self.vs[l][row:row + 1] if self.vs[l] is not None else None
        else:
            k8, v8, ks, vs = self.k8[l], self.v8[l], self.ks[l], self.vs[l]
        self._i8_kvl[:B].copy_(torch.tensor(kv_lens, dtype=torch.int32, device=self.device))
        o = torch.empty(B, self.nq, self.hd, device=self.device, dtype=torch.half)
        kvq_decode(q.contiguous(), k8, v8, ks, vs, o,
                   self._i8_po[:B], self._i8_pl[:B], self._i8_kvl[:B],
                   B, self.nq, self.nkv, self._i8_splits,
                   self.hd ** -0.5, self.hd, none_tensor)
        return o

    def _i8_attn_verify(self, l: int, q: torch.Tensor, kv_len: int, row: int) -> torch.Tensor:
        T = q.shape[1]
        hr = self.nq * T
        b = self._i8_ver_bufs.get((l, T))
        if b is None:
            with torch.inference_mode(False):
                b = (torch.empty(1, self._i8_splits, hr, self.hd, dtype=torch.float32, device=self.device),
                     torch.empty(1, self._i8_splits, hr, 2, dtype=torch.float32, device=self.device),
                     torch.empty(1, T, self.nq, self.hd, dtype=torch.half, device=self.device))
            self._i8_ver_bufs[(l, T)] = b
        po, pl, o = b
        kvl = torch.tensor([kv_len], dtype=torch.int32, device=self.device)
        from exllamav2.cache import kvq_attn
        kvq_attn(q.contiguous(), self.k8[l][row:row + 1], self.v8[l][row:row + 1],
                 self.ks[l][row:row + 1] if self.ks[l] is not None else None,
                 self.vs[l][row:row + 1] if self.vs[l] is not None else None,
                 o, po, pl, kvl, 1, T, self.nq, self.nkv, self._i8_splits,
                 self.hd ** -0.5, self.hd, none_tensor)
        return o

    def _pf_begin(self, needed: int):
        """Transient fp16 staging for INT8-primary prefill (FI paged-prefill reads
        fp16; the int8 verify partials explode at chunk q_len). Per layer; the
        committed prefix of the prefilling row is restored from INT8."""
        if not self._int8_kv:
            return
        depth = ((max(needed, self.page_size) + self.page_size - 1) // self.page_size) * self.page_size
        depth = min(depth, self.max_seq_len)
        with torch.inference_mode(False):
            for l in range(self.num_layers):
                if self._pf_k[l] is None or self._pf_k[l].shape[1] < depth:
                    self._pf_k[l] = torch.zeros((self.max_batch, depth, self.nkv, self.hd), dtype=torch.half, device=self.device)
                    self._pf_v[l] = torch.zeros((self.max_batch, depth, self.nkv, self.hd), dtype=torch.half, device=self.device)
                    r = self._row
                    n = min(self.kv_lens[r] - 1, depth)   # pair slots committed
                    if n > 0:
                        from exllamav2.cache import kvq_dequant
                        kvq_dequant(self.k8[l][r], self.v8[l][r],
                                    self.ks[l][r] if self.ks[l] is not None else None,
                                    self.vs[l][r] if self.vs[l] is not None else None,
                                    self._pf_k[l][r, :n], self._pf_v[l][r, :n],
                                    0, n, self.nkv, self.hd)
        torch.cuda.synchronize(self.device)

    def _pf_end(self):
        if not self._int8_kv:
            return
        self._pf_k = [None] * self.num_layers
        self._pf_v = [None] * self.num_layers
        torch.cuda.empty_cache()

    def _fi_wrappers(self):
        if self._fi_decode is None:
            import flashinfer
            from exllamav2 import attn_backend
            with torch.inference_mode(False):
                ws = attn_backend.FlashInferPaged._get_workspace(self.device)
                self._fi_decode = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", backend="fa2")
                self._fi_prefill = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend="fa2")

    def _attn_own_kv(self, l: int, q: torch.Tensor, kv_len: int) -> torch.Tensor:
        """q (1, T, nq, hd) fp16; causal attention over layer-l own KV [0, kv_len)."""
        from exllamav2 import attn_backend
        if not attn_backend.has_flashinfer or \
                os.environ.get("EXL2_EAGLE_TORCH_ATTN", "0") != "0":
            return self._attn_own_kv_torch(l, q, kv_len)
        self._fi_wrappers()
        B, T, _, _ = q.shape
        r = self._row
        kc = self._pf_k[l] if self._int8_kv else self.k_cache[l]
        vc = self._pf_v[l] if self._int8_kv else self.v_cache[l]
        kp = kc[r].view(-1, self.page_size, self.nkv, self.hd)
        vp = vc[r].view(-1, self.page_size, self.nkv, self.hd)
        pv = (kv_len + self.page_size - 1) // self.page_size
        indptr = torch.tensor([0, pv], dtype=torch.int32, device=self.device)
        indices = torch.arange(pv, dtype=torch.int32, device=self.device)
        lpl = torch.tensor([kv_len - (pv - 1) * self.page_size], dtype=torch.int32, device=self.device)
        if T == 1:
            # FI's fa2 paged DECODE dispatches GQA group sizes {1,2,3,4,6,8,16} only
            # (DISPATCH_GQA_GROUP_SIZE, decode.cuh); Mistral's nq96/nkv8 (ratio 12)
            # raises "Unsupported group_size: 12". Guard ONLY the decode -- the torch
            # fallback materializes an O(T*kv_len*hd) fp32 broadcast that OOMs on
            # prefill chunks, so T>1 must stay on FI paged-PREFILL below (prefill.cuh
            # has no group_size dispatch; it serves any GQA ratio).
            if self.nq % self.nkv or (self.nq // self.nkv) not in (1, 2, 3, 4, 6, 8, 16):
                return self._attn_own_kv_torch(l, q, kv_len)
            self._fi_decode.plan(
                indptr=indptr, indices=indices, last_page_len=lpl,
                num_qo_heads=self.nq, num_kv_heads=self.nkv, head_dim=self.hd,
                page_size=self.page_size, pos_encoding_mode="NONE",
                logits_soft_cap=None, sm_scale=self.hd ** -0.5,
                q_data_type=torch.half, kv_data_type=torch.half)
            return self._fi_decode.run(q.view(B, self.nq, self.hd), (kp, vp)).view(B, T, self.nq, self.hd)
        # T>1 prefill/commit: FI paged-prefill serves any GQA ratio (no decode-style
        # group_size dispatch). Never route this to the quadratic torch fallback.
        qo_indptr = torch.tensor([0, T], dtype=torch.int32, device=self.device)
        self._fi_prefill.plan(
            qo_indptr=qo_indptr,
            paged_kv_indptr=indptr, paged_kv_indices=indices, paged_kv_last_page_len=lpl,
            num_qo_heads=self.nq, num_kv_heads=self.nkv, head_dim_qk=self.hd,
            page_size=self.page_size, causal=True, pos_encoding_mode="NONE",
            logits_soft_cap=None, sm_scale=self.hd ** -0.5,
            q_data_type=torch.half, kv_data_type=torch.half)
        return self._fi_prefill.run(q.view(T, self.nq, self.hd), (kp, vp)).view(B, T, self.nq, self.hd)

    def _attn_own_kv_torch(self, l: int, q: torch.Tensor, kv_len: int, row: int | None = None) -> torch.Tensor:
        """No-FlashInfer fallback: causal GQA fp32 masked matmul (lower-right)."""
        r = self._row if row is None else row
        kc = self._pf_k[l] if self._int8_kv else self.k_cache[l]
        vc = self._pf_v[l] if self._int8_kv else self.v_cache[l]
        T = q.shape[1]
        nq, nkv, hd = self.nq, self.nkv, self.hd
        g = nq // nkv
        k = kc[r, :kv_len].permute(1, 0, 2).float()
        v = vc[r, :kv_len].permute(1, 0, 2).float()
        qg = q[0].view(T, nkv, g, hd).permute(1, 0, 2, 3).float()
        scores = torch.matmul(qg, k.transpose(-1, -2).unsqueeze(1)) * (hd ** -0.5)
        qi = torch.arange(T, device=q.device).view(T, 1) + (kv_len - T)
        ki = torch.arange(kv_len, device=q.device).view(1, kv_len)
        scores = scores.masked_fill((ki > qi).view(1, T, 1, kv_len), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, v.unsqueeze(1))
        out = out.permute(1, 0, 2, 3).reshape(1, T, nq, hd)
        return out.to(q.dtype)

    def _attn_own_kv_batch_decode(self, l: int, q: torch.Tensor, kv_lens: list) -> torch.Tensor:
        """Batched T=1 decode over all rows' layer-l pages."""
        B = q.shape[0]
        from exllamav2 import attn_backend
        # Same decode-only GQA guard as _attn_own_kv (FI fa2 decode group sizes
        # {1,2,3,4,6,8,16}). T=1 per-row torch fallback here is memory-safe (no
        # T-broadcast); prefill never routes through this batched-decode path.
        # EXL2_EAGLE_TORCH_ATTN=1 forces the torch reference (kernel-vs-torch A/B),
        # matching the int8 path -- read dynamically so it applies under hot-reload.
        if not attn_backend.has_flashinfer or \
                os.environ.get("EXL2_EAGLE_TORCH_ATTN", "0") != "0":
            outs = [self._attn_own_kv_torch(l, q[bi].view(1, 1, self.nq, self.hd),
                                            kv_lens[bi], row=bi)[0, 0]
                    for bi in range(B)]
            return torch.stack(outs, dim=0)
        self._fi_wrappers()
        if self.nq % self.nkv or (self.nq // self.nkv) not in (1, 2, 3, 4, 6, 8, 16):
            # GQA ratio unsupported by fa2 DECODE (e.g. Mistral 12): use paged
            # PREFILL at q_len=1 per row (prefill.cuh has no group-size dispatch).
            # Same kernel the draft graph uses; replaces the per-row torch outlier.
            kc = self._pf_k[l] if self._int8_kv else self.k_cache[l]
            vc = self._pf_v[l] if self._int8_kv else self.v_cache[l]
            kp = kc.view(self.max_batch * self.npages, self.page_size, self.nkv, self.hd)
            vp = vc.view(self.max_batch * self.npages, self.page_size, self.nkv, self.hd)
            indptr = [0]
            indices = []
            lpl = []
            for bi in range(B):
                ln = max(1, kv_lens[bi])
                pv = (ln + self.page_size - 1) // self.page_size
                base = bi * self.npages
                indices.extend(range(base, base + pv))
                indptr.append(indptr[-1] + pv)
                lpl.append(ln - (pv - 1) * self.page_size)
            self._fi_prefill.plan(
                qo_indptr=torch.arange(B + 1, dtype=torch.int32, device=self.device),
                paged_kv_indptr=torch.tensor(indptr, dtype=torch.int32, device=self.device),
                paged_kv_indices=torch.tensor(indices, dtype=torch.int32, device=self.device),
                paged_kv_last_page_len=torch.tensor(lpl, dtype=torch.int32, device=self.device),
                num_qo_heads=self.nq, num_kv_heads=self.nkv,
                head_dim_qk=self.hd, head_dim_vo=self.hd,
                page_size=self.page_size, causal=True, pos_encoding_mode="NONE",
                logits_soft_cap=None, sm_scale=self.hd ** -0.5,
                q_data_type=torch.half, kv_data_type=torch.half)
            return self._fi_prefill.run(q.view(B, self.nq, self.hd), (kp, vp))
        kc = self._pf_k[l] if self._int8_kv else self.k_cache[l]
        vc = self._pf_v[l] if self._int8_kv else self.v_cache[l]
        kp = kc.view(self.max_batch * self.npages, self.page_size, self.nkv, self.hd)
        vp = vc.view(self.max_batch * self.npages, self.page_size, self.nkv, self.hd)
        indptr = [0]
        indices = []
        lpl = []
        for bi in range(B):
            ln = max(1, kv_lens[bi])
            pv = (ln + self.page_size - 1) // self.page_size
            base = bi * self.npages
            indices.extend(range(base, base + pv))
            indptr.append(indptr[-1] + pv)
            lpl.append(ln - (pv - 1) * self.page_size)
        self._fi_decode.plan(
            indptr=torch.tensor(indptr, dtype=torch.int32, device=self.device),
            indices=torch.tensor(indices, dtype=torch.int32, device=self.device),
            last_page_len=torch.tensor(lpl, dtype=torch.int32, device=self.device),
            num_qo_heads=self.nq, num_kv_heads=self.nkv, head_dim=self.hd,
            page_size=self.page_size, pos_encoding_mode="NONE",
            logits_soft_cap=None, sm_scale=self.hd ** -0.5,
            q_data_type=torch.half, kv_data_type=torch.half)
        return self._fi_decode.run(q.view(B, self.nq, self.hd), (kp, vp))

    # -------------------------------------------------------------- layer fwd

    def _layer(self, l: int, x: torch.Tensor, slot: int) -> torch.Tensor:
        """One decoder layer over (1, T, H) [EAGLE-1] or (1, T, 2H) [EAGLE-3 midlayer],
        own KV at pair slots [slot, slot+T). RoPE at the slot positions (EAGLE shifted)."""
        B, T, _ = x.shape
        assert B == 1
        L = self.layers[l]
        self._ldbg(f"L{l}.in", x)
        if self.eagle3:
            # EAGLE-3 midlayer: x = cat([embed, fc_fused]) (2H). Norm each half
            # separately; the residual is the UN-normed fused hidden; q/k/v read 2H.
            emb, fused = x.split(self.hidden_size, dim=-1)
            residual = fused
            xn = torch.cat([_rms_norm(emb, L["input_norm"], self.eps),
                            _rms_norm(fused, L["hidden_norm"], self.eps)], dim=-1)
        else:
            residual = x
            xn = _rms_norm(x, L["attention_norm"], self.eps)
        q = self._lin(xn, L["q"], key=f"{l}.q").view(B, T, self.nq, self.hd)
        k = self._lin(xn, L["k"], key=f"{l}.k").view(B, T, self.nkv, self.hd)
        v = self._lin(xn, L["v"], key=f"{l}.v").view(B, T, self.nkv, self.hd)
        ext_c.rope_(q, self.sin, self.cos, slot, self.nq, self.hd, none_tensor, True)
        ext_c.rope_(k, self.sin, self.cos, slot, self.nkv, self.hd, none_tensor, True)
        r = self._row
        if self._int8_kv:
            from exllamav2.cache import kvq_quant_chunk
            kvq_quant_chunk(k[0], v[0], self.k8[l][r:r + 1], self.v8[l][r:r + 1],
                            self.ks[l][r:r + 1] if self.ks[l] is not None else None,
                            self.vs[l][r:r + 1] if self.vs[l] is not None else None,
                            slot, T, self.nkv, self.hd)
            if self._pf_k[l] is not None:
                self._pf_k[l][r, slot:slot + T] = k[0]
                self._pf_v[l][r, slot:slot + T] = v[0]
        else:
            self.k_cache[l][r, slot:slot + T] = k[0]
            self.v_cache[l][r, slot:slot + T] = v[0]
        kv_len = slot + T
        if T == 1 and self._int8_kv:
            ao = self._i8_attn_decode(l, q.view(B, self.nq, self.hd), [kv_len], row=r)
            ao = ao.view(B, T, self.nq, self.hd)
        elif self._int8_kv and self._pf_k[l] is None:
            ao = self._i8_attn_verify(l, q, kv_len, r)
        else:
            ao = self._attn_own_kv(l, q, kv_len)
        self._ldbg(f"L{l}.attn_out", ao)
        ao = ao.view(B, T, self.nq * self.hd)
        x = self._lin(ao, L["o"], key=f"{l}.o") + residual
        self._ldbg(f"L{l}.o_res", x)
        residual = x
        xn = _rms_norm(x, L["ffn_norm"], self.eps)
        g = self._lin(xn, L["w1"], key=f"{l}.w1")
        u = self._lin(xn, L["w3"], key=f"{l}.w3")
        inter = F.silu(g) * u
        self._ldbg(f"L{l}.inter", inter)
        d = self._lin(inter, L["w2"], key=f"{l}.w2")
        out = d + residual
        self._ldbg(f"L{l}.out", out)
        return out

    def _layer_batch_decode(self, l: int, x: torch.Tensor, slots: list) -> torch.Tensor:
        """Batched single-token layer: x (B,1,H) [EAGLE-1] / (B,1,2H) [EAGLE-3]."""
        B = x.shape[0]
        L = self.layers[l]
        self._ldbg(f"L{l}.in", x)
        if self.eagle3:
            emb, fused = x.split(self.hidden_size, dim=-1)
            residual = fused
            xn = torch.cat([_rms_norm(emb, L["input_norm"], self.eps),
                            _rms_norm(fused, L["hidden_norm"], self.eps)], dim=-1)
        else:
            residual = x
            xn = _rms_norm(x, L["attention_norm"], self.eps)
        self._ldbg(f"L{l}.attn_norm", xn)
        q = self._lin(xn, L["q"], key=f"{l}.q").view(B, 1, self.nq, self.hd)
        k = self._lin(xn, L["k"], key=f"{l}.k").view(B, 1, self.nkv, self.hd)
        v = self._lin(xn, L["v"], key=f"{l}.v").view(B, 1, self.nkv, self.hd)
        self._ldbg(f"L{l}.q", q)
        self._ldbg(f"L{l}.k", k)
        self._ldbg(f"L{l}.v", v)
        pos_t = torch.tensor(slots, dtype=torch.int32, device=self.device)
        ext_c.rope_(q, self.sin, self.cos, -1, self.nq, self.hd, pos_t, True)
        ext_c.rope_(k, self.sin, self.cos, -1, self.nkv, self.hd, pos_t, True)
        kv_lens = []
        for bi in range(B):
            s = slots[bi]
            if not self._int8_kv:
                self.k_cache[l][bi, s] = k[bi, 0]
                self.v_cache[l][bi, s] = v[bi, 0]
            kv_lens.append(s + 1)
        if self._int8_kv:
            from exllamav2.cache import kvq_quant_new
            kvq_quant_new(k, v, self.k8[l], self.v8[l], self.ks[l], self.vs[l],
                          pos_t, B, 1, self.nkv, self.hd, none_tensor)
            ao = self._i8_attn_decode(l, q.view(B, self.nq, self.hd), kv_lens)
        else:
            ao = self._attn_own_kv_batch_decode(l, q.view(B, self.nq, self.hd), kv_lens)
        self._ldbg(f"L{l}.attn_out", ao)
        ao = ao.view(B, 1, self.nq * self.hd)
        x = self._lin(ao, L["o"], key=f"{l}.o") + residual
        self._ldbg(f"L{l}.o_res", x)
        residual = x
        xn = _rms_norm(x, L["ffn_norm"], self.eps)
        self._ldbg(f"L{l}.ffn_norm", xn)
        g = self._lin(xn, L["w1"], key=f"{l}.w1")
        u = self._lin(xn, L["w3"], key=f"{l}.w3")
        self._ldbg(f"L{l}.gate", g)
        self._ldbg(f"L{l}.up", u)
        inter = F.silu(g) * u
        self._ldbg(f"L{l}.inter", inter)
        d = self._lin(inter, L["w2"], key=f"{l}.w2")
        self._ldbg(f"L{l}.down", d)
        out = d + residual
        self._ldbg(f"L{l}.out", out)
        return out

    def _norm_out(self, h: torch.Tensor) -> torch.Tensor:
        return _rms_norm(h, self.norm_w, self.eps)

    def _normed_target_h(self, h: torch.Tensor) -> torch.Tensor:
        """H-wide target final post-norm hidden (NO repeat). The draft graph fills its
        H-wide state buffer with this and applies the EAGLE-3 3x repeat inside captured
        step 0, so the recurrence buffer stays H-wide across all W steps."""
        if self.target_norm_w is not None and os.environ.get("EXL2_MTP_TARGET_NORM", "1") != "0":
            return _rms_norm(h, self.target_norm_w, self.eps).half()
        return h.half()

    def _target_hidden(self, h: torch.Tensor) -> torch.Tensor:
        hn = self._normed_target_h(h)
        if self.eagle3:
            # EAGLE-3 (single-final-hidden variant): the fc is 3H->H and consumes the
            # target's final POST-norm hidden repeated 3x. Mark it 3H so _fc_in applies
            # fc; the drafter's own recurrence hidden stays H (fc skipped).
            hn = hn.repeat(1, 1, 3)
        return hn

    # ---- per-stage localization debug (EXL2_EAGLE_LAYER_DEBUG=1). Prints rms /
    # sum / absmax + the top-3 outlier channels at EVERY drafter stage so the
    # exact point where the hidden explodes / saturates into the whitespace
    # attractor is visible. Gated; .float() reductions sync (debug only).
    def _ldbg(self, tag, x):
        if not _LAYER_DBG:
            return
        xf = x.detach().float().reshape(-1, x.shape[-1])
        ch = xf.abs().amax(0)
        tv, ti = ch.topk(min(3, ch.numel()))
        print(f"[eldbg] {tag} rms={xf.pow(2).mean().sqrt().item():.4f} "
              f"sum={xf.sum().item():.1f} absmax={xf.abs().max().item():.1f} "
              f"topch={[(int(i), round(float(v), 1)) for v, i in zip(tv, ti)]}", flush=True)

    def _ldbg_logits(self, tag, logits):
        if not _LAYER_DBG:
            return
        lf = logits.detach().float().reshape(-1, logits.shape[-1])
        tv, ti = lf.topk(5, dim=-1)
        print(f"[eldbg] {tag} top5={[(int(i), round(float(v), 2)) for v, i in zip(tv[0], ti[0])]}",
              flush=True)

    def _fc_in(self, tok: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        emb = self._embed(tok)
        self._ldbg("fc.emb", emb)
        self._ldbg("fc.h", h)
        if self.eagle3:
            # EAGLE-3: fc fuses the (3x-repeated) target hidden ALONE (3H->H); the
            # embed is concatenated AFTER fc and normed separately inside the midlayer.
            # Recurrence hidden is already H (the drafter's pre-norm output) -> no fc.
            if h.shape[-1] == 3 * self.hidden_size:
                fused = self._lin(h, self.fc_w, key="fc")
            else:
                fused = h
            self._ldbg("fc.out", fused)
            return torch.cat([emb, fused], dim=-1)
        out = self._lin(torch.cat([emb, h], dim=-1), self.fc_w, key="fc")
        self._ldbg("fc.out", out)
        return out

    def _step(self, tok: torch.Tensor, h: torch.Tensor, slot: int):
        """One drafter step at PAIR SLOT `slot` (EAGLE: token one ahead of the
        hidden). Returns (logits (1,1,V), next post-norm hidden (1,1,H))."""
        if _LAYER_DBG:
            print(f"[eldbg] === step slot={slot} tok={int(tok[0,0]) if torch.is_tensor(tok) else int(tok)} ===", flush=True)
        x = self._fc_in(tok, h)
        for l in range(self.num_layers):
            x = self._layer(l, x, slot)
        out = self._norm_out(x)
        self._ldbg("norm_out", out)
        logits = self._draft_logits(out)
        self._ldbg_logits("logits", logits)
        # EAGLE-3 recurrences on the PRE-norm hidden (x); EAGLE-1 on post-norm (out).
        return logits, (x if self.eagle3 else out)

    def _step_batch(self, tok: torch.Tensor, h: torch.Tensor, slots: list):
        if _LAYER_DBG:
            print(f"[eldbg] === step_batch slots={slots} tok={tok.flatten().tolist()} ===", flush=True)
        x = self._fc_in(tok, h)
        for l in range(self.num_layers):
            x = self._layer_batch_decode(l, x, slots)
        out = self._norm_out(x)
        self._ldbg("norm_out", out)
        logits = self._draft_logits(out)
        self._ldbg_logits("logits", logits)
        return logits, (x if self.eagle3 else out)

    # ---------------------------------------------------- streaming interface

    @property
    def kv_len(self):
        return self.kv_lens[self._row]

    @kv_len.setter
    def kv_len(self, value):
        self.kv_lens[self._row] = int(value)

    def reset(self):
        self.kv_len = 0
        self._last_tok[self._row] = None
        self._hist_valid_from[self._row] = 0

    @torch.inference_mode()
    def prefill(self, ids: torch.Tensor, target_states: torch.Tensor, start_pos: int = 0):
        """Draft-extend over tokens at absolute positions [start_pos, start_pos+T).
        EAGLE pairing: slot j consumes (token_{j+1}, hidden_j). A fresh prefill
        fills slots 0..T-2 (token 0 has no preceding hidden -- vLLM drops it too);
        an append prefill (start_pos>0) also fills slot start_pos-1 from the ring's
        hidden_{start_pos-1}. The ring keeps hidden_{start_pos+T-1} for the next
        operation. kv_len lands at start_pos+T (TOKEN convention)."""
        if start_pos == 0:
            self.reset()
        else:
            self.kv_len = min(self.kv_len, start_pos)
        T = ids.shape[1]
        if T == 0:
            return
        r = self._row
        if os.environ.get("EXL2_EAGLE_DEBUG_TOKENS", "0") != "0":
            _ts = target_states.float()
            _hn = self._target_hidden(target_states.to(self.device)).float()
            print(f"[eagle-prefill-dbg] row={r} start={start_pos} T={T} "
                  f"states_rms={_ts.pow(2).mean().sqrt().item():.4f} "
                  f"states_sum={_ts.sum().item():.3f} "
                  f"normed_rms={_hn.pow(2).mean().sqrt().item():.4f} "
                  f"last_normed_rms={_hn[:, -1:].pow(2).mean().sqrt().item():.4f}",
                  flush=True)
        h_all = self._target_hidden(target_states.to(self.device))
        self._ensure_hist()
        # Pair hiddens: [ring[start_pos-1]] + h_all[0:T-1] (append), or h_all[0:T-1]
        # (fresh). Pair tokens: ids[0:T] (append) / ids[1:T] (fresh).
        if start_pos > 0:
            h_prev = self._hist_load(r, start_pos - 1)
            h_pairs = torch.cat([h_prev, h_all[:, :T - 1]], dim=1) if T > 1 else h_prev
            toks = ids
            slot0 = start_pos - 1
        else:
            h_pairs = h_all[:, :T - 1]
            toks = ids[:, 1:]
            slot0 = 0
        n_pairs = toks.shape[1]
        self._pf_begin(slot0 + n_pairs)
        chunk = 1024
        for s in range(0, n_pairs, chunk):
            e = min(s + chunk, n_pairs)
            x = self._fc_in(toks[:, s:e].to(self.device), h_pairs[:, s:e])
            for l in range(self.num_layers):
                x = self._layer(l, x, slot0 + s)
            self._hist_store(r, slot0 + s, h_pairs[:, s:e])
        self._pf_end()
        # Mirror the freshly prefilled own-KV into the TP head-local slices.
        self._tp_sync_kv(r, slot0, n_pairs)
        # Frontier hidden (of the LAST token) for the next slot / commit / heal.
        self._hist_store(r, start_pos + T - 1, h_all[:, T - 1:T])
        self.kv_len = start_pos + T
        self._last_tok[r] = int(ids[0, -1])
        self._hist_valid_from[r] = min(self._hist_valid_from[r], start_pos)
        if os.environ.get("EXL2_EAGLE_DEBUG_TOKENS", "0") != "0":
            _n = min(self.kv_len, self.max_seq_len)
            _kvr = []
            for _l in range(self.num_layers):
                _kk = self._own_kv_fp16(_l, r, _n)[0].float()
                _kvr.append(round(_kk.pow(2).mean().sqrt().item(), 4))
            print(f"[eagle-prefill-dbg] row={r} own-KV rms per layer={_kvr} kv_len={self.kv_len}",
                  flush=True)

    def gather_target(self, cache):
        pass

    def _heal_refill(self, row: int, pos: int):
        """The batch heal trims the row to pos-1 tokens but never re-commits the
        drafter (no commit_bonus in begin_row). Restore the dropped frontier pair
        slot pos-2 = (token_{pos-1}, hidden_{pos-2}) from the ring + last_tok."""
        if self.kv_lens[row] == pos - 1 and pos >= 2 \
                and self._last_tok[row] is not None \
                and self._hist is not None and pos - 2 >= self._hist_valid_from[row]:
            saved_row = self._row
            self._row = row
            tok = torch.tensor([[self._last_tok[row]]], dtype=torch.long, device=self.device)
            h = self._hist_load(row, pos - 2)
            x = self._fc_in(tok, h)
            for l in range(self.num_layers):
                x = self._layer(l, x, pos - 2)
            self._tp_sync_kv(row, pos - 2, 1)
            self.kv_lens[row] = pos
            self._row = saved_row

    @torch.inference_mode()
    def draft_window(self, base_tok: torch.Tensor, base_state: torch.Tensor, pos: int, num_tokens: int):
        """Greedy draft of `num_tokens` from frontier `pos`. Mode-B contract:
        base_tok is the UNCOMMITTED bonus at pos, base_state the hidden at pos-1.
        EAGLE processes the bonus at PAIR SLOT pos-1 (RoPE pos-1), each step
        processes its input one slot ahead of the paired hidden. Provisional KV
        is rewound to the frontier afterwards."""
        if getattr(self, "_tp_enabled", False) and not self._tp_lora_head_active():
            return self.draft_window_tp(base_tok, base_state, [pos], num_tokens), None
        self._heal_refill(self._row, pos)
        kv_save = self.kv_len
        tok = base_tok.to(self.device)
        h = self._target_hidden(base_state.to(self.device))
        if os.environ.get("EXL2_EAGLE_HEAD_CHECK", "0") != "0" and not self.eagle3 \
                and not getattr(self, "_head_checked", False):
            self._head_checked = True
            lg = self._head_logits(h)
            am = int(lg.argmax(-1).item())
            tk = lg.topk(5, dim=-1).indices.flatten().tolist()
            nm = self.model.modules[self.model.head_layer_idx - 1]
            nw = getattr(nm, "weight", None)
            tn = self.target_norm_w
            cmp = "None"
            if nw is not None and tn is not None:
                cmp = f"{F.cosine_similarity(tn.float().flatten(), nw.float().flatten(), dim=0).item():.5f}"
            print(f"[head-check] norm_mod={type(nm).__name__} tnw_vs_mod={cmp} "
                  f"tnw_none={tn is None} h_rms={h.float().pow(2).mean().sqrt().item():.4f} "
                  f"bs_rms={base_state.float().pow(2).mean().sqrt().item():.4f} "
                  f"argmax={am} bonus={int(base_tok[0, 0])} match={am == int(base_tok[0, 0])}",
                  flush=True)
        drafts = []
        sp = self.sparse
        probe = sp is not None and sp.should_probe()
        # Scalar B=1 rides the SAME whole-window graph as the batch path (keyed B=1).
        # The gate previously lived only in draft_window_batch, so the scalar driver
        # ran eager forever. Under TP the graph needs the master-local sparse subset
        # GEMV (the full-head fanout's .cpu()+pipe per step is not capturable);
        # sparse-inactive / probe windows stay eager, exactly like the batch path.
        _sparse_local = sp is not None and sp.active
        if self._draft_graph_enabled and (not self._tp_head or _sparse_local) and not probe \
                and num_tokens == self.num_draft_tokens:
            g = self._draft_window_graph(base_tok, base_state, [pos], 1)
            if g is not None:
                self.kv_len = kv_save
                return g, None
        slot = pos - 1
        _dbg = os.environ.get("EXL2_EAGLE_HEAD_CHECK", "0") != "0"
        for i in range(num_tokens):
            logits, h = self._step(tok, h, slot)
            if _dbg:
                _hr = h.float().pow(2).mean().sqrt().item()
                _lf = logits.float()
                print(f"[draft-step] i={i} slot={slot} tok={int(_lf.argmax(-1).item())} "
                      f"h_rms={_hr:.4f} logit_max={float(_lf.max().item()):.3f} "
                      f"in_tok={int(tok[0,0]) if torch.is_tensor(tok) else int(tok)}",
                      flush=True)
            if i == 0 and probe:
                sp.probe(h)
            tok = self._argmax_draft(logits)
            drafts.append(tok)
            slot += 1
        self.kv_len = kv_save
        return torch.cat(drafts, dim=-1), None

    @torch.inference_mode()
    def commit(self, ids: torch.Tensor, target_states: torch.Tensor, pos: int):
        """Advance own KV over committed tokens at [pos, pos+n). EAGLE pairs:
        slot pos-1+k = (ids[k], hidden_{pos-1+k}); the first hidden comes from the
        ring (it is the previous round's base_state), the rest are states[:-1].
        The ring keeps states[-1] as the next frontier hidden."""
        n = ids.shape[1]
        if n == 0:
            return
        r = self._row
        h_all = self._target_hidden(target_states.to(self.device))
        h_prev = self._hist_load(r, pos - 1)
        h_pairs = torch.cat([h_prev, h_all[:, :n - 1]], dim=1) if n > 1 else h_prev
        x = self._fc_in(ids.to(self.device), h_pairs)
        for l in range(self.num_layers):
            x = self._layer(l, x, pos - 1)
        self._hist_store(r, pos - 1, h_pairs)
        self._hist_store(r, pos + n - 1, h_all[:, n - 1:n])
        self._tp_sync_kv(r, pos - 1, n)
        self.kv_len = max(self.kv_len, pos + n)
        self._last_tok[r] = int(ids[0, -1])

    @torch.inference_mode()
    def commit_bonus(self, tok: torch.Tensor, state: torch.Tensor, pos: int):
        """Heal re-commit of the token at pos: idempotent rewrite of pair slot
        pos-1 = (tok, hidden_{pos-1} from the ring); the fresh state becomes the
        frontier hidden at pos."""
        r = self._row
        h_prev = self._hist_load(r, pos - 1)
        x = self._fc_in(tok.to(self.device), h_prev)
        for l in range(self.num_layers):
            x = self._layer(l, x, pos - 1)
        self._hist_store(r, pos, self._target_hidden(state.to(self.device)))
        self._tp_sync_kv(r, pos - 1, 1)
        self.kv_len = max(self.kv_len, pos + 1)
        self._last_tok[r] = int(tok[0, -1])

    def rewind(self, pos: int):
        self.kv_len = min(self.kv_len, pos)

    # ---------------------------------------------------- multi-batch interface

    def gather_target_batch(self, rows):
        pass

    def prefill_row(self, row: int, ids: torch.Tensor, target_states: torch.Tensor,
                    start_pos: int = 0):
        self._row = row
        self.prefill(ids, target_states, start_pos)

    def reset_row(self, row: int):
        self.kv_lens[row] = 0
        self._last_tok[row] = None
        self._hist_valid_from[row] = 0

    @torch.inference_mode()
    def draft_window_batch(self, base_tok: torch.Tensor, base_state: torch.Tensor,
                           pos: list, num_tokens: int):
        B = base_tok.shape[0]
        if _TP_DBG:
            _tp = getattr(self, "_tp_enabled", False) and not self._tp_lora_head_active()
            _sp = self.sparse is not None and self.sparse.active
            _gr = (self._draft_graph_enabled and (not self._tp_head or _sp)
                   and num_tokens == self.num_draft_tokens)
            _br = "TP" if _tp else ("GRAPH" if _gr else "EAGER")
            print(f"[eagle-route] branch={_br} B={B} tp={int(_tp)} "
                  f"graph_en={int(self._draft_graph_enabled)} cached={int(B in self._draft_graphs)} "
                  f"sparse={int(_sp)} tp_head={int(self._tp_head)} ntok={num_tokens} pos={pos}", flush=True)
        if getattr(self, "_tp_enabled", False) and not self._tp_lora_head_active():
            return self.draft_window_tp(base_tok, base_state, pos, num_tokens)
        for bi in range(B):
            self._heal_refill(bi, pos[bi])
        kv_save = list(self.kv_lens[:B])
        # DEBUG isolation: route through the verified scalar draft path per row
        # (EXL2_EAGLE_SCALAR_DRAFT=1) to separate batch-compute bugs from states/head.
        if os.environ.get("EXL2_EAGLE_SCALAR_DRAFT", "0") != "0":
            out = []
            for bi in range(B):
                self._row = bi
                d, _ = self.draft_window(base_tok[bi:bi + 1], base_state[bi:bi + 1],
                                         pos[bi], num_tokens)
                out.append(d)
            self.kv_lens[:B] = kv_save
            return torch.cat(out, dim=0).cpu()
        sp = self.sparse
        probe = sp is not None and sp.should_probe()
        # The TP-head fanout (draft_head_logits) does a .cpu() copy + pipe send per
        # step, which is not CUDA-graph-capturable. BUT when the sparse head is ACTIVE
        # the draft logits are a master-local subset GEMV (no fanout/collective), so the
        # window IS capturable under mtp_tp. Allow the graph in that case; the sparse_sig
        # guard in _draft_window_graph recaptures on subset swap/disable, and probe
        # windows (full-head fanout) stay eager. Sparse-inactive under TP stays eager.
        _sparse_local = sp is not None and sp.active
        if self._draft_graph_enabled and (not self._tp_head or _sparse_local) and not probe \
                and num_tokens == self.num_draft_tokens:
            g = self._draft_window_graph(base_tok, base_state, pos, B)
            if g is not None:
                self.kv_lens[:B] = kv_save
                return g
        tok = base_tok.to(self.device)
        h = self._target_hidden(base_state.to(self.device))
        # Real-round seed probe (the scalar head-check fires once on warmup only).
        # head(hidden_{pos-1}) must predict the bonus at pos; match=False on a live
        # round means the base_state arriving from the TP target is wrong.
        if os.environ.get("EXL2_EAGLE_HEAD_CHECK", "0") != "0" and not self.eagle3:
            self._hc_n = getattr(self, "_hc_n", 0) + 1
            if self._hc_n == 2 or self._hc_n % 50 == 0:
                lg = self._head_logits(h[0:1])
                am = int(lg.argmax(-1).item())
                bt = int(base_tok[0, 0])
                print(f"[head-check-batch] n={self._hc_n} pos={pos[0]} kv_len={self.kv_lens[0]} "
                      f"h_rms={h[0].float().pow(2).mean().sqrt().item():.4f} "
                      f"bs_rms={base_state[0].float().pow(2).mean().sqrt().item():.4f} "
                      f"argmax={am} bonus={bt} match={am == bt}", flush=True)
        slots = [p - 1 for p in pos]
        # Isolate the provisional draft KV exactly like the captured graph does
        # around its warmup: the W draft steps write speculative K/V at slots
        # [pos-1 .. pos+W-2] that are NOT committed. The graph snapshots/restores
        # its touched KV region; the eager loop historically left the speculative
        # stripes in the primary, so a later round whose accepted frontier lands
        # below a stale speculative slot attends garbage (round-1 matches the
        # graph, then eager acceptance decays round over round). Snapshot the
        # touched region per row and restore it after the window so speculative
        # KV never leaks across rounds.
        _kv_iso = None
        if self._int8_kv:
            _lo = [max(0, p - 1) for p in pos]
            _hi = [min(self.max_seq_len, p - 1 + num_tokens) for p in pos]
            _kv_iso = []
            for l in range(self.num_layers):
                row_snap = []
                for bi in range(B):
                    a, b = _lo[bi], _hi[bi]
                    row_snap.append((
                        self.k8[l][bi, a:b].clone(),
                        self.v8[l][bi, a:b].clone(),
                        self.ks[l][bi, a:b].clone() if self.ks[l] is not None else None,
                        self.vs[l][bi, a:b].clone() if self.vs[l] is not None else None))
                _kv_iso.append(row_snap)
        drafts = []
        _dbg_lg0 = None
        for i in range(num_tokens):
            logits, h = self._step_batch(tok, h, slots)
            if i == 0:
                _dbg_lg0 = logits
            if i == 0 and probe:
                sp.probe(h)
            tok = self._argmax_draft(logits)
            drafts.append(tok)
            slots = [s + 1 for s in slots]
        if _kv_iso is not None:
            for l in range(self.num_layers):
                for bi in range(B):
                    a, b = _lo[bi], _hi[bi]
                    sk, sv, sks, svs = _kv_iso[l][bi]
                    self.k8[l][bi, a:b].copy_(sk)
                    self.v8[l][bi, a:b].copy_(sv)
                    if sks is not None:
                        self.ks[l][bi, a:b].copy_(sks)
                    if svs is not None:
                        self.vs[l][bi, a:b].copy_(svs)
        if os.environ.get("EXL2_EAGLE_HEAD_CHECK", "0") != "0":
            _n = getattr(self, "_hc_n", 0)
            if _n == 2 or _n % 50 == 0:
                d0 = torch.cat(drafts, dim=-1)[0].tolist()
                tk = _dbg_lg0[0].float().topk(5, dim=-1).indices.tolist()
                kvr = "na"
                if self._int8_kv:
                    _kn = min(self.kv_lens[0], self.max_seq_len)
                    _kk = self._own_kv_fp16(0, 0, _kn)[0].float()
                    kvr = f"{_kk.pow(2).mean().sqrt().item():.4f}"
                print(f"[draft-dump] n={_n} drafts={d0} top5={tk} kv0_rms={kvr}",
                      flush=True)
        self.kv_lens[:B] = kv_save
        return torch.cat(drafts, dim=-1).cpu()

    def commit_batch(self, rows: list, ids_list: list, states_list: list, pos_list: list):
        for bi, r in enumerate(rows):
            self._row = bi
            self.commit(ids_list[bi], states_list[bi], pos_list[bi])

    def rewind_batch(self, rows: list, pos_list: list):
        for bi, r in enumerate(rows):
            self.kv_lens[bi] = min(self.kv_lens[bi], pos_list[bi])

    def rewind_row(self, row: int, n: int):
        self.kv_lens[row] = min(self.kv_lens[row], n)

    def verify_warmup(self, pg):
        """Load-time verification (EXL2_EAGLE_VERIFY=1): distinguish an EAGLE
        IMPLEMENTATION fault from FINETUNE incompatibility, on the loaded server.

        Runs a fixed prompt through the serving prefill extraction and checks:
          (1) implementation -- drafter.head(target_norm(row_states)) reproduces
              the target's own logits (cosine ~1 / argmax match). This is
              finetune-INDEPENDENT: it only verifies the state plumbing + norm +
              head are correct, whatever the target's weights are.
          (2) finetune compatibility -- drafter drafts vs the target's OWN greedy
              continuation. High match = the drafter predicts this target; zero
              match with (1) passing = the drafter was trained on a different
              target (e.g. base model vs a finetune).
        Uses fixed token ids (no tokenizer / natural text needed). Non-fatal."""
        import torch.nn.functional as F
        r = 0
        n = 48
        ids = torch.arange(2, 2 + n, dtype=torch.long).unsqueeze(0)
        pg.mtp_set_seq_len_row(r, 0)
        self.reset_row(r)
        logits, states = pg.forward_row_states(r, ids)   # (1,1,V), (1,n,H)
        logits = logits.float().cpu()
        if self.eagle3:
            # EAGLE-3 drafts through its OWN head + fc, so it cannot reconstruct the
            # target's logits (check 1 does not apply). Implementation is validated by
            # the draft-vs-greedy match below; report check 1 as n/a.
            pc, am = 1.0, True
            print("[eagle3-verify] own draft head + fc; target-logit reconstruction "
                  "n/a -- validating via draft-vs-greedy match", flush=True)
        else:
            normed = self._target_hidden(states.to(self.device)[:, -1:])
            recon = self._head_logits(normed).float().cpu()
            pc = F.cosine_similarity(recon.flatten(), logits[:, -1].flatten(), 0).item()
            am = int(recon.argmax(-1).item()) == int(logits[:, -1].argmax(-1).item())
        # drafter prefill from the piped states (serving path) + a draft window
        self.prefill_row(r, ids, states.float().cpu(), 0)
        pos = self.kv_lens[r]
        base_tok = logits[:, -1].argmax(-1).view(1, 1)
        base_state = states[:, -1:].float().cpu()
        drafts = self.draft_window_batch(base_tok, base_state, [pos], 3)
        drafts = drafts[0].tolist()
        # target's OWN greedy continuation (the "expected output", finetune-specific)
        pg.mtp_set_seq_len_row(r, pos)
        exp = []
        cur = base_tok
        for _k in range(3):
            lg, _st = pg.forward_state_row(r, cur, last_id_only=True)
            nxt = int(lg.float().argmax(-1).item())
            exp.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long)
        match = sum(a == b for a, b in zip(drafts, exp))
        impl_ok = pc > 0.99 and am
        print(f"[eagle-verify] plumbing cos={pc:.4f} argmax_match={am} -> "
              f"implementation {'OK' if impl_ok else 'FAULT'}", flush=True)
        print(f"[eagle-verify] drafts={drafts} target_greedy={exp} match={match}/3",
              flush=True)
        if not impl_ok:
            print("[eagle-verify] VERDICT: EAGLE implementation plumbing FAULT "
                  "(piped states / norm / head mismatch)", flush=True)
        elif match == 0:
            print("[eagle-verify] VERDICT: implementation OK; 0 draft acceptance = "
                  "FINETUNE incompatibility (drafter trained on a different target)",
                  flush=True)
        else:
            print(f"[eagle-verify] VERDICT: implementation OK; draft acceptance "
                  f"{match}/3 on the target's greedy output", flush=True)
        pg.mtp_set_seq_len_row(r, 0)
        self.reset_row(r)

    # ---------------------------------------------------- whole-window draft graph

    def _ensure_draft_graph(self, B: int):
        ent = self._draft_graphs.get(B)
        if ent is not None:
            return ent
        if B in self._draft_graph_failed:
            return None
        try:
            # The captured window chains device argmax tokens into _embed; build the
            # GPU-resident embed now so capture never hits the host ids.to("cpu") copy.
            self._ensure_gpu_embed()
            import flashinfer
            from exllamav2 import attn_backend
            dev = self.device
            H = self.hidden_size
            W = self.num_draft_tokens
            page = self.page_size
            ws = attn_backend.FlashInferPaged._get_workspace(dev)

            # FI fa2 paged DECODE only dispatches GQA group sizes {1,2,3,4,6,8,16};
            # Mistral nq96/nkv8 (ratio 12) crashes "Unsupported group_size: 12" and
            # aborts the whole draft-graph capture -> eager fallback (big perf loss).
            # paged PREFILL has no group-size dispatch (serves any ratio), so for fp16
            # own-KV with an unsupported ratio capture q_len=1-per-row PREFILL wrappers
            # instead of decode wrappers. INT8 own-KV uses the custom int8_decode kernel
            # (generic GQA) and is unaffected.
            _gqa_ok = (self.nq % self.nkv == 0) and (self.nq // self.nkv) in (1, 2, 3, 4, 6, 8, 16)
            _pf_attn = (not self._int8_kv) and not _gqa_ok

            def mk_wrap():
                if _pf_attn:
                    # FI 0.7.4 prefill wrapper graph buffers use the *_buf suffix
                    # (the decode wrapper uses *_buffer); max_total_num_rows freezes
                    # the schedule for capture (q_len=1 per row -> B total q rows).
                    return flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                        ws, "NHD", use_cuda_graph=True, backend="fa2",
                        qo_indptr_buf=torch.arange(B + 1, dtype=torch.int32, device=dev),
                        paged_kv_indptr_buf=torch.zeros(B + 1, dtype=torch.int32, device=dev),
                        paged_kv_indices_buf=torch.empty(B * self.npages, dtype=torch.int32, device=dev),
                        paged_kv_last_page_len_buf=torch.zeros(B, dtype=torch.int32, device=dev),
                        max_total_num_rows=B)
                return flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                    ws, "NHD", use_cuda_graph=True, backend="fa2",
                    paged_kv_indptr_buffer=torch.zeros(B + 1, dtype=torch.int32, device=dev),
                    paged_kv_indices_buffer=torch.empty(B * self.npages, dtype=torch.int32, device=dev),
                    paged_kv_last_page_len_buffer=torch.zeros(B, dtype=torch.int32, device=dev))

            with torch.inference_mode(False):
                ent = {
                    "graph": None,
                    "wraps": [[mk_wrap() for _ in range(W)] for _ in range(self.num_layers)],
                    "state": torch.empty((B, 1, H), dtype=torch.half, device=dev),
                    "id_in": torch.empty((B, 1), dtype=torch.long, device=dev),
                    "ids": torch.empty((B, W), dtype=torch.long, device=dev),
                    "pos": torch.zeros((B,), dtype=torch.int32, device=dev),
                    "kvl": torch.zeros((B,), dtype=torch.int32, device=dev),
                    "sparse_sig": self._sparse_sig(),
                }
                ent["id_in"].zero_()
                ent["state"].zero_()
                ent["pos"].fill_(1)
                ent["kvl"].fill_(2)
                if not self._int8_kv:
                    for l in range(self.num_layers):
                        for k in range(W):
                            self._plan_graph_wrap(ent["wraps"][l][k], [2 + k] * B, B)

                def step_fn():
                    tok = ent["id_in"]
                    h = ent["state"]
                    p = ent["pos"]
                    # EAGLE-3: only the FIRST step consumes the target hidden, repeated
                    # 3x for the 3H->H fc; later steps recurrence on the H-wide pre-norm
                    # output (fc skipped). k_step is the capture-time unroll index, so
                    # this branch resolves statically per unrolled step.
                    if self.eagle3 and k_step == 0:
                        h = h.repeat(1, 1, 3)
                    x = self._fc_in(tok, h)
                    for l in range(self.num_layers):
                        L = self.layers[l]
                        if self.eagle3:
                            # midlayer: x = cat([embed, fc_fused]) (2H); norm each half,
                            # residual = un-normed fused, q/k/v read 2H.
                            emb, fused = x.split(self.hidden_size, dim=-1)
                            residual = fused
                            xn = torch.cat([_rms_norm(emb, L["input_norm"], self.eps),
                                            _rms_norm(fused, L["hidden_norm"], self.eps)], dim=-1)
                        else:
                            residual = x
                            xn = _rms_norm(x, L["attention_norm"], self.eps)
                        q = self._lin(xn, L["q"], key=f"{l}.q").view(B, 1, self.nq, self.hd)
                        kk = self._lin(xn, L["k"], key=f"{l}.k").view(B, 1, self.nkv, self.hd)
                        vv = self._lin(xn, L["v"], key=f"{l}.v").view(B, 1, self.nkv, self.hd)
                        ext_c.rope_(q, self.sin, self.cos, -1, self.nq, self.hd, p, True)
                        ext_c.rope_(kk, self.sin, self.cos, -1, self.nkv, self.hd, p, True)
                        if not self._int8_kv:
                            ext_c.kv_write(kk, vv, self.k_cache[l], self.v_cache[l], p, B, 1,
                                           self.nkv, self.hd, none_tensor)
                            ao = ent["wraps"][l][k_step].run(q.view(B, self.nq, self.hd),
                                                             (self.k_cache[l].view(self.max_batch * self.npages, page, self.nkv, self.hd),
                                                              self.v_cache[l].view(self.max_batch * self.npages, page, self.nkv, self.hd)))
                        else:
                            # kvq_quant_new (NOT the legacy ext_c.kv_quant_new):
                            # the legacy binding requires kChar (int8) storage and
                            # rejects q6/int4 uint8 stripes -> capture aborted to
                            # eager. The wrapper dispatches by the storage precision,
                            # same as the eager _layer write; pure kernel launch,
                            # graph-safe.
                            from exllamav2.cache import kvq_quant_new, kvq_decode
                            kvq_quant_new(kk, vv, self.k8[l], self.v8[l], self.ks[l], self.vs[l],
                                          p, B, 1, self.nkv, self.hd, none_tensor)
                            ao = torch.empty(B, self.nq, self.hd, device=dev, dtype=torch.half)
                            # kvq_decode (NOT int8_decode): infers per-side granularity
                            # from the scale shapes, so q6/int4 own-KV is read correctly
                            # (int8_decode would reinterpret q6/int4 bytes as int8 ->
                            # garbage attention -> attractor). Same call as the eager
                            # _i8_attn_decode; static po/pl/kvl buffers are graph-safe.
                            kvq_decode(q.view(B, self.nq, self.hd).contiguous(),
                                       self.k8[l], self.v8[l], self.ks[l], self.vs[l], ao,
                                       self._i8_po[:B], self._i8_pl[:B], ent["kvl"],
                                       B, self.nq, self.nkv, self._i8_splits,
                                       self.hd ** -0.5, self.hd, none_tensor)
                        ao = ao.view(B, 1, self.nq * self.hd)
                        x = self._lin(ao, L["o"], key=f"{l}.o") + residual
                        residual = x
                        xn = _rms_norm(x, L["ffn_norm"], self.eps)
                        gg = self._lin(xn, L["w1"], key=f"{l}.w1")
                        uu = self._lin(xn, L["w3"], key=f"{l}.w3")
                        dd = self._lin(F.silu(gg) * uu, L["w2"], key=f"{l}.w2")
                        x = dd + residual
                    out = self._norm_out(x)
                    logits = self._draft_logits(out)
                    # Under mtp_tp the graph is only valid while the sparse head keeps
                    # the logits master-local. If it disabled mid-capture, _draft_logits
                    # would take the non-capturable fanout — abort so replay never bakes a
                    # collective (caller falls back to eager).
                    if self._tp_head and (self.sparse is None or not self.sparse.active):
                        raise RuntimeError("sparse head inactive under TP; draft graph needs the master-local subset")
                    tok = self._argmax_draft(logits)
                    ent["ids"][:, k_step:k_step + 1].copy_(tok)
                    # EAGLE-3 recurrences on the PRE-norm hidden (x); EAGLE-1 post-norm.
                    ent["state"].copy_(x if self.eagle3 else out)
                    ent["id_in"].copy_(tok)
                    ent["pos"].add_(1)
                    if self._int8_kv:
                        ent["kvl"].add_(1)

                # W steps unrolled (k_step is the capture-time loop variable).
                def full_fn():
                    nonlocal k_step
                    for k_step in range(W):
                        step_fn()

                k_step = 0
                # The capture warmup + capture run full_fn 4x, and each step WRITES
                # provisional KV (kv_quant_new / kv_write) at ent["pos"], which starts
                # at 1. That overwrites the drafter's COMMITTED prefill KV at slots
                # 1..4W with garbage (zero id_in/state), so every subsequent replay
                # attends corrupted early slots -> the MP-only whitespace-attractor
                # collapse (scalar/eager paths never capture, hence clean). Snapshot
                # the KV region the warmup will touch and restore it after capture.
                _save_n = min(4 * W + 2, self.max_seq_len)
                _kv_save = None
                if self._int8_kv:
                    _kv_save = [(self.k8[l][:, :_save_n].clone(),
                                 self.v8[l][:, :_save_n].clone(),
                                 self.ks[l][:, :_save_n].clone(),
                                 self.vs[l][:, :_save_n].clone())
                                for l in range(self.num_layers)]
                else:
                    _kv_save = [(self.k_cache[l][:, :_save_n].clone(),
                                 self.v_cache[l][:, :_save_n].clone())
                                for l in range(self.num_layers)]
                with torch.cuda.device(dev):
                    s = torch.cuda.Stream(dev)
                    s.wait_stream(torch.cuda.current_stream(dev))
                    with torch.cuda.stream(s):
                        for _ in range(3):
                            full_fn()
                    torch.cuda.current_stream(dev).wait_stream(s)
                    g = torch.cuda.CUDAGraph()
                    with capture_gate(), torch.cuda.graph(g, pool=torch.cuda.graph_pool_handle()):
                        full_fn()
                ent["graph"] = g
                if self._int8_kv:
                    for l in range(self.num_layers):
                        sk, sv, sks, svs = _kv_save[l]
                        self.k8[l][:, :_save_n].copy_(sk)
                        self.v8[l][:, :_save_n].copy_(sv)
                        self.ks[l][:, :_save_n].copy_(sks)
                        self.vs[l][:, :_save_n].copy_(svs)
                else:
                    for l in range(self.num_layers):
                        sk, sv = _kv_save[l]
                        self.k_cache[l][:, :_save_n].copy_(sk)
                        self.v_cache[l][:, :_save_n].copy_(sv)
                del _kv_save
            self._draft_graphs[B] = ent
            print(f"[eagle] captured {W}-step batch draft graph (B={B}, "
                  f"{self.num_layers} layers, tp={int(getattr(self, '_tp_enabled', False))})", flush=True)
            return ent
        except Exception as e:
            self._draft_graph_failed.add(B)
            print(f"[eagle] draft graph capture failed B={B} "
                  f"tp={int(getattr(self, '_tp_enabled', False))} "
                  f"({type(e).__name__}: {e}); eager fallback", flush=True)
            return None

    def _plan_graph_wrap(self, wrap, kv_lens: list, B: int):
        indptr = [0]
        indices = []
        lpl = []
        for bi in range(B):
            ln = max(1, kv_lens[bi])
            pv = (ln + self.page_size - 1) // self.page_size
            base = bi * self.npages
            indices.extend(range(base, base + pv))
            indptr.append(indptr[-1] + pv)
            lpl.append(ln - (pv - 1) * self.page_size)
        if type(wrap).__name__ == "BatchPrefillWithPagedKVCacheWrapper":
            # q_len=1 per row (decode-shaped) via the prefill kernel, which serves
            # any GQA ratio (fa2 decode does not support group 12). qo_indptr is
            # static [0,1,...,B]; causal=True is trivial at q_len=1.
            wrap.plan(
                qo_indptr=torch.arange(B + 1, dtype=torch.int32, device=self.device),
                paged_kv_indptr=torch.tensor(indptr, dtype=torch.int32, device=self.device),
                paged_kv_indices=torch.tensor(indices, dtype=torch.int32, device=self.device),
                paged_kv_last_page_len=torch.tensor(lpl, dtype=torch.int32, device=self.device),
                num_qo_heads=self.nq, num_kv_heads=self.nkv,
                head_dim_qk=self.hd, head_dim_vo=self.hd,
                page_size=self.page_size, causal=True, pos_encoding_mode="NONE",
                logits_soft_cap=None, sm_scale=self.hd ** -0.5,
                q_data_type=torch.half, kv_data_type=torch.half)
            return
        wrap.plan(
            indptr=torch.tensor(indptr, dtype=torch.int32, device=self.device),
            indices=torch.tensor(indices, dtype=torch.int32, device=self.device),
            last_page_len=torch.tensor(lpl, dtype=torch.int32, device=self.device),
            num_qo_heads=self.nq, num_kv_heads=self.nkv, head_dim=self.hd,
            page_size=self.page_size, pos_encoding_mode="NONE",
            logits_soft_cap=None, sm_scale=self.hd ** -0.5,
            q_data_type=torch.half, kv_data_type=torch.half)

    def _sparse_sig(self):
        sp = self.sparse
        if sp is None:
            return None
        return (id(sp.subset), sp.disabled)

    def _draft_window_graph(self, base_tok, base_state, pos, B):
        ent = self._ensure_draft_graph(B)
        if ent is None:
            return None
        if ent["sparse_sig"] != self._sparse_sig():
            self._draft_graphs.pop(B, None)
            ent = self._ensure_draft_graph(B)
            if ent is None:
                return None
        W = self.num_draft_tokens
        # Step k attends over pair slots [0, pos-1+k+1) -> kv_len = pos+k.
        if not self._int8_kv:
            for l in range(self.num_layers):
                for k in range(W):
                    self._plan_graph_wrap(ent["wraps"][l][k], [p + k for p in pos], B)
        ent["id_in"].copy_(base_tok.to(self.device))
        # H-wide normed target hidden; EAGLE-3's 3x repeat is applied inside captured
        # step 0 so the recurrence state buffer stays H-wide for all W steps.
        ent["state"].copy_(self._normed_target_h(base_state.to(self.device)))
        ent["pos"].copy_(torch.tensor([p - 1 for p in pos], dtype=torch.int32, device=self.device))
        ent["kvl"].copy_(torch.tensor(pos, dtype=torch.int32, device=self.device))
        ent["graph"].replay()
        return ent["ids"].cpu()

    # ---------------------------------------------------- lineage save / restore

    # ---------------------------------------------------- TP-sharded drafter
    def setup_tp(self, pg):
        """Shard the INT8 drafter weights Megatron-style across the TP ranks and
        scatter shards 1..world-1 to the workers (master keeps shard 0 AND the
        full _w8k for prefill/commit/heal, which stay master-only). Own-KV becomes
        head-local: master keeps its full cache for export plus a contiguous
        rank-0 slice (_tp_kv) for the draft attention; workers hold their slice,
        synced on every KV write (_tp_sync_kv). Opt-in EXL2_EAGLE_TP=1; eager
        path first (the master-only draft graph is bypassed while TP is active)."""
        self._tp_enabled = False
        if os.environ.get("EXL2_EAGLE_TP", "0") == "0":
            return
        if self.eagle3:
            print("[eagle3] EXL2_EAGLE_TP weight sharding not wired for EAGLE-3 (own "
                  "full-vocab head + 3H fc); staying master-only", flush=True)
            return
        if not getattr(pg, "workers", None):
            print("[eagle] EXL2_EAGLE_TP needs the MP process group; staying master-only", flush=True)
            return
        if not self._int8_w:
            print("[eagle] EXL2_EAGLE_TP needs INT8/INT4 drafter weights; staying master-only", flush=True)
            return
        world = pg._world_size
        if self.nq % world or self.nkv % world:
            print(f"[eagle] EXL2_EAGLE_TP needs nq/nkv divisible by world={world}; "
                  f"staying master-only", flush=True)
            return
        head = self.model.modules[self.model.head_layer_idx]
        if not getattr(self.model, "_tp_vocab_head", False):
            print("[eagle] EXL2_EAGLE_TP needs the vocab-parallel head (EXL2_TP_VOCAB_HEAD=1); "
                  "staying master-only", flush=True)
            return
        if getattr(head, "lora_head_shards", None):
            print("[eagle] EXL2_EAGLE_TP incompatible with a trained LoRA head; "
                  "staying master-only", flush=True)
            return
        from exllamav2.tensor_p import BROADCAST_VC
        self._tp_pg = pg
        self._tp_group = pg.master_ctx["draft_group"]
        self._tp_world = world
        self._tp_rank = 0
        self._tp_nkv_loc = self.nkv // world
        nq_loc, nkv_loc = self.nq // world, self._tp_nkv_loc
        # get_split_full: ALL ranks' VC slices (get_split returns only the local
        # rank's slice in MP mode -- BUG 71). The allgather needs every width.
        self._tp_split = sorted(self.model.tp_context.get_split_full(BROADCAST_VC),
                                key=lambda t: t[0])
        self._tp_vocab = self.cfg.vocab_size
        # column-parallel (split output N) vs row-parallel (split input K)
        col_keys = {"fc": False}
        for l in range(self.num_layers):
            col_keys[f"{l}.q"] = True; col_keys[f"{l}.k"] = True; col_keys[f"{l}.v"] = True
            col_keys[f"{l}.o"] = False
            col_keys[f"{l}.w1"] = True; col_keys[f"{l}.w3"] = True; col_keys[f"{l}.w2"] = False
        shards = [{} for _ in range(world)]
        for key, e in self._w8k.items():
            if key == "head":
                continue  # head uses the target's vocab shard via head_fn, not _w8k
            w8, ws = e[0], e[1]
            grp = e[2] if len(e) > 2 else self._w8_group
            # Logical K from the PACKED width: int4 = 2 nibbles/byte, q6 = 4
            # values/3 bytes, int8 = 1 byte/value. Row-parallel shards slice K,
            # so the packed-byte offsets must use the same expansion.
            N = w8.shape[0]
            if self._w_bits == 4:
                K = w8.shape[1] * 2
            elif self._w_bits == 6:
                K = w8.shape[1] * 4 // 3
            else:
                K = w8.shape[1]
            is_col = col_keys.get(key, True)
            for r in range(world):
                if is_col:
                    a, b = N * r // world, N * (r + 1) // world
                    sw, ss = w8[a:b].contiguous(), ws[a:b].contiguous()
                else:
                    ka, kb = K * r // world, K * (r + 1) // world
                    assert ka % grp == 0 and kb % grp == 0, \
                        f"EAGLE TP row shard {key} K[{ka}:{kb}] not group({grp})-aligned"
                    if self._w_bits == 4:
                        sw = w8[:, ka // 2:kb // 2].contiguous()
                    elif self._w_bits == 6:
                        sw = w8[:, ka * 3 // 4:kb * 3 // 4].contiguous()
                    else:
                        sw = w8[:, ka:kb].contiguous()
                    ss = ws[:, ka // grp:kb // grp].contiguous()
                shards[r][key] = (sw, ss, grp)
        # scatter shards 1..world-1 to workers (CPU tensors over the pipe); master
        # keeps shard 0. Workers rebuild rope/embed/head locally.
        wcfg = self._tp_cfg_dict(nq_loc, nkv_loc, for_worker=True)
        for r in range(1, world):
            payload = ({k: (v[0].detach().cpu(), v[1].detach().cpu(), v[2])
                        for k, v in shards[r].items()}, wcfg)
            pg.workers[r].send("eagle-tp-load", payload)
        for r in range(1, world):
            pg.workers[r].recv()
        self._w8k_tp = shards[0]
        self._tp_C = self._tp_cfg_dict(nq_loc, nkv_loc)
        self._tp_C["embed"] = lambda ids: _eagle_tp_embed(
            ids, self.model.modules[0], self._tp_group, self.device)
        self._tp_C["head_fn"] = lambda o2: _eagle_tp_head_shard_logits(self.model, o2)
        self._tp_C["head_gather"] = self._tp_head_gather
        self._tp_C["fp16_attn"] = self._tp_fp16_attn
        self._tp_kv = self._alloc_tp_kv(nkv_loc)
        self._tp_enabled = True
        print(f"[eagle] TP-sharded drafter enabled (world={world}, "
              f"nq_loc={nq_loc}, nkv_loc={nkv_loc}, eager)", flush=True)

    def _tp_cfg_dict(self, nq_loc, nkv_loc, for_worker=False):
        d = {
            "H": self.hidden_size, "nq_loc": nq_loc, "nkv_loc": nkv_loc,
            "hd": self.hd, "nkg": self.nkg, "eps": self.eps,
            "num_layers": self.num_layers, "w_bits": self._w_bits,
            "int8_kv": self._int8_kv, "kv_group": self._kv_group,
            "kv_bits": tuple(self._kv_bits), "kvng": list(self._kvng),
            "splits": getattr(self, "_i8_splits", 16),
            "max_batch": self.max_batch, "max_seq_len": self.max_seq_len,
            "page_size": self.page_size, "npages": self.npages,
            "vocab": self._tp_vocab, "world": self._tp_world,
            "split": self._tp_split,
            "attn_norm": [self.layers[l]["attention_norm"] for l in range(self.num_layers)],
            "ffn_norm": [self.layers[l]["ffn_norm"] for l in range(self.num_layers)],
            "norm_w": self.norm_w,
        }
        if for_worker:
            d["attn_norm"] = [t.detach().cpu() for t in d["attn_norm"]]
            d["ffn_norm"] = [t.detach().cpu() for t in d["ffn_norm"]]
            d["norm_w"] = d["norm_w"].detach().cpu()
            d["rank"] = None  # worker fills its own rank
        else:
            d["rank"] = 0
            d["sin"] = self.sin
            d["cos"] = self.cos
        return d

    def _alloc_tp_kv(self, nkv_loc):
        with torch.inference_mode(False):
            kv = {"k8": [], "v8": [], "ks": [], "vs": [], "k": [], "v": []}
            if self._int8_kv:
                from exllamav2.cache import kv_storage_shape, kv_storage_dtype
                nq_loc = self.nq // self._tp_world
                for _ in range(self.num_layers):
                    kv["k8"].append(torch.zeros(kv_storage_shape(self.max_batch, self.max_seq_len, nkv_loc, self.hd, self._kv_bits[0]), dtype=kv_storage_dtype(self._kv_bits[0]), device=self.device))
                    kv["v8"].append(torch.zeros(kv_storage_shape(self.max_batch, self.max_seq_len, nkv_loc, self.hd, self._kv_bits[1]), dtype=kv_storage_dtype(self._kv_bits[1]), device=self.device))
                    kv["ks"].append(torch.zeros((self.max_batch, self.max_seq_len, nkv_loc, self._kvng[0]), dtype=torch.half, device=self.device) if self._kv_bits[0] != 16 else None)
                    kv["vs"].append(torch.zeros((self.max_batch, self.max_seq_len, nkv_loc, self._kvng[1]), dtype=torch.half, device=self.device) if self._kv_bits[1] != 16 else None)
                kv["kvl"] = torch.zeros((self.max_batch,), dtype=torch.int32, device=self.device)
                kv["po"] = torch.empty((self.max_batch, self._i8_splits, nq_loc, self.hd), dtype=torch.float32, device=self.device)
                kv["pl"] = torch.empty((self.max_batch, self._i8_splits, nq_loc, 2), dtype=torch.float32, device=self.device)
            else:
                for _ in range(self.num_layers):
                    kv["k"].append(torch.zeros((self.max_batch, self.max_seq_len, nkv_loc, self.hd), dtype=torch.half, device=self.device))
                    kv["v"].append(torch.zeros((self.max_batch, self.max_seq_len, nkv_loc, self.hd), dtype=torch.half, device=self.device))
            return kv

    def _tp_lora_head_active(self):
        head = self.model.modules[self.model.head_layer_idx]
        return bool(getattr(head, "lora_head_shards", None))

    def _tp_sync_kv(self, row, slot0, T):
        """Mirror a master own-KV write into the rank-0 head-local _tp_kv and
        scatter the other ranks' head slices to the workers. Called after every
        committed KV write (prefill / commit / commit_bonus / heal / import) so
        the workers' head-local KV stays identical to the master's full cache."""
        if not getattr(self, "_tp_enabled", False) or T <= 0:
            return
        e = min(slot0 + T, self.max_seq_len)
        T = e - slot0
        if T <= 0:
            return
        pg = self._tp_pg
        world = self._tp_world
        nkv_loc = self._tp_nkv_loc
        for l in range(self.num_layers):
            if self._int8_kv:
                self._tp_kv["k8"][l][row, slot0:e].copy_(self.k8[l][row, slot0:e, 0:nkv_loc])
                self._tp_kv["v8"][l][row, slot0:e].copy_(self.v8[l][row, slot0:e, 0:nkv_loc])
                if self.ks[l] is not None:
                    self._tp_kv["ks"][l][row, slot0:e].copy_(self.ks[l][row, slot0:e, 0:nkv_loc])
                if self.vs[l] is not None:
                    self._tp_kv["vs"][l][row, slot0:e].copy_(self.vs[l][row, slot0:e, 0:nkv_loc])
            else:
                self._tp_kv["k"][l][row, slot0:e].copy_(self.k_cache[l][row, slot0:e, 0:nkv_loc])
                self._tp_kv["v"][l][row, slot0:e].copy_(self.v_cache[l][row, slot0:e, 0:nkv_loc])
        for r in range(1, world):
            a, b = r * nkv_loc, (r + 1) * nkv_loc
            layers = []
            for l in range(self.num_layers):
                if self._int8_kv:
                    ent = (self.k8[l][row, slot0:e, a:b].detach().cpu(),
                           self.v8[l][row, slot0:e, a:b].detach().cpu(),
                           self.ks[l][row, slot0:e, a:b].detach().cpu() if self.ks[l] is not None else None,
                           self.vs[l][row, slot0:e, a:b].detach().cpu() if self.vs[l] is not None else None)
                else:
                    ent = (self.k_cache[l][row, slot0:e, a:b].detach().cpu(),
                           self.v_cache[l][row, slot0:e, a:b].detach().cpu(), None, None)
                layers.append(ent)
            pg.workers[r].send("eagle-tp-kv", (row, slot0, T, layers))
        for r in range(1, world):
            pg.workers[r].recv()

    def draft_window_tp(self, base_tok, base_state, pos, num_tokens):
        """Master fan-out: heal + sync, send the seed to the workers, run W TP
        steps in NCCL lockstep (each rank holds its weight shard + head-local
        own-KV), argmax the allgathered full logits. Returns (B, W) CPU draft ids.
        Provisional KV beyond the frontier is discarded by the kv_lens restore."""
        B = base_tok.shape[0]
        pg = self._tp_pg
        for bi in range(B):
            self._heal_refill(bi, pos[bi])
        if os.environ.get("EXL2_EAGLE_TP_VERIFY", "0") != "0" and self._int8_kv:
            n = max(0, pos[0] - 1)
            nl = self._tp_nkv_loc
            for l in range(self.num_layers):
                a = self.k8[l][0, :n, 0:nl]
                b = self._tp_kv["k8"][l][0, :n]
                if not torch.equal(a, b):
                    sl = (a != b).any(dim=-1).nonzero().flatten().tolist()
                    print(f"[tp-verify] _tp_kv K MISMATCH L{l} n={n} slots={sl[:8]}", flush=True)
                av = self.v8[l][0, :n, 0:nl]
                bv = self._tp_kv["v8"][l][0, :n]
                if not torch.equal(av, bv):
                    sl = (av != bv).any(dim=-1).nonzero().flatten().tolist()
                    print(f"[tp-verify] _tp_kv V MISMATCH L{l} n={n} slots={sl[:8]}", flush=True)
            for r in range(1, self._tp_world):
                pg.workers[r].send("eagle-tp-kv-check", (n,))
            for r in range(1, self._tp_world):
                out = pg.workers[r].recv()
                a, b = r * nl, (r + 1) * nl
                for l, (wk, wv) in enumerate(out):
                    if not torch.equal(wk.to(self.device), self.k8[l][0, :n, a:b]):
                        sl = (wk.to(self.device) != self.k8[l][0, :n, a:b]).any(dim=-1).nonzero().flatten().tolist()
                        print(f"[tp-verify] WORKER{r} K MISMATCH L{l} n={n} slots={sl[:8]}", flush=True)
                    if not torch.equal(wv.to(self.device), self.v8[l][0, :n, a:b]):
                        sl = (wv.to(self.device) != self.v8[l][0, :n, a:b]).any(dim=-1).nonzero().flatten().tolist()
                        print(f"[tp-verify] WORKER{r} V MISMATCH L{l} n={n} slots={sl[:8]}", flush=True)
        kv_save = list(self.kv_lens[:B])
        tok = base_tok.to(self.device)
        h = self._target_hidden(base_state.to(self.device))
        slots = [p - 1 for p in pos]
        pg.fanout_eagle_tp_draft(tok, h, slots, num_tokens)
        # Isolate this rank's provisional draft KV (workers do the same on their
        # slices inside _worker_eagle_tp_draft) so speculative stripes never leak
        # into a later round's committed prefix.
        _iso = _eagle_tp_kv_snapshot(self._tp_kv, slots, num_tokens, self._int8_kv)
        drafts = []
        C = self._tp_C
        for i in range(num_tokens):
            logits, h = eagle_tp_step(self._w8k_tp, self._tp_kv, C, tok, h, slots, self._tp_group)
            tok = logits.argmax(dim=-1)
            drafts.append(tok)
            slots = [s + 1 for s in slots]
        for r in range(1, self._tp_world):
            pg.workers[r].recv()
        _eagle_tp_kv_restore(self._tp_kv, _iso)
        self.kv_lens[:B] = kv_save
        return torch.cat(drafts, dim=-1).cpu()

    def _tp_head_gather(self, hl):
        return self._tp_pg.draft_head_logits_from_shard(hl)

    def _tp_fp16_attn(self, l, q, kv_lens):
        self._fi_wrappers()
        return _eagle_tp_fp16_attn(self._tp_kv, l, q, kv_lens, self.page_size,
                                   self.npages, self.max_batch, self._tp_nkv_loc,
                                   self.hd, self._fi_prefill, self.device)

    def export_row(self, row: int, boundary: int | None = None):
        n = self.kv_lens[row]
        out = {"kv_len": n, "last_tok": self._last_tok[row]}
        npairs = max(0, n - 1)
        if self._int8_kv:
            for l in range(self.num_layers):
                out[f"k8_{l}"] = self.k8[l][row, :npairs].detach().cpu()
                out[f"v8_{l}"] = self.v8[l][row, :npairs].detach().cpu()
                out[f"ks_{l}"] = self.ks[l][row, :npairs].detach().cpu()
                out[f"vs_{l}"] = self.vs[l][row, :npairs].detach().cpu()
        else:
            for l in range(self.num_layers):
                out[f"k_{l}"] = self.k_cache[l][row, :npairs].detach().cpu()
                out[f"v_{l}"] = self.v_cache[l][row, :npairs].detach().cpu()
        # Frontier hiddens: commit at pos=n reads ring[n-1]; the heal refill reads
        # ring[n-2]. Sync first: the ring writes are async D2H on the current
        # stream, and at npairs==0 no blocking .cpu() copy above has drained them.
        torch.cuda.current_stream(self.device).synchronize()
        if self._hist is not None and n >= 1:
            out["hist_last"] = self._hist[row, n - 1].clone()
        if self._hist is not None and n >= 2:
            out["hist_prev"] = self._hist[row, n - 2].clone()
        # Prompt-boundary frontier: a cold restore lands at the full committed
        # position, then the scheduler rewinds to the prompt boundary and prefills
        # the re-rendered tail -- the append seed is ring[boundary-1], far below
        # the tail frontier. Carry those two hiddens too (the KV bundle's ring
        # snapshot analogue) so the boundary rewind can seed instead of asserting.
        if boundary is not None and self._hist is not None and 1 <= boundary <= n:
            vf = self._hist_valid_from[row]
            if boundary - 1 >= vf:
                out["hist_boundary"] = int(boundary)
                out["hist_b_last"] = self._hist[row, boundary - 1].clone()
                if boundary - 2 >= vf:
                    out["hist_b_prev"] = self._hist[row, boundary - 2].clone()
        return out

    def import_row(self, row: int, st: dict, p: int):
        if st is None:
            self.reset_row(row)
            return
        n = min(st["kv_len"], p)
        if p < st["kv_len"] - 1:
            # The bundle carries only the two frontier hiddens; a restore deeper
            # than frontier-1 would place them at the wrong positions and leave
            # the ring unreadable below. Restore is prefix-matched in every live
            # flow -- fail loudly rather than corrupt the draft lineage.
            raise RuntimeError(
                f"[eagle] partial restore below exported frontier-1 "
                f"(p={p}, kv={st['kv_len']}) -- hidden history unavailable")
        npairs = max(0, n - 1)
        with torch.inference_mode():
            if npairs > 0:
                for l in range(self.num_layers):
                    if self._int8_kv:
                        if f"k8_{l}" in st:
                            self.k8[l][row, :npairs].copy_(st[f"k8_{l}"][:npairs], non_blocking=True)
                            self.v8[l][row, :npairs].copy_(st[f"v8_{l}"][:npairs], non_blocking=True)
                            self.ks[l][row, :npairs].copy_(st[f"ks_{l}"][:npairs], non_blocking=True)
                            self.vs[l][row, :npairs].copy_(st[f"vs_{l}"][:npairs], non_blocking=True)
                        else:
                            chunk = 4096
                            for s in range(0, npairs, chunk):
                                e = min(s + chunk, npairs)
                                kc = st[f"k_{l}"][s:e].to(self.device, non_blocking=True)
                                vc = st[f"v_{l}"][s:e].to(self.device, non_blocking=True)
                                from exllamav2.cache import kvq_quant_chunk
                                kvq_quant_chunk(kc, vc,
                                                self.k8[l][row:row + 1], self.v8[l][row:row + 1],
                                                self.ks[l][row:row + 1], self.vs[l][row:row + 1],
                                                s, e - s, self.nkv, self.hd)
                    else:
                        self.k_cache[l][row, :npairs].copy_(st[f"k_{l}"][:npairs], non_blocking=True)
                        self.v_cache[l][row, :npairs].copy_(st[f"v_{l}"][:npairs], non_blocking=True)
            torch.cuda.current_stream().synchronize()
        self._ensure_hist()
        # Place the frontier hiddens at their EXPORTED positions (kv_full-1 /
        # kv_full-2), clipped to the restored range n -- NOT at n-1 / n-2. On a
        # trimmed continuation restore (n < kv_full: the drafter committed past the
        # matched prompt boundary, overshoot > 0) the old placement shifted hist_last
        # one slot early, so the frontier seed was the wrong target hidden ->
        # near-zero acceptance on cached continuations (fresh prefills were fine).
        # When trimmed by one, hist_prev (kv_full-2 == n-1) correctly becomes the
        # frontier; hist_last falls outside the restored range and is dropped.
        kv_full = st["kv_len"]
        if "hist_last" in st and 0 <= kv_full - 1 < n:
            self._hist[row, kv_full - 1].copy_(st["hist_last"])
        if "hist_prev" in st and 0 <= kv_full - 2 < n:
            self._hist[row, kv_full - 2].copy_(st["hist_prev"])
        # Boundary frontier (if exported): place at the EXPORTED boundary positions
        # so a restore-then-rewind-to-boundary prefill can seed ring[boundary-1].
        # The readable floor drops to the boundary frontier -- positions between
        # it and the tail frontier are NOT restored; live flows only read at the
        # boundary or the tail (prefill seed / heal), never in between.
        b = st.get("hist_boundary")
        floor = max(0, n - 2)
        if b is not None:
            if "hist_b_last" in st and 0 <= b - 1 < n:
                self._hist[row, b - 1].copy_(st["hist_b_last"])
            if "hist_b_prev" in st and 0 <= b - 2 < n:
                self._hist[row, b - 2].copy_(st["hist_b_prev"])
            floor = min(floor, max(0, b - 2 if "hist_b_prev" in st else b - 1))
        self.kv_lens[row] = n
        self._last_tok[row] = st.get("last_tok")
        self._hist_valid_from[row] = floor
        self._tp_sync_kv(row, 0, npairs)