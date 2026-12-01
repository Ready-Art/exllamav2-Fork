from __future__ import annotations
import os
import torch
import torch.nn.functional as F
from torch import nn
from exllamav2.stloader import STFile
from exllamav2.ext import exllamav2_ext as ext_c, none_tensor
from exllamav2.compat import safe_move_tensor

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from exllamav2.model import ExLlamaV2


# ---------------------------------------------------------------------------
# Built-in MTP drafter for Qwen3.5 / Qwen3.8 (newplan.md P6, EXPERIMENTAL).
#
# The checkpoint ships its own one-layer MTP decoder under `mtp.*` (no separate
# assistant model). Structure (HF config + exl3/SGLang/vLLM cross-checked):
#
#   mtp.pre_fc_norm_hidden / pre_fc_norm_embedding : RMSNorm (1 + w)
#   mtp.fc                                         : 2H -> H linear
#   mtp.layers.0                                   : full-attention decoder layer
#                                                    (output-gated q, q/k norm,
#                                                     partial NEOX rope, MLP)
#   mtp.norm                                       : final RMSNorm (1 + w)
#
# The drafter borrows the target's embed_tokens and lm_head. Input at each step
# is cat(norm_emb(tok), norm_hidden(h)) -> fc, where h is the target's
# POST-final-norm hidden state (first step) or the drafter's own post-mtp.norm
# output (later steps, EAGLE-style). The MTP layer keeps its OWN K/V cache,
# built by a draft-extend pass over the prompt (prefill) and advanced over
# committed tokens (commit).
#
# Everything here is fp16 torch (the mtp.* tensors are copied through the
# converter unquantized). Correctness first; quantizing the drafter and graphing
# it are follow-ups.
# ---------------------------------------------------------------------------


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen3.5 RMSNorm: zero-centered (1 + w), fp32 reduction. The loader pre-adds
    the 1.0 bias into the fp16 weight (rmsnorm.py norm_constant_bias pattern), so
    the fused ext kernel does the identical math in one launch instead of the
    ~8-dispatch pure-torch fp32 chain (BUG 38 / mtp_drafter._rmsnorm)."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    y = torch.empty_like(x2)
    ext_c.rms_norm(x2, weight, y, eps)
    return y.view(shape)


# Norm weights that carry the zero-centered (1 + w) bias; pre-added at load.
_NORM_KEYS = [
    "mtp.pre_fc_norm_hidden.weight",
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.layers.0.input_layernorm.weight",
    "mtp.layers.0.post_attention_layernorm.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.norm.weight",
]


class Qwen35MTPDrafter:

    def __init__(
        self,
        model: ExLlamaV2,
        device: int | str = 0,
        num_draft_tokens: int = 3,
        max_seq_len: int | None = None,
        max_batch: int = 1,
    ):
        self.model = model
        self.cfg = model.config
        self.device = torch.device(device if isinstance(device, str) else f"cuda:{device}")
        self.num_draft_tokens = num_draft_tokens
        self.max_batch = max_batch
        self._row = 0
        self.kv_lens = [0] * max_batch
        self.hidden_size = self.cfg.hidden_size
        self.nq = self.cfg.num_attention_heads
        self.nkv = self.cfg.num_key_value_heads
        self.hd = self.cfg.head_dim
        self.nkg = self.nq // self.nkv
        self.eps = self.cfg.norm_eps
        self.rope_dim = int(self.hd * self.cfg.partial_rotary_factor)
        self.max_seq_len = max_seq_len or self.cfg.max_seq_len

        self.weights = {}
        self._load_weights()
        for k in _NORM_KEYS:
            self.weights[k] = (self.weights[k].float() + 1.0).half()

        # The MTP driver pipes the target's PRE-final-norm hidden state
        # (extract_state_indices taps the norm module's input). HF's MTP fusion
        # consumes the POST-norm hidden, so apply the target's final norm here.
        self.target_norm_w = None
        nk = getattr(self.cfg.arch.lm, "norm_key", "norm")
        if nk:
            tn_key = self.cfg.arch.lm_prefix + nk + ".weight"
            fn = self.cfg.tensor_file_map.get(tn_key)
            if fn is not None:
                st = STFile.open(fn, keymap=self.cfg.arch.keymap)
                self.target_norm_w = (st.get_tensor(tn_key, device=self.device).float() + 1.0).half()

        # On MP the master's embedding/lm_head are VOCAB-SHARDED; the drafter
        # runs on the master alone (workers idle), so it needs full tables.
        self._full_embed = None
        self._full_head = None
        emb_mod = self.model.modules[0]
        if getattr(emb_mod, "_tp_vocab_shard", None) is not None:
            key = self.cfg.arch.lm_prefix + getattr(self.cfg.arch.lm, "embed_key", "embed_tokens") + ".weight"
            fn = self.cfg.tensor_file_map.get(key)
            if fn is not None:
                st = STFile.open(fn, keymap=self.cfg.arch.keymap)
                self._full_embed = st.get_tensor(key, device=self.device).half()
        head = self.model.modules[self.model.head_layer_idx]
        if getattr(head, "_tp_vocab_parallel", False):
            key = self.cfg.arch.lm_prefix + "lm_head.weight"
            fn = self.cfg.tensor_file_map.get(key)
            if fn is not None:
                st = STFile.open(fn, keymap=self.cfg.arch.keymap)
                self._full_head = st.get_tensor(key, device=self.device).half()

        # Own K/V cache for the single MTP attention layer. Allocated OUTSIDE
        # InferenceMode (mtp_drafter convention): __init__ runs under the loader's
        # mode, but the job thread mutates these in place -- inference tensors
        # forbid that outside the mode. Depth rounded to whole 128-token pages so
        # the cache doubles as a FlashInfer paged KV tensor (NHD page layout).
        self.page_size = 128
        self.max_seq_len = ((self.max_seq_len + self.page_size - 1) // self.page_size) * self.page_size
        self.npages = self.max_seq_len // self.page_size
        with torch.inference_mode(False):
            self.k_cache = torch.zeros((max_batch, self.max_seq_len, self.nkv, self.hd), dtype=torch.half, device=self.device)
            self.v_cache = torch.zeros((max_batch, self.max_seq_len, self.nkv, self.hd), dtype=torch.half, device=self.device)

        # FlashInfer wrappers over the own-KV pages: batch-decode for the T=1
        # draft steps, paged-prefill (causal, lower-right) for prefill/commit.
        # Replaces the fp32 materialized-matmul attention (which upcast + repeated
        # the whole KV prefix to nq heads -- GB-scale at long context).
        self._fi_decode = None
        self._fi_prefill = None

        # Whole-window draft CUDA graph (EXL2_MTP_DRAFT_GRAPH, opt-in). Default OFF:
        # the built-in drafter writes its own KV each step so kv_len grows per step,
        # needing W FI replans/round (host-bound) -- the graph captures but measured
        # no draft gain (12.7ms graphed vs 12.5ms eager). The assistant drafter's
        # constant-kv_len graph is the case where this pays off. Eager batched chain
        # is the default; capture failure also falls back to it.
        self._draft_graph_enabled = os.environ.get("EXL2_MTP_DRAFT_GRAPH", "0") != "0"
        self._draft_graphs = {}
        self._draft_graph_failed = set()

        # RoPE tables: same geometry as the target's full-attention layers.
        self._build_rope()

    # ------------------------------------------------------------------ load

    def _load_weights(self):
        cfg = self.cfg
        needed = [
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.fc.weight",
            "mtp.norm.weight",
            "mtp.layers.0.input_layernorm.weight",
            "mtp.layers.0.post_attention_layernorm.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
            "mtp.layers.0.self_attn.k_proj.weight",
            "mtp.layers.0.self_attn.v_proj.weight",
            "mtp.layers.0.self_attn.o_proj.weight",
            "mtp.layers.0.self_attn.q_norm.weight",
            "mtp.layers.0.self_attn.k_norm.weight",
            "mtp.layers.0.mlp.gate_proj.weight",
            "mtp.layers.0.mlp.up_proj.weight",
            "mtp.layers.0.mlp.down_proj.weight",
        ]
        files = {}
        for k in needed:
            fn = cfg.tensor_file_map.get(k)
            assert fn is not None, f"Built-in MTP requires {k} in the checkpoint"
            files.setdefault(fn, []).append(k)
        for fn, keys in files.items():
            st = STFile.open(fn, keymap=cfg.arch.keymap)
            for k in keys:
                self.weights[k] = st.get_tensor(k, device=self.device).half()

    def _build_rope(self):
        from exllamav2 import rope
        inv_freq, _ = rope.get_rope_params_default(self.device, self.cfg, self.cfg.rotary_embedding_base, self.rope_dim)
        t = torch.arange(self.max_seq_len, device=self.device, dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.sin = emb.sin()[None, None, :, :].half()
        self.cos = emb.cos()[None, None, :, :].half()

    def _w(self, key):
        return self.weights[key]

    # ------------------------------------------------------------- embeddings

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_full_embed", None) is not None:
            return F.embedding(ids.to(self._full_embed.device), self._full_embed).to(self.device)
        emb_mod = self.model.modules[0]
        w = emb_mod.get_weight() if hasattr(emb_mod, "get_weight") else emb_mod.weight
        if isinstance(w, tuple):
            w = w[0]
        return F.embedding(ids.to(w.device), w).to(self.device)

    def _head_logits(self, h: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_full_head", None) is not None:
            return F.linear(h.to(self._full_head.device), self._full_head).to(self.device)
        head = self.model.modules[self.model.head_layer_idx]
        if head.q_handle is not None:
            # Quantized head: run through the module on its device.
            hh = safe_move_tensor(h, head.device())
            return head.forward(hh).to(self.device)
        w = head.linear.weight if head.linear is not None else head.get_weight()
        return F.linear(h.to(w.device), w).to(self.device)

    # -------------------------------------------------------------- MTP layer

    def _mtp_layer(self, x: torch.Tensor, start_pos: int) -> torch.Tensor:
        """
        One full-attention decoder layer over (B, T, H), writing/reading own KV at
        contiguous absolute positions [start_pos, start_pos+T). B=1 (the drafter is
        single-sequence). Returns post-layer hidden (B, T, H).
        """
        B, T, _ = x.shape
        assert B == 1, "built-in MTP drafter is single-sequence (experimental)"
        w = self._w
        residual = x
        xn = _rms_norm(x, w("mtp.layers.0.input_layernorm.weight"), self.eps)

        q = F.linear(xn, w("mtp.layers.0.self_attn.q_proj.weight"))
        k = F.linear(xn, w("mtp.layers.0.self_attn.k_proj.weight"))
        v = F.linear(xn, w("mtp.layers.0.self_attn.v_proj.weight"))

        qg = q.view(B, T, self.nq, 2 * self.hd)
        q = qg[..., :self.hd].contiguous()
        gate = qg[..., self.hd:].contiguous()
        k = k.view(B, T, self.nkv, self.hd)
        v = v.view(B, T, self.nkv, self.hd)

        q = _rms_norm(q, w("mtp.layers.0.self_attn.q_norm.weight"), self.eps)
        k = _rms_norm(k, w("mtp.layers.0.self_attn.k_norm.weight"), self.eps)

        # Partial NEOX rope on the first rope_dim dims (kernel pairs i, i+rope_dim/2).
        ext_c.rope_(q, self.sin, self.cos, start_pos, self.nq, self.hd, none_tensor, True)
        ext_c.rope_(k, self.sin, self.cos, start_pos, self.nkv, self.hd, none_tensor, True)

        # Write own KV at the contiguous positions (current row).
        r = self._row
        self.k_cache[r, start_pos:start_pos + T] = k[0]
        self.v_cache[r, start_pos:start_pos + T] = v[0]
        kv_len = start_pos + T
        self.kv_len = max(self.kv_len, kv_len)

        # Causal attention over own KV prefix (lower-right), FlashInfer over the
        # paged view of the cache: one decode kernel per draft step, one paged
        # prefill kernel for multi-token passes. GQA handled natively (no fp32
        # upcast / repeat_interleave of the KV prefix).
        ao = self._attn_own_kv(q, kv_len)            # (B, T, nq, hd) fp16
        ao = ao * torch.sigmoid(gate)
        ao = ao.view(B, T, self.nq * self.hd)
        attn_proj = F.linear(ao, w("mtp.layers.0.self_attn.o_proj.weight"))
        x = attn_proj + residual

        residual = x
        xn = _rms_norm(x, w("mtp.layers.0.post_attention_layernorm.weight"), self.eps)
        g = F.linear(xn, w("mtp.layers.0.mlp.gate_proj.weight"))
        u = F.linear(xn, w("mtp.layers.0.mlp.up_proj.weight"))
        d = F.linear(F.silu(g) * u, w("mtp.layers.0.mlp.down_proj.weight"))
        return d + residual

    def _fi_wrappers(self):
        if self._fi_decode is None:
            import flashinfer
            from exllamav2 import attn_backend
            # Allocate OUTSIDE InferenceMode so the wrappers' internal metadata
            # buffers are normal tensors: plan() mutates them from the scheduler
            # thread (begin_row prefill) which is not under InferenceMode.
            with torch.inference_mode(False):
                ws = attn_backend.FlashInferPaged._get_workspace(self.device)
                self._fi_decode = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", backend="fa2")
                self._fi_prefill = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend="fa2")

    def _attn_own_kv(self, q: torch.Tensor, kv_len: int) -> torch.Tensor:
        """q (B, T, nq, hd) fp16, B=1; causal attention over own KV [0, kv_len)."""
        self._fi_wrappers()
        B, T, _, _ = q.shape
        r = self._row
        kp = self.k_cache[r].view(self.npages, self.page_size, self.nkv, self.hd)
        vp = self.v_cache[r].view(self.npages, self.page_size, self.nkv, self.hd)
        pv = (kv_len + self.page_size - 1) // self.page_size
        indptr = torch.tensor([0, pv], dtype=torch.int32, device=self.device)
        indices = torch.arange(pv, dtype=torch.int32, device=self.device)
        lpl = torch.tensor([kv_len - (pv - 1) * self.page_size], dtype=torch.int32, device=self.device)
        if T == 1:
            self._fi_decode.plan(
                indptr=indptr, indices=indices, last_page_len=lpl,
                num_qo_heads=self.nq, num_kv_heads=self.nkv, head_dim=self.hd,
                page_size=self.page_size, pos_encoding_mode="NONE",
                logits_soft_cap=None, sm_scale=self.hd ** -0.5,
                q_data_type=torch.half, kv_data_type=torch.half)
            return self._fi_decode.run(q.view(B, self.nq, self.hd), (kp, vp)).view(B, T, self.nq, self.hd)
        qo_indptr = torch.tensor([0, T], dtype=torch.int32, device=self.device)
        self._fi_prefill.plan(
            qo_indptr=qo_indptr,
            paged_kv_indptr=indptr, paged_kv_indices=indices, paged_kv_last_page_len=lpl,
            num_qo_heads=self.nq, num_kv_heads=self.nkv, head_dim_qk=self.hd,
            page_size=self.page_size, causal=True, pos_encoding_mode="NONE",
            logits_soft_cap=None, sm_scale=self.hd ** -0.5,
            q_data_type=torch.half, kv_data_type=torch.half)
        return self._fi_prefill.run(q.view(T, self.nq, self.hd), (kp, vp)).view(B, T, self.nq, self.hd)

    def _attn_own_kv_batch_decode(self, q: torch.Tensor, kv_lens: list) -> torch.Tensor:
        """Batched T=1 decode: q (B, nq, hd), per-row KV prefix lengths kv_lens.
        One FlashInfer batch-decode over all rows' own-KV pages (vs B scalar runs)."""
        self._fi_wrappers()
        B = q.shape[0]
        kp = self.k_cache.view(self.max_batch * self.npages, self.page_size, self.nkv, self.hd)
        vp = self.v_cache.view(self.max_batch * self.npages, self.page_size, self.nkv, self.hd)
        indptr = [0]
        indices = []
        lpl = []
        for bi in range(B):
            l = max(1, kv_lens[bi])
            pv = (l + self.page_size - 1) // self.page_size
            base = bi * self.npages
            indices.extend(range(base, base + pv))
            indptr.append(indptr[-1] + pv)
            lpl.append(l - (pv - 1) * self.page_size)
        self._fi_decode.plan(
            indptr=torch.tensor(indptr, dtype=torch.int32, device=self.device),
            indices=torch.tensor(indices, dtype=torch.int32, device=self.device),
            last_page_len=torch.tensor(lpl, dtype=torch.int32, device=self.device),
            num_qo_heads=self.nq, num_kv_heads=self.nkv, head_dim=self.hd,
            page_size=self.page_size, pos_encoding_mode="NONE",
            logits_soft_cap=None, sm_scale=self.hd ** -0.5,
            q_data_type=torch.half, kv_data_type=torch.half)
        return self._fi_decode.run(q.view(B, self.nq, self.hd), (kp, vp))

    def _mtp_layer_batch_decode(self, x: torch.Tensor, pos_list: list) -> torch.Tensor:
        """Batched single-token MTP layer: x (B, 1, H), per-row absolute positions."""
        B = x.shape[0]
        w = self._w
        residual = x
        xn = _rms_norm(x, w("mtp.layers.0.input_layernorm.weight"), self.eps)
        q = F.linear(xn, w("mtp.layers.0.self_attn.q_proj.weight"))
        k = F.linear(xn, w("mtp.layers.0.self_attn.k_proj.weight"))
        v = F.linear(xn, w("mtp.layers.0.self_attn.v_proj.weight"))
        qg = q.view(B, 1, self.nq, 2 * self.hd)
        q = qg[..., :self.hd].contiguous()
        gate = qg[..., self.hd:].contiguous()
        k = k.view(B, 1, self.nkv, self.hd)
        v = v.view(B, 1, self.nkv, self.hd)
        q = _rms_norm(q, w("mtp.layers.0.self_attn.q_norm.weight"), self.eps)
        k = _rms_norm(k, w("mtp.layers.0.self_attn.k_norm.weight"), self.eps)
        pos_t = torch.tensor(pos_list, dtype=torch.int32, device=self.device)
        ext_c.rope_(q, self.sin, self.cos, -1, self.nq, self.hd, pos_t, True)
        ext_c.rope_(k, self.sin, self.cos, -1, self.nkv, self.hd, pos_t, True)
        kv_lens = []
        for bi in range(B):
            p = pos_list[bi]
            self.k_cache[bi, p] = k[bi, 0]
            self.v_cache[bi, p] = v[bi, 0]
            self.kv_lens[bi] = max(self.kv_lens[bi], p + 1)
            kv_lens.append(p + 1)
        ao = self._attn_own_kv_batch_decode(q.view(B, self.nq, self.hd), kv_lens)
        ao = ao.view(B, 1, self.nq, self.hd) * torch.sigmoid(gate)
        ao = ao.view(B, 1, self.nq * self.hd)
        x = F.linear(ao, w("mtp.layers.0.self_attn.o_proj.weight")) + residual
        residual = x
        xn = _rms_norm(x, w("mtp.layers.0.post_attention_layernorm.weight"), self.eps)
        g = F.linear(xn, w("mtp.layers.0.mlp.gate_proj.weight"))
        u = F.linear(xn, w("mtp.layers.0.mlp.up_proj.weight"))
        d = F.linear(F.silu(g) * u, w("mtp.layers.0.mlp.down_proj.weight"))
        return d + residual

    def _step_batch(self, tok: torch.Tensor, h: torch.Tensor, pos_list: list):
        """Batched drafter step: tok (B,1), h (B,1,H), per-row positions. Returns
        (logits (B,1,V), next post-norm hidden (B,1,H))."""
        emb = self._embed(tok)
        en = _rms_norm(emb, self._w("mtp.pre_fc_norm_embedding.weight"), self.eps)
        hn = _rms_norm(h, self._w("mtp.pre_fc_norm_hidden.weight"), self.eps)
        x = F.linear(torch.cat([en, hn], dim=-1), self._w("mtp.fc.weight"))
        hl = self._mtp_layer_batch_decode(x, pos_list)
        out = self._norm_out(hl)
        logits = self._head_logits(out)
        return logits, out

    def _norm_out(self, h: torch.Tensor) -> torch.Tensor:
        return _rms_norm(h, self._w("mtp.norm.weight"), self.eps)

    def _target_hidden(self, h: torch.Tensor) -> torch.Tensor:
        # The driver pipes fp32 states; the drafter is fp16.
        if self.target_norm_w is not None and os.environ.get("EXL2_MTP_TARGET_NORM", "1") != "0":
            return _rms_norm(h, self.target_norm_w, self.eps).half()
        return h.half()

    def _step(self, tok: torch.Tensor, h: torch.Tensor, position: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        One drafter step. tok (B, 1) ids, h (B, 1, H) post-norm hidden, absolute
        position. Returns (logits (B, 1, vocab), next post-norm hidden (B, 1, H)).
        """
        emb = self._embed(tok)
        en = _rms_norm(emb, self._w("mtp.pre_fc_norm_embedding.weight"), self.eps)
        hn = _rms_norm(h, self._w("mtp.pre_fc_norm_hidden.weight"), self.eps)
        x = F.linear(torch.cat([en, hn], dim=-1), self._w("mtp.fc.weight"))
        hl = self._mtp_layer(x, position)
        out = self._norm_out(hl)
        logits = self._head_logits(out)
        return logits, out

    # ---------------------------------------------------- streaming interface

    @property
    def kv_len(self):
        return self.kv_lens[self._row]

    @kv_len.setter
    def kv_len(self, value):
        self.kv_lens[self._row] = int(value)

    def reset(self):
        self.kv_len = 0

    @torch.inference_mode()
    def prefill(self, ids: torch.Tensor, target_states: torch.Tensor):
        """
        Draft-extend: build the MTP layer's KV over the given positions using the
        target's per-position post-final-norm states. ids (1, T) and target_states
        (1, T, H) cover the SAME positions [0, T); the caller forwards prompt[:, :-1]
        so the last prompt token's entry is created by the first draft step instead.
        """
        self.reset()
        L = ids.shape[1]
        if L == 0:
            return
        chunk = 1024
        for s in range(0, L, chunk):
            e = min(s + chunk, L)
            tok = ids[:, s:e].to(self.device)
            h = self._target_hidden(target_states[:, s:e].to(self.device))
            emb = self._embed(tok)
            en = _rms_norm(emb, self._w("mtp.pre_fc_norm_embedding.weight"), self.eps)
            hn = _rms_norm(h, self._w("mtp.pre_fc_norm_hidden.weight"), self.eps)
            x = F.linear(torch.cat([en, hn], dim=-1), self._w("mtp.fc.weight"))
            self._mtp_layer(x, s)

    def gather_target(self, cache):
        # Built-in MTP keeps its own KV; nothing to gather from the target.
        pass

    @torch.inference_mode()
    def draft_window(self, base_tok: torch.Tensor, base_state: torch.Tensor, pos: int, num_tokens: int):
        """
        Greedy autoregressive draft of `num_tokens` tokens starting at frontier
        position `pos` (the position the first draft token will occupy). base_tok
        (1, 1) is the last committed token; base_state (1, 1, H) its post-norm
        hidden. Own KV is advanced provisionally then rewound to `pos` so the
        verify/commit path can re-advance it over accepted tokens.
        """
        kv_save = self.kv_len
        tok = base_tok.to(self.device)
        h = self._target_hidden(base_state.to(self.device))
        drafts = []
        # Mode-B contract (MTPMPDriver): base_tok is the UNCOMMITTED bonus at `pos`;
        # process it at pos (its KV row is fresh, beyond kv_len) and predict pos+1.
        # Each step processes its input at p and predicts the token at p+1.
        p = pos
        for _ in range(num_tokens):
            logits, h = self._step(tok, h, p)
            tok = logits.argmax(dim=-1)
            drafts.append(tok)
            p += 1
        # Rewind own KV: the committed prefix ends at pos-1.
        self.kv_len = kv_save
        return torch.cat(drafts, dim=-1), None

    @torch.inference_mode()
    def commit(self, ids: torch.Tensor, target_states: torch.Tensor, pos: int):
        """
        Advance own KV over committed tokens (accepted drafts + bonus) using the
        target's post-norm states at those positions. ids (1, n), states (1, n, H),
        pos = absolute position of ids[0].
        """
        n = ids.shape[1]
        if n == 0:
            return
        tok = ids.to(self.device)
        h = self._target_hidden(target_states.to(self.device))
        emb = self._embed(tok)
        en = _rms_norm(emb, self._w("mtp.pre_fc_norm_embedding.weight"), self.eps)
        hn = _rms_norm(h, self._w("mtp.pre_fc_norm_hidden.weight"), self.eps)
        x = F.linear(torch.cat([en, hn], dim=-1), self._w("mtp.fc.weight"))
        self._mtp_layer(x, pos)

    def rewind(self, pos: int):
        """Truncate own KV to `pos` tokens (after a rejected verify tail)."""
        self.kv_len = min(self.kv_len, pos)

    # ---------------------------------------------------- multi-batch interface
    # The target verify is batched + graphed by MTPMPBatchDriver; the drafter runs
    # per-row (each row owns an independent KV slice). draft_window_batch loops the
    # verified scalar draft over rows -- correct by construction, the expensive
    # target pass stays batched.

    def gather_target_batch(self, rows):
        # Built-in drafter keeps its own per-row KV; nothing to gather.
        pass

    def prefill_row(self, row: int, ids: torch.Tensor, target_states: torch.Tensor):
        self._row = row
        self.prefill(ids, target_states)

    def reset_row(self, row: int):
        self.kv_lens[row] = 0

    @torch.inference_mode()
    def draft_window_batch(self, base_tok: torch.Tensor, base_state: torch.Tensor,
                           pos: list, num_tokens: int):
        # True batched draft: one FI batch-decode per step over all rows (not B
        # scalar chains). Own KV advanced provisionally then rewound to the frontier.
        B = base_tok.shape[0]
        kv_save = list(self.kv_lens[:B])
        if self._draft_graph_enabled and num_tokens == self.num_draft_tokens:
            g = self._draft_window_graph(base_tok, base_state, pos, B)
            if g is not None:
                self.kv_lens[:B] = kv_save
                return g
        tok = base_tok.to(self.device)
        h = self._target_hidden(base_state.to(self.device))
        p = list(pos)
        drafts = []
        for _ in range(num_tokens):
            logits, h = self._step_batch(tok, h, p)
            tok = logits.argmax(dim=-1)
            drafts.append(tok)
            p = [pi + 1 for pi in p]
        self.kv_lens[:B] = kv_save
        return torch.cat(drafts, dim=-1).cpu()

    # ---------------------------------------------------- whole-window draft graph
    # Captures the W-step batched chain into one CUDA graph (EXL2_MTP_DRAFT_GRAPH,
    # default on for the built-in drafter). Own-KV writes use ext_c.kv_write with a
    # device pos buffer (incremented inside the graph); attention uses W graph-mode
    # FI batch-decode wrappers replanned per round outside the graph (kv_len grows
    # one per step). Capture failure falls back to the eager batched chain.

    def _ensure_draft_graph(self, B: int):
        ent = self._draft_graphs.get(B)
        if ent is not None:
            return ent
        if B in self._draft_graph_failed:
            return None
        try:
            import flashinfer
            from exllamav2 import attn_backend
            dev = self.device
            H = self.hidden_size
            W = self.num_draft_tokens
            page = self.page_size
            ws = attn_backend.FlashInferPaged._get_workspace(dev)
            kp = self.k_cache.view(self.max_batch * self.npages, page, self.nkv, self.hd)
            vp = self.v_cache.view(self.max_batch * self.npages, page, self.nkv, self.hd)

            def mk_wrap():
                return flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                    ws, "NHD", use_cuda_graph=True, backend="fa2",
                    paged_kv_indptr_buffer=torch.zeros(B + 1, dtype=torch.int32, device=dev),
                    paged_kv_indices_buffer=torch.empty(B * self.npages, dtype=torch.int32, device=dev),
                    paged_kv_last_page_len_buffer=torch.zeros(B, dtype=torch.int32, device=dev))

            with torch.inference_mode(False):
                ent = {
                    "graph": None,
                    "wraps": [mk_wrap() for _ in range(W)],
                    "state": torch.empty((B, 1, H), dtype=torch.half, device=dev),
                    "id_in": torch.empty((B, 1), dtype=torch.long, device=dev),
                    "ids": torch.empty((B, W), dtype=torch.long, device=dev),
                    "pos": torch.zeros((B,), dtype=torch.int32, device=dev),
                    "kp": kp, "vp": vp,
                }
                ent["id_in"].zero_()
                ent["state"].zero_()
                ent["pos"].fill_(1)
                # Plan each step's wrapper for the capture-time lengths (pos=1 -> kv_len
                # 2..W+1); replanned per round before replay.
                for k in range(W):
                    self._plan_graph_wrap(ent["wraps"][k], [2 + k] * B, B)

                def step_fn():
                    tok = ent["id_in"]
                    h = ent["state"]
                    p = ent["pos"]
                    w = self._w
                    for k in range(W):
                        emb = self._embed(tok)
                        en = _rms_norm(emb, w("mtp.pre_fc_norm_embedding.weight"), self.eps)
                        hn = _rms_norm(h, w("mtp.pre_fc_norm_hidden.weight"), self.eps)
                        x = F.linear(torch.cat([en, hn], dim=-1), w("mtp.fc.weight"))
                        residual = x
                        xn = _rms_norm(x, w("mtp.layers.0.input_layernorm.weight"), self.eps)
                        q = F.linear(xn, w("mtp.layers.0.self_attn.q_proj.weight"))
                        kk = F.linear(xn, w("mtp.layers.0.self_attn.k_proj.weight"))
                        vv = F.linear(xn, w("mtp.layers.0.self_attn.v_proj.weight"))
                        qg = q.view(B, 1, self.nq, 2 * self.hd)
                        q = qg[..., :self.hd].contiguous()
                        gate = qg[..., self.hd:].contiguous()
                        kk = kk.view(B, 1, self.nkv, self.hd)
                        vv = vv.view(B, 1, self.nkv, self.hd)
                        q = _rms_norm(q, w("mtp.layers.0.self_attn.q_norm.weight"), self.eps)
                        kk = _rms_norm(kk, w("mtp.layers.0.self_attn.k_norm.weight"), self.eps)
                        ext_c.rope_(q, self.sin, self.cos, -1, self.nq, self.hd, p, True)
                        ext_c.rope_(kk, self.sin, self.cos, -1, self.nkv, self.hd, p, True)
                        ext_c.kv_write(kk, vv, self.k_cache, self.v_cache, p, B, 1,
                                       self.nkv, self.hd, none_tensor)
                        ao = ent["wraps"][k].run(q.view(B, self.nq, self.hd), (kp, vp))
                        ao = ao.view(B, 1, self.nq, self.hd) * torch.sigmoid(gate)
                        ao = ao.view(B, 1, self.nq * self.hd)
                        x = F.linear(ao, w("mtp.layers.0.self_attn.o_proj.weight")) + residual
                        residual = x
                        xn = _rms_norm(x, w("mtp.layers.0.post_attention_layernorm.weight"), self.eps)
                        gg = F.linear(xn, w("mtp.layers.0.mlp.gate_proj.weight"))
                        uu = F.linear(xn, w("mtp.layers.0.mlp.up_proj.weight"))
                        dd = F.linear(F.silu(gg) * uu, w("mtp.layers.0.mlp.down_proj.weight"))
                        hl = dd + residual
                        out = self._norm_out(hl)
                        logits = self._head_logits(out)
                        tok = logits.argmax(dim=-1)
                        ent["ids"][:, k:k + 1].copy_(tok)
                        h = out
                        p = p + 1
                    ent["pos_final"] = p

                # Side-stream warmup (settles cuBLAS workspaces + FI graph-mode run),
                # then capture into a shared pool (assistant-drafter pattern).
                with torch.cuda.device(dev):
                    s = torch.cuda.Stream(dev)
                    s.wait_stream(torch.cuda.current_stream(dev))
                    with torch.cuda.stream(s):
                        for _ in range(3):
                            step_fn()
                    torch.cuda.current_stream(dev).wait_stream(s)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=torch.cuda.graph_pool_handle()):
                        step_fn()
                ent["graph"] = g
            self._draft_graphs[B] = ent
            print(f"[mtp-builtin] captured {W}-step batch draft graph (B={B})", flush=True)
            return ent
        except Exception as e:
            self._draft_graph_failed.add(B)
            print(f"[mtp-builtin] draft graph capture failed B={B} "
                  f"({type(e).__name__}: {e}); eager fallback", flush=True)
            return None

    def _plan_graph_wrap(self, wrap, kv_lens: list, B: int):
        indptr = [0]
        indices = []
        lpl = []
        for bi in range(B):
            l = max(1, kv_lens[bi])
            pv = (l + self.page_size - 1) // self.page_size
            base = bi * self.npages
            indices.extend(range(base, base + pv))
            indptr.append(indptr[-1] + pv)
            lpl.append(l - (pv - 1) * self.page_size)
        wrap.plan(
            indptr=torch.tensor(indptr, dtype=torch.int32, device=self.device),
            indices=torch.tensor(indices, dtype=torch.int32, device=self.device),
            last_page_len=torch.tensor(lpl, dtype=torch.int32, device=self.device),
            num_qo_heads=self.nq, num_kv_heads=self.nkv, head_dim=self.hd,
            page_size=self.page_size, pos_encoding_mode="NONE",
            logits_soft_cap=None, sm_scale=self.hd ** -0.5,
            q_data_type=torch.half, kv_data_type=torch.half)

    def _draft_window_graph(self, base_tok, base_state, pos, B):
        ent = self._ensure_draft_graph(B)
        if ent is None:
            return None
        W = self.num_draft_tokens
        # Per-round host plans: step k attends over kv_len = pos + k + 1.
        for k in range(W):
            self._plan_graph_wrap(ent["wraps"][k], [p + k + 1 for p in pos], B)
        ent["id_in"].copy_(base_tok.to(self.device))
        ent["state"].copy_(self._target_hidden(base_state.to(self.device)))
        ent["pos"].copy_(torch.tensor(pos, dtype=torch.int32, device=self.device))
        ent["graph"].replay()
        return ent["ids"].cpu()

    def commit_batch(self, rows: list, ids_list: list, states_list: list, pos_list: list):
        for bi, r in enumerate(rows):
            self._row = bi
            self.commit(ids_list[bi], states_list[bi], pos_list[bi])

    def rewind_batch(self, rows: list, pos_list: list):
        for bi, r in enumerate(rows):
            self.kv_lens[bi] = min(self.kv_lens[bi], pos_list[bi])

    def rewind_row(self, row: int, n: int):
        self.kv_lens[row] = min(self.kv_lens[row], n)
