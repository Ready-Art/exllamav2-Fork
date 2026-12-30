from __future__ import annotations
import os
import torch
import torch.nn.functional as F
from torch import nn
from exllamav2.stloader import STFile
from exllamav2.ext import exllamav2_ext as ext_c, none_tensor
from exllamav2.compat import safe_move_tensor
from exllamav2.capture_gate import capture_gate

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
# The mtp.* tensors are copied through the converter unquantized (fp16). Opt-in
# INT8 weight-only GEMVs (EXL2_MTP_INT8_W), an INT8 own-KV copy read by the
# int8_decode kernel on T=1 draft steps (EXL2_MTP_INT8_KV), and a frequency-subset
# sparse draft head (sparse_draft_head) mirror the assistant drafter's knobs;
# verification always uses the target's full head, so the output distribution is
# unaffected -- only the acceptance rate can move.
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
        sparse_head_columns: int = 0,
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

        self._vram_trace = os.environ.get("EXL2_VRAM_TRACE", "1") != "0"
        self._vram_stage("init start (target loaded, drafter empty)")

        self.weights = {}
        self._load_weights()
        for k in _NORM_KEYS:
            self.weights[k] = (self.weights[k].float() + 1.0).half()
        self._vram_stage("layer weights fp16")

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

        # On MP the master's embedding/lm_head are VOCAB-SHARDED. EXL2_MTP_TP
        # (multi-GPU drafter, opt-in): the full HEAD is NOT copied to the master --
        # the rare full-head uses (sparse probe / rebuild / inactive fallback) fan
        # out to the workers' vocab shards via the process group (self._pg, set by
        # BuiltinMTPMPAdapter). The hot draft path keeps the small sparse subset on
        # the master, so draft tok/s is unchanged. The embed copy stays for now.
        self._tp_head = os.environ.get("EXL2_MTP_TP", "0") != "0"
        self._pg = None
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
        if getattr(head, "_tp_vocab_parallel", False) and not self._tp_head:
            key = self.cfg.arch.lm_prefix + "lm_head.weight"
            fn = self.cfg.tensor_file_map.get(key)
            if fn is not None:
                st = STFile.open(fn, keymap=self.cfg.arch.keymap)
                self._full_head = st.get_tensor(key, device=self.device).half()
        self._vram_stage("full embed/head copies")

        # Weight-only quant opt-ins (default OFF, fp16 path unchanged), same env
        # flags as the assistant drafter:
        #   EXL2_MTP_WEIGHTS / legacy EXL2_MTP_INT8_W -- weight-only INT8/INT4 GEMVs
        #                       (mtp_int8_gemm / mtp_int4_gemm, m <= 8); fp16
        #                       originals kept for prefill (m > 8) + sparse
        #                       head rebuild/probe. INT8 = legacy per-output-row;
        #                       INT4 = per-group(32) packed nibbles.
        #   EXL2_MTP_INT8_KV -- INT8 copy of the drafter's OWN K/V, read by the
        #                       int8_decode kernel on the T=1 draft steps (halves
        #                       the long-context own-KV read). fp16 stays the
        #                       write path + the T>1 prefill/commit attention
        #                       source; adds ~50% of the own-KV VRAM.
        from exllamav2.weight_quant import resolve_weight_mode
        self._w_mode = resolve_weight_mode("EXL2_MTP_WEIGHTS", "EXL2_MTP_INT8_W")
        self._int8_w = self._w_mode == "int8"
        self._int4_w = self._w_mode == "int4"
        self._q6_w = self._w_mode == "q6"
        self._int8_kv = os.environ.get("EXL2_MTP_INT8_KV", "0") != "0"
        # Per-group INT8 KV along head_dim (EXL2_MTP_KV_GROUP, default 0 = legacy
        # per-(token,head)). Same granularity fix as the target's EXL2_KV_INT8_GROUP
        # and EAGLE's EXL2_EAGLE_KV_GROUP: one scale per group of dims keeps
        # outlier-heavy K/V rows accurate instead of coarsely quantized under a
        # single hd-wide scale. Requires hd % group == 0.
        self._kv_group = int(os.environ.get("EXL2_MTP_KV_GROUP", "0"))
        if self._kv_group <= 0 or self._kv_group >= self.hd or self.hd % self._kv_group:
            self._kv_group = 0
        self._kv_ng = self.hd // self._kv_group if self._kv_group else 1
        self._w8 = {}
        self._w4 = {}
        self._w6 = {}

        # Sparse draft head (opt-in): frequency-subset vocab columns for the draft
        # argmax; verification keeps the target's full head. Needs a full fp16 head
        # on the drafter device (subset rebuild + miss-gate probe read it).
        self.sparse = None
        if sparse_head_columns > 0:
            from exllamav2.sparse_head import SparseHead, stats_key_for
            from exllamav2.weight_quant import resolve_sparse_weight_mode
            _smode = resolve_sparse_weight_mode(self._w_mode)
            _skey = stats_key_for(getattr(self.cfg, "model_dir", "model"), self.cfg.vocab_size)
            if self._tp_head:
                # Distributed full head: subset rows + probe logits fetched from the
                # workers' vocab shards (no full copy on master).
                self.sparse = SparseHead(
                    None, sparse_head_columns, _skey, self.cfg.vocab_size,
                    self.device, int8=(_smode == "int8"), int4=(_smode == "int4"),
                    q6=(_smode == "q6"),
                    full_logits_fn=self._tp_full_logits, full_rows_fn=self._tp_full_rows)
            else:
                if self._full_head is None:
                    key = self.cfg.arch.lm_prefix + "lm_head.weight"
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
                        int4=(_smode == "int4"), q6=(_smode == "q6"))
                else:
                    print("[mtp-builtin] sparse_draft_head needs an fp16 lm_head in the "
                          "checkpoint; staying full head", flush=True)

        self._vram_stage("sparse head")

        if self._int8_w or self._int4_w:
            self._quantize_weights()
        self._vram_stage("int8 weight copies")

        # Own K/V cache for the single MTP attention layer. Allocated OUTSIDE
        # InferenceMode (mtp_drafter convention): __init__ runs under the loader's
        # mode, but the job thread mutates these in place -- inference tensors
        # forbid that outside the mode. Depth rounded to whole 128-token pages so
        # the cache doubles as a FlashInfer paged KV tensor (NHD page layout).
        self.page_size = 128
        self.max_seq_len = ((self.max_seq_len + self.page_size - 1) // self.page_size) * self.page_size
        self.npages = self.max_seq_len // self.page_size
        with torch.inference_mode(False):
            # INT8 PRIMARY (opt-in EXL2_MTP_INT8_KV): the INT8 tensors are the ONLY
            # full-depth own-KV storage -- NO persistent fp16 shadow (the user's
            # hard rule, same as the target KV). fp16 exists solely as TRANSIENT
            # prefill staging (self._pf_k/v), allocated around prefill and freed at
            # its end; commit (T<=W+1) and draft (T=1) read INT8 kernels directly.
            # fp16 mode (int8_kv off): full-depth fp16 k_cache/v_cache as before.
            self.k8 = self.v8 = self.ks = self.vs = None
            self._i8_kvl = None
            self._i8_po = self._i8_pl = None
            self._i8_ver_bufs = {}
            self._pf_k = self._pf_v = None
            self._pf_depth = 0
            if self._int8_kv:
                self.k_cache = self.v_cache = None
                self.k8 = torch.zeros((max_batch, self.max_seq_len, self.nkv, self.hd), dtype=torch.int8, device=self.device)
                self.v8 = torch.zeros((max_batch, self.max_seq_len, self.nkv, self.hd), dtype=torch.int8, device=self.device)
                _ss = (max_batch, self.max_seq_len, self.nkv, self._kv_ng) if self._kv_group \
                    else (max_batch, self.max_seq_len, self.nkv)
                self.ks = torch.zeros(_ss, dtype=torch.half, device=self.device)
                self.vs = torch.zeros(_ss, dtype=torch.half, device=self.device)
                if self._kv_group:
                    print(f"[mtp-builtin] per-group own-KV scales: "
                          f"EXL2_MTP_KV_GROUP={self._kv_group}", flush=True)
                self._i8_kvl = torch.zeros((max_batch,), dtype=torch.int32, device=self.device)
                splits = max(8, min(256, self.max_seq_len // 512))
                self._i8_splits = splits
                self._i8_po = torch.empty((max_batch, splits, self.nq, self.hd), dtype=torch.float32, device=self.device)
                self._i8_pl = torch.empty((max_batch, splits, self.nq, 2), dtype=torch.float32, device=self.device)
            else:
                self.k_cache = torch.zeros((max_batch, self.max_seq_len, self.nkv, self.hd), dtype=torch.half, device=self.device)
                self.v_cache = torch.zeros((max_batch, self.max_seq_len, self.nkv, self.hd), dtype=torch.half, device=self.device)
        self._vram_stage("own KV (fp16 write path + int8 copy)")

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
        self._draft_graph_enabled = os.environ.get("EXL2_MTP_DRAFT_GRAPH", "1") != "0"
        self._draft_graphs = {}
        self._draft_graph_failed = set()

        # RoPE tables: same geometry as the target's full-attention layers.
        self._build_rope()
        self._vram_stage("init done (rope built)")

    def _vram_stage(self, label):
        if getattr(self, "_vram_trace", False):
            a = torch.cuda.memory_allocated(self.device) / 1024 ** 2
            r = torch.cuda.memory_reserved(self.device) / 1024 ** 2
            print(f"[mtp-builtin][vram] {label}: alloc {a:.0f} MiB "
                  f"reserved {r:.0f} MiB", flush=True)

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

    def _tp_full_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Distributed full-head logits (workers' vocab shards + VC allgather)."""
        shp = h.shape
        # Fanout assembles on the master device; move to the drafter device so
        # draft_device != 0 doesn't mix devices in probe/argmax.
        return self._pg.draft_head_logits(h.reshape(-1, shp[-1])).view(*shp[:-1], -1).to(self.device)

    def _tp_full_rows(self, ids: torch.Tensor) -> torch.Tensor:
        """Distributed full-head rows for the sparse subset rebuild."""
        return self._pg.draft_head_rows(ids).to(self.device)

    def _head_logits(self, h: torch.Tensor) -> torch.Tensor:
        if self._tp_head:
            return self._tp_full_logits(h)
        if getattr(self, "_full_head", None) is not None:
            return self._lin(h.to(self._full_head.device), self._full_head).to(self.device)
        head = self.model.modules[self.model.head_layer_idx]
        if head.q_handle is not None:
            # Quantized head: run through the module on its device.
            hh = safe_move_tensor(h, head.device())
            return head.forward(hh).to(self.device)
        if getattr(head, "_head_int8", False):
            hh = safe_move_tensor(h, head.device()).reshape(-1, h.shape[-1])
            return head.head_int8_matmul(hh).view(*h.shape[:-1], -1).to(self.device)
        w = head.linear.weight if head.linear is not None else head.get_weight()
        return F.linear(h.to(w.device), w).to(self.device)

    # -------------------------------------------------------------- INT8 / sparse

    def _quantize_weights(self):
        """Weight-only quant for every drafter GEMV weight. INT8 = per-output-row
        symmetric + fp16 scale (assistant-drafter scheme); INT4 = per-group(32)
        packed nibbles. fp16 originals stay: prefill/commit run m > 8 through
        them, and the sparse head rebuilds from the full head."""
        from exllamav2.mtp_drafter import Gemma4AssistantDrafter
        ws = [self.weights[k] for k in (
            "mtp.fc.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
            "mtp.layers.0.self_attn.k_proj.weight",
            "mtp.layers.0.self_attn.v_proj.weight",
            "mtp.layers.0.self_attn.o_proj.weight",
            "mtp.layers.0.mlp.gate_proj.weight",
            "mtp.layers.0.mlp.up_proj.weight",
            "mtp.layers.0.mlp.down_proj.weight",
        )]
        if getattr(self, "_full_head", None) is not None:
            ws.append(self._full_head)
        if self._q6_w:
            from exllamav2.weight_quant import quantize_q6, q6_group_for
            with torch.inference_mode(False):
                for w in ws:
                    grp = q6_group_for(w.shape[1])
                    if grp == 0:
                        print(f"[mtp-builtin] Q6 needs K % 4 == 0 (got {w.shape[1]}); "
                              f"staying fp16", flush=True)
                        self._q6_w = False
                        return
                    self._w6[id(w)] = (*quantize_q6(w, grp), grp)
            print(f"[mtp-builtin] Q6 weight-only GEMVs enabled ({len(ws)} matrices, "
                  f"per-group(32))", flush=True)
            return
        if self._int4_w:
            from exllamav2.weight_quant import quantize_int4, int4_group_for
            with torch.inference_mode(False):
                for w in ws:
                    grp = int4_group_for(w.shape[1])
                    if grp == 0:
                        print(f"[mtp-builtin] INT4 needs K % 8 == 0 (got {w.shape[1]}); "
                              f"staying fp16", flush=True)
                        self._int4_w = False
                        return
                    self._w4[id(w)] = (*quantize_int4(w, grp), grp)
            print(f"[mtp-builtin] INT4 weight-only GEMVs enabled ({len(ws)} matrices, "
                  f"per-group(32))", flush=True)
            return
        with torch.inference_mode(False):
            for w in ws:
                self._w8[id(w)] = Gemma4AssistantDrafter._quant_rows(w)
        print(f"[mtp-builtin] INT8 weight-only GEMVs enabled ({len(ws)} matrices)",
              flush=True)

    def _lin(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """x @ w.t() with the INT8/INT4 weight-only kernel when quantized (m <= 8)."""
        shp = x.shape
        if x.numel() // shp[-1] <= 8:
            if self._q6_w:
                e = self._w6.get(id(w))
                if e is not None:
                    return ext_c.mtp_q6_gemm(
                        x.reshape(-1, shp[-1]).contiguous(), e[0], e[1],
                        e[2]).view(*shp[:-1], w.shape[0])
            elif self._int4_w:
                e = self._w4.get(id(w))
                if e is not None:
                    return ext_c.mtp_int4_gemm(
                        x.reshape(-1, shp[-1]).contiguous(), e[0], e[1],
                        e[2]).view(*shp[:-1], w.shape[0])
            elif self._int8_w:
                e = self._w8.get(id(w))
                if e is not None:
                    return ext_c.mtp_int8_gemm(
                        x.reshape(-1, shp[-1]).contiguous(), e[0], e[1]).view(*shp[:-1], w.shape[0])
        return F.linear(x, w)

    def _draft_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Draft-head logits: the sparse subset when active, else the full head.
        Verification always uses the target's full head -- output is unaffected."""
        sp = self.sparse
        if sp is not None and sp.active:
            return sp.logits(h)
        return self._head_logits(h)

    def _argmax_draft(self, logits: torch.Tensor) -> torch.Tensor:
        tok = logits.argmax(dim=-1)
        sp = self.sparse
        if sp is not None and sp.active:
            tok = sp.map_ids(tok)
        return tok

    def observe_tokens(self, ids: torch.Tensor):
        if self.sparse is not None:
            self.sparse.observe(ids)
            if self.sparse.warmed:
                self.refresh_sparse_head()

    def refresh_sparse_head(self):
        """Job-boundary subset rebuild (driver begin/begin_row). A changed subset
        invalidates captured draft graphs (the subset GEMM is baked into them).
        Also fires on the cold-start warm-up swap (SparseHead.warmed)."""
        if self.sparse is not None and (self.sparse.rebuild() or self.sparse.warmed):
            self.sparse.warmed = False
            self._sparse_warmed = True
            self._draft_graphs.clear()

    def _i8_attn_decode(self, q: torch.Tensor, kv_lens: list, row: int = None) -> torch.Tensor:
        """INT8 own-KV flash-decode (T=1). q (B, nq, hd) normed + RoPE'd; per-row
        KV prefix lengths. row=None: physical rows 0..B-1 (batched draft); else
        the single physical cache row (scalar draft on a multi-batch cache)."""
        B = q.shape[0]
        if row is not None:
            k8, v8 = self.k8[row:row + 1], self.v8[row:row + 1]
            ks, vs = self.ks[row:row + 1], self.vs[row:row + 1]
        else:
            k8, v8, ks, vs = self.k8, self.v8, self.ks, self.vs
        self._i8_kvl[:B].copy_(torch.tensor(kv_lens, dtype=torch.int32, device=self.device))
        o = torch.empty(B, self.nq, self.hd, device=self.device, dtype=torch.half)
        ext_c.int8_decode(q.contiguous(), k8, v8, ks, vs, o,
                          self._i8_po[:B], self._i8_pl[:B], self._i8_kvl[:B],
                          B, self.nq, self.nkv, self._i8_splits,
                          self.hd ** -0.5, self.hd, none_tensor, self._kv_group)
        return o

    def _i8_attn_verify(self, q: torch.Tensor, kv_len: int, row: int) -> torch.Tensor:
        """INT8-primary T>1 attention (commit window, q_len<=W+1) over own KV.
        q (1, T, nq, hd) normed + RoPE'd; reads k8/v8[row] directly (no fp16).
        Causal frontier kv_len - T + r + 1, same contract as the target verify
        (int8_attn_fast warp kernel serves hd256 / any q_len)."""
        T = q.shape[1]
        hr = self.nq * T
        b = self._i8_ver_bufs.get(T)
        if b is None:
            with torch.inference_mode(False):
                b = (torch.empty(1, self._i8_splits, hr, self.hd, dtype=torch.float32, device=self.device),
                     torch.empty(1, self._i8_splits, hr, 2, dtype=torch.float32, device=self.device),
                     torch.empty(1, T, self.nq, self.hd, dtype=torch.half, device=self.device))
            self._i8_ver_bufs[T] = b
        po, pl, o = b
        kvl = torch.tensor([kv_len], dtype=torch.int32, device=self.device)
        ext_c.int8_attn_fast(q.contiguous(), self.k8[row:row + 1], self.v8[row:row + 1],
                             self.ks[row:row + 1], self.vs[row:row + 1], o, po, pl, kvl,
                             1, T, self.nq, self.nkv, self._i8_splits,
                             self.hd ** -0.5, self.hd, none_tensor, self._kv_group)
        return o

    # ------------------------------------------- INT8-primary transient prefill staging
    # fp16 own-KV exists ONLY between _pf_begin and _pf_end (prefill attention reads
    # fp16 FI paged-prefill; the int8 verify kernel's partials explode at chunk q_len).
    # Freed at prefill end -> steady-state own-KV is INT8-only, no fp16 shadow.

    def _pf_begin(self, needed: int):
        if not self._int8_kv:
            return
        depth = ((max(needed, self.page_size) + self.page_size - 1) // self.page_size) * self.page_size
        depth = min(depth, self.max_seq_len)
        with torch.inference_mode(False):
            if self.k_cache is None or self.k_cache.shape[1] < depth:
                self.k_cache = torch.zeros((self.max_batch, depth, self.nkv, self.hd), dtype=torch.half, device=self.device)
                self.v_cache = torch.zeros((self.max_batch, depth, self.nkv, self.hd), dtype=torch.half, device=self.device)
                # Fresh staging lost the fp16 prefix; restore the prefilling row's
                # committed prefix from INT8 (continuation prefill).
                r = self._row
                n = min(self.kv_lens[r], depth)
                if n > 0:
                    ext_c.kv_dequant(self.k8[r], self.v8[r], self.ks[r], self.vs[r],
                                     self.k_cache[r, :n], self.v_cache[r, :n],
                                     0, n, self.nkv, self.hd, self._kv_group)
        torch.cuda.synchronize(self.device)

    def _pf_end(self):
        if not self._int8_kv:
            return
        self.k_cache = self.v_cache = None
        torch.cuda.empty_cache()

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

        q = self._lin(xn, w("mtp.layers.0.self_attn.q_proj.weight"))
        k = self._lin(xn, w("mtp.layers.0.self_attn.k_proj.weight"))
        v = self._lin(xn, w("mtp.layers.0.self_attn.v_proj.weight"))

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

        # Write own KV at the contiguous positions (current row). INT8-primary:
        # quantize straight into k8/v8 (the only full-depth storage); fp16 staging
        # is written only while a prefill is active (self.k_cache not None).
        r = self._row
        if self._int8_kv:
            ext_c.kv_quant_chunk(k[0], v[0], self.k8[r:r + 1], self.v8[r:r + 1],
                                 self.ks[r:r + 1], self.vs[r:r + 1],
                                 start_pos, T, self.nkv, self.hd, self._kv_group)
            if self.k_cache is not None:
                self.k_cache[r, start_pos:start_pos + T] = k[0]
                self.v_cache[r, start_pos:start_pos + T] = v[0]
        else:
            self.k_cache[r, start_pos:start_pos + T] = k[0]
            self.v_cache[r, start_pos:start_pos + T] = v[0]
        kv_len = start_pos + T
        self.kv_len = max(self.kv_len, kv_len)

        # Causal attention over own KV prefix (lower-right). INT8-primary: T=1 draft
        # reads int8_decode; T>1 commit reads int8_attn_fast directly (no fp16);
        # T>1 prefill reads the transient fp16 staging via FlashInfer (the int8
        # verify partials explode at chunk q_len). fp16 mode: FlashInfer paged view.
        if T == 1 and self._int8_kv:
            ao = self._i8_attn_decode(q.view(B, self.nq, self.hd), [kv_len], row=r)
            ao = ao.view(B, T, self.nq, self.hd)
        elif self._int8_kv and self.k_cache is None:
            ao = self._i8_attn_verify(q, kv_len, r)   # (B, T, nq, hd) INT8 primary
        else:
            ao = self._attn_own_kv(q, kv_len)         # (B, T, nq, hd) fp16 staging
        ao = ao * torch.sigmoid(gate)
        ao = ao.view(B, T, self.nq * self.hd)
        attn_proj = self._lin(ao, w("mtp.layers.0.self_attn.o_proj.weight"))
        x = attn_proj + residual

        residual = x
        xn = _rms_norm(x, w("mtp.layers.0.post_attention_layernorm.weight"), self.eps)
        g = self._lin(xn, w("mtp.layers.0.mlp.gate_proj.weight"))
        u = self._lin(xn, w("mtp.layers.0.mlp.up_proj.weight"))
        d = self._lin(F.silu(g) * u, w("mtp.layers.0.mlp.down_proj.weight"))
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
        from exllamav2 import attn_backend
        if not attn_backend.has_flashinfer:
            return self._attn_own_kv_torch(q, kv_len)
        self._fi_wrappers()
        B, T, _, _ = q.shape
        r = self._row
        kp = self.k_cache[r].view(-1, self.page_size, self.nkv, self.hd)
        vp = self.v_cache[r].view(-1, self.page_size, self.nkv, self.hd)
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

    def _attn_own_kv_torch(self, q: torch.Tensor, kv_len: int, row: int | None = None) -> torch.Tensor:
        """No-FlashInfer fallback (Windows) for _attn_own_kv: causal GQA over the own-KV
        prefix [0, kv_len) as fp32 masked matmul. Same contract as the FI paged wrappers
        (sm_scale hd**-0.5, pos_encoding_mode NONE -- q/k already RoPE'd, lower-right
        causal alignment: query i sits at absolute position kv_len - T + i).
        q (1, T, nq, hd); returns (1, T, nq, hd)."""
        r = self._row if row is None else row
        T = q.shape[1]
        nq, nkv, hd = self.nq, self.nkv, self.hd
        g = nq // nkv
        k = self.k_cache[r, :kv_len].permute(1, 0, 2).float()      # (nkv, S, hd)
        v = self.v_cache[r, :kv_len].permute(1, 0, 2).float()
        qg = q[0].view(T, nkv, g, hd).permute(1, 0, 2, 3).float()  # (nkv, T, g, hd)
        scores = torch.matmul(qg, k.transpose(-1, -2).unsqueeze(1)) * (hd ** -0.5)
        qi = torch.arange(T, device = q.device).view(T, 1) + (kv_len - T)
        ki = torch.arange(kv_len, device = q.device).view(1, kv_len)
        scores = scores.masked_fill((ki > qi).view(1, T, 1, kv_len), float("-inf"))
        probs = torch.softmax(scores, dim = -1)
        out = torch.matmul(probs, v.unsqueeze(1))                  # (nkv, T, g, hd)
        out = out.permute(1, 0, 2, 3).reshape(1, T, nq, hd)
        return out.to(q.dtype)

    def _attn_own_kv_batch_decode(self, q: torch.Tensor, kv_lens: list) -> torch.Tensor:
        """Batched T=1 decode: q (B, nq, hd), per-row KV prefix lengths kv_lens.
        One FlashInfer batch-decode over all rows' own-KV pages (vs B scalar runs)."""
        B = q.shape[0]
        from exllamav2 import attn_backend
        if not attn_backend.has_flashinfer:
            # Windows / no-FlashInfer: per-row torch decode (same math, B small).
            outs = [self._attn_own_kv_torch(q[bi].view(1, 1, self.nq, self.hd),
                                            kv_lens[bi], row = bi)[0, 0]
                    for bi in range(B)]
            return torch.stack(outs, dim = 0)
        self._fi_wrappers()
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
        q = self._lin(xn, w("mtp.layers.0.self_attn.q_proj.weight"))
        k = self._lin(xn, w("mtp.layers.0.self_attn.k_proj.weight"))
        v = self._lin(xn, w("mtp.layers.0.self_attn.v_proj.weight"))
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
            if self.k_cache is not None:
                self.k_cache[bi, p] = k[bi, 0]
                self.v_cache[bi, p] = v[bi, 0]
            self.kv_lens[bi] = max(self.kv_lens[bi], p + 1)
            kv_lens.append(p + 1)
        if self._int8_kv:
            ext_c.kv_quant_new(k, v, self.k8, self.v8, self.ks, self.vs,
                               pos_t, B, 1, self.nkv, self.hd, none_tensor, self._kv_group)
            ao = self._i8_attn_decode(q.view(B, self.nq, self.hd), kv_lens)
        else:
            ao = self._attn_own_kv_batch_decode(q.view(B, self.nq, self.hd), kv_lens)
        ao = ao.view(B, 1, self.nq, self.hd) * torch.sigmoid(gate)
        ao = ao.view(B, 1, self.nq * self.hd)
        x = self._lin(ao, w("mtp.layers.0.self_attn.o_proj.weight")) + residual
        residual = x
        xn = _rms_norm(x, w("mtp.layers.0.post_attention_layernorm.weight"), self.eps)
        g = self._lin(xn, w("mtp.layers.0.mlp.gate_proj.weight"))
        u = self._lin(xn, w("mtp.layers.0.mlp.up_proj.weight"))
        d = self._lin(F.silu(g) * u, w("mtp.layers.0.mlp.down_proj.weight"))
        return d + residual

    def _step_batch(self, tok: torch.Tensor, h: torch.Tensor, pos_list: list):
        """Batched drafter step: tok (B,1), h (B,1,H), per-row positions. Returns
        (logits (B,1,V), next post-norm hidden (B,1,H))."""
        emb = self._embed(tok)
        en = _rms_norm(emb, self._w("mtp.pre_fc_norm_embedding.weight"), self.eps)
        hn = _rms_norm(h, self._w("mtp.pre_fc_norm_hidden.weight"), self.eps)
        x = self._lin(torch.cat([en, hn], dim=-1), self._w("mtp.fc.weight"))
        hl = self._mtp_layer_batch_decode(x, pos_list)
        out = self._norm_out(hl)
        logits = self._draft_logits(out)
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
        x = self._lin(torch.cat([en, hn], dim=-1), self._w("mtp.fc.weight"))
        hl = self._mtp_layer(x, position)
        out = self._norm_out(hl)
        logits = self._draft_logits(out)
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
    def prefill(self, ids: torch.Tensor, target_states: torch.Tensor, start_pos: int = 0):
        """
        Draft-extend: build the MTP layer's KV over the given positions using the
        target's per-position post-final-norm states. ids (1, T) and target_states
        (1, T, H) cover the SAME absolute positions [start_pos, start_pos+T).
        start_pos=0 (fresh prompt) resets the row first; start_pos>0 (prompt-cache
        reuse/restore) APPENDS the suffix -- the committed prefix's own KV stays.
        """
        if start_pos == 0:
            self.reset()
        else:
            self.kv_len = min(self.kv_len, start_pos)
        L = ids.shape[1]
        if L == 0:
            return
        # INT8-primary: open transient fp16 staging for the prefill (FI paged-prefill
        # reads fp16); freed at the end so steady-state own-KV stays INT8-only.
        self._pf_begin(start_pos + L)
        chunk = 1024
        for s in range(0, L, chunk):
            e = min(s + chunk, L)
            tok = ids[:, s:e].to(self.device)
            h = self._target_hidden(target_states[:, s:e].to(self.device))
            emb = self._embed(tok)
            en = _rms_norm(emb, self._w("mtp.pre_fc_norm_embedding.weight"), self.eps)
            hn = _rms_norm(h, self._w("mtp.pre_fc_norm_hidden.weight"), self.eps)
            x = self._lin(torch.cat([en, hn], dim=-1), self._w("mtp.fc.weight"))
            self._mtp_layer(x, start_pos + s)
        self._pf_end()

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
        sp = self.sparse
        probe = sp is not None and sp.should_probe()
        p = pos
        for i in range(num_tokens):
            logits, h = self._step(tok, h, p)
            if i == 0 and probe:
                sp.probe(h)
            tok = self._argmax_draft(logits)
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
        x = self._lin(torch.cat([en, hn], dim=-1), self._w("mtp.fc.weight"))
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

    def prefill_row(self, row: int, ids: torch.Tensor, target_states: torch.Tensor,
                    start_pos: int = 0):
        self._row = row
        self.prefill(ids, target_states, start_pos)

    def reset_row(self, row: int):
        self.kv_lens[row] = 0

    @torch.inference_mode()
    def draft_window_batch(self, base_tok: torch.Tensor, base_state: torch.Tensor,
                           pos: list, num_tokens: int):
        # True batched draft: one FI batch-decode per step over all rows (not B
        # scalar chains). Own KV advanced provisionally then rewound to the frontier.
        B = base_tok.shape[0]
        kv_save = list(self.kv_lens[:B])
        sp = self.sparse
        probe = sp is not None and sp.should_probe()
        # Probe windows run the eager chain: the miss gate needs the per-step
        # hidden states, which a captured graph does not expose.
        if self._draft_graph_enabled and not probe and num_tokens == self.num_draft_tokens:
            g = self._draft_window_graph(base_tok, base_state, pos, B)
            if g is not None:
                self.kv_lens[:B] = kv_save
                return g
        tok = base_tok.to(self.device)
        h = self._target_hidden(base_state.to(self.device))
        p = list(pos)
        drafts = []
        for i in range(num_tokens):
            logits, h = self._step_batch(tok, h, p)
            if i == 0 and probe:
                sp.probe(h)
            tok = self._argmax_draft(logits)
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
            kp = self.k_cache.view(self.max_batch * self.npages, page, self.nkv, self.hd) \
                if self.k_cache is not None else None
            vp = self.v_cache.view(self.max_batch * self.npages, page, self.nkv, self.hd) \
                if self.v_cache is not None else None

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
                    "kvl": torch.zeros((B,), dtype=torch.int32, device=dev),
                    "sparse_sig": self._sparse_sig(),
                    "kp": kp, "vp": vp,
                }
                ent["id_in"].zero_()
                ent["state"].zero_()
                ent["pos"].fill_(1)
                ent["kvl"].fill_(2)
                # Plan each step's wrapper for the capture-time lengths (pos=1 -> kv_len
                # 2..W+1); replanned per round before replay. INT8 own-KV reads the
                # device kvl buffer instead (no FI plans).
                if not self._int8_kv:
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
                        x = self._lin(torch.cat([en, hn], dim=-1), w("mtp.fc.weight"))
                        residual = x
                        xn = _rms_norm(x, w("mtp.layers.0.input_layernorm.weight"), self.eps)
                        q = self._lin(xn, w("mtp.layers.0.self_attn.q_proj.weight"))
                        kk = self._lin(xn, w("mtp.layers.0.self_attn.k_proj.weight"))
                        vv = self._lin(xn, w("mtp.layers.0.self_attn.v_proj.weight"))
                        qg = q.view(B, 1, self.nq, 2 * self.hd)
                        q = qg[..., :self.hd].contiguous()
                        gate = qg[..., self.hd:].contiguous()
                        kk = kk.view(B, 1, self.nkv, self.hd)
                        vv = vv.view(B, 1, self.nkv, self.hd)
                        q = _rms_norm(q, w("mtp.layers.0.self_attn.q_norm.weight"), self.eps)
                        kk = _rms_norm(kk, w("mtp.layers.0.self_attn.k_norm.weight"), self.eps)
                        ext_c.rope_(q, self.sin, self.cos, -1, self.nq, self.hd, p, True)
                        ext_c.rope_(kk, self.sin, self.cos, -1, self.nkv, self.hd, p, True)
                        if self.k_cache is not None:
                            ext_c.kv_write(kk, vv, self.k_cache, self.v_cache, p, B, 1,
                                           self.nkv, self.hd, none_tensor)
                        if self._int8_kv:
                            ext_c.kv_quant_new(kk, vv, self.k8, self.v8, self.ks, self.vs,
                                               p, B, 1, self.nkv, self.hd, none_tensor, self._kv_group)
                            ao = torch.empty(B, self.nq, self.hd, device=dev, dtype=torch.half)
                            ext_c.int8_decode(q.view(B, self.nq, self.hd).contiguous(),
                                              self.k8, self.v8, self.ks, self.vs, ao,
                                              self._i8_po[:B], self._i8_pl[:B], ent["kvl"],
                                              B, self.nq, self.nkv, self._i8_splits,
                                              self.hd ** -0.5, self.hd, none_tensor, self._kv_group)
                            ent["kvl"].add_(1)
                        else:
                            ao = ent["wraps"][k].run(q.view(B, self.nq, self.hd), (kp, vp))
                        ao = ao.view(B, 1, self.nq, self.hd) * torch.sigmoid(gate)
                        ao = ao.view(B, 1, self.nq * self.hd)
                        x = self._lin(ao, w("mtp.layers.0.self_attn.o_proj.weight")) + residual
                        residual = x
                        xn = _rms_norm(x, w("mtp.layers.0.post_attention_layernorm.weight"), self.eps)
                        gg = self._lin(xn, w("mtp.layers.0.mlp.gate_proj.weight"))
                        uu = self._lin(xn, w("mtp.layers.0.mlp.up_proj.weight"))
                        dd = self._lin(F.silu(gg) * uu, w("mtp.layers.0.mlp.down_proj.weight"))
                        hl = dd + residual
                        out = self._norm_out(hl)
                        logits = self._draft_logits(out)
                        tok = self._argmax_draft(logits)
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
                    with capture_gate(), torch.cuda.graph(g, pool=torch.cuda.graph_pool_handle()):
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

    def _sparse_sig(self):
        sp = self.sparse
        if sp is None:
            return None
        return (id(sp.subset), sp.disabled)

    def _draft_window_graph(self, base_tok, base_state, pos, B):
        ent = self._ensure_draft_graph(B)
        if ent is None:
            return None
        # The sparse subset (and the miss-gate state) is baked into the captured
        # GEMMs; a rebuild/disable invalidates the graph (recapture lazily).
        if ent["sparse_sig"] != self._sparse_sig():
            self._draft_graphs.pop(B, None)
            ent = self._ensure_draft_graph(B)
            if ent is None:
                return None
        W = self.num_draft_tokens
        # Per-round host plans: step k attends over kv_len = pos + k + 1.
        if not self._int8_kv:
            for k in range(W):
                self._plan_graph_wrap(ent["wraps"][k], [p + k + 1 for p in pos], B)
        ent["id_in"].copy_(base_tok.to(self.device))
        ent["state"].copy_(self._target_hidden(base_state.to(self.device)))
        ent["pos"].copy_(torch.tensor(pos, dtype=torch.int32, device=self.device))
        ent["kvl"].copy_(torch.tensor([p + 1 for p in pos], dtype=torch.int32, device=self.device))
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

    # ---------------------------------------------------- lineage save / restore
    # Prompt-cache clone/offload: the drafter's own KV is part of the lineage
    # state (the target K/V alone cannot reconstruct it). export_row D2Hs the
    # committed prefix; import_row H2Ds it back into a (possibly different) row,
    # truncated to the restore position.

    def export_row(self, row: int, boundary: int | None = None):
        # boundary accepted for protocol uniformity with EAGLE; the built-in
        # drafter has no hidden-history recurrence, so nothing extra to carry.
        n = self.kv_lens[row]
        out = {"kv_len": n}
        if self._int8_kv:
            # INT8-primary: the INT8 tensors ARE the storage (no fp16 shadow).
            out.update(k8=self.k8[row, :n].detach().cpu(),
                       v8=self.v8[row, :n].detach().cpu(),
                       ks=self.ks[row, :n].detach().cpu(),
                       vs=self.vs[row, :n].detach().cpu())
        else:
            out.update(k=self.k_cache[row, :n].detach().cpu(),
                       v=self.v_cache[row, :n].detach().cpu())
        return out

    def import_row(self, row: int, st: dict, p: int):
        if st is None:
            self.kv_lens[row] = 0
            return
        n = min(st["kv_len"], p)
        with torch.inference_mode():
            if n > 0:
                if self._int8_kv:
                    if "k8" in st:
                        self.k8[row, :n].copy_(st["k8"][:n], non_blocking=True)
                        self.v8[row, :n].copy_(st["v8"][:n], non_blocking=True)
                        self.ks[row, :n].copy_(st["ks"][:n], non_blocking=True)
                        self.vs[row, :n].copy_(st["vs"][:n], non_blocking=True)
                    else:
                        # fp16-only bundle (INT8 enabled after the offload): H2D + quantize.
                        chunk = 4096
                        for s in range(0, n, chunk):
                            e = min(s + chunk, n)
                            kc = st["k"][s:e].to(self.device, non_blocking=True)
                            vc = st["v"][s:e].to(self.device, non_blocking=True)
                            ext_c.kv_quant_chunk(kc, vc,
                                                 self.k8[row:row + 1], self.v8[row:row + 1],
                                                 self.ks[row:row + 1], self.vs[row:row + 1],
                                                 s, e - s, self.nkv, self.hd, self._kv_group)
                else:
                    self.k_cache[row, :n].copy_(st["k"][:n], non_blocking=True)
                    self.v_cache[row, :n].copy_(st["v"][:n], non_blocking=True)
            torch.cuda.current_stream().synchronize()
        self.kv_lens[row] = n
