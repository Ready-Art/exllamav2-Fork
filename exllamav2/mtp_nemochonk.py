from __future__ import annotations

"""
Built-in MTP drafter for NemoChonk-Nano (nemochonk-plan.md P3).

The checkpoint ships a one-layer MoE MTP decoder under mtp_* (EAGLE-style, depth 3).
Structure (reference mistral_large5/nvidia/mtp.py + checkpoint):

  mtp_norm_e / mtp_norm_h : RMSNorm (plain x*w) on embedding / hidden
  mtp_linear              : 2H -> H
  mtp_layers.0            : single-stream pre-norm DSA-MQA + latent MoE block
                            (attention_norm -> DSA w/ own indexer+KV; post_attention
                             add+norm; shortcut_moe_pre_norm reads the BLOCK INPUT x;
                             latent MoE + shared; residual = x + attn + moe)
  mtp_norm                : final RMSNorm

Each step: cat(norm_e(embed(tok)), norm_h(h)) -> mtp_linear -> MTP layer -> mtp_norm
-> borrowed target lm_head. h is the target's final post-norm hidden (first step) or
the drafter's own mtp_norm output (later steps). The MTP DSA keeps its OWN per-row
K/V + indexer-key cache (fp16 KV per mtp.dsa.fp8_kv_cache=false; fp8 indexer).

The mtp_* tensors are copied through the converter unquantized (fp16). This drafter
mirrors Qwen35MTPDrafter's scalar + per-row batch protocol so BuiltinMTPMPAdapter /
MTPMPDriver / MTPMPBatchDriver drive it unchanged.
"""

import os
import torch
import torch.nn.functional as F

from exllamav2.stloader import STFile
from exllamav2.compat import safe_move_tensor
from exllamav2.ext import exllamav2_ext as ext_c
from exllamav2.nemochonk import (
    _clamped_relu2, _rms_norm, _layer_norm, _fp8_fake_quant,
)

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from exllamav2.model import ExLlamaV2


class NemoChonkMTPDrafter:

    def __init__(self, model: ExLlamaV2, device=0, num_draft_tokens: int = 3,
                 max_seq_len: int | None = None, max_batch: int = 1,
                 sparse_head_columns: int = 0):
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
        self.max_seq_len = max_seq_len or self.cfg.max_seq_len
        self.clamp = self.cfg.nemo_clamp_scale
        self.routed_scale = self.cfg.nemo_routed_scale
        self.topk = self.cfg.num_experts_per_token
        self.num_experts = self.cfg.num_experts
        self.latent = self.cfg.nemo_expert_latent_dim
        self.inter = self.cfg.nemo_expert_hidden_dim
        self.inh = self.cfg.nemo_index_heads
        self.ihd = self.cfg.nemo_index_head_dim
        self.index_eps = self.cfg.nemo_index_norm_eps
        self.index_topk = self.cfg.nemo_index_topk
        self.fp8_indexer = self.cfg.nemo_fp8_indexer
        self.weights_scale = (self.ihd ** -0.5) * (self.inh ** -0.5)
        # The driver pipes the PRE-readout 3-stream residual (extract_state_indices
        # taps the readout module's input); the drafter applies the readout itself.
        self.backbone_hidden_size = self.cfg.nemo_num_residuals * self.hidden_size
        self._pg = None
        self.sparse_head_columns = sparse_head_columns

        self.weights = {}
        self._load_weights()

        # Borrowed target embed + head, mirroring Qwen35MTPDrafter. On MP the
        # master's embed/head are VOCAB-SHARDED; EXL2_MTP_TP fans the rare
        # full-head uses (sparse probe / rebuild / inactive fallback) out to the
        # workers' vocab shards via self._pg (set by BuiltinMTPMPAdapter), so NO
        # full fp16 head copy lives on the master (it was ~1.6 GB, plus a ~3.2 GB
        # fp32 upcast EVERY draft step in the old _step). The full embed lives on
        # CPU: lookup + H2D per call (~6 KB/draft token; saves ~1.6 GB VRAM).
        self._tp_head = os.environ.get("EXL2_MTP_TP", "0") != "0"
        self._full_embed = None
        self._full_head = None
        emb_mod = self.model.modules[0]
        if getattr(emb_mod, "_tp_vocab_shard", None) is not None:
            key = self.cfg.arch.lm_prefix + getattr(self.cfg.arch.lm, "embed_key", "embed_tokens") + ".weight"
            fn = self.cfg.tensor_file_map.get(key)
            if fn is not None:
                st = STFile.open(fn, keymap=self.cfg.arch.keymap)
                self._full_embed = st.get_tensor(key, device="cpu").half()
        else:
            w = emb_mod.get_weight() if hasattr(emb_mod, "get_weight") else None
            if isinstance(w, tuple):
                w = w[0]
            if w is not None:
                self._full_embed = w.detach().to("cpu", torch.half)
        head_mod = self.model.modules[self.model.head_layer_idx]
        if not self._tp_head:
            _hk = self.cfg.arch.lm_prefix + self.cfg.arch.lm.keys.get("lm_head", "lm_head") + ".weight"
            if getattr(head_mod, "_tp_vocab_parallel", False):
                fn = self.cfg.tensor_file_map.get(_hk)
                if fn is not None:
                    st = STFile.open(fn, keymap=self.cfg.arch.keymap)
                    self._full_head = st.get_tensor(_hk, device=self.device).half()
            elif getattr(head_mod, "linear", None) is not None and head_mod.linear.weight is not None:
                self._full_head = head_mod.linear.weight.data
        # Target readout (mix + final norm) applied to the piped 3-stream state.
        self._readout_logit = None
        self._target_norm_w = None
        self._load_readout()

        # Weight-only INT8/INT4/Q6 GEMVs (EXL2_MTP_WEIGHTS / legacy EXL2_MTP_INT8_W),
        # mirroring Qwen35MTPDrafter. The 512-expert MoE is the VRAM hog (~6 GB fp16);
        # quantize the experts and DROP the fp16 fused copies (m>8 prefill/commit
        # dequantizes per expert on the fly), so the drafter fits a 24 GB rank.
        from exllamav2.weight_quant import resolve_weight_mode
        self._w_mode = resolve_weight_mode("EXL2_MTP_WEIGHTS", "EXL2_MTP_INT8_W")
        self._int8_w = self._w_mode == "int8"
        self._int4_w = self._w_mode == "int4"
        self._q6_w = self._w_mode == "q6"
        self._w8 = {}
        self._w4 = {}
        self._w6 = {}
        self._exp_q = {}      # id(fused) -> list of per-expert (q, s, group)
        self._exp_kind = {}   # id(fused) -> "int4"/"int8"/"q6"
        # Sparse draft head (opt-in sparse_draft_head): frequency-subset vocab
        # columns for the draft argmax; verification keeps the target's full
        # head, so output is unaffected. Mirrors Qwen35MTPDrafter (distributed
        # full-head fns under EXL2_MTP_TP; subset int4 ~25 MB vs 1.6 GB full).
        self.sparse = None
        if sparse_head_columns > 0:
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
            elif self._full_head is not None:
                self.sparse = SparseHead(
                    self._full_head, sparse_head_columns,
                    stats_key_for(getattr(self.cfg, "model_dir", "model"),
                                  self._full_head.shape[0]),
                    self.cfg.vocab_size, self.device, int8=(_smode == "int8"),
                    int4=(_smode == "int4"), q6=(_smode == "q6"))
            else:
                print("[mtp-nemo] sparse_draft_head needs an fp16 lm_head in the "
                      "checkpoint; staying full head", flush=True)
        if self._int8_w or self._int4_w or self._q6_w:
            self._quantize_experts()      # CPU-first; drops the fp16 fused experts
        self._weights_to_device()         # move surviving small fp16 weights to GPU
        if self._int8_w or self._int4_w or self._q6_w:
            self._quantize_2d()           # key by id(GPU w) -- stable for the drafter's life

        # Per-row own KV + indexer cache (fp16). Allocate as NORMAL tensors (exit
        # InferenceMode): the scheduler thread zeroes/writes them outside InferenceMode
        # (reset_row / prefill / import_row at job admission). Inference tensors created
        # under the loader's InferenceMode would raise "Inplace update to inference tensor
        # outside InferenceMode" on the first reset_row.
        with torch.inference_mode(False):
            self.k_cache = torch.zeros((max_batch, self.max_seq_len, self.nkv, self.hd),
                                       dtype=torch.half, device=self.device)
            self.v_cache = torch.zeros_like(self.k_cache)
            self.idx_cache = torch.zeros((max_batch, self.max_seq_len, self.ihd),
                                         dtype=torch.half, device=self.device)
        self._draft_state = None  # last h_out per row (EAGLE recurrence)

    # ------------------------------------------------------------------ loading

    def _st(self, key):
        fn = self.cfg.tensor_file_map.get(key)
        if fn is None:
            return None
        st = STFile.open(fn, keymap=self.cfg.arch.keymap)
        # Load to CPU: quantize the experts on CPU and transfer ONLY the packed
        # weight-only result to the GPU (quantize_cpu_first). Loading the ~6 GB
        # fp16 fused experts straight to the master GPU OOMs a 24 GB rank.
        return st.get_tensor(key, device="cpu")

    def _load_weights(self):
        w = self.weights
        for k in ["mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_norm.weight", "mtp_linear.weight"]:
            w[k] = self._st(k).half()
        p = "mtp_layers.0."
        for k in ["attention.wq.weight", "attention.wk.weight", "attention.wv.weight", "attention.wo.weight",
                  "attention_norm.weight", "ffn_norm.weight",
                  "attention.indexer.wq_b.weight", "attention.indexer.wk.weight",
                  "attention.indexer.weights_proj.weight",
                  "attention.indexer.k_norm.weight", "attention.indexer.k_norm.bias",
                  "attention.indexer.q_input_norm.weight", "attention.indexer.q_input_norm.bias",
                  "gate.weight", "routed_expert_down_proj.weight", "routed_expert_up_proj.weight",
                  "routed_expert_norm.weight", "shortcut_moe_pre_norm.weight",
                  "shared_experts.w1.weight", "shared_experts.w2.weight",
                  "experts.w1", "experts.w2"]:
            w[p + k] = self._st(p + k).half()
        w[p + "router_biases"] = self._st(p + "router_biases").float()

    def _load_readout(self):
        rl = self._st("wide_residual_readout.read_logit")
        if rl is not None:
            self._readout_logit = rl.float().to(self.device)
        nk = getattr(self.cfg.arch.lm, "norm_key", "norm")
        tn = self._st(self.cfg.arch.lm_prefix + nk + ".weight")
        if tn is not None:
            self._target_norm_w = tn.half().to(self.device)

    def _weights_to_device(self):
        # After CPU quantization (experts dropped), move the surviving fp16
        # weights (norms, projections, gate, latent/shared, router biases) to GPU.
        for k, v in self.weights.items():
            if v is not None and v.device != self.device:
                self.weights[k] = v.to(self.device)

    # ---------------------------------------------------- embed / head / sparse

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        if self._full_embed is not None:
            return F.embedding(ids.to(self._full_embed.device), self._full_embed).to(self.device)
        emb_mod = self.model.modules[0]
        w = emb_mod.get_weight() if hasattr(emb_mod, "get_weight") else emb_mod.weight
        if isinstance(w, tuple):
            w = w[0]
        return F.embedding(ids.to(w.device), w).to(self.device)

    def _tp_full_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Distributed full-head logits (workers' vocab shards + VC allgather)."""
        shp = h.shape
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
            hh = safe_move_tensor(h, head.device())
            return head.forward(hh).to(self.device)
        if getattr(head, "_head_int8", False):
            hh = safe_move_tensor(h, head.device()).reshape(-1, h.shape[-1])
            return head.head_int8_matmul(hh).view(*h.shape[:-1], -1).to(self.device)
        w = head.linear.weight if head.linear is not None else head.get_weight()
        return F.linear(h.to(w.device), w).to(self.device)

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
        """Job-boundary subset rebuild (driver begin/begin_row). Also fires on the
        cold-start warm-up swap (SparseHead.warmed)."""
        if self.sparse is not None and (self.sparse.rebuild() or self.sparse.warmed):
            self.sparse.warmed = False
            self._sparse_warmed = True

    # ---------------------------------------------------- weight-only quant GEMVs

    def _quant_cfg(self):
        from exllamav2.weight_quant import (
            quantize_int4, int4_group_for, quantize_int8, int8_group_for,
            quantize_q6, q6_group_for)
        if self._q6_w:
            return quantize_q6, q6_group_for, "q6", self._w6
        if self._int4_w:
            return quantize_int4, int4_group_for, "int4", self._w4
        return quantize_int8, int8_group_for, "int8", self._w8

    def _quantize_experts(self):
        # CPU-first: quantize the ~6 GB fp16 fused experts on CPU and DROP them
        # BEFORE any GPU move (loading them fp16 to the master OOMs a 24 GB rank).
        # Keyed by fused-tensor NAME (stable), consumed by _expert_lin.
        from exllamav2.weight_quant import quantize_cpu_first
        quant, grp_for, kind, _ = self._quant_cfg()
        p = "mtp_layers.0."
        with torch.inference_mode(False):
            for fk in (p + "experts.w1", p + "experts.w2"):
                fused = self.weights.get(fk)
                if fused is None:
                    continue
                per, ok = [], True
                for e in range(fused.shape[0]):
                    grp = grp_for(fused.shape[2])
                    if grp == 0:
                        ok = False
                        break
                    q, s = quantize_cpu_first(fused[e], quant, grp, self.device)
                    per.append((q, s, grp))
                if ok:
                    self._exp_q[fk] = per
                    self._exp_kind[fk] = kind
                    self.weights[fk] = None

    def _quantize_2d(self):
        # MUST run AFTER _weights_to_device: key by id(GPU tensor), which lives
        # for the drafter's lifetime. The old order quantized the CPU tensors and
        # keyed by id(CPU w); _weights_to_device then freed them and Python REUSED
        # those ids for the new GPU tensors, so e.g. wk's id collided with wq's
        # 4096-wide packed quant -> "shape [1,6,256] invalid for input 24576".
        from exllamav2.weight_quant import quantize_cpu_first
        quant, grp_for, kind, store = self._quant_cfg()
        p = "mtp_layers.0."
        keys_2d = ["mtp_linear.weight",
                   p + "attention.wq.weight", p + "attention.wk.weight",
                   p + "attention.wv.weight", p + "attention.wo.weight",
                   p + "attention.indexer.wq_b.weight", p + "attention.indexer.wk.weight",
                   p + "attention.indexer.weights_proj.weight",
                   p + "gate.weight", p + "routed_expert_down_proj.weight",
                   p + "routed_expert_up_proj.weight",
                   p + "shared_experts.w1.weight", p + "shared_experts.w2.weight"]
        n2d = 0
        with torch.inference_mode(False):
            for k in keys_2d:
                w = self.weights.get(k)
                if w is None:
                    continue
                grp = grp_for(w.shape[1])
                if grp == 0:
                    continue
                q, s = quantize_cpu_first(w, quant, grp, self.device)
                store[id(w)] = (q, s, grp)
                n2d += 1
        print(f"[mtp-nemo] {kind} weight-only GEMVs ({n2d} matrices, "
              f"{len(self._exp_q)} expert tensors; fp16 experts dropped)", flush=True)

    def _lin(self, x, w):
        """x @ w.t() with the weight-only kernel when quantized (m <= 8)."""
        shp = x.shape
        if w is not None and x.numel() // shp[-1] <= 8:
            if self._q6_w:
                e = self._w6.get(id(w))
                if e is not None:
                    return ext_c.mtp_q6_gemm(x.reshape(-1, shp[-1]).contiguous(),
                                             e[0], e[1], e[2]).view(*shp[:-1], w.shape[0])
            elif self._int4_w:
                e = self._w4.get(id(w))
                if e is not None:
                    return ext_c.mtp_int4_gemm(x.reshape(-1, shp[-1]).contiguous(),
                                               e[0], e[1], e[2]).view(*shp[:-1], w.shape[0])
            elif self._int8_w:
                e = self._w8.get(id(w))
                if e is not None:
                    return ext_c.mtp_int8_gemm(x.reshape(-1, shp[-1]).contiguous(),
                                               e[0], e[1], e[2]).view(*shp[:-1], w.shape[0])
        return F.linear(x, w)

    def _expert_lin(self, x, fk, e):
        """Expert e of fused tensor fk: weight-only GEMV (m<=8) else dequant-on-fly."""
        per = self._exp_q.get(fk)
        if per is None:
            return F.linear(x, self.weights[fk][e])
        q, s, grp = per[e]
        kind = self._exp_kind[fk]
        if x.shape[0] <= 8:
            if kind == "int4":
                return ext_c.mtp_int4_gemm(x.contiguous(), q, s, grp)
            if kind == "q6":
                return ext_c.mtp_q6_gemm(x.contiguous(), q, s, grp)
            return ext_c.mtp_int8_gemm(x.contiguous(), q, s, grp)
        from exllamav2.weight_quant import dequant_int4, dequant_int8, dequant_q6
        if kind == "int4":
            we = dequant_int4(q, s, grp)
        elif kind == "q6":
            we = dequant_q6(q, s, grp)
        else:
            we = dequant_int8(q, s, grp)
        return F.linear(x, we)

    def _apply_readout(self, streams):
        # streams (B,T,nr*H) -> mix + final norm -> (B,T,H). The driver pipes the
        # pre-readout 3-stream residual (extract_state_indices = readout input).
        nr = self.cfg.nemo_num_residuals
        B, T, _ = streams.shape
        r = streams.view(B, T, nr, self.hidden_size)
        f = torch.sigmoid(self._readout_logit).to(streams.dtype)
        mix = torch.matmul(f, r)
        return _rms_norm(mix, self._target_norm_w, self.eps)

    def _target_hidden(self, streams):
        # Piped target state is the pre-readout 3-stream residual -> post-readout H.
        return self._apply_readout(streams.to(self.device)).half()

    # ------------------------------------------------------------------ MTP layer

    def _dsa(self, x, row, past_len):
        """NoPE sparse MQA over the drafter's own KV cache. x (B,T,H)."""
        w = self.weights
        p = "mtp_layers.0."
        B, T, _ = x.shape
        q = self._lin(x, w[p + "attention.wq.weight"]).view(B, T, self.nq, self.hd)
        k = self._lin(x, w[p + "attention.wk.weight"]).view(B, T, self.nkv, self.hd)
        v = self._lin(x, w[p + "attention.wv.weight"]).view(B, T, self.nkv, self.hd)
        # write own KV (fp16; mtp fp8_kv_cache=false)
        kc = self.k_cache[row:row + 1]
        vc = self.v_cache[row:row + 1]
        kc[:, past_len:past_len + T] = k
        vc[:, past_len:past_len + T] = v
        kv_len = past_len + T
        # indexer keys
        ip = p + "attention.indexer."
        ik = _layer_norm(self._lin(x, w[ip + "wk.weight"]),
                         w[ip + "k_norm.weight"], w[ip + "k_norm.bias"], self.index_eps)
        if self.fp8_indexer:
            ik = _fp8_fake_quant(ik, self.ihd)
        self.idx_cache[row:row + 1, past_len:kv_len] = ik
        # attention
        if kv_len <= self.index_topk:
            ao = self._attn_dense(q, kc[:, :kv_len], vc[:, :kv_len], kv_len, past_len)
        else:
            sel = self._index_select(x, ik, row, past_len, kv_len)
            ao = self._attn_sparse(q, kc, vc, sel, past_len)
        return self._lin(ao.reshape(B, T, self.nq * self.hd), w[p + "attention.wo.weight"])

    def _index_select(self, x, ik, row, past_len, kv_len):
        w = self.weights
        p = "mtp_layers.0.attention.indexer."
        B, T, _ = x.shape
        qn = _layer_norm(x, w[p + "q_input_norm.weight"], w[p + "q_input_norm.bias"], self.index_eps)
        iq = self._lin(qn, w[p + "wq_b.weight"]).view(B, T, self.inh, self.ihd)
        iw = self._lin(x, w[p + "weights_proj.weight"])
        if self.fp8_indexer:
            iq = _fp8_fake_quant(iq, self.ihd)
        allk = self.idx_cache[row:row + 1, :kv_len]
        # Per-head ReLU before the weighted sum (reference indexer scoring;
        # matches nemochonk.py _indexer_select / exl3 DSAIndexer).
        scores = torch.einsum("bthd,bsd->bths", iq.float(), allk.float()).clamp_min(0.0)
        scores = (scores * iw.float().unsqueeze(-1)).sum(2) * self.weights_scale
        qpos = past_len + torch.arange(T, device=x.device)
        kpos = torch.arange(kv_len, device=x.device)
        scores = scores.masked_fill((kpos[None, None, :] > qpos[None, :, None]), float("-inf"))
        kk = min(self.index_topk, kv_len)
        return scores.topk(kk, dim=-1).indices

    def _attn_dense(self, q, kc, vc, kv_len, past_len):
        B, T, nq, hd = q.shape
        kf = kc[:B, :kv_len].float().repeat_interleave(self.nkg, dim=2)
        vf = vc[:B, :kv_len].float().repeat_interleave(self.nkg, dim=2)
        aw = torch.einsum("btqh,bsqh->btqs", q.float(), kf) * (hd ** -0.5)
        qpos = past_len + torch.arange(T, device=q.device)
        kpos = torch.arange(kv_len, device=q.device)
        aw = aw.masked_fill((kpos[None, None, :] > qpos[None, :, None]).unsqueeze(2), float("-inf"))
        aw = torch.softmax(aw, dim=-1)
        return torch.einsum("btqs,bsqh->btqh", aw, vf).to(q.dtype)

    def _attn_sparse(self, q, kc, vc, sel, past_len):
        B, T, nq, hd = q.shape
        S = sel.shape[-1]
        ao = torch.empty((B, T, nq, hd), dtype=q.dtype, device=q.device)
        qpos = past_len + torch.arange(T, device=q.device)
        sub = max(1, min(T, 268435456 // max(1, S * self.nkv * hd * 4 + nq * S * 4)))
        for s in range(0, T, sub):
            e = min(s + sub, T)
            t = e - s
            idx = sel[:, s:e]
            kg = torch.stack([kc[b].index_select(0, idx[b].reshape(-1)).view(t, S, self.nkv, hd) for b in range(B)])
            vg = torch.stack([vc[b].index_select(0, idx[b].reshape(-1)).view(t, S, self.nkv, hd) for b in range(B)])
            kf = kg.float().repeat_interleave(self.nkg, dim=3)
            vf = vg.float().repeat_interleave(self.nkg, dim=3)
            aw = torch.einsum("btqh,btsqh->btqs", q[:, s:e].float(), kf) * (hd ** -0.5)
            valid = idx <= qpos[s:e].view(1, t, 1)
            aw = aw.masked_fill(~valid.unsqueeze(2), float("-inf"))
            aw = torch.softmax(aw, dim=-1)
            ao[:, s:e] = torch.einsum("btqs,btsqh->btqh", aw, vf).to(q.dtype)
        return ao

    def _moe(self, ffn_in, shortcut):
        w = self.weights
        p = "mtp_layers.0."
        B, T, H = ffn_in.shape
        x = ffn_in.view(-1, H)
        sc = shortcut.view(-1, H)
        latent = self._lin(sc, w[p + "routed_expert_down_proj.weight"])
        # Router stays fp32 (routing precision); gate is small. It reads the
        # NORMED SHORTCUT (same input as down_proj), not the post-attention ffn
        # read — reference routed_prologue / exl3 alt_residual_channel.
        logits = F.linear(sc.float(), w[p + "gate.weight"].float())
        scores = torch.sigmoid(logits)
        keys = scores + w[p + "router_biases"]
        _, sel = torch.topk(keys, self.topk, dim=-1)
        rw = scores.gather(-1, sel)
        rw = (rw / rw.sum(-1, keepdim=True) * self.routed_scale).to(x.dtype)
        out = torch.zeros(x.shape[0], self.latent, dtype=x.dtype, device=x.device)
        rows = x.shape[0]
        if rows <= 8:
            # Draft/commit: loop the top-k slots (<= rows*10 expert GEMVs) instead
            # of ALL 512 experts -- the torch.where loop was ~3000 kernel launches
            # per draft step. One host sync for the routing ids; the int4 GEMVs
            # stay on device. fp16 accumulation order differs from the grouped
            # path (topk order vs expert order) -- rounding-level only.
            sel_l = sel.tolist()
            for bi in range(rows):
                for j, e in enumerate(sel_l[bi]):
                    cur = latent[bi:bi + 1]
                    h = _clamped_relu2(self._expert_lin(cur, p + "experts.w1", e), self.clamp)
                    d = self._expert_lin(h, p + "experts.w2", e)
                    out[bi] += (d[0] * rw[bi, j]).to(out.dtype)
        else:
            # Prefill: group tokens per expert (the 512-loop amortizes over rows).
            mask = F.one_hot(sel, num_classes=self.num_experts).permute(2, 1, 0)
            for e in range(self.num_experts):
                idx, tx = torch.where(mask[e])
                if tx.shape[0] == 0:
                    continue
                cur = latent[tx]
                h = _clamped_relu2(self._expert_lin(cur, p + "experts.w1", e), self.clamp)
                d = self._expert_lin(h, p + "experts.w2", e)
                out.index_add_(0, tx, (d * rw[tx, idx, None]).to(out.dtype))
        routed = self._lin(_rms_norm(out, w[p + "routed_expert_norm.weight"], self.eps),
                           w[p + "routed_expert_up_proj.weight"])
        sh = _clamped_relu2(self._lin(x, w[p + "shared_experts.w1.weight"]), self.clamp)
        shared = self._lin(sh, w[p + "shared_experts.w2.weight"])
        return (routed + shared).view(B, T, H)

    def _layer(self, x, row, past_len):
        """Single-stream MTP decoder block. Returns (h_out, new_past_len)."""
        w = self.weights
        p = "mtp_layers.0."
        shortcut_in = x
        normed_attn = _rms_norm(x, w[p + "attention_norm.weight"], self.eps)
        attn_out = self._dsa(normed_attn, row, past_len)
        residual = x + attn_out
        normed_ffn = _rms_norm(residual, w[p + "ffn_norm.weight"], self.eps)
        routed_in = _rms_norm(shortcut_in, w[p + "shortcut_moe_pre_norm.weight"], self.eps)
        moe_out = self._moe(normed_ffn, routed_in)
        residual = residual + moe_out
        h_out = _rms_norm(residual, w["mtp_norm.weight"], self.eps)
        return h_out, past_len + x.shape[1]

    def _step(self, tok, h, row, past_len):
        """One draft step. tok (B,) long, h (B,H). Returns (logits, h_out, new_len)."""
        w = self.weights
        emb = self._embed(tok)
        ne = _rms_norm(emb, w["mtp_norm_e.weight"], self.eps)
        nh = _rms_norm(h, w["mtp_norm_h.weight"], self.eps)
        x = self._lin(torch.cat([ne, nh], dim=-1), w["mtp_linear.weight"]).unsqueeze(1)
        h_out, new_len = self._layer(x, row, past_len)
        h_out = h_out[:, 0]
        logits = self._draft_logits(h_out)
        return logits, h_out, new_len

    # ------------------------------------------------------------------ protocol

    def reset(self):
        self._row = 0
        self.kv_lens = [0] * self.max_batch
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.idx_cache.zero_()
        self._draft_state = None

    def reset_row(self, row):
        self.kv_lens[row] = 0
        self.k_cache[row].zero_()
        self.v_cache[row].zero_()
        self.idx_cache[row].zero_()

    def gather_target(self, cache):
        return None

    def prefill(self, ids, target_states, start_pos=0):
        """Build own KV over the prompt. ids (1,L), target_states (1,L,H) pre-readout.
        start_pos>0 appends a suffix (prompt-cache restore) at that absolute position."""
        if start_pos == 0:
            self.reset_row(self._row)
        self._prefill_impl(ids, target_states, self._row, start_pos)

    def prefill_row(self, row, ids, target_states, start_pos=0):
        # Adapter protocol (BuiltinMTPMPAdapter.prefill_target_row): row first.
        self._row = row
        self.prefill(ids, target_states, start_pos)

    def _prefill_impl(self, ids, target_states, row, start_pos):
        w = self.weights
        L = ids.shape[1]
        if L == 0:
            return
        h = self._target_hidden(target_states)
        emb = self._embed(ids)
        ne = _rms_norm(emb, w["mtp_norm_e.weight"], self.eps)
        nh = _rms_norm(h, w["mtp_norm_h.weight"], self.eps)
        x = self._lin(torch.cat([ne, nh], dim=-1), w["mtp_linear.weight"])
        # Process the prompt through the MTP layer to populate KV (no head needed).
        self._layer(x, row, start_pos)
        self.kv_lens[row] = start_pos + L

    def draft_window(self, base_tok, base_state, pos, num_tokens):
        """Greedy draft num_tokens from base_tok/base_state at frontier pos. Own KV
        advanced provisionally then rewound (verify/commit re-advances over accepted).
        Returns (drafts (num_tokens,), None)."""
        self._row = 0
        kv_save = self.kv_lens[0]
        tok = base_tok.view(1).to(self.device)
        h = self._target_hidden(base_state.view(1, 1, -1)).view(1, self.hidden_size)
        past = pos
        drafts = []
        for _ in range(num_tokens):
            logits, h, past = self._step(tok, h, 0, past)
            tok = self._argmax_draft(logits)
            drafts.append(tok)
        self.kv_lens[0] = kv_save
        # (1, W) contract (MTPMPDriver cat's with base_tok (1,1)). _step squeezes
        # to (1,) per token, so cat(dim=-1) yields (W,) -- reshape to (1, W).
        return torch.cat(drafts, dim=-1).view(1, -1), None

    def commit(self, ids, target_states, pos):
        """Advance own KV over committed ids (1,n) with target states (1,n,H) at pos."""
        w = self.weights
        n = ids.shape[1]
        if n == 0:
            return
        r = self._row
        h = self._target_hidden(target_states)
        emb = self._embed(ids)
        ne = _rms_norm(emb, w["mtp_norm_e.weight"], self.eps)
        nh = _rms_norm(h, w["mtp_norm_h.weight"], self.eps)
        x = self._lin(torch.cat([ne, nh], dim=-1), w["mtp_linear.weight"])
        self._layer(x, r, pos)
        self.kv_lens[r] = pos + n

    def commit_batch(self, rows, ids_list, states_list, pos_list):
        # Adapter protocol: per-row lists; the drafter's own cache is indexed by the
        # compacted batch index bi (matches Qwen35MTPDrafter.commit_batch).
        for bi, r in enumerate(rows):
            self._row = bi
            self.commit(ids_list[bi], states_list[bi], pos_list[bi])

    def rewind(self, pos):
        self.kv_lens[0] = pos

    def rewind_row(self, row, pos):
        self.kv_lens[row] = min(self.kv_lens[row], pos)

    def draft_window_batch(self, base_tok, base_state, pos, num_tokens):
        """Per-row greedy draft. base_tok (B,), base_state (B,1,3H) pre-readout, pos
        list of frontiers. Own KV advanced provisionally then rewound per row.
        Returns (B,num_tokens) on CPU (adapter/driver contract)."""
        B = base_tok.shape[0]
        rows = list(range(B))
        drafts = torch.zeros((B, num_tokens), dtype=torch.long, device=self.device)
        kv_save = [self.kv_lens[r] for r in rows]
        # The driver passes base_tok as (B,1); _step expects (B,) (its embedding then
        # yields (B,H), matching the (B,H) hidden -- a (1,1) slice would embed to 3-D
        # (1,1,H) and crash cat([ne, nh]) with "got 3 and 2"). Flatten to match _step's
        # contract, like the scalar draft_window's base_tok.view(1).
        toks = base_tok.reshape(B).clone().to(self.device)
        hs = self._target_hidden(base_state.view(B, 1, -1)).view(B, self.hidden_size)
        pasts = list(pos)
        for _ in range(num_tokens):
            for bi, r in enumerate(rows):
                logits, hs[bi], pasts[bi] = self._step(toks[bi:bi + 1], hs[bi:bi + 1], r, pasts[bi])
                toks[bi] = self._argmax_draft(logits)[0]
                drafts[bi, _] = toks[bi]
        for bi, r in enumerate(rows):
            self.kv_lens[r] = kv_save[bi]
        return drafts.cpu()

    def export_row(self, row, boundary=None):
        # boundary accepted for protocol uniformity; the built-in drafter has no
        # hidden-history recurrence beyond its own KV + indexer (carried here).
        n = self.kv_lens[row]
        return {"kv_len": n,
                "k": self.k_cache[row, :n].detach().cpu(),
                "v": self.v_cache[row, :n].detach().cpu(),
                "idx": self.idx_cache[row, :n].detach().cpu()}

    def import_row(self, row, st, p):
        if st is None:
            self.kv_lens[row] = 0
            return
        n = min(st["kv_len"], p)
        if n > 0:
            self.k_cache[row, :n].copy_(st["k"][:n], non_blocking=True)
            self.v_cache[row, :n].copy_(st["v"][:n], non_blocking=True)
            self.idx_cache[row, :n].copy_(st["idx"][:n], non_blocking=True)
        torch.cuda.current_stream().synchronize()
        self.kv_lens[row] = n
