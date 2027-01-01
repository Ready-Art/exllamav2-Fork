from __future__ import annotations

"""
MP adapter for the built-in MTP drafters (Qwen3.5 / Qwen3.8-27B and
Qwen3.8-Flash-Next). Exposes the MTPMPDriver protocol on top of a drafter that
keeps its OWN draft KV (no target-KV gather):

  * gather_target(pg)      -> no-op (own KV)
  * prefill_target(ids, states) -> drafter.prefill  (driver begin() hook)
  * draft_window(...)      -> drafter.draft_window (provisional advance + rewind)
  * commit_accepted(ids, states, pos) -> drafter.commit (driver post-accept hook)
  * commit_bonus(tok, state, pos)     -> drafter.commit (legacy bonus forward)
  * trim(n)                -> distributed rewind tracking (mtp_set_seq_len hook)

The target-side GDN/PLE recurrent state is staged during the verify forward and
restored by the distributed rewind (tp_mp set-seqlen -> model.gdn_rewind_to),
so rejected verify rows never corrupt the hybrid backbone state.

Greedy drafting only (the built-in drafters are greedy chains); sampled MTP
acceptance still works because the driver resamples from the target's verified
logits -- draft quality only affects the acceptance rate.
"""

import torch


class BuiltinMTPMPAdapter:

    def __init__(self, drafter, pg):
        import inspect
        self.d = drafter
        self.pg = pg
        # Multi-GPU drafter (EXL2_MTP_TP): the drafter fans full-head probe/rebuild
        # out to the workers' vocab shards through the process group.
        drafter._pg = pg
        # TP-sharded EAGLE drafter (EXL2_EAGLE_TP, opt-in): shard the drafter weights
        # + own-KV across the ranks; setup_tp self-gates on env/MP/weight-mode.
        if hasattr(drafter, "setup_tp"):
            drafter.setup_tp(pg)
        self.is_dflash = False
        self.is_builtin = True
        self.num_draft_tokens = drafter.num_draft_tokens
        # NemoChonk pipes the pre-readout wide-residual (num_residuals * H); other
        # built-in drafters report backbone_hidden_size == hidden_size.
        self.backbone_hidden_size = getattr(drafter, "backbone_hidden_size", drafter.hidden_size)
        # Append-capable prefill (prompt-cache reuse/restore prefills only the
        # suffix at its absolute start position). Qwen3.5 chain: yes; Qwen4-Exp: no.
        self._prefill_append = "start_pos" in inspect.signature(drafter.prefill).parameters

    # -------------------------------------------------- driver protocol

    def observe_tokens(self, ids):
        if hasattr(self.d, "observe_tokens"):
            self.d.observe_tokens(ids)

    def refresh_sparse_head(self):
        if hasattr(self.d, "refresh_sparse_head"):
            self.d.refresh_sparse_head()
        if getattr(self.d, "_sparse_warmed", False):
            self.d._sparse_warmed = False
            self._sparse_warmed = True

    def gather_target(self, pg):
        return 0

    def gather_target_batch(self, rows):
        return 0

    def prefill_target(self, ids, states, start_pos: int = 0):
        if start_pos and self._prefill_append:
            self.d.prefill(ids, states, start_pos)
        else:
            self.d.prefill(ids, states)

    def draft_window(self, base_tok, base_state, pos, num_tokens):
        return self.d.draft_window(base_tok, base_state, pos, num_tokens)

    def commit_accepted(self, ids, states, pos):
        self.d.commit(ids, states, pos)

    def commit_bonus(self, tok, state, pos):
        self.d.commit(tok, state, pos)

    def trim(self, n):
        # The built-in drafters keep ordinary attention KV (no recurrent state):
        # truncation to n is exact -- rows [0, n) stay valid. This also covers the
        # driver's token-healing rewind (n = committed - 1) and full resets.
        self.d.rewind(n)

    # -------------------------------------------------- batch-driver protocol
    # The built-in drafter keeps per-row own KV (max_batch slices). The target
    # verify is batched + graphed; drafting loops the verified scalar chain per
    # row. The target GDN state is staged per-row during verify and restored by
    # the distributed set-seqlens -> model.gdn_rewind_to_rows.

    def draft_window_batch(self, base_tok, base_state, pos, num_tokens):
        return self.d.draft_window_batch(base_tok, base_state, pos, num_tokens)

    def commit_batch(self, rows, ids_list, states_list, pos_list):
        self.d.commit_batch(rows, ids_list, states_list, pos_list)

    def prefill_target_row(self, row, ids, states, start_pos: int = 0):
        self.d.prefill_row(row, ids, states, start_pos)

    def reset_row(self, row):
        self.d.reset_row(row)

    def trim_row(self, row, n):
        self.d.rewind_row(row, n)

    # ---------------------------------------------------- lineage save / restore

    def export_row(self, row, boundary=None):
        if hasattr(self.d, "export_row"):
            return self.d.export_row(row, boundary)
        return None

    def import_row(self, row, st, p):
        if hasattr(self.d, "import_row"):
            self.d.import_row(row, st, p)


class NullMTPDrafter:
    """Weightless no-speculation drafter for MP batch + prompt cache WITHOUT a real
    draft model (draft_mode: none). Satisfies the BuiltinMTPMPAdapter / MTPMPBatchDriver
    protocol as no-ops so the existing slot scheduler, batched decode rounds (W=0) and
    per-slot prompt cache (V1/V2) run unchanged — but loads NO weights and allocates NO
    draft KV, so it costs no VRAM. num_draft_tokens=0 forces the driver's decode-only
    path (the same W=0 shape the acceptance bypass uses); every draft is empty, every
    commit/rewind/export is a no-op. The target KV is still cached/restored per slot
    (pg.offload_row/restore_row are drafter-agnostic; export_row returns None so no
    drafter state travels in the bundle)."""

    is_dflash = False
    is_builtin = True

    def __init__(self, hidden_size: int):
        self.hidden_size = int(hidden_size)
        self.backbone_hidden_size = int(hidden_size)
        self.num_draft_tokens = 0
        self._pg = None
        self._sparse_warmed = False

    # -- driver protocol (all no-ops / empty drafts) --
    def prefill(self, ids, states, start_pos: int = 0):
        pass

    def prefill_row(self, row, ids, states, start_pos: int = 0):
        pass

    def draft_window(self, base_tok, base_state, pos, num_tokens):
        return torch.empty((1, 0), dtype=torch.long), None

    def draft_window_batch(self, base_tok, base_state, pos, num_tokens, **kw):
        b = base_tok.shape[0]
        out = torch.empty((b, 0), dtype=torch.long)
        return (out, None) if kw.get("return_qinfo") else out

    def commit(self, ids, states, pos):
        pass

    def commit_batch(self, rows, ids_list, states_list, pos_list):
        pass

    def rewind(self, n):
        pass

    def reset_row(self, row):
        pass

    def rewind_row(self, row, n):
        pass

    def gather_target(self, pg):
        return 0

    def gather_target_batch(self, rows):
        return 0

    def observe_tokens(self, ids):
        pass

    def export_row(self, row, boundary=None):
        return None

    def import_row(self, row, st, p):
        pass
