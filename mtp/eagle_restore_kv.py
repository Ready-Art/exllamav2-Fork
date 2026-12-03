"""Localize the heal logits error: KV bytes (write path) vs attention (read path)."""
import os, sys, torch
sys.path.insert(0, "/home/westfox35/exl2work/exllamav2-Fork")


def main():
    os.environ["EXL2_MTP_INT8_W"] = "0"
    os.environ["EXL2_MTP_INT8_KV"] = "0"
    os.environ["EXL2_MTP_DRAFT_GRAPH"] = "0"
    os.environ["EXL2_MTP_TP"] = "1"
    from mtp.synth_mistral_eagle_test import WORK, SEED, _setup_pg
    from exllamav2.eagle_drafter import EagleMistralDrafter
    from exllamav2.mtp_builtin_mp import BuiltinMTPMPAdapter
    import torch.nn.functional as F

    torch.manual_seed(SEED)
    ids = torch.randint(2, 256, (1, 30))
    pg = _setup_pg(os.path.join(WORK, "mistral_quant"), 4, 2, "ExLlamaV2Cache")
    drafter = EagleMistralDrafter(pg.model, os.path.join(WORK, "eagle"), device=0,
                                  num_draft_tokens=3, max_seq_len=4096, max_batch=2)
    adapter = BuiltinMTPMPAdapter(drafter, pg)
    pg.enable_mtp(adapter, num_draft_tokens=3)

    def kv_snapshot():
        c = pg.cache
        out = {}
        for li in (0, 1, 2, 3):
            out[li] = (c.key_states[li][0, :42].clone().float().cpu(),
                       c.value_states[li][0, :42].clone().float().cpu())
        return out

    def cmp_kv(a, b, label):
        worst = 0.0
        for li in a:
            for x, y in zip(a[li], b[li]):
                md = (x - y).abs().max().item()
                worst = max(worst, md)
        print(f"{label}: KV maxdiff over layers0-3 rows0-41 = {worst:.6f}")

    with torch.inference_mode():
        lg, rs = pg.forward_row_states(0, ids)
        from exllamav2.mtp_mp import MTPMPBatchDriver
        drv = MTPMPBatchDriver(pg, adapter, window=3)
        drv.begin_row(0, ids, lg, rs[:, -1:, :], full_states=rs, prefill_start=0)
        got1 = []
        while len(got1) < 12:
            out = drv.step_batch([0], {}, None, {})
            got1.extend(out.get(0, []))
        seq = torch.cat([ids, torch.tensor([got1[:12]])], dim=-1)

        # clean prefill
        pg.mtp_reset_cache(); drafter.reset_row(0)
        lgA, _ = pg.forward_state_row(0, seq, last_id_only=True)
        kvA = kv_snapshot()
        # prefill + heal
        pg.mtp_reset_cache(); drafter.reset_row(0)
        pg.forward_row_states(0, seq)
        kvPre = kv_snapshot()
        pg.mtp_set_seq_len_row(0, 41)
        _ctx = pg.model.tp_context
        print(f"pre-heal graph_mode={_ctx.graph_mode} "
              f"pos_tp={ {k: v.tolist() for k, v in _ctx.pos_tp.items()} } "
              f"seq_lens={pg.cache.seq_lens}")
        lgB, _ = pg.forward_state_row(0, seq[:, -1:], last_id_only=True)
        kvB = kv_snapshot()
        cmp_kv(kvA, kvPre, "clean vs rowst-prefill (no heal)")
        cmp_kv(kvPre, kvB, "rowst-prefill vs after-heal")
        cmp_kv(kvA, kvB, "clean vs after-heal")
        # per-position KV diff clean vs heal to find WHERE
        for li in (0, 3):
            d = (kvA[li][0] - kvB[li][0]).abs().amax(dim=(1, 2))
            bad = [(i, round(v.item(), 4)) for i, v in enumerate(d) if v > 1e-3]
            print(f"layer{li} K per-pos maxdiff>1e-3: {bad[:10]}")

        # F: NORMAL generation -- prefill 41 then solo token41 (no trim/recommit).
        pg.mtp_reset_cache(); drafter.reset_row(0)
        pg.forward_row_states(0, seq[:, :41])
        lgF, _ = pg.forward_state_row(0, seq[:, 41:42], last_id_only=True)
        kvF = kv_snapshot()
        cmp_kv(kvA, kvF, "clean vs normal-gen (prefill41+solo)")
        # position-shift cross-check: does heal K[41] match clean K at another pos?
        for li in (0,):
            hk = kvB[li][0][41]
            best = sorted(((round((hk - kvA[li][0][p]).abs().max().item(), 4), p)
                           for p in range(42)))[:3]
            print(f"layer{li} heal K[41] closest clean positions (diff,pos): {best}")
    pg.close()


if __name__ == "__main__":
    main()