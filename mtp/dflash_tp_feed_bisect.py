"""Bisect the TP feed_context crash (12k-token prompt, illegal memory
access in _dtp_kv_quant_store / _dtp_mm). Feeds synthetic aux rows in
increasing sizes through the REAL TP-sharded drafter and reports the
first failing row count, isolating chunk/dequant sizing from prefill.

Usage (from ~/exl2work, GPUs free):
  DFLASH_MODEL_DIR=models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16 \
  venv/bin/python exllamav2-Fork/mtp/dflash_tp_feed_bisect.py
Each size runs in a fresh process (CUDA context is poisoned after an
illegal access), so this script re-execs itself per size.
"""

import os
import subprocess
import sys

SIZES = [int(x) for x in os.environ.get("BISECT_SIZES", "159,512,1024,1025,2048,4096,8192,16384,20397").split(",")]


def main():
    if os.environ.get("BISECT_CHILD"):
        run_child(int(os.environ["BISECT_CHILD"]))
        return
    for n in SIZES:
        env = dict(os.environ, BISECT_CHILD=str(n))
        print(f"=== feed rows={n} ===", flush=True)
        # Child must run in exl2work (parent of exllamav2-Fork): model
        # dirs are relative to it. (Previously two dirname()s landed in
        # exllamav2-Fork and every size failed on the model-dir assert.)
        workdir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        r = subprocess.run([sys.executable, os.path.abspath(__file__)],
                           env=env, cwd=workdir)
        print(f"rows={n} exit={r.returncode}", flush=True)
        if r.returncode != 0:
            print(f"FIRST FAILING SIZE: {n} (bisect smaller sizes / chunk)")
            break
    else:
        print("ALL SIZES PASS")


def run_child(n):
    os.environ.setdefault("EXL2_KV_POOL", "1")
    os.environ.setdefault("EXL2_KV_K", "int8")
    os.environ.setdefault("EXL2_KV_V", "int8")
    os.environ.setdefault("EXL2_KV_SWA", "fp16")
    os.environ.setdefault("EXL2_MTP_WEIGHTS", "q6")
    os.environ.setdefault("EXL2_EAGLE_KV", "int8")
    os.environ.setdefault("EXL2_HEAD_WEIGHTS", "int8")
    os.environ.setdefault("EXL2_SPARSE_WEIGHTS", "q6")
    import torch
    from exllamav2 import ExLlamaV2Config
    from exllamav2.tp_mp import TPProcessGroup
    from exllamav2.dflash_drafter import DFlashDrafter

    md = os.environ.get("DFLASH_MODEL_DIR", "models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16")
    draft = os.environ.get("DFLASH_DRAFT_DIR", "weights/Muse-Glimmer-1.5-30B-assistant")
    if not os.path.isabs(md) and not os.path.exists(md):
        _wd = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if os.path.exists(os.path.join(_wd, md)):
            md = os.path.join(_wd, md)
            draft = os.path.join(_wd, draft) if not os.path.isabs(draft) else draft
    print(f"[bisect] cwd={os.getcwd()} model_dir={md}", flush=True)
    c = ExLlamaV2Config()
    c.model_dir = md
    c.prepare()
    c.arch_compat_overrides()
    c.max_seq_len = 32768
    pg = TPProcessGroup(md, [20, 22, 22, 22], 32768, 32768,
                        "ExLlamaV2Cache_SWA", max_batch=4)
    pg.start()
    drafter = DFlashDrafter(pg, draft, device=0, num_draft_tokens=3)
    pg.enable_mtp(drafter, drafter.num_draft_tokens)
    assert getattr(drafter, "_tp_enabled", False), "TP drafter not enabled"
    feat = len(drafter.target_layer_ids) * drafter.hidden_size
    aux = torch.randn(n, feat, dtype=torch.half, device="cuda:0") * 0.1
    print(f"[bisect] feeding {n} aux rows (feat={feat})", flush=True)
    drafter.feed_context(aux, 0)
    print(f"[bisect] feed OK rows={n} ctx_len={drafter._ctx_len[0]}", flush=True)
    pg.close()
    os._exit(0)


if __name__ == "__main__":
    main()
