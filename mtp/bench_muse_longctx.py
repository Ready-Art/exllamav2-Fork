"""Long-context Muse-Glimmer DFlash bench for the head-group KV shard A/B.

Prefills a filler prompt to CTX tokens, then generates NGEN greedily with DFlash
window W. Reports prefill s, gen tok/s, acc/round and ms/round so the attention
layout can be compared at depth (where KV bandwidth dominates) rather than at the
18-token prompt of dflash2_muse_test.py.

Usage (from ~/exl2work):
  EXL2_TP_KV_GROUP=0|1 venv/bin/python exllamav2-Fork/mtp/bench_muse_longctx.py CTX W NGEN
Env: DFLASH_MODEL_DIR / DFLASH_DRAFT_DIR / KV precision (EXL2_KV_K/V/SWA), EXL2_KV_POOL.
"""
import os
import sys
import time

os.environ.setdefault("EXL2_KV_POOL", "1")
os.environ.setdefault("EXL2_KV_K", "int8")
os.environ.setdefault("EXL2_KV_V", "int8")
os.environ.setdefault("EXL2_KV_SWA", "fp16")

import torch

MD = os.environ.get("DFLASH_MODEL_DIR", "models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16")
DRAFT = os.environ.get("DFLASH_DRAFT_DIR", "weights/Muse-Glimmer-1.5-30B-assistant")
CTX = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
W = int(sys.argv[2]) if len(sys.argv) > 2 else 2
NGEN = int(sys.argv[3]) if len(sys.argv) > 3 else 128
SPLIT = [float(x) for x in os.environ.get("BENCH_SPLIT", "18,22,22,22").split(",")]
BOS = 200000

FILLER = ("The history of computing is a long and intricate story that begins with "
          "mechanical calculators and passes through punched cards, vacuum tubes, "
          "transistors and integrated circuits. ")


def main():
    from exllamav2 import ExLlamaV2Config, ExLlamaV2Tokenizer
    from exllamav2.tp_mp import TPProcessGroup
    from exllamav2.dflash_drafter import DFlashDrafter
    from exllamav2.mtp_mp import MTPMPDriver

    maxseq = int(os.environ.get("BENCH_MAXSEQ", str(CTX + NGEN + 512)))
    if maxseq < CTX + NGEN + 64:
        raise SystemExit("BENCH_MAXSEQ must exceed CTX + NGEN + 64")
    c = ExLlamaV2Config()
    c.model_dir = MD
    c.prepare()
    c.arch_compat_overrides()
    c.max_seq_len = maxseq
    c.max_input_len = int(os.environ.get("BENCH_CHUNK", "2048"))
    tok = ExLlamaV2Tokenizer(c)

    ids = torch.tensor([[BOS]], dtype=torch.long)
    filler = tok.encode(FILLER)
    if hasattr(filler, "tolist"):
        filler = filler.view(1, -1)
    while ids.shape[-1] < CTX:
        ids = torch.cat([ids, filler], dim=-1)
    ids = ids[:, :CTX]
    tail = tok.encode("\n\nQuestion: Summarize the passage above in two sentences.\nAnswer:")
    if hasattr(tail, "tolist"):
        tail = tail.view(1, -1)
    ids = torch.cat([ids, tail], dim=-1)
    n_prompt = ids.shape[-1]

    pg = TPProcessGroup(MD, SPLIT, maxseq, maxseq, "ExLlamaV2Cache_SWA",
                        max_batch=int(os.environ.get("BENCH_BATCH", "1")))
    pg.start()
    drafter = DFlashDrafter(pg, DRAFT, device=0, num_draft_tokens=W)
    pg.enable_mtp(drafter, drafter.num_draft_tokens)
    print("[bench] kv_group=%s pool=%s k=%s v=%s swa=%s ctx=%d W=%d split=%s"
          % (os.environ.get("EXL2_TP_KV_GROUP", "1"), os.environ.get("EXL2_KV_POOL"),
             os.environ.get("EXL2_KV_K"), os.environ.get("EXL2_KV_V"),
             os.environ.get("EXL2_KV_SWA"), n_prompt, W, SPLIT), flush=True)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    logits, state, aux = pg.forward_state(ids, last_id_only=True, cpu_logits=True,
                                          return_row_aux=True)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0

    drv = MTPMPDriver(pg, drafter, window=drafter.num_draft_tokens)
    drv.begin(ids, logits, state, aux=aux, aux_p0=0)
    for _ in range(8):
        drv.step()
    torch.cuda.synchronize()
    r0, a0 = drv.total_rounds, drv.total_acc
    t0 = time.perf_counter()
    out = [drv.step() for _ in range(NGEN)]
    torch.cuda.synchronize()
    gen_s = time.perf_counter() - t0
    st = drv.stats()
    dr = max(1, drv.total_rounds - r0)
    text = tok.decode(torch.tensor([out]))[0]
    print("[bench] prefill_s=%.2f (%.0f tok/s) gen_s=%.3f gen_tps=%.2f "
          "acc_per_round=%.3f ms_per_round=%.2f rounds=%d"
          % (prefill_s, n_prompt / prefill_s, gen_s, NGEN / gen_s,
             (drv.total_acc - a0) / dr, gen_s * 1000 / dr, dr), flush=True)
    print("[bench] stats=%s" % st, flush=True)
    print("=== TEXT BEGIN ===", flush=True)
    print(text, flush=True)
    print("=== TEXT END ===", flush=True)
    for i in range(torch.cuda.device_count()):
        print("[bench] dev%d alloc=%.0f MiB reserved=%.0f MiB"
              % (i, torch.cuda.memory_allocated(i) / 1024 ** 2,
                 torch.cuda.memory_reserved(i) / 1024 ** 2), flush=True)
    pg.close()
    # Hard exit after results: skips interpreter-shutdown NCCL/CUDA static
    # destructors that std::terminate once peers have exited (benign EXIT 134).
    os._exit(0)


if __name__ == "__main__":
    main()
