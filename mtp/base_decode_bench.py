"""Base (no-MTP) decode benchmark for the Qwen3.8 hybrid on MP.

Measures plain greedy decode t/s (the substrate MTP verify rides on) and a
per-phase breakdown via CUDA events around the graphed/eager forward. Fresh
subprocess per run (second process-group init crashes). __main__ guard required.

Env: EXL2_KV_INT8, EXL2_TP_GRAPHS, BENCH_CTX (prompt tokens), BENCH_N (decode steps).
"""
import os
import sys
import time
import torch

sys.path.insert(0, "/home/westfox35/exl2work/exllamav2-Fork")
EXL_DIR = "/home/westfox35/exl2work/models/Qwen3.8-27B-EXL25-6U-HAD-AWQ-HB16"
HF_DIR = "/home/westfox35/exl2work/models/qwen3.8-27B"


def main():
    from transformers import AutoTokenizer
    from exllamav2.tp_mp import TPProcessGroup

    tok = AutoTokenizer.from_pretrained(HF_DIR)
    ctx = int(os.environ.get("BENCH_CTX", "2048"))
    n = int(os.environ.get("BENCH_N", "300"))
    base = "Write a detailed technical essay about the history of computing. "
    ids = tok(base * 200, return_tensors="pt").input_ids[:, :ctx]

    pg = TPProcessGroup(EXL_DIR, [19.0, 22.0, 22.0, 22.0],
                        max_seq_len=ctx + n + 64, cache_tokens=ctx + n + 64,
                        cache_base_name="ExLlamaV2Cache_Hybrid",
                        max_batch=1, max_input_len=2048)
    pg.start()

    with torch.inference_mode():
        logits, state = pg.forward_state(ids, last_id_only=True, cpu_logits=True)
        cur = logits.argmax(-1).cpu()
        # warmup (graph capture + JIT)
        for _ in range(20):
            logits, state = pg.forward_state(cur, last_id_only=True, cpu_logits=True)
            cur = logits.argmax(-1).cpu()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            logits, state = pg.forward_state(cur, last_id_only=True, cpu_logits=True)
            cur = logits.argmax(-1).cpu()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    ms = dt / n * 1000
    print(f"[base-decode] ctx={ctx} n={n} ms/step={ms:.3f} t/s={1000/ms:.2f}", flush=True)
    pg.close()


if __name__ == "__main__":
    main()