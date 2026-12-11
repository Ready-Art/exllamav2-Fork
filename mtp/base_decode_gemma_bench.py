"""Base (no-MTP) decode benchmark for Gemma-4-31B-IT EXL2.5 on MP.

Mirrors the user's config.yml geometry: EXL25-8U-HAD-AWQ-HB16, gpu_split
[20,22,22,22], int8 K/V on full layers + fp16 SWA, chunk 3072, TP graphs + P2P
(defaults). Measures plain greedy decode t/s -- the substrate MTP verify rides on.

Env: BENCH_CTX (prompt tokens), BENCH_N (decode steps), BENCH_MODEL (model dir
override), EXL2_* passthrough. Fresh subprocess per run (second process-group
init crashes). __main__ guard required.
"""
import os
import sys
import time
import torch

sys.path.insert(0, "/home/westfox35/exl2work/exllamav2-Fork")
MODEL_ROOT = "/home/westfox35/exl2work/models"
EXL_DIR = os.environ.get("BENCH_MODEL", MODEL_ROOT + "/Gemma-4-31B-IT-EXL25-8U-HAD-AWQ-HB16")
HF_DIR = MODEL_ROOT + "/gemma-4-31B-it"


def main():
    from transformers import AutoTokenizer
    from exllamav2.tp_mp import TPProcessGroup

    os.environ.setdefault("EXL2_KV_K", "int8")
    os.environ.setdefault("EXL2_KV_V", "int8")

    tok = AutoTokenizer.from_pretrained(HF_DIR)
    ctx = int(os.environ.get("BENCH_CTX", "2048"))
    n = int(os.environ.get("BENCH_N", "300"))
    base = ("The old lighthouse stood at the edge of the town, and every evening "
            "the keeper climbed the stairs to light the lamp. ")
    if os.environ.get("BENCH_VARIED"):
        base = ("The old lighthouse stood at the edge of the town, and every evening "
                "the keeper climbed the stairs to light the lamp. Ships passed in the "
                "night, their bells ringing softly across the water. In the morning "
                "the market square filled with fishermen mending nets and arguing "
                "about the weather. A stranger arrived on the Tuesday coach, carrying "
                "a leather case and a letter nobody wanted to deliver. The keeper's "
                "daughter watched him from the window of the chandlery, counting the "
                "buttons on his coat. By Friday the whole town knew his name, and by "
                "Sunday they wished they did not. Storms came early that year, and the "
                "lamp burned longer than it ever had. Nobody spoke of what the light "
                "had shown them on the third night of the gale. ")
    ids = tok(base * 4000, return_tensors="pt").input_ids[:, :ctx]
    if os.environ.get("BENCH_TEXT_FILE"):
        with open(os.environ["BENCH_TEXT_FILE"]) as f:
            text = f.read()
        ids = tok(text, return_tensors="pt").input_ids[:, :ctx]
    assert ids.shape[-1] == ctx, f"prompt too short: {ids.shape[-1]}"

    maxseq = ctx + n + 64
    pg = TPProcessGroup(EXL_DIR, [20.0, 22.0, 22.0, 22.0],
                        max_seq_len=maxseq, cache_tokens=maxseq,
                        cache_base_name="ExLlamaV2Cache_SWA",
                        max_batch=1, max_input_len=3072)
    pg.start()

    with torch.inference_mode():
        t0 = time.perf_counter()
        logits, state = pg.forward_state(ids, last_id_only=True, cpu_logits=True)
        cur = logits.argmax(-1).cpu()
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        # warmup (graph capture + JIT)
        for _ in range(20):
            logits, state = pg.forward_state(cur, last_id_only=True, cpu_logits=True)
            cur = logits.argmax(-1).cpu()
        torch.cuda.synchronize()
        if os.environ.get("BENCH_PROFILE"):
            torch.cuda.cudart().cudaProfilerStart()
        t0 = time.perf_counter()
        gen_ids = []
        for _ in range(n):
            logits, state = pg.forward_state(cur, last_id_only=True, cpu_logits=True)
            cur = logits.argmax(-1).cpu()
            gen_ids.append(int(cur[0, 0]))
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if os.environ.get("BENCH_PROFILE"):
            torch.cuda.cudart().cudaProfilerStop()
    ms = dt / n * 1000
    print(f"[base-decode-gemma] model={os.path.basename(EXL_DIR)} ctx={ctx} n={n} "
          f"prefill={prefill_s:.2f}s ({ctx/prefill_s:.0f} t/s) "
          f"ms/step={ms:.3f} t/s={1000/ms:.2f}", flush=True)
    print("[gen-head] " + repr(tok.decode(gen_ids[:60]))[:300], flush=True)
    pg.close()


if __name__ == "__main__":
    main()