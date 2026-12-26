"""Logit-level A/B for EXL2_TP_KV_GROUP: same prompt, same greedy walk, dump the
full last-position logits at prefill and at each of N decode steps. Text parity can
flip at a near-tie when GEMM tiling changes, so compare the actual distributions.

Usage (from ~/exl2work):
  EXL2_TP_KV_GROUP=0|1 venv/bin/python exllamav2-Fork/mtp/kvg_logit_probe.py OUT.pt
"""
import os
import sys

os.environ.setdefault("EXL2_KV_POOL", "1")
os.environ.setdefault("EXL2_KV_K", "int8")
os.environ.setdefault("EXL2_KV_V", "int8")
os.environ.setdefault("EXL2_KV_SWA", "fp16")

import torch

MD = os.environ.get("DFLASH_MODEL_DIR", "models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16")
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/kvg_logits.pt"
NSTEPS = int(os.environ.get("PROBE_STEPS", "12"))
BOS = 200000

PROMPT = ("The history of computing is a long and intricate story that begins with "
          "mechanical calculators and passes through punched cards, vacuum tubes, "
          "transistors and integrated circuits. Each generation made machines smaller, "
          "faster and cheaper, until a single chip could hold what once filled a room. "
          "\n\nQuestion: What came after vacuum tubes?\nAnswer:")


def main():
    from exllamav2 import ExLlamaV2Config, ExLlamaV2Tokenizer
    from exllamav2.tp_mp import TPProcessGroup

    c = ExLlamaV2Config()
    c.model_dir = MD
    c.prepare()
    c.arch_compat_overrides()
    c.max_seq_len = 4096
    c.max_input_len = 2048
    tok = ExLlamaV2Tokenizer(c)
    enc = tok.encode(PROMPT)
    if hasattr(enc, "tolist"):
        enc = enc.view(-1).tolist()
    ids = torch.tensor([[BOS] + list(enc)], dtype=torch.long)
    n = ids.shape[-1]

    pg = TPProcessGroup(MD, [18.0, 22.0, 22.0, 22.0], 4096, 4096,
                        "ExLlamaV2Cache_SWA", max_batch=1)
    pg.start()
    rec = {"group": os.environ.get("EXL2_TP_KV_GROUP", "1"), "n_prompt": n, "steps": []}
    logits = pg.forward(ids, 0, n, 1, True)
    rec["prefill"] = logits[0, -1].float().cpu().clone()
    nxt = int(torch.argmax(rec["prefill"]))
    past = n
    for _ in range(NSTEPS):
        cur = torch.tensor([[nxt]], dtype=torch.long)
        lg = pg.forward(cur, past, 1, 1, True)[0, -1].float().cpu().clone()
        rec["steps"].append(lg)
        nxt = int(torch.argmax(lg))
        past += 1
    torch.save(rec, OUT)
    print("[probe] group=%s n=%d steps=%d saved %s argmax0=%d"
          % (rec["group"], n, len(rec["steps"]), OUT, int(torch.argmax(rec["prefill"]))),
          flush=True)
    pg.close()
    os._exit(0)


if __name__ == "__main__":
    main()
