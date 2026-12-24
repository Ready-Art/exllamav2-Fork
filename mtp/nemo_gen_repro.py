"""NemoChonk greedy generation repro / TP-vs-single parity harness.

Modes:
  tp     -- MP rank-local TP (TPProcessGroup, ExLlamaV2Cache_Nemo), the live
            server path: prefill + greedy decode, per-step argmax + top-8.
  single -- single-process autosplit plain forward (reference), same ids.

Env knobs (defaults match the live server config):
  EXL2_KV_K / EXL2_KV_V   int8 (set fp16 to bisect KV precision)
  EXL2_TP_GRAPHS          1   (set 0 to bisect CUDA graphs)
  EXL2_TP_P2P             1   (set 0 to bisect P2P collectives)
  EXL2_RESIDUAL_TRACE     1   per-module rms/sum trace (divergence localization)
  NEMO_PROMPT             prompt text
  NEMO_TOKENS             decode steps (default 40)

Usage (from ~/exl2work, node must be FREE):
  venv/bin/python exllamav2-Fork/mtp/nemo_gen_repro.py tp
  venv/bin/python exllamav2-Fork/mtp/nemo_gen_repro.py single
"""
import os
import sys

os.environ.setdefault("EXL2_KV_K", "int8")
os.environ.setdefault("EXL2_KV_V", "int8")
os.environ.setdefault("EXL2_TP_GRAPHS", "1")
os.environ.setdefault("NCCL_P2P_LEVEL", "PXB")

import torch

MD = os.environ.get("NEMO_MODEL_DIR",
                    "models/NemoChonk-Nano-95B-A7B-EXL25-6U-HAD-AWQ-HB16")
MAXSEQ = int(os.environ.get("NEMO_MAXSEQ", "4096"))
MAXINPUT = int(os.environ.get("NEMO_MAXINPUT", "2048"))
SPLIT = [20.0, 22.0, 22.0, 22.0]
PROMPT = os.environ.get("NEMO_PROMPT", "The capital of France is")
NTOK = int(os.environ.get("NEMO_TOKENS", "40"))
MODE = sys.argv[1] if len(sys.argv) > 1 else "tp"


def get_ids():
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer
    tok = Tekkenizer.from_file(os.path.join(MD, "tekken.json"))
    enc = tok.encode(PROMPT, bos=True, eos=False)
    return tok, torch.tensor([enc], dtype=torch.long)


def top8(logits_row):
    v, i = torch.topk(logits_row.float(), 8)
    return [(int(a), round(float(b), 3)) for a, b in zip(i, v)]


def run_tp():
    from exllamav2.tp_mp import TPProcessGroup
    tok, ids = get_ids()
    n = ids.shape[-1]
    pg = TPProcessGroup(MD, SPLIT, MAXSEQ, MAXSEQ, "ExLlamaV2Cache_Nemo",
                        max_input_len=MAXINPUT)
    pg.start()
    print(f"[repro] TP loaded kv_k={os.environ.get('EXL2_KV_K')} "
          f"graphs={os.environ.get('EXL2_TP_GRAPHS')} p2p={os.environ.get('EXL2_TP_P2P', '1')}",
          flush=True)
    logits = pg.forward(ids, 0, n, 1, True)
    nxt = int(torch.argmax(logits[0, -1].float()))
    print(f"[repro] prefill n={n} first={nxt} top8={top8(logits[0, -1])}", flush=True)
    out = [nxt]
    past = n
    for step in range(NTOK):
        cur = torch.tensor([[nxt]], dtype=torch.long)
        lg = pg.forward(cur, past, 1, 1, True)
        nxt = int(torch.argmax(lg[0, -1].float()))
        out.append(nxt)
        if step < 5:
            print(f"[repro] step{step} tok={nxt} top8={top8(lg[0, -1])}", flush=True)
        past += 1
    print("[repro] IDS:", out, flush=True)
    print("[repro] TEXT:", tok.decode(out), flush=True)
    pg.close()
    print("[repro] CLOSED", flush=True)


def run_single():
    from exllamav2.config import ExLlamaV2Config
    from exllamav2.model import ExLlamaV2
    from exllamav2.cache import ExLlamaV2Cache_Nemo
    tok, ids = get_ids()
    cfg = ExLlamaV2Config()
    cfg.model_dir = MD
    cfg.max_seq_len = MAXSEQ
    cfg.max_input_len = MAXINPUT
    cfg.max_batch_size = 1
    cfg.prepare()
    if os.environ.get("NEMO_NO_FP8") == "1":
        cfg.nemo_fp8_kv = False
        cfg.nemo_fp8_indexer = False
        print("[repro] fp8 KV/indexer fake-quant DISABLED", flush=True)
    model = ExLlamaV2(cfg)
    cache = ExLlamaV2Cache_Nemo(model, batch_size=1, max_seq_len=MAXSEQ, lazy=True)
    model.load_autosplit(cache)
    print("[repro] single autosplit loaded", flush=True)
    logits, _ = model.forward(ids, cache=cache, return_last_state=True)
    nxt = int(torch.argmax(logits[0, -1].float()))
    print(f"[repro] prefill n={ids.shape[-1]} first={nxt} top8={top8(logits[0, -1])}", flush=True)
    out = [nxt]
    for step in range(NTOK):
        cur = torch.tensor([[nxt]], dtype=torch.long)
        lg, _ = model.forward(cur, cache=cache, return_last_state=True)
        nxt = int(torch.argmax(lg[0, -1].float()))
        out.append(nxt)
        if step < 5:
            print(f"[repro] step{step} tok={nxt} top8={top8(lg[0, -1])}", flush=True)
    print("[repro] IDS:", out, flush=True)
    print("[repro] TEXT:", tok.decode(out), flush=True)


if __name__ == "__main__":
    if MODE == "tp":
        run_tp()
    else:
        run_single()
