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
import time

os.environ.setdefault("EXL2_KV_K", "int8")
os.environ.setdefault("EXL2_KV_V", "int8")
os.environ.setdefault("EXL2_TP_GRAPHS", "1")
os.environ.setdefault("NCCL_P2P_LEVEL", "PXB")

import torch

MD = os.environ.get("NEMO_MODEL_DIR",
                    "models/NemoChonk-Nano-95B-A7B-EXL25-6U-HAD-AWQ-HB16")
MAXSEQ = int(os.environ.get("NEMO_MAXSEQ", "4096"))
MAXINPUT = int(os.environ.get("NEMO_MAXINPUT", "2048"))
SPLIT = [float(x) for x in os.environ.get("NEMO_SPLIT", "20,22,22,22").split(",")]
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
    t0 = time.perf_counter()
    logits = pg.forward(ids, 0, n, 1, True)
    t_pf = time.perf_counter() - t0
    nxt = int(torch.argmax(logits[0, -1].float()))
    print(f"[repro] prefill n={n} {t_pf*1000:.0f} ms first={nxt} top8={top8(logits[0, -1])}", flush=True)
    out = [nxt]
    past = n
    t0 = time.perf_counter()
    for step in range(NTOK):
        cur = torch.tensor([[nxt]], dtype=torch.long)
        lg = pg.forward(cur, past, 1, 1, True)
        nxt = int(torch.argmax(lg[0, -1].float()))
        out.append(nxt)
        if step < 5:
            print(f"[repro] step{step} tok={nxt} top8={top8(lg[0, -1])}", flush=True)
        past += 1
    dt = time.perf_counter() - t0
    print(f"[repro] decode {NTOK} steps {dt:.2f} s = {NTOK/dt:.2f} t/s", flush=True)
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


def run_mtp():
    from exllamav2.tp_mp import TPProcessGroup
    from exllamav2.mtp_nemochonk import NemoChonkMTPDrafter
    from exllamav2.mtp_builtin_mp import BuiltinMTPMPAdapter
    from exllamav2.mtp_mp import MTPMPDriver
    tok, ids = get_ids()
    n = ids.shape[-1]
    W = int(os.environ.get("NEMO_W", "3"))
    pg = TPProcessGroup(MD, SPLIT, MAXSEQ, MAXSEQ, "ExLlamaV2Cache_Nemo",
                        max_input_len=MAXINPUT, max_batch=1)
    pg.start()
    drafter = NemoChonkMTPDrafter(pg.model, device=0, num_draft_tokens=W,
                                 max_seq_len=MAXSEQ, max_batch=1,
                                 sparse_head_columns=int(os.environ.get("NEMO_SPARSE_HEAD", "0")))
    adapter = BuiltinMTPMPAdapter(drafter, pg)
    pg.enable_mtp(adapter, num_draft_tokens=W)
    print(f"[repro] MTP loaded W={W}", flush=True)
    logits, state = pg.forward_state(ids, last_id_only=True, cpu_logits=True,
                                     return_row_states=True)
    drv = MTPMPDriver(pg, adapter, window=W, heal=True)
    drv.begin(ids, logits, state)
    print(f"[repro] begin cur={pg.cache.current_seq_len} expected_pos={drv.expected_pos}", flush=True)
    t0 = time.perf_counter()
    out = [drv.step() for _ in range(NTOK)]
    dt = time.perf_counter() - t0
    print(f"[repro] MTP {len(out)} tokens {dt:.2f} s = {len(out)/dt:.2f} t/s", flush=True)
    st = drv.stats() if hasattr(drv, "stats") else {}
    print("[repro] MTP stats:", {k: st.get(k) for k in ("rounds", "acc_per_round", "emitted_per_round")}, flush=True)
    print("[repro] IDS:", out, flush=True)
    print("[repro] TEXT:", tok.decode(out), flush=True)
    pg.close()
    print("[repro] CLOSED", flush=True)


if __name__ == "__main__":
    if MODE == "tp":
        run_tp()
    elif MODE == "mtp":
        run_mtp()
    else:
        run_single()
