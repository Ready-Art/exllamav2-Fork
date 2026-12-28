"""LoRA-on-Muse parity: fork MP combine mode vs HF bf16 with merged adapter deltas.

Phases (each its own subprocess; second NCCL init in-process is unsafe):
  hf    -- CPU bf16 MuseGlimmerForConditionalGeneration, manually merge the
           adapter deltas (W += scaling * alpha/r * B@A) into the HF weights,
           greedy-generate the cases, save token ids.
  fork  -- MP TP4 EXL2.5 checkpoint, pg.load_lora per spec, COMBINE identity
           (pg.combined_lora_id -> set_row_lora), greedy-generate, compare.
  both  -- run hf then fork, report parity.

Env:
  LORA_MODEL_DIR  fork checkpoint (default models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16)
  LORA_HF_DIR     HF bf16 source (default weights/Muse-Glimmer-1.5-30B)
  LORA_SPECS      "dir:scaling[,dir:scaling]" (default lora/Spiced-Musings-30B-LoRA:1.0)
  LORA_REF        ref file (default lora_muse_ref.pt)
  LORA_MAXSEQ     default 4096
  WITH_DFLASH=1   fork phase also runs DFlash2 greedy verify == plain greedy
  LORA_OFF=1      fork phase loads NO adapters (base A/B; must differ from LoRA-on)

Usage (from ~/exl2work):
  python exllamav2-Fork/mtp/lora_muse_test.py both
"""
import json
import os
import subprocess
import sys
import time

import torch

BASE = os.environ.get("EXL2WORK", "/home/westfox35/exl2work")
MD = os.environ.get("LORA_MODEL_DIR", f"{BASE}/models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16")
HF_DIR = os.environ.get("LORA_HF_DIR", f"{BASE}/weights/Muse-Glimmer-1.5-30B")
DRAFT_DIR = os.environ.get("DFLASH_DRAFT_DIR", f"{BASE}/weights/Muse-Glimmer-1.5-30B-assistant")
SPECS = os.environ.get("LORA_SPECS", f"{BASE}/lora/Spiced-Musings-30B-LoRA:1.0")
REF = os.environ.get("LORA_REF", f"{BASE}/lora_muse_ref.pt")
MAXSEQ = int(os.environ.get("LORA_MAXSEQ", "4096"))
BOS = 200000

CASES = [
    ("What is 2+2? Answer in one sentence.", 64),
    ("Explain what a hash map is and when to use one, in three short paragraphs.", 128),
]


def parse_specs():
    out = []
    for part in SPECS.split(","):
        part = part.strip()
        if not part:
            continue
        d, _, s = part.rpartition(":")
        out.append((d, float(s) if s else 1.0))
    return out


def build_prompt(tok, q):
    enc = tok.encode(q)
    if hasattr(enc, "tolist"):
        enc = enc.view(-1).tolist()
    return [BOS] + list(enc)


def hf_phase():
    from transformers import AutoTokenizer, MuseGlimmerForConditionalGeneration
    from safetensors.torch import load_file
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        HF_DIR, torch_dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True)
    model.eval()
    params = dict(model.named_parameters())
    specs = parse_specs()
    for d, scaling in specs:
        cfg = json.load(open(os.path.join(d, "adapter_config.json")))
        r = cfg["r"]
        alpha = float(cfg["lora_alpha"])
        fac = alpha / (r ** 0.5) if cfg.get("use_rslora") else alpha / r
        f = load_file(os.path.join(d, "adapter_model.safetensors"), device="cpu")
        pairs = {}
        for k, t in f.items():
            if k.endswith(".lora_A.weight"):
                pairs.setdefault(k[:-len(".lora_A.weight")], {})["A"] = t
            elif k.endswith(".lora_B.weight"):
                pairs.setdefault(k[:-len(".lora_B.weight")], {})["B"] = t
        n = 0
        for stem, ab in pairs.items():
            pname = stem.replace("base_model.model.", "", 1) + ".weight"
            if pname not in params:
                raise KeyError(f"HF param not found for adapter key {stem} -> {pname}")
            w = params[pname]
            delta = (ab["B"].float() @ ab["A"].float()) * (fac * scaling)
            w.data = (w.data.float() + delta).to(torch.bfloat16)
            n += 1
        print(f"[hf] merged {n} deltas from {os.path.basename(d)} "
              f"(r={r} alpha={alpha} scaling={scaling})", flush=True)
    results = []
    for ci, (q, nmax) in enumerate(CASES):
        ids = build_prompt(tok, q)
        inp = torch.tensor([ids], dtype=torch.long)
        past = None
        out_ids = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(nmax):
                out = model(input_ids=inp, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = int(out.logits[0, -1].float().argmax())
                out_ids.append(nxt)
                inp = torch.tensor([[nxt]], dtype=torch.long)
        dt = time.perf_counter() - t0
        text = tok.decode(out_ids)
        print(f"=== CASE {ci} BEGIN ===\n{text}\n=== CASE {ci} END ===", flush=True)
        print(f"[hf case {ci}] {len(out_ids)} tok in {dt:.1f}s", flush=True)
        results.append({"prompt": ids, "out": out_ids})
    torch.save({"specs": specs, "cases": results}, REF)
    print(f"[hf] saved {REF}", flush=True)


def make_pg():
    from exllamav2 import ExLlamaV2Config, ExLlamaV2Tokenizer
    from exllamav2.tp_mp import TPProcessGroup
    c = ExLlamaV2Config()
    c.model_dir = MD
    c.prepare()
    c.arch_compat_overrides()
    c.max_seq_len = MAXSEQ
    tok = ExLlamaV2Tokenizer(c)
    pg = TPProcessGroup(MD, [20.0] * 4, MAXSEQ, MAXSEQ, "ExLlamaV2Cache_SWA")
    pg.start()
    return pg, tok


def greedy(pg, ids_t, nmax):
    np_ = ids_t.shape[-1]
    logits = pg.forward(ids_t, 0, np_, 1, True)
    nxt = int(torch.argmax(logits[0, -1].float()))
    past = np_
    out_ids = [nxt]
    t0 = time.perf_counter()
    while len(out_ids) < nmax:
        cur = torch.tensor([[nxt]], dtype=torch.long)
        lg = pg.forward(cur, past, 1, 1, True)
        nxt = int(torch.argmax(lg[0, -1].float()))
        out_ids.append(nxt)
        past += 1
    return out_ids, time.perf_counter() - t0


def fork_phase():
    pg, tok = make_pg()
    try:
        specs = [] if os.environ.get("LORA_OFF") == "1" else parse_specs()
        for d, scaling in specs:
            lid = pg.load_lora(d, scaling)
            print(f"[fork] loaded {os.path.basename(d)} scaling={scaling} id={lid}", flush=True)
        if specs:
            comb = pg.combined_lora_id()
            pg.set_row_lora(0, comb)
            print(f"[fork] combine identity {comb} on row 0", flush=True)
        ref = torch.load(REF) if os.path.exists(REF) else None
        ok = True
        for ci, (q, nmax) in enumerate(CASES):
            ids = build_prompt(tok, q)
            ids_t = torch.tensor([ids], dtype=torch.long)
            out_ids, dt = greedy(pg, ids_t, nmax)
            text = tok.decode(torch.tensor([out_ids]))[0]
            print(f"=== CASE {ci} BEGIN ===\n{text}\n=== CASE {ci} END ===", flush=True)
            print(f"[fork case {ci}] {len(out_ids)} tok in {dt:.2f}s "
                  f"({len(out_ids)/dt:.1f} t/s)", flush=True)
            if ref is not None:
                r = ref["cases"][ci]["out"]
                same = sum(a == b for a, b in zip(out_ids, r))
                first = next((i for i, (a, b) in enumerate(zip(out_ids, r)) if a != b), min(len(out_ids), len(r)))
                # Quant noise may flip a near-tie argmax; require the short case
                # exact and the long case to track the reference closely.
                good = (same == len(r)) if nmax <= 64 else (first >= 32 or same >= 0.95 * len(r))
                ok &= good
                print(f"[{'PASS' if good else 'FAIL'}] case {ci} vs HF: "
                      f"{same}/{len(r)} positional match, first divergence @{first}", flush=True)
            pg.mtp_reset_cache()
        if os.environ.get("WITH_DFLASH") == "1" and specs:
            from exllamav2.dflash_drafter import DFlashDrafter
            from exllamav2.mtp_mp import MTPMPDriver
            drafter = DFlashDrafter(pg, DRAFT_DIR, device=0, num_draft_tokens=3)
            pg.enable_mtp(drafter, drafter.num_draft_tokens)
            pg.mtp_reset_cache()
            for ci, (q, nmax) in enumerate(CASES):
                ids = build_prompt(tok, q)
                ids_t = torch.tensor([ids], dtype=torch.long)
                plain, _ = greedy(pg, ids_t, nmax)
                pg.mtp_reset_cache()
                logits, state, aux = pg.forward_state(ids_t, last_id_only=True,
                                                      cpu_logits=True, return_row_aux=True)
                drv = MTPMPDriver(pg, drafter, window=drafter.num_draft_tokens)
                drv.begin(ids_t, logits, state, aux=aux, aux_p0=0)
                d_out = [drv.step() for _ in range(nmax)]
                match = d_out == plain
                ok &= match
                print(f"[{'PASS' if match else 'FAIL'}] case {ci} DFlash2+LoRA greedy == plain greedy "
                      f"(acc/round {drv.stats().get('acc_per_round', '?')})", flush=True)
                pg.mtp_reset_cache()
        print("FORK ALL PASS" if ok else "FORK FAILURES PRESENT", flush=True)
        sys.exit(0 if ok else 1)
    finally:
        pg.close()


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "both"
    if phase in ("hf", "fork"):
        {"hf": hf_phase, "fork": fork_phase}[phase]()
        return
    for p in ("hf", "fork"):
        print(f"\n########## {p} ##########", flush=True)
        r = subprocess.run([sys.executable, os.path.abspath(__file__), p],
                           capture_output=True, text=True)
        sys.stdout.write(r.stdout)
        sys.stderr.write(r.stderr)
        if p == "fork" and r.returncode != 0:
            print("*** fork phase FAILED ***", flush=True)
            sys.exit(1)
        if p == "hf" and r.returncode != 0:
            print("*** hf phase FAILED ***", flush=True)
            sys.exit(1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
