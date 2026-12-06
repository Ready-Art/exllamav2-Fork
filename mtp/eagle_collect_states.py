"""Phase 1 of EAGLE-on-Behemoth fine-tuning: collect the target's hidden states.

Loads Behemoth (EXL2.5 quant) across GPUs via the fork's single-process split load,
runs forward over a text dataset, and streams (token_id, POST-final-norm hidden) pairs
to disk as raw memmap-friendly binaries. States are written incrementally -- the full
cache never sits in system RAM (the box has ~110 GB usable; 2M tokens of fp16 hidden
is ~48 GB on disk, fine on /cache's 468 GB).

Output (in --out):
  hidden.bin   fp16 LE, shape (total_tokens, hidden_size), row-major
  tokens.bin   int32 LE, shape (total_tokens,)
  meta.json    {total_tokens, hidden_size, norm_eps, norm_applied:true, model, seq_len}

Usage:
  python mtp/eagle_collect_states.py \
      --model /home/westfox35/exl2work/models/Behemoth-128B-v3-EXL25-4U-HAD-AWQ-HB16 \
      --norm-model /home/westfox35/exl2work/models/Behemoth-128B-v3 \
      --data /path/to/behemoth_style_text.jsonl --out /cache/eagle_states \
      --seq-len 2048 --max-tokens 2000000 --gpu-split 18 18 18 18

--data: a .txt (whole file), .jsonl ({"text": ...} per line), or a directory of those.
Use Behemoth-style creative/roleplay text so the features match your serving workload.
"""
import argparse, json, os, sys, glob
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def read_texts(path):
    files = []
    if os.path.isdir(path):
        for ext in ("*.jsonl", "*.txt", "*.json"):
            files += sorted(glob.glob(os.path.join(path, ext)))
    else:
        files = [path]
    for fp in files:
        if fp.endswith(".jsonl"):
            with open(fp, encoding="utf8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        t = obj.get("text") or obj.get("content") or ""
                    except json.JSONDecodeError:
                        t = line
                    if t:
                        yield t
        else:
            with open(fp, encoding="utf8") as f:
                yield f.read()


def load_norm_weight(norm_model_dir, device):
    """Load the target final-norm weight (fp16) from the original BF16 checkpoint."""
    from safetensors import safe_open
    idx_path = os.path.join(norm_model_dir, "model.safetensors.index.json")
    key = "model.norm.weight"
    if os.path.exists(idx_path):
        idx = json.load(open(idx_path))
        shard = idx["weight_map"][key]
        fp = os.path.join(norm_model_dir, shard)
    else:
        fp = os.path.join(norm_model_dir, "model.safetensors")
    with safe_open(fp, framework="pt") as f:
        return f.get_tensor(key).to(device).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Behemoth EXL2.5 quant dir")
    ap.add_argument("--norm-model", required=True, help="original BF16 dir (for model.norm.weight)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=2_000_000)
    ap.add_argument("--gpu-split", type=float, nargs="+", default=[22, 22, 22, 22])
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    from exllamav2 import ExLlamaV2, ExLlamaV2Config, ExLlamaV2Tokenizer
    config = ExLlamaV2Config()
    config.model_dir = args.model
    config.max_input_len = args.seq_len
    config.max_batch_size = 1
    config.prepare()
    # prepare() resets max_seq_len to the config's 262144; override AFTER it so the
    # attention scratch (sized by max_seq_len) stays bounded for short-seq collection.
    config.max_seq_len = args.seq_len
    config.max_input_len = args.seq_len
    tokenizer = ExLlamaV2Tokenizer(config)
    model = ExLlamaV2(config)
    print(f"[collect] loading {args.model} split={args.gpu_split}", flush=True)
    model.load(gpu_split=args.gpu_split)
    dev = torch.device("cpu")   # fork keeps token embeddings on CPU (embed_cpu=True)
    norm_w = load_norm_weight(args.norm_model, dev)
    eps = float(config.norm_eps)
    H = config.hidden_size
    print(f"[collect] H={H} eps={eps} norm_w_rms={norm_w.pow(2).mean().sqrt().item():.4f}", flush=True)

    hidden_path = os.path.join(args.out, "hidden.bin")
    tokens_path = os.path.join(args.out, "tokens.bin")
    fh = open(hidden_path, "wb")
    ft = open(tokens_path, "wb")
    total = 0
    buf_ids = []
    import time
    t0 = time.time()
    seq = args.seq_len

    def flush_seq(ids):
        nonlocal total
        if len(ids) < seq:
            return
        x = torch.tensor(ids[:seq], dtype=torch.long, device=dev).unsqueeze(0)
        with torch.inference_mode():
            out = model.forward(x, return_row_states=True, last_id_only=True)
        row = out[1] if isinstance(out, tuple) else out
        row = row[0].detach().cpu().float()  # (seq, H) pre-final-norm
        # post-final-norm RMSNorm (matches the fork EAGLE _target_hidden)
        row = row * torch.rsqrt(row.pow(2).mean(-1, keepdim=True) + eps) * norm_w
        fh.write(row.half().cpu().numpy().tobytes())
        ft.write(np.asarray(ids[:seq], dtype=np.int32).tobytes())
        total += seq
        if total % (seq * 50) == 0:
            fh.flush(); ft.flush()
            el = time.time() - t0
            print(f"[collect] {total} tokens ({total/el:.0f} t/s)", flush=True)

    stop = False
    for text in read_texts(args.data):
        if stop:
            break
        ids = tokenizer.encode(text).tolist()
        if isinstance(ids[0], list):
            ids = ids[0]
        buf_ids.extend(ids)
        while len(buf_ids) >= seq:
            flush_seq(buf_ids[:seq])
            buf_ids = buf_ids[seq:]
            if total >= args.max_tokens:
                stop = True
                break
    fh.close(); ft.close()
    meta = dict(total_tokens=total, hidden_size=H, norm_eps=eps, norm_applied=True,
                model=args.model, seq_len=seq)
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    el = time.time() - t0
    print(f"[collect] DONE {total} tokens in {el/60:.1f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
