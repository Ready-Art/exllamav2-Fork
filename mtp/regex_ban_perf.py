"""CPU perf probe for the regex-ban mask with the operator's regex.yml patterns
on a given model's tokenizer. Feeds prose tails token-by-token and times
ban_spec() (the core per-position mask computation) -- the path that collapsed
to ~5 s/round before exl2 5cc16ef / ff45bb0. No GPU, no server, no auth.

  venv/bin/python exllamav2-Fork/mtp/regex_ban_perf.py [model_dir]
"""
import json
import statistics
import sys
import time

from exllamav2.config import ExLlamaV2Config
from exllamav2.tokenizer.tokenizer import ExLlamaV2Tokenizer
from exllamav2.generator.filters.regex_ban import RegexBanFilter

MD = sys.argv[1] if len(sys.argv) > 1 else "models/Amuse-Glummer-30B-v1-EXL25-6U-HAD-AWQ-HB16"
cfg = ExLlamaV2Config()
cfg.model_dir = MD
cfg.prepare()
tok = ExLlamaV2Tokenizer(cfg)
pats = json.load(open("/home/westfox35/regex.yml"))
print(f"model={MD} vocab={tok.get_vocab_size()} patterns={len(pats)}", flush=True)

SLOP = ("She smiled, her eyes flashing with something he couldn't name. "
        "It was not just a warning but a promise, and he knew it. "
        "He isn't tired — he is exhausted, his shoulders slumping. "
        "This is not about money — it's about trust. "
        "Her gaze drifted, fingers tapping the table, breath catching. "
        "It was more than just a feeling, less about speed and more about control. ") * 6
CLEAN = ("The afternoon light fell across the quiet street. A dog barked somewhere "
         "near the river, and the wind carried the smell of rain. He walked slowly, "
         "thinking about the letter he had received that morning. ") * 6


def probe(label, text):
    f = RegexBanFilter(None, tok, pats)
    f.begin("")
    enc = tok.encode(text, add_bos=False)
    ids = enc.tolist() if hasattr(enc, "tolist") else list(enc)
    while ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    times = []
    nban = 0
    for t in ids:
        f.feed(int(t))
        t0 = time.perf_counter()
        bids, chars = f.ban_spec()
        times.append((time.perf_counter() - t0) * 1000.0)
        nban += len(bids)
    times.sort()
    p99 = times[min(len(times) - 1, int(len(times) * 0.99))]
    print(f"[{label}] tokens={len(ids)} ban_spec ms mean={statistics.mean(times):.3f} "
          f"max={max(times):.3f} p99={p99:.3f} total={sum(times):.1f} "
          f"banned_ids_sum={nban} exact_warn={f.engine._exact_test_warned}", flush=True)


probe("SLOP", SLOP)
probe("CLEAN", CLEAN)
