#!/usr/bin/env python3
"""Stage 3 client: sustained-performance bench against a running tabby
server. Sampling is pinned per the request: temperature 1.0, top_k 64,
min_p 0.05, max_tokens 4096.

Phases (each reported as one summary line, appended to the bench log):
  A. cold 12k-token prompt, single reply (prefill + decode t/s)
  B. sequential continuations (same conversation, growing context --
     the "multiple replies" regime; cache reuse should keep TTFT low)
  C. REGEX on/off A/B: same 12k prompt, ban_regex present vs absent
  D. 3 concurrent requests on the 12k prompt (max_batch regime)

Streamed via SSE so TTFT (first content token) and decode t/s are
measured separately. Stdlib only.
"""

import json
import os
import sys
import threading
import time
import urllib.request

BASE = os.environ.get("BENCH_BASE", "http://127.0.0.1:5000")
KEY = os.environ.get("BENCH_API_KEY", "")
SAMPLING = {"temperature": 1.0, "top_k": 64, "min_p": 0.05, "top_p": 0.95,
            "max_tokens": 4096}
BAN_PATTERNS = [
    r"\bnot\s+(?:just|only|merely)?\s*(?:(?!but\b|[.?!]).){1,50}?[,;:—–-]?\s*but\s+(?:also\s+)?",
    r"\bnot\s+only\s+(?:(?!but\b|[.?!]).){1,50}?[,;:—–-]?\s*but\s+also\s+",
]

PARA = ("The harbour at dawn was quiet, and the gulls argued over the last of "
        "the bread crusts while the fishermen mended their nets. Nobody in the "
        "town remembered a summer quite like this one, and the old lighthouse "
        "keeper insisted the sea had been talking in its sleep. She wrote it "
        "all down in a ledger bound in oilcloth, page after page, because "
        "somebody had to keep the record straight when the tide took "
        "everything else away.\n")


def make_prompt(n_paras=220):
    return "".join(f"Entry {i}. {PARA}" for i in range(n_paras))


def chat(messages, extra=None, timeout=1800):
    body = {"model": "bench", "messages": messages, "stream": True,
            "stream_options": {"include_usage": True}, **SAMPLING}
    if extra:
        body.update(extra)
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 **({"Authorization": f"Bearer {KEY}"} if KEY else {})})
    t0 = time.perf_counter()
    ttft = None
    n_tokens = 0
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except Exception:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    n_tokens += 1
    total = time.perf_counter() - t0
    return {"ttft_s": ttft, "total_s": total, "chunks": n_tokens,
            "usage": usage}


def report(tag, r):
    u = r["usage"]
    gen = u.get("completion_tokens", r["chunks"])
    prompt = u.get("prompt_tokens", "?")
    decode = max(r["total_s"] - (r["ttft_s"] or 0), 1e-9)
    print(f"[bench] {tag}: ttft={r['ttft_s']:.2f}s total={r['total_s']:.1f}s "
          f"prompt_tok={prompt} gen_tok={gen} decode_tps={gen / decode:.1f} "
          f"usage={u}", flush=True)
    return r


def main():
    prompt = make_prompt(220)
    print(f"[bench] prompt chars={len(prompt)} sampling={SAMPLING}", flush=True)
    report("A_cold_12k", chat([{"role": "user", "content": prompt + "\nWrite the next entry."}]))
    history = [{"role": "user", "content": prompt + "\nWrite the next entry."},
               {"role": "assistant", "content": "Entry continues."}]
    for i in range(3):
        history.append({"role": "user", "content": f"Continue entry {i + 1}, keeping the ledger style."})
        r = report(f"B_continuation_{i + 1}", chat(history))
        history.append({"role": "assistant", "content": "Continued."})
    report("C_regex_on", chat(
        [{"role": "user", "content": prompt + "\nWrite the next entry."}],
        {"ban_regex": BAN_PATTERNS}))
    report("C_regex_off", chat(
        [{"role": "user", "content": prompt + "\nWrite the next entry."}]))
    results = {}

    def worker(idx):
        results[idx] = chat([{"role": "user",
                              "content": prompt + f"\nWrite entry {idx}."}])

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for i in sorted(results):
        report(f"D_concurrent_{i}", results[i])
    print(f"[bench] D_wall_total={time.perf_counter() - t0:.1f}s", flush=True)
    print("SERVER_BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
