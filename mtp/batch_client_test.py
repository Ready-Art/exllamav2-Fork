"""Concurrent built-in-MTP batch test against the live tabby server (port 5002).
Sends B concurrent greedy (temp 0) requests, checks coherence, and compares one
batch row's output to a solo request of the same prompt (must match for greedy)."""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "http://127.0.0.1:5002"
PROMPTS = [
    "Write a short story about a robot learning to paint.",
    "Explain how a rainbow forms, in simple terms.",
    "List three ideas for a weekend project and briefly describe each.",
    "What is the capital of France? Answer in one sentence.",
]


def post(payload, timeout=300):
    req = urllib.request.Request(
        BASE + "/v1/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    resp = urllib.request.urlopen(req, timeout=timeout)
    return json.loads(resp.read())


def gen(prompt, max_tokens=120):
    r = post({"messages": [{"role": "user", "content": prompt}],
              "max_tokens": max_tokens, "temperature": 0.0,
              "chat_template_kwargs": {"enable_thinking": False}})
    return r["choices"][0]["message"]["content"]


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    prompts = PROMPTS[:B]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=B) as ex:
        outs = list(ex.map(lambda p: gen(p), prompts))
    dt = time.time() - t0
    for i, o in enumerate(outs):
        print(f"--- batch row {i} ({len(o)} chars) ---")
        print(o[:300])
    # Solo reference for row 0 (greedy must match the batched row 0).
    solo = gen(prompts[0])
    match = solo.strip() == outs[0].strip()
    print(f"\nB={B} concurrent wall {dt:.1f}s; solo-vs-batch row0 match={match}")
    if not match:
        print("SOLO:", solo[:300])
    ok = all(len(o) > 5 for o in outs)
    print("COHERENT:", ok, "GREEDY_MATCH:", match)


if __name__ == "__main__":
    main()
