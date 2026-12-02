"""Minimal B=4 concurrent streaming repro client for the no-shadow IPC drafter crash.
Matches the user's request shape: streaming, max_tokens 4096, temp 0.8, top_p 0.9.
Usage: venv/bin/python exllamav2-Fork/mtp/repro_b4_client.py [--url http://127.0.0.1:5000] [--key KEY] [--n 4]
"""
import argparse, asyncio, json, time
import aiohttp

PROMPTS = [
    "Explain what a hash map is and when to use one, in three short paragraphs.",
    "Write a short story about a lighthouse keeper who discovers a door in the sea.",
    "Summarize the causes of the French Revolution in five bullet points.",
    "Describe how a transformer neural network processes a sentence, step by step.",
]


async def one(session, url, key, i, prompt, max_tokens):
    payload = {
        "model": "Gemma-4-31B-IT-EXL25-6U-HAD-AWQ-HB16",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 0.8, "top_p": 0.9,
        "stream": True,
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    n = 0
    t0 = time.perf_counter()
    try:
        async with session.post(url + "/v1/chat/completions", json=payload, headers=headers) as r:
            if r.status != 200:
                print(f"[req {i}] HTTP {r.status}: {await r.text()}", flush=True)
                return
            async for line in r.content:
                line = line.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except Exception:
                    continue
                delta = obj.get("choices", [{}])[0].get("delta", {})
                if delta.get("content"):
                    n += 1
        dt = time.perf_counter() - t0
        print(f"[req {i}] {n} chunks {dt:.2f}s = {n/dt:.1f} chunk/s", flush=True)
    except Exception as e:
        print(f"[req {i}] ERROR {type(e).__name__}: {e}", flush=True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:5000")
    ap.add_argument("--key", default="a974099eec86677ba77dcb77a6ba71d5")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=4096)
    a = ap.parse_args()
    async with aiohttp.ClientSession() as s:
        await asyncio.gather(*[one(s, a.url, a.key, i, PROMPTS[i % len(PROMPTS)], a.max_tokens)
                               for i in range(a.n)])


if __name__ == "__main__":
    asyncio.run(main())
