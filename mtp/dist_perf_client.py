"""Long-context B=1 perf probe: send a ~20k-token prompt, generate, so the server logs
[mtp-mp] draft ms/round. Compare dist-xattn (local KV) vs IPC (peer KV over P2P).
Usage: venv/bin/python exllamav2-Fork/mtp/dist_perf_client.py [--key KEY] [--gen 256]
"""
import argparse, time, requests

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:5000")
ap.add_argument("--key", default="a974099eec86677ba77dcb77a6ba71d5")
ap.add_argument("--gen", type=int, default=256)
a = ap.parse_args()

# ~20k tokens of repeated filler + a question at the end.
filler = ("The history of computing spans many decades, from early mechanical calculators "
          "to modern semiconductor processors. ") * 1400
prompt = filler + "\n\nBased on the text above, write a detailed 600-word essay about the history of computing. Do not stop early."
r = requests.post(a.url + "/v1/chat/completions",
                  headers={"Authorization": f"Bearer {a.key}"},
                  json={"model": "Gemma-4-31B-IT-EXL25-6U-HAD-AWQ-HB16",
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": a.gen, "temperature": 0.8, "stream": False},
                  timeout=600)
d = r.json()
u = d.get("usage") or {}
print("prompt_tokens:", u.get("prompt_tokens"), "completion_tokens:", u.get("completion_tokens"))
if "choices" in d:
    print("text:", d["choices"][0]["message"]["content"][:120])
else:
    print("resp:", str(d)[:200])
