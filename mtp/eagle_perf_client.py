"""EAGLE serving perf + acceptance probe. Streaming, temp 0, long prompt to
trigger sparse-head activation (>=4096 observed tokens). Measures gen t/s."""
import json, os, sys, time, urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
# Must match the served model name (the quant directory name). Override with
# EAGLE_MODEL when the checkpoint dir is named differently.
MODEL = os.environ.get("EAGLE_MODEL", "Behemoth-123B-v3-EXL25-4U-HAD-AWQ-HB16")
GEN = int(sys.argv[2]) if len(sys.argv) > 2 else 400
LONG = (len(sys.argv) > 3 and sys.argv[3] == "long")
KEY = os.environ.get("API_KEY", "")

para = ("The ocean covers more than seventy percent of the Earth's surface, "
        "driving weather, climate, and the cycles of life across the planet. ")
if LONG:
    content = "Consider the following text and then continue it naturally.\n\n" + (para * 220)
else:
    content = "Write a detailed paragraph about the ocean and its currents."

body = {
    "model": MODEL,
    "messages": [{"role": "user", "content": content}],
    "max_tokens": GEN, "stream": True, "temperature": 0,
}
req = urllib.request.Request(
    f"http://127.0.0.1:{PORT}/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})

t0 = time.perf_counter()
ttft = None
n = 0
last = t0
with urllib.request.urlopen(req, timeout=600) as r:
    for raw in r:
        line = raw.decode("utf8", "ignore").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            obj = json.loads(payload)
        except Exception:
            continue
        delta = obj.get("choices", [{}])[0].get("delta", {})
        piece = delta.get("content") or delta.get("reasoning_content") or ""
        if piece:
            now = time.perf_counter()
            if ttft is None:
                ttft = now - t0
            n += 1
            last = now
total = last - t0
gen_t = total - (ttft or 0)
tps = (n - 1) / gen_t if gen_t > 0 and n > 1 else 0
print(f"prompt_chars={len(content)} tokens_out={n} TTFT={ttft:.2f}s "
      f"gen_time={gen_t:.2f}s GEN_TPS={tps:.2f}")