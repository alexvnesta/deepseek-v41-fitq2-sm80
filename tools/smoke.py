"""Short end-to-end smoke prompts against an OpenAI-compatible endpoint (stdlib only)."""
import json
import sys
import time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18142/v1/chat/completions"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "modcall-f2-fitq"
PROMPTS = [
    ("chat", "In two sentences, what is a Hadamard transform used for in model quantization?", "low"),
    ("math", "What is 17 * 23 + 144 / 12? Show the arithmetic briefly and give the final number.", "low"),
    ("code", "Write a Python function is_prime(n) with a short docstring. Output only the code.", "low"),
    ("fact", "Name the capital of Australia and the year Canberra was officially founded.", "none"),
]
for name, prompt, effort in PROMPTS:
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": 1500,
            "temperature": 1.0, "top_p": 0.95, "stream": True, "stream_options": {"include_usage": True},
            "reasoning_effort": effort}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; content = []; rlen = 0; usage = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            for ch in d.get("choices", []):
                de = ch.get("delta", {})
                if (de.get("content") or de.get("reasoning_content") or de.get("reasoning")) and first is None:
                    first = time.time()
                content.append(de.get("content") or "")
                rlen += len(de.get("reasoning_content") or de.get("reasoning") or "")
    t1 = time.time()
    n = (usage or {}).get("completion_tokens", 0)
    rate = n / (t1 - first) if first and t1 > first else 0
    print(f"=== {name}: {n} tok, ttft {first - t0 if first else -1:.2f}s, {rate:.1f} tok/s, reasoning chars {rlen}")
    print("".join(content).strip()[:700])
