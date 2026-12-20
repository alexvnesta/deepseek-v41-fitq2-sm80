"""Live smoke test of parallel tool calls on the engine or the router (stdlib only).

    python3 toolcall_live_check.py --url http://127.0.0.1:8012 --out toolcalls.json

Asks for two tool calls in one turn whose argument payloads are both `{"x": 1}`, against two
schemas: `set_point` takes `x` directly, `submit_job` has a real parameter named `arguments`.
That is the shape of vllm-project/vllm#75792 (serve/patch_dsv41_toolcalls.py): each call must be
converted with its own schema, giving `{"x": 1}` and `{"arguments": {"x": 1}}`. Run once without
and once with streaming. The model chooses how it writes the calls, so this shows the patched
parser working end to end; the exact failing text is covered by serve/test_dsv41_toolcalls.py.
"""
import argparse
import json
import sys
import urllib.request

TOOLS = [
    {"type": "function", "function": {
        "name": "set_point", "description": "Set the integer set point x.",
        "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}},
    {"type": "function", "function": {
        "name": "submit_job", "description": "Submit a job. `arguments` is the job's argument object.",
        "parameters": {"type": "object", "properties": {"arguments": {"type": "object"}},
                       "required": ["arguments"]}}},
]
PROMPT = ("In one turn, make two tool calls in parallel and write nothing else: "
          "set_point with x = 1, and submit_job whose `arguments` parameter is the object {\"x\": 1}.")
EXPECTED = {"set_point": {"x": 1}, "submit_job": {"arguments": {"x": 1}}}


def post(base, body, timeout=300):
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def run(base, model, stream, seed):
    body = {"model": model, "messages": [{"role": "user", "content": PROMPT}], "tools": TOOLS,
            "tool_choice": "auto", "max_tokens": 400, "seed": seed, "temperature": 0.7, "top_p": 0.95,
            "reasoning_effort": "none", "stream": stream}
    calls, finish = {}, None
    with post(base, body) as r:
        if not stream:
            choice = json.loads(r.read())["choices"][0]
            finish = choice.get("finish_reason")
            for i, c in enumerate(choice["message"].get("tool_calls") or []):
                calls[i] = [c["function"]["name"], c["function"]["arguments"]]
        else:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                for choice in json.loads(line[5:]).get("choices", []):
                    finish = choice.get("finish_reason") or finish
                    for c in (choice.get("delta") or {}).get("tool_calls") or []:
                        slot = calls.setdefault(c["index"], ["", ""])
                        fn = c.get("function") or {}
                        slot[0] += fn.get("name") or ""
                        slot[1] += fn.get("arguments") or ""
    parsed = []
    for i in sorted(calls):
        name, raw_args = calls[i]
        try:
            parsed.append([name, json.loads(raw_args)])
        except ValueError:
            parsed.append([name, {"_unparsed": raw_args}])
    ok = len(parsed) == 2 and all(EXPECTED.get(n) == a for n, a in parsed) and \
        {n for n, _ in parsed} == set(EXPECTED)
    return {"stream": stream, "seed": seed, "finish_reason": finish, "calls": parsed, "ok": ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18141")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--out", default="")
    ap.add_argument("--seeds", default="1,2")
    a = ap.parse_args()
    runs = [run(a.url, a.model, stream, int(s)) for stream in (False, True) for s in a.seeds.split(",")]
    for r in runs:
        print(json.dumps(r))
    result = {"url": a.url, "expected": EXPECTED, "runs": runs, "all_ok": all(r["ok"] for r in runs)}
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)
    print("ALL OK" if result["all_ok"] else "NOT ALL OK")
    return 0 if result["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
