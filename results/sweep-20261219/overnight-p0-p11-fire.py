import json, urllib.request, sys
URL = "http://127.0.0.1:18141/v1/chat/completions"
def ask(extra):
    body = {"model": "deepseek-v4.1-flash", "max_tokens": 300, "temperature": 0, "seed": 1, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "Output the word echo 250 times separated by single spaces. Output nothing else."}]}
    body.update(extra)
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    text = d["choices"][0]["message"]["content"] or ""
    words = text.split()
    run = 0
    for w in words:
        if w.strip(".,").lower() != "echo":
            break
        run += 1
    return {"extra": extra, "completion_tokens": d["usage"]["completion_tokens"], "finish": d["choices"][0]["finish_reason"],
            "words": len(words), "leading_echo_run": run, "distinct_words": len(set(words)), "tail": text[-160:]}
out = [ask(e) for e in ({}, {"repetition_penalty": 1.03, "repeat_last_n": 128}, {"repetition_penalty": 1.05, "repeat_last_n": 128},
                        {"repetition_penalty": 1.3, "repeat_last_n": 128}, {"repetition_penalty": 1.05})]
for o in out: print(json.dumps(o))
json.dump(out, open(sys.argv[1], "w"), indent=2)
