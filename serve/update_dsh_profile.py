#!/usr/bin/env python3
"""Update a DSH cordis.patch.yml for the 2026-12-19 FITQ promotion (DeepSeek-only local route)."""
import re
import sys
from pathlib import Path

OLD_NAME = 'name: "DeepSeek V4.1 Flash 1214 · 320K · A4NX · DSpark · ablated"'
NEW_NAME = 'name: "DeepSeek V4.1 Flash 1214 · 262K · FITQ-t3 · TP2 · DSpark · vision · uncensored"'
OLD_COMMENT = (
    "#     llm.orchestrated.bio, managed by glm-qwen-switcher). All three dual-A100\n"
    "#     models run on vLLM with clean base weights + runtime abliteration:\n"
    "#       - deepseek-v4.1-flash (resident default: 1214 · A4NX + DSpark + Maya L25)\n"
    "#       - GLM-5.3-Flash       (on-demand: A4NX + DFlash2 + weightless GLP)\n"
    "#       - qwen3.8-flash-next  (on-demand: W4A16 + DFlash2 + ablation-v2)\n"
)
NEW_COMMENT = (
    "#     llm.orchestrated.bio, llm-router). Since 2026-12-19 the dual-A100 box\n"
    "#     serves one model (Qwen3.8-Flash-Next and GLM-5.3-Flash were removed):\n"
    "#       - deepseek-v4.1-flash (Modcall 1214 UNCENSORED F2 FITQ-t3 · TP=2 · DSpark k=5\n"
    "#         · CPU-offloaded vision · GPU->RAM->NVMe KV tiers · 262K context)\n"
)
DROP_IDS = ("GLM-5.3-Flash", "qwen3.8-flash-next")


def drop_model_blocks(text: str) -> str:
    lines = text.splitlines(keepends=True)
    out, i = [], 0
    while i < len(lines):
        m = re.match(r"^(\s*)- id: (\S+)\s*$", lines[i])
        if m and m.group(2) in DROP_IDS:
            indent = len(m.group(1))
            i += 1
            while i < len(lines):
                nxt = lines[i]
                stripped = nxt.lstrip(" ")
                cur = len(nxt) - len(stripped)
                if stripped.strip() and (cur < indent or (cur == indent and stripped.startswith("- "))):
                    break
                i += 1
            continue
        out.append(lines[i])
        i += 1
    return "".join(out)


def main(path: str):
    p = Path(path)
    text = p.read_text()
    assert text.count(OLD_NAME) == 1, "deepseek display name not found exactly once"
    text = text.replace(OLD_NAME, NEW_NAME)
    # contextWindow of the deepseek entry only (first occurrence after the new name)
    idx = text.index(NEW_NAME)
    j = text.index("contextWindow: 327680", idx)
    text = text[:j] + "contextWindow: 262144" + text[j + len("contextWindow: 327680"):]
    if OLD_COMMENT in text:
        text = text.replace(OLD_COMMENT, NEW_COMMENT)
    text = drop_model_blocks(text)
    for bad in DROP_IDS:
        assert f"- id: {bad}" not in text, bad
    p.write_text(text)
    print(f"updated {p}")


if __name__ == "__main__":
    main(sys.argv[1])
