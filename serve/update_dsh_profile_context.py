#!/usr/bin/env python3
"""Set the context window of the deepseek-v4.1-flash entry in a DSH cordis.patch.yml.

    update_dsh_profile_context.py <cordis.patch.yml> [old=262144] [new=327680]

Edits only the deepseek-v4.1-flash model entry (its contextWindow and the size in its display
name) and the header comment that states the context size. Other models are left alone. The
caller makes the backup.
"""
import re
import sys
from pathlib import Path


LABELS = {262144: "262K", 327680: "320K", 524288: "512K"}   # as written in the display names


def label(tokens: int) -> str:
    return LABELS[tokens]


def main(path: str, old: int = 262144, new: int = 327680) -> None:
    p = Path(path)
    lines = p.read_text().splitlines(keepends=True)
    start = next(i for i, ln in enumerate(lines) if re.match(r"^\s*- id: deepseek-v4\.1-flash\s*$", ln))
    indent = len(lines[start]) - len(lines[start].lstrip(" "))
    end = start + 1
    while end < len(lines):
        ln = lines[end]
        cur = len(ln) - len(ln.lstrip(" "))
        if ln.strip() and (cur < indent or (cur == indent and ln.lstrip().startswith("- "))):
            break
        end += 1
    block = "".join(lines[start:end])
    assert block.count(f"contextWindow: {old}") == 1, "contextWindow of the deepseek entry not found once"
    assert block.count(f"· {label(old)} ·") == 1, "size label in the deepseek display name not found once"
    block = block.replace(f"contextWindow: {old}", f"contextWindow: {new}")
    block = block.replace(f"· {label(old)} ·", f"· {label(new)} ·")
    text = "".join(lines[:start]) + block + "".join(lines[end:])
    text = text.replace(f"KV tiers · {label(old)} context)", f"KV tiers · {label(new)} context)")
    p.write_text(text)
    print(f"updated {p}: deepseek-v4.1-flash contextWindow {old} -> {new}")


if __name__ == "__main__":
    main(sys.argv[1], *(int(x) for x in sys.argv[2:4]))
