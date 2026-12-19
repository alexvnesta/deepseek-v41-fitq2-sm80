#!/usr/bin/env python3
"""Make llm-router DeepSeek-only (removes Qwen3.8-Flash-Next and GLM-5.3-Flash backends).

Exact-string edits with count assertions; writes .bak-pre-deepseek-only-20261219 backups first.
Rollback: copy the .bak files back and restart llm-router.
"""
import shutil
from pathlib import Path

D = Path("/home/alex/strata-deepseek-test-20261024/reliability-optimization-20261025/apps-model-router")
SUFFIX = ".bak-pre-deepseek-only-20261219"

EDITS = {
    "controller.py": [
        ("TARGETS = ('deepseek', 'qwen', 'glm')", "TARGETS = ('deepseek',)"),
    ],
    "switcher.py": [
        ("CANONICAL={'deepseek':'deepseek-v4.1-flash','qwen':'qwen3.8-flash-next','glm':'GLM-5.3-Flash'}",
         "CANONICAL={'deepseek':'deepseek-v4.1-flash'}"),
        ("ALIASES={'deepseek':{'deepseek','deepseek-v4.1-flash','deepseek-v4.1-flash-iq2-xs','deepseek-v4.1-flash-a4nx-2.2bpw'},"
         "'qwen':{'qwen','qwen3.8-flash-next','qwen3.8-flashnext','qwen3.8-flash-next-abliterated','qwen3.8-flash-next-code'},"
         "'glm':{'glm','glm-5.3-flash','glm-5.3-flash-low','glm-5.3-flash-high','glm-5.3-flash-max'}}",
         "ALIASES={'deepseek':{'deepseek','deepseek-v4.1-flash','deepseek-v4.1-flash-iq2-xs','deepseek-v4.1-flash-a4nx-2.2bpw',"
         "'deepseek-v4.1-flash-fitq','deepseek-v41-f2-fitq'}}"),
        ('ids = [CANONICAL["deepseek"], CANONICAL["qwen"], "GLM-5.3-Flash", "GLM-5.3-Flash-low", "GLM-5.3-Flash-high", "GLM-5.3-Flash-max"]',
         'ids = [CANONICAL["deepseek"]]'),
        # The Qwen API key file is only needed for the removed Qwen backend; tolerate its absence.
        ("        self.qwen_key=Path(os.environ.get('SWITCHER_QWEN_KEY_FILE','/home/alex/.qwen-api-key')).read_text().strip()\n"
         "        if not self.qwen_key:raise RuntimeError('Qwen key file is empty')\n",
         "        try:self.qwen_key=Path(os.environ.get('SWITCHER_QWEN_KEY_FILE','/home/alex/.qwen-api-key')).read_text().strip()\n"
         "        except OSError:self.qwen_key=''\n"),
        # CANONICAL no longer has 'qwen'; keep the attribute defined without a KeyError.
        ("        self.qwen_model=CANONICAL['qwen'];self.records={}",
         "        self.qwen_model=\"qwen-removed\";self.records={}"),
    ],
}


def main():
    staged = {}
    for name, edits in EDITS.items():
        p = D / name
        text = p.read_text()
        for old, new in edits:
            n = text.count(old)
            if n != 1:
                raise SystemExit(f"{name}: expected 1 match, found {n}: {old[:80]!r}")
            text = text.replace(old, new)
        staged[name] = text
    for name, text in staged.items():
        p = D / name
        bak = p.with_name(p.name + SUFFIX)
        if not bak.exists():
            shutil.copy2(p, bak)
        p.write_text(text)
        compile(text, str(p), "exec")
        print(f"patched {p} (backup {bak.name})")


if __name__ == "__main__":
    main()
