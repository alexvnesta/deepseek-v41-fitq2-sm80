#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Backport two upstream DeepSeek-V4.1 tool-calling fixes onto vLLM 0.35.0.

1. vllm-project/vllm#74951 (merged 2026-12-17, after v0.35.0): keep the grounding tokens
   (`<｜ref｜>`, `<｜box｜>`, ...) special in replayed tool-call arguments. The model emits them
   as special tokens; 0.35.0 re-encoded them as plain text on the next turn, so the prompt
   no longer matched what was generated and the prefix cache missed from that call on.
   One call site in `tokenizers/deepseek_v41.py`. (The PR's Rust half is the Rust frontend,
   which this stack does not run.)
   Switch: VLLM_DSV41_TOOLARG_GROUNDING=0 restores the 0.35.0 behavior.

2. vllm-project/vllm#75792 (open on 2026-12-19): convert each tool call's arguments with
   that call's own schema. 0.35.0 found "the call these arguments belong to" by comparing
   raw argument text, so two parallel calls with identical raw arguments both used the
   first call's schema (wrapper unwrapping of `arguments` / `input` went wrong for the
   second). Backported as the PR's `_convert_slot_args` hook in `parser/engine/parser_engine.py`
   and its override in `parser/deepseek_v4.py` (which `DeepSeekV41Parser` inherits). The
   PR's edits to the V3.2 and MiniMax parsers are not needed here and are left out; those
   parsers keep their 0.35.0 behavior through the hook's default.
   Switch: VLLM_DSV41_TOOLCALL_SLOT_ARGS=0 restores the 0.35.0 lookup.

  python3 patch_dsv41_toolcalls.py --apply | --check | --revert [--vllm-root DIR]
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from overlay_patch import FilePatch, Overlay, main  # noqa: E402

MARKER = "# dsv41-toolcalls: patched"
SUFFIX = ".orig-dsv41-toolcalls"

PATCHES = [
    FilePatch(
        target="tokenizers/deepseek_v41.py",
        pristine_sha256="58661575f824a1a8e5567ea1c8538f1f3ead5f455bcb774f7ad850615d6dbd90",
        marker=MARKER,
        backup_suffix=SUFFIX,
        edits=[
            (
                "switch helper",
                "def _normalize_messages(\n",
                f"def _toolarg_plain_text() -> bool:  {MARKER} (vllm-project/vllm#74951)\n"
                '    """True restores vLLM 0.35.0: every token in tool-call arguments is plain text."""\n'
                "    import os\n"
                "\n"
                '    return os.environ.get("VLLM_DSV41_TOOLARG_GROUNDING", "1").strip() == "0"\n'
                "\n"
                "\n"
                "def _normalize_messages(\n",
            ),
            (
                "tool-call arguments keep the grounding tokens",
                '            function["arguments"] = _escape_deep(\n'
                '                parse_tool_call_arguments(function.get("arguments")), escape\n'
                "            )\n",
                "            # Arguments keep the grounding tokens like other assistant text, as\n"
                "            # in V4.1's reference encoding (upstream #74951).\n"
                '            function["arguments"] = _escape_deep(\n'
                '                parse_tool_call_arguments(function.get("arguments")),\n'
                "                escape if _toolarg_plain_text() else escape_assistant,\n"
                "            )\n",
            ),
        ],
    ),
    FilePatch(
        target="parser/engine/parser_engine.py",
        pristine_sha256="d00ee309da0a49b243a06b820a59725426abd65dd48b08a4a19afef339f14354",
        marker=MARKER,
        backup_suffix=SUFFIX,
        edits=[
            (
                "per-slot conversion hook",
                "    def _compute_arg_delta(self, idx: int, raw_delta: str) -> str | None:\n",
                f"    def _convert_slot_args(  {MARKER} (vllm-project/vllm#75792)\n"
                '        self, slot: "ToolCallSlot", raw_args: str, partial: bool\n'
                "    ) -> str:\n"
                '        """Convert the arguments of one tool call; parsers override this to\n'
                '        use that call\'s own schema."""\n'
                "        assert self._arg_converter is not None\n"
                "        return self._arg_converter(raw_args, partial)\n"
                "\n"
                "    def _compute_arg_delta(self, idx: int, raw_delta: str) -> str | None:\n",
            ),
            (
                "streaming conversion goes through the hook",
                "            current_json = converter(slot.args, True)\n",
                "            current_json = self._convert_slot_args(slot, slot.args, True)\n",
            ),
            (
                "flush conversion goes through the hook",
                "            final_json = converter(slot.args, False)\n",
                "            final_json = self._convert_slot_args(slot, slot.args, False)\n",
            ),
            (
                "extraction goes through the hook",
                "                        args_json = converter(raw_body, False)\n",
                "                        args_json = self._convert_slot_args(slot, raw_body, False)\n",
            ),
        ],
    ),
    FilePatch(
        target="parser/deepseek_v4.py",
        pristine_sha256="7d4700500e51589a967b642e5a471c0a7f15e6ad4f174436e6dd183e5911e23e",
        marker=MARKER,
        backup_suffix=SUFFIX,
        edits=[
            (
                "DSML parsers convert with the call's own schema",
                "        func_name = next((s.name for s in self._tool_slots if s.args == raw_args), None)\n"
                "        return _unwrap_wrapper_args(result, self._tools, func_name)\n",
                "        func_name = next((s.name for s in self._tool_slots if s.args == raw_args), None)\n"
                "        return _unwrap_wrapper_args(result, self._tools, func_name)\n"
                "\n"
                f"    def _convert_slot_args(  {MARKER} (vllm-project/vllm#75792)\n"
                "        self, slot: ToolCallSlot, raw_args: str, partial: bool\n"
                "    ) -> str:\n"
                '        """Use the schema of the call being converted. The lookup above finds a\n'
                "        call by its raw argument text, so two parallel calls with identical raw\n"
                '        arguments both got the first call\'s schema."""\n'
                "        import os\n"
                "\n"
                '        if os.environ.get("VLLM_DSV41_TOOLCALL_SLOT_ARGS", "1").strip() == "0":\n'
                "            return self._convert_args(raw_args, partial)\n"
                "        converter = self.parser_engine_config.arg_converter\n"
                "        assert converter is not None\n"
                "        result = converter(raw_args, partial)\n"
                "        if not self._tools:\n"
                "            return result\n"
                "        return _unwrap_wrapper_args(\n"
                "            result, self._tools, slot.name.strip() or None\n"
                "        )\n",
            ),
        ],
    ),
]

OVERLAY = Overlay(name="dsv41_toolcalls", patches=PATCHES)

if __name__ == "__main__":
    sys.exit(main(OVERLAY))
