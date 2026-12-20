# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU tests for patch_dsv41_toolcalls.py. Run inside the patched image:

  DSV41_TOKENIZER_DIR=/models/<model dir> python3 -m pytest -q test_dsv41_toolcalls.py

Every test runs against the installed (patched) vllm package. Each fix is tested with
its switch on (fixed) and off (must reproduce vLLM 0.35.0), so a test that passes
both ways cannot hide a patch that never took effect.
"""

from __future__ import annotations

import json
import os

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.deepseek_v41 import DeepSeekV41Parser
from vllm.tokenizers import deepseek_v41 as tok_mod

TOKENIZER_DIR = os.environ.get("DSV41_TOKENIZER_DIR", "")
REF, REF_END = "<｜ref｜>", "<｜/ref｜>"

needs_tokenizer = pytest.mark.skipif(
    not TOKENIZER_DIR, reason="set DSV41_TOKENIZER_DIR to the served model directory"
)


@pytest.fixture(scope="module")
def tokenizer():
    return tok_mod.DeepseekV41Tokenizer.from_pretrained(TOKENIZER_DIR)


# ── #75792: each parallel call converts with its own schema ──────────────────

PARAM = (
    '<｜DSML｜ parameter name="arguments" string="false">'
    '{"x": 1}</｜DSML｜ parameter>\n'
)
TWO_CALLS = (
    "<｜DSML｜ calls>\n"
    '<｜DSML｜ invoke name="tool_wrapped">\n'
    f"{PARAM}"
    "</｜DSML｜ invoke>\n"
    '<｜DSML｜ invoke name="tool_literal">\n'
    f"{PARAM}"
    "</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls>"
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "tool_wrapped",
            "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tool_literal",
            "parameters": {
                "type": "object",
                "properties": {"arguments": {"type": "object"}},
            },
        },
    },
]
FIXED = [{"x": 1}, {"arguments": {"x": 1}}]


def _request(tools=TOOLS) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "go"}], tools=tools
    )


def _parser(tokenizer) -> DeepSeekV41Parser:
    return DeepSeekV41Parser(tokenizer, chat_template_kwargs={"thinking": False})


def _extract(tokenizer, text: str, tools=TOOLS) -> list[tuple[str, dict]]:
    info = _parser(tokenizer).extract_tool_calls(text, _request(tools))
    return [(c.function.name, json.loads(c.function.arguments)) for c in info.tool_calls]


def _stream_raw(tokenizer, text: str, chunk: int, tools=TOOLS) -> list[tuple[str, str]]:
    """Feed the text in pieces of `chunk` characters and join the argument deltas."""
    parser, request = _parser(tokenizer), _request(tools)
    names: dict[int, str] = {}
    args: dict[int, str] = {}
    pieces = [text[i : i + chunk] for i in range(0, len(text), chunk)]
    for n, piece in enumerate(pieces):
        delta = parser.parse_delta(
            piece, [], request, prompt_token_ids=[], finished=n == len(pieces) - 1
        )
        for call in (delta.tool_calls if delta else None) or []:
            if call.function and call.function.name:
                names[call.index] = call.function.name
            if call.function and call.function.arguments:
                args[call.index] = args.get(call.index, "") + call.function.arguments
    return [(names[i], args.get(i, "")) for i in sorted(names)]


def _stream(tokenizer, text: str, chunk: int, tools=TOOLS) -> list[tuple[str, dict]]:
    return [(n, json.loads(a)) for n, a in _stream_raw(tokenizer, text, chunk, tools)]


@needs_tokenizer
def test_parallel_identical_raw_args_extract(tokenizer, monkeypatch):
    monkeypatch.delenv("VLLM_DSV41_TOOLCALL_SLOT_ARGS", raising=False)
    calls = _extract(tokenizer, TWO_CALLS)
    assert [name for name, _ in calls] == ["tool_wrapped", "tool_literal"]
    assert [a for _, a in calls] == FIXED


@needs_tokenizer
@pytest.mark.parametrize("chunk", [1, 7, 13, 64, 4096])
def test_parallel_identical_raw_args_streaming(tokenizer, monkeypatch, chunk):
    monkeypatch.delenv("VLLM_DSV41_TOOLCALL_SLOT_ARGS", raising=False)
    calls = _stream(tokenizer, TWO_CALLS, chunk)
    assert [name for name, _ in calls] == ["tool_wrapped", "tool_literal"]
    assert [a for _, a in calls] == FIXED


@needs_tokenizer
def test_switch_off_reproduces_035(tokenizer, monkeypatch):
    """Off, both calls resolve to the first call's schema, as in 0.35.0."""
    monkeypatch.setenv("VLLM_DSV41_TOOLCALL_SLOT_ARGS", "0")
    calls = _extract(tokenizer, TWO_CALLS)
    assert [a for _, a in calls] == [{"x": 1}, {"x": 1}]
    # Streaming is worse off: the second call's `{"arguments": ` prefix is sent
    # before the wrong schema unwraps it, so its arguments never complete.
    streamed = _stream_raw(tokenizer, TWO_CALLS, 13)
    assert json.loads(streamed[0][1]) == {"x": 1}
    with pytest.raises(json.JSONDecodeError):
        json.loads(streamed[1][1])


@needs_tokenizer
@pytest.mark.parametrize("switch", [None, "0"])
def test_other_tool_calls_unchanged(tokenizer, monkeypatch, switch):
    """Calls the fix does not concern give the same result with it on or off."""
    if switch is None:
        monkeypatch.delenv("VLLM_DSV41_TOOLCALL_SLOT_ARGS", raising=False)
    else:
        monkeypatch.setenv("VLLM_DSV41_TOOLCALL_SLOT_ARGS", switch)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                    },
                },
            },
        }
    ]
    text = (
        "<｜DSML｜ calls>\n"
        '<｜DSML｜ invoke name="get_weather">\n'
        '<｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
        '<｜DSML｜ invoke name="get_weather">\n'
        '<｜DSML｜ parameter name="city" string="true">Oslo</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>"
    )
    expected = [
        ("get_weather", {"city": "Paris", "days": 3}),
        ("get_weather", {"city": "Oslo", "days": 3}),
    ]
    assert _extract(tokenizer, text, tools) == expected
    assert _stream(tokenizer, text, 11, tools) == expected
    # A wrapped single call is still unwrapped.
    wrapped = (
        "<｜DSML｜ calls>\n"
        '<｜DSML｜ invoke name="get_weather">\n'
        '<｜DSML｜ parameter name="arguments" string="false">'
        '{"city": "Rome", "days": 1}</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>"
    )
    assert _extract(tokenizer, wrapped, tools) == [
        ("get_weather", {"city": "Rome", "days": 1})
    ]


# ── #74951: grounding tokens stay special in replayed tool-call arguments ────


def _escapes():
    all_re = tok_mod._compile_added_tokens_pattern([REF, REF_END, "</think>"])
    assistant_re = tok_mod._compile_added_tokens_pattern(["</think>"])
    return tok_mod._make_escape(all_re, "n"), tok_mod._make_escape(assistant_re, "n")


def _tool_turn(arguments: str) -> list[dict]:
    return [
        {"role": "user", "content": f"find {REF}the cat{REF_END}"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "locate", "arguments": arguments},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]


ARGUMENT_FORMS = {
    "value": lambda v: json.dumps({"x": v}),
    "key": lambda v: json.dumps({v: 1}),
    "nested": lambda v: json.dumps({"x": [v]}),
    "double_encoded": lambda v: json.dumps(json.dumps({"x": v})),
}


@pytest.mark.parametrize("form", sorted(ARGUMENT_FORMS))
@pytest.mark.parametrize("switch", [None, "0"])
def test_normalize_messages_escaping(monkeypatch, form, switch):
    if switch is None:
        monkeypatch.delenv("VLLM_DSV41_TOOLARG_GROUNDING", raising=False)
    else:
        monkeypatch.setenv("VLLM_DSV41_TOOLARG_GROUNDING", switch)
    escape, escape_assistant = _escapes()
    value = f"{REF}cat{REF_END}</think>"
    out = tok_mod._normalize_messages(
        _tool_turn(ARGUMENT_FORMS[form](value)), escape, escape_assistant
    )
    rendered = json.dumps(out[1]["tool_calls"][0]["function"]["arguments"], ensure_ascii=False)
    escaped_ref = f"{tok_mod._ESCAPE_OPEN}n:{REF}{tok_mod._ESCAPE_CLOSE}"
    escaped_think = f"{tok_mod._ESCAPE_OPEN}n:</think>{tok_mod._ESCAPE_CLOSE}"
    # Every other reserved token in arguments is plain text either way.
    assert escaped_think in rendered
    assert (escaped_ref in rendered) == (switch == "0")
    # Client text is never special.
    assert escaped_ref in out[0]["content"]


@needs_tokenizer
@pytest.mark.parametrize("form", sorted(ARGUMENT_FORMS))
def test_rendered_prompt_token_ids(tokenizer, monkeypatch, form):
    ref_id = tokenizer.get_vocab()[REF]
    think_id = tokenizer.get_vocab()["</think>"]

    def render(value: str, switch: str | None) -> list[int]:
        if switch is None:
            monkeypatch.delenv("VLLM_DSV41_TOOLARG_GROUNDING", raising=False)
        else:
            monkeypatch.setenv("VLLM_DSV41_TOOLARG_GROUNDING", switch)
        return list(
            tokenizer.apply_chat_template(
                _tool_turn(ARGUMENT_FORMS[form](value)), tokenize=True
            )
        )

    plain = render("cat", None)
    fixed = render(f"{REF}cat", None)
    shipped = render(f"{REF}cat", "0")
    # The user turn spells the token too; it must stay plain text in both.
    assert fixed.count(ref_id) == plain.count(ref_id) + 1
    assert shipped.count(ref_id) == plain.count(ref_id)
    # Other reserved tokens in arguments stay plain text with the fix on.
    assert render("</think>cat", None).count(think_id) == plain.count(think_id)
    # Arguments without a grounding token render identically on and off.
    assert plain == render("cat", "0")
