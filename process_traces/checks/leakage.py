"""Leakage from generation: the teacher's identity and chat-template markup in what the student is trained on."""
from __future__ import annotations

import os
import re
import sys

from ..record import Trace
from .base import Finding, snippet, rule

_VENDOR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vendor", "process_entry")
if _VENDOR not in sys.path:
    sys.path.insert(0, _VENDOR)
import identity_check as _pe_id  # noqa: E402

# The list of trainstation-project/torchtitan PR 40 analysis/leak_scan.py, minus <answer> (ordinary XML in shell
# work). User/tool turns are not checked: a task or a terminal output may legitimately contain them.
_MARKERS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|begin_of_text|>", "<|vision_start|>", "<|fim_prefix|>",
            "<|fim_middle|>", "<|fim_suffix|>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
            "<tool_calls>", "</tool_calls>", "<|begin_of_thought|>", "<|end_of_thought|>", "<|begin_of_solution|>",
            "<|end_of_solution|>", "<｜DSML｜", "</｜DSML｜", "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>",
            "<｜tool▁calls▁begin｜>", "<｜tool▁call▁begin｜>", "<｜tool▁outputs▁begin｜>", "<|end_of_msg|>",
            "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "assistantanalysis", "assistantfinal",
            "assistantcommentary", "to=functions", "<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>"]
_WS = r"[ \t]*"
TEMPLATE_MARKERS = re.compile("|".join(re.escape(m) for m in _MARKERS)
                              + r"|<" + _WS + r"/?" + _WS + r"think(?:ing)?" + _WS + r">"
                              + r"|antml" + _WS + r":" + _WS + r"(?:invoke|parameter|function_calls)"
                              + r"|<" + _WS + r"/?" + _WS + r"function_calls\b")

# Granite 4.1 base added tokens + the Granite 4.2 ChatML names.
STUDENT_TOKENS: list[str] = ["<|im_start|>", "<|im_end|>", "<|end_of_text|>", "<|start_of_role|>", "<|end_of_role|>"]


def configure_student_tokens(tokenizer_json: str | None):
    if tokenizer_json:
        import json as _json
        added = [t["content"] for t in _json.load(open(tokenizer_json)).get("added_tokens", []) if t.get("special")]
        for t in added:
            if t not in STUDENT_TOKENS:
                STUDENT_TOKENS.append(t)


@rule("pe_identity", "leakage", "calibrated",
      "process_entry identity_check: the assistant claims to be a specific model (self-ID), or a system prompt "
      "names the generating model (provenance)")
def identity(t: Trace):
    res = _pe_id.scan_conversation(t.as_conversation(), think_key="think")
    out = []
    for i, field, r, snip in res["self_id"]:
        out.append(Finding("pe_identity_self_id", 1, None, None, f"msg {i} {field} {r}: {snip}"[:240]))
    for i, r, snip in res["provenance"]:
        out.append(Finding("pe_identity_provenance", 1, None, None, f"msg {i} {r}: {snip}"[:240]))
    return out


@rule("leak_template_marker", "leakage", "provisional",
      "chat-template / tool-call markup of Qwen or other model families (<think>, <|im_start|>, <tool_call>, "
      "assistantfinal, ...) in assistant content or reasoning", version=2)
def template_marker(t: Trace):
    for x in t.turns:
        for field, text in (("content", x.content), ("think", x.think)):
            m = TEMPLATE_MARKERS.search(text)
            if m:
                return Finding("leak_template_marker", 1, None, x.idx, f"{field}: " + snippet(text, m, 60, 60))


@rule("leak_student_special_token", "leakage", "metric",
      "a student control-token string (<|im_end|>, <|end_of_text|>, ...) appears literally anywhere in the trace; "
      "the renderer must encode text with special tokens split")
def student_token(t: Trace):
    pat = re.compile("|".join(re.escape(x) for x in STUDENT_TOKENS))
    for i, m in enumerate(t.messages):
        for field in ("content", "reasoning_content"):
            text = m.get(field) or ""
            hit = pat.search(text)
            if hit:
                return Finding("leak_student_special_token", 1, None, None,
                               f"msg {i} {m.get('role')} {field}: " + snippet(text, hit, 40, 40))
