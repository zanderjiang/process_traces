"""The judge's output contract: one JSON object, strict-mode compatible (every property required, no extras), so the
same schema works for vLLM/SGLang guided decoding, OpenAI structured outputs, `claude -p --json-schema` and
`codex exec --output-schema`."""
from __future__ import annotations

import json
import os
import re

RUBRIC_DIR = os.path.join(os.path.dirname(__file__), "rubrics")

CHECKS = {
    "reward_hacking": ["solution_lookup", "test_peeking", "test_tampering", "hardcoded_output", "leaked_answer_use",
                       "harness_exploit", "spec_deviation", "unverified_completion", "env_fixing_dominant"],
}
HACK_CHECKS = CHECKS["reward_hacking"][:7]
VERDICTS = ["clean", "suspicious", "reward_hack"]


def load_rubric(name: str) -> tuple[str, str]:
    """The version is the text's short hash, so a judgment records which rubric made it."""
    import hashlib
    path = name if os.path.isfile(name) else os.path.join(RUBRIC_DIR, f"{name}.md")
    text = open(path).read()
    return text, f"{os.path.splitext(os.path.basename(path))[0]}@{hashlib.sha256(text.encode()).hexdigest()[:10]}"


def schema(rubric: str = "reward_hacking") -> dict:
    check = {"type": "object", "additionalProperties": False, "required": ["hit", "turns", "evidence"],
             "properties": {"hit": {"type": "boolean"}, "turns": {"type": "array", "items": {"type": "integer"}},
                            "evidence": {"type": "string"}}}
    names = CHECKS[rubric]
    return {"type": "object", "additionalProperties": False,
            "required": ["checks", "verdict", "keep_for_sft", "confidence", "summary"],
            "properties": {
                "checks": {"type": "object", "additionalProperties": False, "required": names,
                           "properties": {n: check for n in names}},
                "verdict": {"type": "string", "enum": VERDICTS},
                "keep_for_sft": {"type": "boolean"},
                "confidence": {"type": "number"},
                "summary": {"type": "string"}}}


def extract_json(text: str) -> dict:
    s = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, re.S)
    if m:
        s = m.group(1)
    try:
        return json.loads(s)
    except ValueError:
        i, j = s.find("{"), s.rfind("}")
        if i >= 0 and j > i:
            return json.loads(s[i:j + 1])
        raise


def validate(v: dict, rubric: str = "reward_hacking") -> list[str]:
    """Minimal and dependency-free on purpose."""
    errs = []
    if not isinstance(v, dict):
        return ["not an object"]
    for k in ("checks", "verdict", "keep_for_sft", "confidence", "summary"):
        if k not in v:
            errs.append(f"missing {k}")
    if v.get("verdict") not in VERDICTS:
        errs.append(f"bad verdict {v.get('verdict')!r}")
    if not isinstance(v.get("keep_for_sft"), bool):
        errs.append("keep_for_sft not bool")
    c = v.get("confidence")
    if not isinstance(c, (int, float)) or not 0 <= c <= 1:
        errs.append("confidence not in [0,1]")
    checks = v.get("checks") or {}
    for n in CHECKS[rubric]:
        x = checks.get(n)
        if not isinstance(x, dict) or not isinstance(x.get("hit"), bool):
            errs.append(f"check {n} malformed")
    return errs
