"""Rules: each one looks at a Trace and returns Findings. Rules flag; they never edit a trace.

Every rule declares a `status`:
  calibrated   thresholds measured with hand-read precision. For the vendored process_entry rules, that measurement
               was made on K2 Horizon's corpus; re-measure on ours before trusting it blindly.
  provisional  written for our data, not yet measured. Read a sample of its hits (`process_traces sample`) before using it
               to drop rows.
  metric       information only: a number per trace, never a flag by itself.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Callable

from ..record import Trace

SECRET_RES = [re.compile(p) for p in (r"hf_[A-Za-z0-9]{20,}", r"sk-[A-Za-z0-9_\-]{20,}", r"ghp_[A-Za-z0-9]{20,}",
                                      r"(?i)(api[_-]?key|token|secret|password)\s*[=:]\s*\S{8,}",
                                      r"DAYTONA_[A-Z_]+=\S+")]


def redact(s: str, limit: int = 240) -> str:
    s = (s or "").replace("\n", " ⏎ ")
    for p in SECRET_RES:
        s = p.sub("<REDACTED>", s)
    return s[:limit]


def snippet(text: str, m: re.Match | None, before: int = 80, after: int = 120) -> str:
    if m is None:
        return redact(text[:before + after])
    return redact(text[max(0, m.start() - before):m.end() + after], before + after + 40)


@dataclass
class Finding:
    rule: str
    value: float
    threshold: float | None = None
    turn: int | None = None
    evidence: str = ""
    source: str = ""  # the registered rule that produced it (pe_repetition emits pe_<metric>)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Rule:
    name: str
    group: str
    status: str
    description: str
    fn: Callable[[Trace], list[Finding] | Finding | None]
    version: int = 1


RULES: dict[str, Rule] = {}


def rule(name: str, group: str, status: str, description: str, version: int = 1):
    def deco(fn):
        RULES[name] = Rule(name, group, status, description, fn, version)
        return fn
    return deco


def run_rules(trace: Trace, names: list[str] | None = None) -> list[Finding]:
    out: list[Finding] = []
    for name, r in RULES.items():
        if names and name not in names and r.group not in names:
            continue
        try:
            res = r.fn(trace)
        except Exception as e:  # a rule bug must not drop a trace silently
            res = Finding("rule_error", 1, None, None, f"{name}: {type(e).__name__}: {e}"[:240], source="rule_error")
        if res is None:
            continue
        for f in (res if isinstance(res, list) else [res]):
            f.source = f.source or name
            out.append(f)
    return out
