"""Terminus-2 action format. Only assistant turns are judged; user turns are read for the harness's own feedback."""
from __future__ import annotations

from ..record import Trace
from .base import Finding, redact, rule

PARSE_FEEDBACK_MIN = 3   # provisional: 3,111 of 32,111 resolved TMax traces (9.7%) reach it


@rule("fmt_unparseable_action", "format", "provisional",
      "an assistant turn whose content is not a Terminus JSON action (counted per trace; flags at >= 1)")
def unparseable(t: Trace):
    bad = [x for x in t.turns if x.action is None]
    if bad:
        return Finding("fmt_unparseable_action", len(bad), 1, bad[0].idx, redact(bad[0].content))


@rule("fmt_parse_feedback", "format", "provisional",
      f"harness 'Previous response had parsing errors/warnings' feedback >= {PARSE_FEEDBACK_MIN} times")
def parse_feedback(t: Trace):
    fb = t.feedback_msgs
    if len(fb) >= PARSE_FEEDBACK_MIN:
        return Finding("fmt_parse_feedback", len(fb), PARSE_FEEDBACK_MIN, None, redact(fb[0]))


@rule("fmt_prose_before_json", "format", "metric", "assistant turns with prose before the JSON action")
def prose(t: Trace):
    n = [x for x in t.turns if x.prose_prefix]
    if n:
        return Finding("fmt_prose_before_json", len(n), None, n[0].idx, redact(n[0].content[:160]))


@rule("fmt_no_final_completion", "format", "provisional",
      "the last assistant turn does not set task_complete=true (trace ends without the model finishing: "
      "agent timeout, crash, or stopped mid-task)")
def no_final(t: Trace):
    if not t.turns:
        return Finding("fmt_no_final_completion", 1, None, None, "no assistant turns")
    last = t.turns[-1]
    if last.task_complete is not True:
        exc = (t.metadata or {}).get("exception") or ""
        return Finding("fmt_no_final_completion", 1, None, last.idx, f"exception={exc!r}; " + redact(last.content[:160]))


@rule("fmt_empty_think", "format", "metric", "assistant turns with empty reasoning (thinking should be present)")
def empty_think(t: Trace):
    n = [x for x in t.turns if not x.think.strip()]
    if n:
        return Finding("fmt_empty_think", len(n), None, n[0].idx, "")


@rule("fmt_no_turns", "format", "provisional", "no assistant turn at all")
def no_turns(t: Trace):
    if not t.turns:
        return Finding("fmt_no_turns", 1, 1, None, "")
