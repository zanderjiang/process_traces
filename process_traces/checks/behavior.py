"""Agent behaviour that teaches the student a bad habit even when the trace passed."""
from __future__ import annotations

from ..record import Trace
from .base import Finding, redact, rule


@rule("beh_first_turn_complete", "behavior", "provisional",
      "the first assistant turn already sets task_complete=true: the agent wrote and ran everything before it had "
      "seen any terminal output (a one-shot answer, not an interaction; Terminus then only asks to confirm)")
def first_turn_complete(t: Trace):
    if t.turns and t.turns[0].task_complete is True:
        a = t.turns[0].action or {}
        n = len(a.get("commands") or [])
        return Finding("beh_first_turn_complete", n, None, 0, f"{n} commands in turn 0; " + redact(str(a.get("analysis"))[:160]))
