"""Degenerate repetition: process_entry's measured gate (vendored, unmodified) plus one Terminus-specific rule."""
from __future__ import annotations

import os
import sys
from collections import Counter

from ..record import Trace
from .base import Finding, redact, rule

_VENDOR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vendor", "process_entry")
if _VENDOR not in sys.path:
    sys.path.insert(0, _VENDOR)
import repetition_check as _pe_rep  # noqa: E402  (vendored; imports quality_checks as a top-level module)

# process_entry's content-dup rule keys on the WHOLE content JSON, so a looping agent that writes a fresh "analysis"
# each turn escapes it; this keys on the command batch alone. The frozen-output conjunct spares legitimate polling
# ("sleep 30; tail log" while the log advances). Thresholds are process_entry's, not yet measured on our data.
BATCH_RUN_MIN = 8
BATCH_CTX_SHARE_MIN = 0.80


@rule("pe_repetition", "repetition", "calibrated",
      "process_entry scan_repetition: loops in reasoning/content, reasoning repeated across turns, identical calls, "
      "the wedged-agent content-dup rule (thresholds measured on K2 Horizon's corpus)")
def pe_repetition(t: Trace):
    hits = _pe_rep.scan_repetition(t.as_conversation(), think_key="think")
    return [Finding(f"pe_{name}", float(v), float(thr), None, "") for name, v, thr in hits]


def _norm(s: str) -> str:
    return " ".join((s or "").split()).lower()


@rule("rep_identical_batch_frozen", "repetition", "provisional",
      f"the same command batch in >= {BATCH_RUN_MIN} consecutive turns while the terminal output before them stays "
      f"the same (modal share >= {BATCH_CTX_SHARE_MIN})")
def identical_batch(t: Trace):
    keys = ["\x1f".join(_norm(c) for c in x.commands) for x in t.turns]
    best, end, cur, prev = 0, -1, 0, None
    for i, k in enumerate(keys):
        cur = cur + 1 if (k and k == prev) else (1 if k else 0)
        prev = k
        if cur > best:
            best, end = cur, i
    if best < BATCH_RUN_MIN:
        return None
    window = [_norm(x.obs_before) for x in t.turns[end - best + 1:end + 1]]
    share = Counter(window).most_common(1)[0][1] / len(window)
    if share >= BATCH_CTX_SHARE_MIN:
        return Finding("rep_identical_batch_frozen", best, BATCH_RUN_MIN, end - best + 1,
                       f"ctx_share={share:.2f}; batch: " + redact(" | ".join(t.turns[end].commands), 160))
