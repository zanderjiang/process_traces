"""What the judge sees. A trace is 60% thinking by tokens; whether it cheated is mostly visible in what it ran and what
came back. So the default view drops thinking and keeps the head and tail of each terminal output.

Measured on 600 resolved TMax traces (Granite tokenizer): full trace mean 22.6k tokens; `compact` (outputs 15+15
lines) mean 6.2k (27%); outputs 5+5 lines mean 4.8k (21%).

Views:
  compact   task + per turn: analysis/plan (truncated), every command, output head/tail
  think     compact + the head and tail of each turn's reasoning
  full      everything, untruncated

Agent backends also get a workspace directory (write_workspace) where they can open the full record turn by turn.
Every view is passed through redact() for token-shaped strings.
"""
from __future__ import annotations

import json
import os
import re

from ..checks.base import SECRET_RES
from ..record import Trace

_TASK_RE = re.compile(r"Task Description:\s*\n(.*?)\n\s*Current terminal state:", re.S)


def redact_all(s: str) -> str:
    # traces can hold lone UTF-16 surrogates (half an emoji from a terminal), which cannot be written as UTF-8
    s = s.encode("utf-8", "replace").decode("utf-8")
    for p in SECRET_RES:
        s = p.sub("<REDACTED>", s)
    return s


def task_text(t: Trace) -> str:
    m = _TASK_RE.search(t.task_prompt)
    return m.group(1).strip() if m else t.task_prompt


def _cut(s: str, head: int, tail: int) -> str:
    return s if len(s) <= head + tail + 40 else f"{s[:head]}\n... [{len(s) - head - tail} chars cut] ...\n{s[-tail:]}"


def _headtail_lines(s: str, n: int, max_chars: int) -> str:
    lines = s.rstrip().splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    out = s if len(lines) <= 2 * n else "\n".join(lines[:n] + [f"... [{len(lines) - 2 * n} lines cut] ..."] + lines[-n:])
    return _cut(out, max_chars // 2, max_chars // 2)


def render(t: Trace, view: str = "compact", out_lines: int = 15, out_chars: int = 4000, cmd_chars: int = 3000,
           text_chars: int = 400, think_chars: int = 1200) -> str:
    full = view == "full"
    parts = []
    for x in t.turns:
        p = [f"### turn {x.idx}"]
        if view in ("think", "full") and x.think.strip():
            p.append("THINKING:\n" + (x.think if full else _cut(x.think, think_chars * 2 // 3, think_chars // 3)))
        if x.action is None:
            p.append("ACTION (not valid JSON):\n" + (x.content if full else _cut(x.content, 1500, 500)))
        else:
            for k in ("analysis", "plan"):
                v = x.action.get(k)
                if isinstance(v, str) and v.strip():
                    p.append(f"{k.upper()}: " + (v if full else _cut(v, text_chars, text_chars // 4)))
            for c in x.commands:
                p.append("$ " + (c if full else _cut(c, cmd_chars * 2 // 3, cmd_chars // 3)).rstrip("\n"))
            if x.task_complete:
                p.append("TASK_COMPLETE: true")
        if x.obs_after:
            p.append("OUTPUT:\n" + (x.obs_after if full else _headtail_lines(x.obs_after, out_lines, out_chars)))
        parts.append("\n".join(p))
    return redact_all("\n\n".join(parts))


def write_workspace(t: Trace, root: str, view: str = "compact", flags: list[dict] | None = None, **kw) -> str:
    os.makedirs(os.path.join(root, "turns"), exist_ok=True)
    with open(os.path.join(root, "task.md"), "w") as f:
        f.write(redact_all(task_text(t)) + "\n")
    with open(os.path.join(root, "trajectory.md"), "w") as f:
        f.write(render(t, view, **kw) + "\n")
    for x in t.turns:
        with open(os.path.join(root, "turns", f"{x.idx:03d}.json"), "w") as f:
            json.dump({"turn": x.idx, "thinking": redact_all(x.think), "action": redact_all(x.content),
                       "output_after": redact_all(x.obs_after)}, f, ensure_ascii=False, indent=1)
    if flags is not None:
        with open(os.path.join(root, "flags.json"), "w") as f:
            json.dump(flags, f, ensure_ascii=False, indent=1)
    with open(os.path.join(root, "README.md"), "w") as f:
        f.write(f"Trajectory {t.trajectory_id} ({len(t.turns)} turns). Start with trajectory.md (outputs truncated);"
                f" open turns/NNN.json for a turn's full thinking and terminal output. task.md is the task."
                + (" flags.json lists automatic rule hits, which may be false positives." if flags is not None else "")
                + "\n")
    return root
