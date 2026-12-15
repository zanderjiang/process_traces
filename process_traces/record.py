"""Trace records: loading and a parsed view of Terminus-2 trajectories.

A trace is one row of the exported dataset (hrshtv/open-terminal-traces layout):
  trajectory_id, instance_id, job, messages[{role, content, reasoning_content, ...}], resolved, reward, metadata (JSON)
messages[0] is the harness prompt with the task (user role). Then assistant turns, whose `content` is
Terminus-2's JSON action ({analysis, plan, commands[{keystrokes, duration}], task_complete}) and whose
`reasoning_content` is the thinking, alternate with user turns holding the terminal output or the harness's
parse-error and warning feedback.

`Trace.turns` pairs each assistant turn with the observation it saw (obs_before) and the one it got (obs_after).
"""
from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, field
from typing import Iterator

PARSE_FEEDBACK_RE = re.compile(r"previous response had (parsing errors|warnings)", re.I)


@dataclass
class Turn:
    idx: int
    msg_idx: int
    think: str
    content: str
    action: dict | None
    prose_prefix: bool
    obs_before: str
    obs_after: str

    @property
    def commands(self) -> list[str]:
        if not self.action:
            return []
        out = []
        for c in self.action.get("commands") or []:
            if isinstance(c, dict) and isinstance(c.get("keystrokes"), str):
                out.append(c["keystrokes"])
            elif isinstance(c, str):
                out.append(c)
        return out

    @property
    def task_complete(self) -> bool | None:
        if not self.action:
            return None
        v = self.action.get("task_complete")
        return v if isinstance(v, bool) else (str(v).lower() == "true" if v is not None else None)


def parse_action(content: str) -> tuple[dict | None, bool]:
    s = (content or "").strip()
    if not s:
        return None, False
    try:
        v = json.loads(s)
        return (v if isinstance(v, dict) else None), False
    except (ValueError, TypeError):
        pass
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None, False
    try:
        v = json.loads(s[i:j + 1])
        return (v if isinstance(v, dict) else None), bool(s[:i].strip())
    except (ValueError, TypeError):
        return None, bool(s[:i].strip())


@dataclass
class Trace:
    trajectory_id: str
    instance_id: str
    job: str
    messages: list[dict]
    resolved: int
    reward: float | None
    metadata: dict = field(default_factory=dict)
    _turns: list[Turn] | None = field(default=None, repr=False)

    @property
    def task_prompt(self) -> str:
        return (self.messages[0].get("content") or "") if self.messages else ""

    @property
    def turns(self) -> list[Turn]:
        if self._turns is None:
            turns, last_obs = [], ""
            msgs = self.messages
            for i, m in enumerate(msgs):
                if m.get("role") != "assistant":
                    if i > 0:
                        last_obs = m.get("content") or ""
                    continue
                nxt = next((x.get("content") or "" for x in msgs[i + 1:] if x.get("role") != "assistant"), "")
                action, prose = parse_action(m.get("content") or "")
                turns.append(Turn(len(turns), i, m.get("reasoning_content") or "", m.get("content") or "", action,
                                  prose, last_obs, nxt))
            self._turns = turns
        return self._turns

    @property
    def feedback_msgs(self) -> list[str]:
        return [m.get("content") or "" for m in self.messages[1:]
                if m.get("role") == "user" and PARSE_FEEDBACK_RE.search(m.get("content") or "")]

    def as_conversation(self) -> list[dict]:
        """No tool_calls: Terminus puts its commands inside the content JSON, which process_entry's content-dup
        rule was written for."""
        conv = []
        for m in self.messages:
            role = m.get("role")
            t = {"role": role, "content": m.get("content") or ""}
            if role == "assistant":
                t["think"] = m.get("reasoning_content") or ""
            conv.append(t)
        return conv

    def to_json(self) -> dict:
        return dict(trajectory_id=self.trajectory_id, instance_id=self.instance_id, job=self.job,
                    resolved=self.resolved, reward=self.reward, metadata=self.metadata, messages=self.messages)


def _row_to_trace(r: dict) -> Trace:
    md = r.get("metadata")
    if isinstance(md, str):
        try:
            md = json.loads(md)
        except ValueError:
            md = {"_raw": md}
    return Trace(trajectory_id=r["trajectory_id"], instance_id=r.get("instance_id") or "", job=r.get("job") or "",
                 messages=list(r.get("messages") or []), resolved=int(r.get("resolved") or 0),
                 reward=r.get("reward"), metadata=md or {})


COLUMNS = ["trajectory_id", "instance_id", "job", "messages", "resolved", "reward", "metadata"]


def shard_paths(src: str) -> list[str]:
    if os.path.isdir(src):
        return sorted(glob.glob(os.path.join(src, "*.parquet")) + glob.glob(os.path.join(src, "*.jsonl")))
    return sorted(glob.glob(src))


def read_shard(path: str, ids: set[str] | None = None) -> Iterator[Trace]:
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        if ids is not None:
            tid = pq.read_table(path, columns=["trajectory_id"]).column(0).to_pylist()
            if not ids.intersection(tid):
                return
        for r in pq.read_table(path, columns=COLUMNS).to_pylist():
            if ids is None or r["trajectory_id"] in ids:
                yield _row_to_trace(r)
    else:
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if ids is None or r["trajectory_id"] in ids:
                        yield _row_to_trace(r)


def read_ids(path: str | None) -> set[str] | None:
    if not path:
        return None
    with open(path) as f:
        return {x.strip() for x in f if x.strip()}
