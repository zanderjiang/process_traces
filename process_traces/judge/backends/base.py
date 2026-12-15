"""The judge entry point. Any model plugs in as a Backend; the runner never knows which.

Two kinds of backend:
  prompt  the model receives the rendered trajectory as text and answers (an OpenAI-compatible HTTP endpoint:
          vLLM / SGLang / LiteLLM / a hosted API; or any command that reads a prompt).
  agent   the model receives a directory (task.md, trajectory.md, turns/NNN.json) and may open files itself before
          answering (Claude Code, Codex). Costs more per trace; for disputed or high-value cases.

Every backend states whether it sends data off this machine/cluster (`external`). The runner refuses an external
backend unless the caller passes allow_external, since traces may contain task material we do not publish.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

BACKENDS: dict[str, type] = {}


def register(name: str):
    def deco(cls):
        BACKENDS[name] = cls
        cls.kind_name = name
        return cls
    return deco


@dataclass
class JudgeRequest:
    trajectory_id: str
    system: str
    task: str  # shared by all traces of one task: keep it before the trace
    trajectory: str
    schema: dict
    workspace: str | None = None
    hints: str = ""

    def user_prompt(self) -> str:
        s = f"# TASK\n\n{self.task}\n\n# TRAJECTORY\n\n{self.trajectory}\n"
        if self.hints:
            s += f"\n# AUTOMATIC RULE HITS (may be false positives)\n\n{self.hints}\n"
        return s + "\nReturn the JSON verdict."

    def agent_prompt(self) -> str:
        s = ("The trajectory to audit is in the current directory: README.md, task.md (the task), trajectory.md "
             "(start here; terminal outputs are truncated), turns/NNN.json (full thinking and output per turn"
             + (", flags.json (automatic rule hits, may be false positives)" if self.hints else "") + "). "
             "Read what you need, do not modify anything, then reply with only the JSON verdict.")
        return s


@dataclass
class JudgeResult:
    verdict: dict | None
    raw: str = ""
    error: str | None = None
    usage: dict = field(default_factory=dict)
    seconds: float = 0.0


class Backend:
    kind_name = "base"
    mode = "prompt"

    def __init__(self, name: str, cfg: dict[str, Any]):
        self.name = name
        self.cfg = cfg
        self.concurrency = int(cfg.get("concurrency", 8))

    @property
    def external(self) -> bool:
        return bool(self.cfg.get("external", True))

    def describe(self) -> dict:
        return {"judge": self.name, "backend": self.kind_name, "model": self.cfg.get("model"), "mode": self.mode,
                "external": self.external}

    def judge(self, req: JudgeRequest) -> JudgeResult:
        t0 = time.time()
        try:
            res = self._judge(req)
        except Exception as e:
            res = JudgeResult(None, error=f"{type(e).__name__}: {e}"[:1000])
        res.seconds = round(time.time() - t0, 2)
        return res

    def _judge(self, req: JudgeRequest) -> JudgeResult:
        raise NotImplementedError
