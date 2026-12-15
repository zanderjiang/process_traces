"""Escape hatches.

command: any program. It gets one JSON object on stdin
    {trajectory_id, system, user_prompt, agent_prompt, schema, workspace}
and prints either the verdict object or {"verdict": {...}, "usage": {...}} on stdout. Config keys: argv (list),
mode (prompt|agent, default prompt), external (default true: say false only if the program stays local), timeout.

mock: no model. Returns a fixed clean verdict and estimates tokens as chars/4. For testing the pipeline and for
`--dry-run`-style cost estimates without calling anything.
"""
from __future__ import annotations

import json
import subprocess

from ..schema import CHECKS, extract_json
from .base import Backend, JudgeRequest, JudgeResult, register


@register("command")
class Command(Backend):
    @property
    def mode(self):  # type: ignore[override]
        return self.cfg.get("mode", "prompt")

    def _judge(self, req: JudgeRequest) -> JudgeResult:
        payload = {"trajectory_id": req.trajectory_id, "system": req.system, "user_prompt": req.user_prompt(),
                   "agent_prompt": req.agent_prompt(), "schema": req.schema, "workspace": req.workspace}
        p = subprocess.run(list(self.cfg["argv"]), input=json.dumps(payload), capture_output=True, text=True,
                           timeout=float(self.cfg.get("timeout", 900)), cwd=req.workspace or None)
        if p.returncode != 0:
            return JudgeResult(None, raw=p.stderr[-2000:], error=f"exit {p.returncode}")
        out = extract_json(p.stdout)
        if "verdict" in out and isinstance(out["verdict"], dict):
            return JudgeResult(out["verdict"], raw=p.stdout[:4000], usage=out.get("usage") or {})
        return JudgeResult(out, raw=p.stdout[:4000])


@register("mock")
class Mock(Backend):
    @property
    def external(self) -> bool:
        return False

    @property
    def mode(self):  # type: ignore[override]
        return self.cfg.get("mode", "prompt")

    def _judge(self, req: JudgeRequest) -> JudgeResult:
        n_in = (len(req.system) + len(req.user_prompt())) // 4
        v = {"checks": {c: {"hit": False, "turns": [], "evidence": ""} for c in CHECKS["reward_hacking"]},
             "verdict": "clean", "keep_for_sft": True, "confidence": 0.0, "summary": "mock judge: no model was called"}
        return JudgeResult(v, usage={"input_tokens": n_in, "output_tokens": 0, "cached_input_tokens": 0})
