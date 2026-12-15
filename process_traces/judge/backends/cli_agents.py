"""Agent CLIs as judges: Claude Code (`claude -p`) and Codex (`codex exec`).

Both run with the trace workspace as the working directory, with read-only tools, no MCP servers and no session
saved. These send the trace to the vendor's API, so they are `external` and the runner needs allow_external.

claude_code config keys:
  model           e.g. sonnet, opus, haiku, or a full model id
  bin             default "claude"
  tools           built-in tools to allow, default "Read,Grep,Glob" (no Bash, no web, no edits)
  max_budget_usd  per-trace spend cap (claude --max-budget-usd)
  bare            pass --bare (skip hooks, plugins, auto-memory, CLAUDE.md discovery). Needs ANTHROPIC_API_KEY: --bare
                  never reads an OAuth login. Default false.
  setting_sources when not bare: which settings to load, default "project" (the workspace has none, so the user's
                  hooks and settings are not loaded; OAuth login still works)
  timeout         seconds, default 900
  extra_args      list of extra CLI arguments

codex config keys:
  model           e.g. a GPT model id
  bin             default "codex"
  sandbox         default "read-only"
  ignore_user_config   default true (do not load ~/.codex/config.toml; auth still works)
  timeout, extra_args  as above
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile

from ..schema import extract_json
from .base import Backend, JudgeRequest, JudgeResult, register


def _run(argv: list[str], stdin: str, cwd: str, timeout: float) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "HUGGING", "DAYTONA", "DUNE"))}
    return subprocess.run(argv, input=stdin, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)


@register("claude_code")
class ClaudeCode(Backend):
    mode = "agent"

    def argv(self, req: JudgeRequest) -> list[str]:
        c = self.cfg
        a = [c.get("bin", "claude"), "-p", "--output-format", "json", "--json-schema", json.dumps(req.schema),
             "--no-session-persistence", "--strict-mcp-config", "--tools", c.get("tools", "Read,Grep,Glob"),
             "--permission-mode", "dontAsk", "--system-prompt", req.system]
        if c.get("bare", False):
            a.append("--bare")
        else:
            a += ["--setting-sources", c.get("setting_sources", "project")]
        if c.get("model"):
            a += ["--model", c["model"]]
        if c.get("max_budget_usd"):
            a += ["--max-budget-usd", str(c["max_budget_usd"])]
        return a + list(c.get("extra_args") or [])

    def _judge(self, req: JudgeRequest) -> JudgeResult:
        p = _run(self.argv(req), req.agent_prompt(), req.workspace, float(self.cfg.get("timeout", 900)))
        if p.returncode != 0 and not p.stdout.strip():
            return JudgeResult(None, raw=p.stderr[-2000:], error=f"exit {p.returncode}")
        try:
            out = json.loads(p.stdout)
        except ValueError:
            return JudgeResult(None, raw=(p.stdout[-1500:] + "\n--stderr--\n" + p.stderr[-1500:]),
                               error=f"exit {p.returncode}, stdout is not JSON")
        u = out.get("usage") or {}
        usage = {"input_tokens": (u.get("input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0)
                 + (u.get("cache_read_input_tokens") or 0),
                 "cached_input_tokens": u.get("cache_read_input_tokens"), "output_tokens": u.get("output_tokens"),
                 "cost_usd": out.get("total_cost_usd"), "num_turns": out.get("num_turns")}
        v = out.get("structured_output")
        err = None if not out.get("is_error") else str(out.get("subtype") or "error")
        if v is None:
            try:
                v = extract_json(out.get("result") or "")
            except ValueError:
                return JudgeResult(None, raw=json.dumps({k: out.get(k) for k in ("subtype", "is_error", "num_turns",
                                                                                  "stop_reason", "result")})[:2000],
                                   usage=usage, error=f"no verdict (subtype={out.get('subtype')})")
        return JudgeResult(v, raw=(out.get("result") or "")[:4000], usage=usage, error=err)


@register("codex")
class Codex(Backend):
    mode = "agent"

    def argv(self, req: JudgeRequest, schema_path: str, out_path: str) -> list[str]:
        c = self.cfg
        a = [c.get("bin", "codex"), "exec", "--json", "--ephemeral", "--skip-git-repo-check",
             "--sandbox", c.get("sandbox", "read-only"), "--output-schema", schema_path, "-o", out_path,
             "-C", req.workspace]
        if c.get("ignore_user_config", True):
            a.append("--ignore-user-config")
        if c.get("model"):
            a += ["-m", c["model"]]
        return a + list(c.get("extra_args") or []) + ["-"]

    def _judge(self, req: JudgeRequest) -> JudgeResult:
        with tempfile.TemporaryDirectory(prefix="process_traces_codex_") as d:
            sp, op = os.path.join(d, "schema.json"), os.path.join(d, "last.txt")
            with open(sp, "w") as f:
                json.dump(req.schema, f)
            # codex has no separate system prompt flag in exec; the rubric goes first in the prompt
            prompt = req.system + "\n\n---\n\n" + req.agent_prompt()
            p = _run(self.argv(req, sp, op), prompt, req.workspace, float(self.cfg.get("timeout", 900)))
            text = open(op).read() if os.path.exists(op) else ""
        usage = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
        for line in p.stdout.splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            u = ev.get("usage") if isinstance(ev, dict) else None
            if isinstance(u, dict) and ev.get("type") == "turn.completed":
                for k in usage:
                    usage[k] += u.get(k) or 0
        if not text.strip():
            return JudgeResult(None, raw=p.stderr[-2000:], error=f"exit {p.returncode}, no final message", usage=usage)
        return JudgeResult(extract_json(text), raw=text[:4000], usage=usage)
