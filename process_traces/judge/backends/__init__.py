from . import cli_agents, command, openai_compat  # noqa: F401  (register backends)
from .base import BACKENDS, Backend, JudgeRequest, JudgeResult  # noqa: F401


def make_backend(name: str, cfg: dict) -> Backend:
    kind = cfg.get("backend")
    if kind not in BACKENDS:
        raise SystemExit(f"judge {name!r}: unknown backend {kind!r}; known: {sorted(BACKENDS)}")
    return BACKENDS[kind](name, cfg)
