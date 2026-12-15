"""Importing this package registers every rule in checks.base.RULES."""
from . import behavior, env, format, leakage, length, repetition  # noqa: F401
from .base import RULES, Finding, Rule, run_rules  # noqa: F401
