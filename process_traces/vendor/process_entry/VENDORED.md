# Vendored from ifm-ai/process_entry

- Source: https://github.com/ifm-ai/process_entry
- Commit: 4aabc78098f814175efd1c16ae92a4e4511b5aae (2026-11-21)
- License: Apache-2.0 (LICENSE in this directory)
- Files: quality_checks.py, repetition_check.py, identity_check.py. Copied byte for byte, with no modifications.
  `repetition_check.py` imports `quality_checks` as a top-level module, so `process_traces/checks/repetition.py` puts this
  directory on `sys.path` instead of editing the import.
- Not vendored: process_entry.py (it needs the K2 tokenizer and validates OpenAI-style tool calls, which Terminus-2
  traces do not have), tool_call_checker.py, tool_call_recovery.py.

To update, copy the three files again from a newer commit, record that commit here, and re-run `tests/`.
