# process_traces

Quality control for agent SFT traces (Terminus-2 / Harbor exports). Modelled on
[ifm-ai/process_entry](https://github.com/ifm-ai/process_entry). Its principles:
- Reject, never repair.
- Check only what the student is trained on.
- Measure a rule before trusting it.

On top of that, it adds a pluggable judge for behaviour that rules cannot decide (reward hacking).

The raw dataset is never modified. Every decision becomes the next ID-list round (`r<k>_<name>_ids.txt` plus the
removed rows with their reason) in the plan's filters directory.

**The whole TMax v1.1 pipeline is reproducible from this repo.** It runs from r0 (every trace on HF) to the
pretokenized SFT rows and to every table in the project notes. Paths in a plan are relative to its `root`
(`configs/tmax_v1.1.toml` uses `../../tbench-gen/review`, a data directory next to this checkout):

```bash
P=configs/tmax_v1.1.toml
uv run -q --project . --extra tokens python -I -m process_traces plan   $P [--check]   # r0 → r13: verifies existing rounds, writes new ones
uv run -q --project . --extra sft    python -I -m process_traces sft    tokenizer $P    # Granite 4.2 tokenizer dir (pinned, sha256-checked)
uv run -q --project . --extra sft    python -I -m process_traces sft    build $P        # SFT parquet of the final round
uv run -q --project . --extra sft    python -I -m process_traces sft    check $P        # renderer checks on 200 traces
uv run -q --project . --extra sft    python -I -m process_traces tables $P [--only funnel,judge,behavior,sft]
```

Two inputs are not computed by the plan; each round records their sha256 in rounds.jsonl:
- the r1/r2 task lists from `tools/decontam_tb21_tasks.py`, a task-level TB2.1 decontamination whose human-review
  labels live in the script;
- the r12 judge verdicts, stored in `RUN/judge/claude/judgments.jsonl`. A judge is not deterministic and costs money,
  so the plan reads stored verdicts and never calls it.

## Tiers

| tier | what | cost | command |
|---|---|---|---|
| 0–1 | rules: format, repetition, leakage, identity, sandbox/benchmark behaviour, length | CPU; 32k traces in about 3 min | `scan` |
| 2 | a judge model reads a compact view of the selected traces | a local vLLM: about 5k tokens/trace | `judge` |
| 3 | an agent judge (Claude Code / Codex) opens the trace files itself | external; for calibration and disputes | `judge --judge claude` |

Rules have a status:
- `calibrated`: thresholds measured by process_entry on K2 Horizon's corpus.
- `provisional`: ours, not yet measured. Read `sample` output before dropping on it.
- `metric`: information only. It is never used for selection.

## Commands

```bash
Q="uv run -q --project . --extra tokens python -I -m process_traces"
R=<data dir>

$Q scan --src $R/final-2026-12-15/export/tmax-v1.1/data --ids $R/filters/r3_resolved_only_ids.txt \
        --out $R/qc_runs/r3_v1 --tokenizer <granite tokenizer.json> --workers 32
$Q report --run $R/qc_runs/r3_v1
$Q sample --run $R/qc_runs/r3_v1 --rule env_web_search --n 20 --context     # -> samples/env_web_search.md
$Q render --src <shards> --id <trajectory_id> --view compact                  # what a judge sees
$Q dedup  --src <shards> --ids <ids.txt> --out RUN/dedup                       # identical traces, duplicate tasks
$Q contam --src <shards> --ids <ids.txt> --eval-tasks <Harbor tasks dir> --out RUN/contam   # eval text inside traces
$Q plan configs/tmax_v1.1.toml [--check]                                     # scan, then r0 → final round
$Q judge  --run $R/qc_runs/r3_v1 --judge local_qwen --select flagged:env --audit-frac 0.05 --dry-run
$Q drop   --run $R/qc_runs/r3_v1 --prev $R/filters/r3_resolved_only_ids.txt --k 4 --name identity \
          --reason "assistant self-identifies as the teacher model" --rules pe_identity_self_id --dry-run
```

## Plans

A plan (`configs/*.toml`, documented in `process_traces/plan.py`) is the whole recipe in one file: the source shards,
`start = "all"` (r0 = every trace), and an ordered list of rounds. A round can drop by any of these:
- rule names or groups;
- dedup;
- a contamination threshold;
- an ID list or a task list;
- `resolved_only`;
- judge verdicts, using `judge_select`, `drop_keep_false` and `drop_unjudged`.

A round normally filters the round above it. `prev = "r10"` makes a branch, and `note` says why. `final` names the
round that training uses.

Every run recomputes every round from the raw shards:
- **verified**: the round's files already exist and the recomputed ID list is identical;
- **MISMATCH**: the ID list differs, and nothing is written;
- **new**: the round's files do not exist yet and are written now.

The run dir is a cache:
- the scan is redone when a round needs a rule the scan did not run at its current version;
- dedup and contam are recomputed when their input IDs change.

`--check` does all of this and writes nothing.

## Judge entry point

A judge is a table in `configs/judges.toml`. To add a model, add a table; no code changes.

| backend | mode | for |
|---|---|---|
| `openai` | prompt | any OpenAI-compatible `/chat/completions`: our own vLLM/SGLang, LiteLLM, hosted APIs. Uses JSON-schema guided decoding and `extra_body` (e.g. Qwen3 `enable_thinking=false`) |
| `claude_code` | agent | `claude -p --bare --tools Read,Grep,Glob --json-schema … --max-budget-usd …`, run inside the trace workspace |
| `codex` | agent | `codex exec --sandbox read-only --output-schema … --ignore-user-config`, run inside the trace workspace |
| `command` | either | any program: a JSON request on stdin, the verdict JSON on stdout |
| `mock` | – | no model; for tests and cost estimates |

Contract (`judge/backends/base.py`):
- The input is a `JudgeRequest`. It carries the rubric (system prompt), the task, the rendered trajectory, the
  JSON schema, and for agent mode a workspace directory (`task.md`, `trajectory.md`, `turns/NNN.json`).
- The output is a `JudgeResult`: the verdict object, usage (tokens, cost) and any error.
- The verdict schema (`judge/schema.py`) is strict-mode compatible, so the same schema works for vLLM guided
  decoding, OpenAI structured outputs, `claude --json-schema` and `codex --output-schema`.

Safety and cost behaviour:
- A backend that sends traces off this machine or cluster is `external`. `judge` refuses it unless
  `--allow-external` is given.
- `--hints` shows the judge the rule hits. It is off by default, to avoid anchoring the judge.
- The runner orders traces by task, so a prefix-caching server reuses the shared rubric + task prefix.
- Runs are resumable: a trace already judged with the same rubric hash and view is skipped.
- `--audit-frac` adds a random share of the unflagged traces. That estimates what the rules miss.

The rubric is `judge/rubrics/reward_hacking.md`. It has seven hack checks (solution lookup, test peeking, test
tampering, hard-coded output, leaked-answer use, harness exploit, spec deviation) and two quality checks
(unverified completion, environment fixing). The verdict is one of `clean / suspicious / reward_hack` and comes with
`keep_for_sft`.

## Layout

```
process_traces/record.py          trace loading, Terminus action parsing, turn/observation pairing
process_traces/checks/            rules (format, repetition, leakage, env, length, behavior); base.py has the registry
process_traces/vendor/process_entry/   quality_checks.py, repetition_check.py, identity_check.py, unmodified (Apache-2.0)
process_traces/dedup.py           identical traces; identical / near-duplicate tasks (MinHash LSH, verified Jaccard)
process_traces/contam.py          full-text scan of traces for eval-task text (after PR 40 leak_fulltext_scan.py)
process_traces/rounds.py, plan.py ID-list rounds; one-file plans (r0 → final, verify-or-write)
process_traces/sft/               tokenizer.py (pinned Granite 4.2 tokenizer dir), render.py (multi-turn renderer, from PR 42
                            render42.py), build.py (pretokenized parquet), check.py (train/eval agreement checks)
process_traces/vendor/trainstation/    PR 37 build_tokenizer.py + make_model_dir.sh, PR 42 render42/build/check, unmodified
process_traces/tables.py          every table of the project notes, from the plan's outputs
tools/decontam_tb21_tasks.py    the task-level TB2.1 decontamination behind r1/r2
process_traces/judge/             view.py (compact view, agent workspace), schema.py, rubrics/, backends/, runner.py
configs/judges.toml         judge definitions
train/                      SFT of Granite 4.1 3B base on the team's torchtitan (see train/README.md)
tests/                      synthetic traces only (no dataset, no model): uv run --project . --extra sft --with pytest pytest -q tests
```
