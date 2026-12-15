"""Tier 2/3: run a judge over a chosen set of traces. Resumable; one JSON line per trace.

Selection (from a scan run's flags.jsonl):
  all              every trace in the scan
  flagged[:GROUPS] traces with any finding (optionally only in these rule groups, e.g. flagged:env)
  rule:A,B         traces with a finding from these rules
  ids:FILE         an explicit list
  + audit_frac     adds a seeded random share of the traces NOT selected, so the judge's view of the unflagged
                   population estimates what the rules miss

Order: by instance_id, so the traces of one task run back to back and a prefix-caching server (vLLM) reuses the
shared rubric + task prefix.

Output: <run>/judge/<judge>/judgments.jsonl and summary.json. A trace already judged with the same judge and rubric
version is skipped, so an interrupted run continues where it stopped.
"""
from __future__ import annotations

import datetime
import json
import os
import random
import shutil
import tempfile
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..record import read_ids, read_shard, shard_paths
from ..scan import load_flags
from .backends import JudgeRequest, make_backend
from .schema import HACK_CHECKS, load_rubric, schema, validate
from .view import render, task_text, write_workspace


def load_judges(path: str) -> dict:
    import tomllib
    with open(path, "rb") as f:
        return tomllib.load(f).get("judges", {})


def select(flags: list[dict], how: str, audit_frac: float = 0.0, limit: int | None = None, seed: int = 0) -> list[str]:
    from ..checks import RULES

    def hit(r, pred):  # `metric` rules are information, never a reason to select
        return any(pred(x) for x in r["findings"]
                   if getattr(RULES.get(x.get("source", "")), "status", "") != "metric")
    if how == "all":
        chosen = [r["trajectory_id"] for r in flags]
    elif how.startswith("flagged"):
        groups = set(how.split(":", 1)[1].split(",")) if ":" in how else None
        chosen = [r["trajectory_id"] for r in flags
                  if hit(r, lambda x: groups is None or getattr(RULES.get(x.get("source", "")), "group", None) in groups)]
    elif how.startswith("rule:"):
        want = set(how[5:].split(","))
        chosen = [r["trajectory_id"] for r in flags if hit(r, lambda x: x["rule"] in want or x.get("source") in want)]
    elif how.startswith("ids:"):
        ids = read_ids(how[4:])
        chosen = [r["trajectory_id"] for r in flags if r["trajectory_id"] in ids]
    else:
        raise SystemExit(f"unknown selection {how!r}")
    rng = random.Random(seed)
    if audit_frac:
        rest = sorted(set(r["trajectory_id"] for r in flags) - set(chosen))
        chosen += rng.sample(rest, round(len(rest) * audit_frac))
    if limit and len(chosen) > limit:
        chosen = rng.sample(chosen, limit)
    return chosen


def run(run_dir: str, judge_name: str, judges_toml: str, how: str = "flagged:env", audit_frac: float = 0.0,
        limit: int | None = None, seed: int = 0, view: str = "compact", rubric: str = "reward_hacking",
        hints: bool = False, allow_external: bool = False, concurrency: int | None = None,
        dry_run: bool = False, within: str | None = None) -> dict:
    cfgs = load_judges(judges_toml)
    if judge_name not in cfgs:
        raise SystemExit(f"judge {judge_name!r} not in {judges_toml}; have {sorted(cfgs)}")
    be = make_backend(judge_name, cfgs[judge_name])
    if be.external and not allow_external and not dry_run:
        raise SystemExit(f"judge {judge_name!r} ({be.kind_name}) sends traces off this machine/cluster. "
                         "Re-run with --allow-external if that is intended.")
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    flags = load_flags(run_dir)
    if within:
        w = read_ids(within)
        flags = [r for r in flags if r["trajectory_id"] in w]
    by_id = {r["trajectory_id"]: r for r in flags}
    chosen = select(flags, how, audit_frac, limit, seed)
    sys_text, rubric_ver = load_rubric(rubric)
    sch = schema(os.path.splitext(os.path.basename(rubric))[0] if os.path.isfile(rubric) else rubric)

    out = os.path.join(run_dir, "judge", judge_name + ("-dryrun" if dry_run else ""))
    os.makedirs(out, exist_ok=True)
    jpath = os.path.join(out, "judgments.jsonl")
    if dry_run and os.path.exists(jpath):
        os.remove(jpath)
    done = set()
    if os.path.exists(jpath):
        for line in open(jpath):
            j = json.loads(line)
            if j.get("rubric") == rubric_ver and j.get("view") == view and j.get("verdict") is not None:
                done.add(j["trajectory_id"])
    todo = set(chosen) - done
    print(f"[judge] {be.describe()} rubric={rubric_ver} view={view} selected={len(chosen)} already={len(done)} "
          f"todo={len(todo)}")
    if not todo:
        return summarize(jpath)

    traces = []
    for p in shard_paths(meta["src"]):
        traces += list(read_shard(p, todo))
    traces.sort(key=lambda t: (t.instance_id, t.trajectory_id))
    lock = threading.Lock()
    tmp_root = tempfile.mkdtemp(prefix="process_traces_ws_")

    def one(t):
        fl = by_id[t.trajectory_id]["findings"]
        ws = None
        if be.mode == "agent":
            ws = write_workspace(t, os.path.join(tmp_root, t.trajectory_id), view, flags=fl if hints else None)
        req = JudgeRequest(t.trajectory_id, sys_text, task_text(t), render(t, view), sch, ws,
                           hints=json.dumps(fl, ensure_ascii=False, indent=0) if hints else "")
        if dry_run:
            rec = {"trajectory_id": t.trajectory_id, "chars_system": len(sys_text), "chars_user": len(req.user_prompt()),
                   "est_input_tokens": (len(sys_text) + len(req.user_prompt())) // 4}
            keep = os.path.join(out, "requests")
            os.makedirs(keep, exist_ok=True)
            if len(os.listdir(keep)) < 20:
                open(os.path.join(keep, t.trajectory_id + ".md"), "w").write(
                    "# SYSTEM\n\n" + sys_text + "\n\n# USER\n\n" + req.user_prompt())
        else:
            res = be.judge(req)
            errs = validate(res.verdict) if res.verdict is not None else []
            rec = {"trajectory_id": t.trajectory_id, "instance_id": t.instance_id, "judge": judge_name,
                   **{k: v for k, v in be.describe().items() if k != "judge"}, "rubric": rubric_ver, "view": view,
                   "hints": hints, "verdict": res.verdict if not errs else None, "invalid": errs or None,
                   "error": res.error, "usage": res.usage, "seconds": res.seconds,
                   "raw": res.raw if (errs or res.error) else None,
                   "flag_rules": sorted({x["rule"] for x in fl}),
                   "time": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        if ws:
            shutil.rmtree(ws, ignore_errors=True)
        with lock:
            with open(jpath, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    n = concurrency or be.concurrency
    try:
        with ThreadPoolExecutor(max_workers=n) as ex:
            futs = [ex.submit(one, t) for t in traces]
            for i, fu in enumerate(as_completed(futs), 1):
                fu.result()
                if i % 20 == 0 or i == len(futs):
                    print(f"\r[judge] {i}/{len(futs)}", end="", flush=True)
        print()
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    return summarize(jpath, dry_run)


def summarize(jpath: str, dry_run: bool = False) -> dict:
    recs = [json.loads(x) for x in open(jpath)]
    if dry_run:
        tok = [r["est_input_tokens"] for r in recs]
        s = {"n": len(recs), "est_input_tokens_total": sum(tok), "est_input_tokens_mean": sum(tok) // max(len(tok), 1)}
    else:
        latest = {r["trajectory_id"]: r for r in recs}.values()
        ok = [r for r in latest if r.get("verdict")]
        verdicts = Counter(r["verdict"]["verdict"] for r in ok)
        checks = Counter(c for r in ok for c, x in r["verdict"]["checks"].items() if x.get("hit"))
        use = Counter()
        for r in latest:
            for k, v in (r.get("usage") or {}).items():
                if isinstance(v, (int, float)):
                    use[k] += v
        s = {"n": len(latest), "ok": len(ok), "errors": sum(1 for r in latest if r.get("error")),
             "invalid": sum(1 for r in latest if r.get("invalid")), "verdicts": dict(verdicts),
             "keep_for_sft_false": sum(1 for r in ok if not r["verdict"]["keep_for_sft"]),
             "hack_checks": {c: checks[c] for c in HACK_CHECKS}, "quality_checks": {c: checks[c] for c in checks
                                                                                   if c not in HACK_CHECKS},
             "usage": dict(use)}
    json.dump(s, open(os.path.join(os.path.dirname(jpath), "summary.json"), "w"), indent=1)
    print(json.dumps(s, indent=1))
    return s
