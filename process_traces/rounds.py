"""Filter rounds: the previous round's ID list minus the traces one criterion removes. Same files as
tbench-gen/scripts/filter_rounds.py:
  <filters>/r<k>_<name>_ids.txt, r<k>_<name>_removed.jsonl, and one line appended to <filters>/rounds.jsonl.

A criterion is any combination of:
  rules / groups   rule hits from a scan run (flags.jsonl)
  dedup            the run's dedup/dedup_removed.jsonl
  contam_min       full-text contamination pairs (run's contam dir) at or above this containment, in contam_channels
  ids_file         an explicit list (txt, or jsonl with trajectory_id)
  tasks_file       a task list (jsonl with task_id, optional label): drop every trace of those tasks
  resolved_only    drop traces the verifier did not pass (resolved != 1)
  judge            a judge's verdicts (verdicts, drop_keep_false). With judge_select (a `process_traces judge --select`
                   spec, applied within the previous round), only the selected traces count, every one of them must
                   have a judgment record, and drop_unjudged drops those whose call gave no verdict (refusal, error)
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
from collections import Counter

from .checks import RULES
from .scan import load_flags


def _read_id_file(path: str) -> dict[str, str]:
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                r = json.loads(line)
                out[r["trajectory_id"]] = r.get("reason") or r.get("duplicate_of") and "duplicate" or "listed"
            else:
                out[line] = "listed"
    return out


class JudgmentsMissing(Exception):
    def __init__(self, judge: str, missing: list[str]):
        super().__init__(f"{len(missing)} selected traces have no {judge} judgment (e.g. {missing[0]})")
        self.judge, self.missing = judge, missing


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def apply_round(run: str, prev_path: str, k: int, name: str, reason: str, filters: str, rules=(), groups=(),
                dedup: bool = False, contam_dir: str | None = None, contam_min: float | None = None,
                contam_channels=("model",), ids_file: str | None = None, judge: str | None = None,
                verdicts=("reward_hack",), drop_keep_false: bool = False, dry_run: bool = False,
                flags: dict | None = None, quiet: bool = False, tasks_file: str | None = None,
                resolved_only: bool = False, judge_select: str | None = None,
                drop_unjudged: bool = False) -> dict:
    prev = [x.strip() for x in open(prev_path) if x.strip()]
    flags = flags or {r["trajectory_id"]: r for r in load_flags(run)}
    missing = [i for i in prev if i not in flags]
    if missing:
        raise SystemExit(f"{len(missing)} ids in {prev_path} were not scanned in {run} (e.g. {missing[0]})")
    rules, groups = set(rules), set(groups)
    extra: dict[str, list[str]] = {}
    inputs: dict[str, str] = {}
    if dedup:
        for tid, why in _read_id_file(os.path.join(run, "dedup", "dedup_removed.jsonl")).items():
            extra.setdefault(tid, []).append("dedup:identical_trace")
    if contam_min is not None:
        with open(os.path.join(contam_dir or os.path.join(run, "contam"), "contam_pairs.jsonl")) as f:
            for line in f:
                p = json.loads(line)
                if p["containment"] >= contam_min and p["channel"] in contam_channels:
                    extra.setdefault(p["trajectory_id"], []).append(f"contam:{p['eval_task']}:{p['kind']}")
    if ids_file:
        inputs["ids_file"] = f"{os.path.abspath(ids_file)} sha256:{sha256_file(ids_file)[:16]}"
        for tid, why in _read_id_file(ids_file).items():
            extra.setdefault(tid, []).append(f"list:{why}")
    if tasks_file:
        inputs["tasks_file"] = f"{os.path.abspath(tasks_file)} sha256:{sha256_file(tasks_file)[:16]}"
        label = {}
        with open(tasks_file) as f:
            for line in f:
                if line.strip():
                    t = json.loads(line)
                    label[t["task_id"]] = t.get("label") or "listed"
        for tid in prev:
            if flags[tid]["instance_id"] in label:
                extra.setdefault(tid, []).append(f"task:{label[flags[tid]['instance_id']]}")
    if resolved_only:
        for tid in prev:
            if flags[tid].get("resolved") != 1:
                extra.setdefault(tid, []).append("unresolved")
    verdict_of, judged, selected = {}, set(), None
    if judge:
        jpath = os.path.join(run, "judge", judge, "judgments.jsonl")
        if not os.path.exists(jpath) and judge_select:
            from .judge.runner import select
            raise JudgmentsMissing(judge, sorted(select([flags[i] for i in prev], judge_select)) or ["(none selected)"])
        inputs["judgments"] = f"{os.path.abspath(jpath)} sha256:{sha256_file(jpath)[:16]}"
        with open(jpath) as f:
            for line in f:
                j = json.loads(line)
                judged.add(j["trajectory_id"])
                if j.get("verdict"):
                    verdict_of[j["trajectory_id"]] = j["verdict"]
        if judge_select:
            from .judge.runner import select
            selected = set(select([flags[i] for i in prev], judge_select))
            missing = sorted(selected - judged)
            if missing:
                raise JudgmentsMissing(judge, missing)
            verdict_of = {i: v for i, v in verdict_of.items() if i in selected}
            if drop_unjudged:
                for tid in selected - set(verdict_of):
                    extra.setdefault(tid, []).append(f"judge:{judge}:unjudged")
    removed, why = [], Counter()
    for tid in prev:
        reasons = sorted({x["rule"] for x in flags[tid]["findings"]
                          if x["rule"] in rules or x.get("source") in rules
                          or getattr(RULES.get(x.get("source", "")), "group", None) in groups})
        reasons += sorted(set(extra.get(tid, [])))
        v = verdict_of.get(tid)
        if v and (v["verdict"] in verdicts or (drop_keep_false and not v["keep_for_sft"])):
            reasons.append(f"judge:{judge}:{v['verdict']}")
        if reasons:
            removed.append({"trajectory_id": tid, "instance_id": flags[tid]["instance_id"], "reasons": reasons})
            why.update(reasons)
    gone = {r["trajectory_id"] for r in removed}
    keep = [i for i in prev if i not in gone]
    statuses = {RULES[x["source"]].status for r in removed for x in flags[r["trajectory_id"]]["findings"]
                if x.get("source") in RULES and (x["rule"] in rules or x.get("source") in rules
                                                 or RULES[x["source"]].group in groups)}
    rec = {"round": k, "name": name, "rule": reason, "prev": os.path.basename(prev_path), "n_in": len(prev),
           "n_removed": len(gone), "n_out": len(keep),
           "resolved_out": sum(1 for i in keep if flags[i].get("resolved")),
           "tasks_out": len({flags[i]["instance_id"] for i in keep}),
           "removed_by_reason": dict(why.most_common()), "rule_status": sorted(statuses),
           "process_traces_run": os.path.abspath(run)}
    if selected is not None:
        rec["judge_selected"] = len(selected)
    if inputs:
        rec["inputs"] = inputs
    if not quiet:
        print(json.dumps(rec, indent=1, ensure_ascii=False))
    if dry_run:
        return rec
    base = f"r{k}_{name}"
    os.makedirs(filters, exist_ok=True)
    with open(os.path.join(filters, base + "_ids.txt"), "w") as f:
        f.write("\n".join(keep) + "\n")
    with open(os.path.join(filters, base + "_removed.jsonl"), "w") as f:
        for r in removed:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rec["time"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(os.path.join(filters, "rounds.jsonl"), "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec
