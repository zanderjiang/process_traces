"""Tier 0/1: run every rule over a set of traces, write one flags row per trace. CPU only, nothing leaves the machine.

Output (run dir):
  flags.jsonl    {trajectory_id, instance_id, job, n_turns, n_tokens, findings: [{rule, value, threshold, turn, evidence}]}
  summary.json   per rule: status, hits, share, solo (traces where it is the only flag), description
  meta.json      inputs and versions, so a run can be reproduced
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

from . import checks
from .checks import length
from .checks.leakage import configure_student_tokens
from .record import read_ids, read_shard, shard_paths


def _scan_shard(args):
    path, ids, names, tokenizer, max_tokens = args
    length.configure(tokenizer, max_tokens)
    configure_student_tokens(tokenizer)
    rows = []
    for t in read_shard(path, ids):
        fs = checks.run_rules(t, names)
        rows.append({"trajectory_id": t.trajectory_id, "instance_id": t.instance_id, "job": t.job,
                     "resolved": t.resolved, "n_turns": len(t.turns), "n_tokens": length.n_tokens(t),
                     "findings": [f.to_dict() for f in fs]})
    return path, rows


def scan(src: str, out: str, ids_path: str | None = None, rules: list[str] | None = None, workers: int = 32,
         tokenizer: str | None = None, max_tokens: int | None = None) -> dict:
    os.makedirs(out, exist_ok=True)
    ids = read_ids(ids_path)
    paths = shard_paths(src)
    if not paths:
        raise SystemExit(f"no shards under {src}")
    rows = []
    with ProcessPoolExecutor(max_workers=min(workers, len(paths))) as ex:
        futs = [ex.submit(_scan_shard, (p, ids, rules, tokenizer, max_tokens)) for p in paths]
        for i, fu in enumerate(as_completed(futs), 1):
            _, r = fu.result()
            rows += r
            print(f"\r[scan] shards {i}/{len(paths)}  traces {len(rows)}", end="", flush=True)
    print()
    rows.sort(key=lambda r: (r["instance_id"], r["trajectory_id"]))
    with open(os.path.join(out, "flags.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(rows)
    hits, solo, source = Counter(), Counter(), {}
    for r in rows:
        names = {x["rule"] for x in r["findings"]}
        for x in r["findings"]:
            source[x["rule"]] = x.get("source") or x["rule"]
        hits.update(names)
        if len(names) == 1:
            solo.update(names)
    reg = checks.RULES

    def info(name):
        r = reg.get(source.get(name, name))
        return (r.status, r.group, r.description) if r else ("error", "-", "")
    summary = {"n_traces": n, "n_flagged": sum(1 for r in rows if r["findings"]),
               "rules": {k: {"status": info(k)[0], "group": info(k)[1], "hits": hits[k],
                             "share": round(hits[k] / max(n, 1), 5), "solo": solo[k], "description": info(k)[2]}
                         for k in sorted(hits, key=lambda k: -hits[k])},
               "never_fired": sorted(set(reg) - set(source.values()))}
    ids_sha = hashlib.sha256(open(ids_path, "rb").read()).hexdigest()[:12] if ids_path else None
    vendored = open(os.path.join(os.path.dirname(__file__), "vendor", "process_entry", "VENDORED.md")).read()
    meta = {"src": os.path.abspath(src), "ids": os.path.abspath(ids_path) if ids_path else None, "ids_sha256": ids_sha,
            "rules": {k: {"version": v.version, "status": v.status} for k, v in reg.items()
                      if not rules or k in rules or v.group in rules},
            "tokenizer": tokenizer, "max_tokens": length.MAX_TOKENS if tokenizer else None,
            "process_entry_commit": next((l.split()[-2] for l in vendored.splitlines() if "Commit:" in l), None),
            "time": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1, ensure_ascii=False)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    return summary


def load_flags(run: str) -> list[dict]:
    with open(os.path.join(run, "flags.jsonl")) as f:
        return [json.loads(x) for x in f if x.strip()]
