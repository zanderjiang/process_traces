"""Within-dataset duplication, after PR 40's mix_data.py (group by normalized problem, drop identical traces).

  identical traces   same reasoning + actions in every turn: all but the first (by trajectory_id) are removed
  identical tasks    same normalized task statement under different instance_ids: reported as groups
  near-dup tasks     MinHash LSH on word 5-gram shingles (64 bands x 2 rows), verified by exact Jaccard >= jaccard:
                     reported as groups (union-find). Groups matter for a held-out split: a held-out task's twin
                     must not be in train.

Output (OUT/):
  dedup_removed.jsonl   {trajectory_id, instance_id, duplicate_of}
  task_groups.jsonl     {group, instance_ids, kind: identical|near, max_jaccard}
  dedup_summary.json
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import random
import re
from concurrent.futures import ProcessPoolExecutor

from .judge.view import task_text
from .record import read_ids, read_shard, shard_paths


def _norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def _shard(args):
    path, ids_path = args
    out = []
    for t in read_shard(path, read_ids(ids_path)):
        body = "\x1e".join(x.think + "\x1f" + x.content for x in t.turns)
        out.append((t.trajectory_id, t.instance_id, hashlib.sha1(body.encode("utf-8", "replace")).hexdigest(),
                    _norm(task_text(t))))
    return out


def _shingles(s: str) -> set[int]:
    w = s.split()
    return {int.from_bytes(hashlib.blake2b(" ".join(w[i:i + 5]).encode(), digest_size=8).digest(), "big")
            for i in range(max(1, len(w) - 4))}


def dedup(src: str, ids_path: str | None, out: str, workers: int = 32, jaccard: float = 0.5) -> dict:
    os.makedirs(out, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_shard, [(p, ids_path) for p in shard_paths(src)]):
            rows += r
    rows.sort()
    first, removed = {}, []
    for tid, inst, h, _ in rows:
        if h in first:
            removed.append({"trajectory_id": tid, "instance_id": inst, "duplicate_of": first[h]})
        else:
            first[h] = tid
    task = {}
    for _, inst, _, txt in rows:
        task.setdefault(inst, txt)
    groups = []
    by_text = collections.defaultdict(list)
    for k, v in task.items():
        by_text[v].append(k)
    for g in by_text.values():
        if len(g) > 1:
            groups.append({"instance_ids": sorted(g), "kind": "identical", "max_jaccard": 1.0})
    reps = sorted(g[0] for g in by_text.values())
    P = (1 << 61) - 1
    rnd = random.Random(0)
    A = [(rnd.randrange(1, P), rnd.randrange(P)) for _ in range(128)]
    S = {k: _shingles(task[k]) for k in reps}
    buckets = collections.defaultdict(list)
    for k in reps:
        mh = [min((a * x + b) % P for x in S[k]) for a, b in A]
        for band in range(64):
            buckets[(band, mh[band * 2], mh[band * 2 + 1])].append(k)
    cand = {tuple(sorted((g[i], g[j]))) for g in buckets.values() if 1 < len(g) < 400
            for i in range(len(g)) for j in range(i + 1, len(g))}
    jac = {p: len(S[p[0]] & S[p[1]]) / len(S[p[0]] | S[p[1]]) for p in cand}
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x
    near = [p for p, j in jac.items() if j >= jaccard]
    for a, b in near:
        parent[find(a)] = find(b)
    comp = collections.defaultdict(list)
    for k in {x for p in near for x in p}:
        comp[find(k)].append(k)
    for members in comp.values():
        groups.append({"instance_ids": sorted(members), "kind": "near",
                       "max_jaccard": round(max(jac[p] for p in near if p[0] in members), 3)})
    for i, g in enumerate(groups):
        g["group"] = i
    with open(os.path.join(out, "dedup_removed.jsonl"), "w") as f:
        for r in removed:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(out, "task_groups.jsonl"), "w") as f:
        for g in groups:
            f.write(json.dumps(g) + "\n")
    summary = {"traces": len(rows), "identical_trace_extra_copies": len(removed), "tasks": len(task),
               "identical_task_groups": sum(g["kind"] == "identical" for g in groups),
               "near_dup_task_groups": sum(g["kind"] == "near" for g in groups), "near_jaccard_min": jaccard,
               "lsh_candidates": len(cand), "max_task_jaccard": round(max(jac.values()), 4) if jac else 0.0}
    json.dump(summary, open(os.path.join(out, "dedup_summary.json"), "w"), indent=1)
    return summary
