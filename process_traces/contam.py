"""Full-text contamination scan: does any trace contain text of an eval task?

Task-level decontamination compares task statements. This instead looks inside every trace, where a teacher
that memorized the benchmark could write an eval task's solution, or an environment could print its files.
Modelled on leak_fulltext_scan.py of trainstation-project/torchtitan PR 40 (7-word windows of AIME problems over
question + reasoning + answer).

Eval tasks are read in Harbor layout (TASKS_DIR/<name>/instruction.md, solution/, tests/). Signals per eval task:
  instr  normalized word 7-grams of instruction.md
  sol    code-token 10-grams of solution/
  tests  code-token 10-grams of tests/
A window is boilerplate, and is not counted, if it occurs in more than DF_MAX traces or in more than TB_DF_MAX eval
tasks. Containment = share of an eval task's non-boilerplate windows found in one trace, per channel:
  model  reasoning + actions (what the student is trained on)
  obs    the task prompt + terminal outputs (what the environment showed)
"""
from __future__ import annotations

import collections
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

from .record import read_ids, read_shard, shard_paths

WORD_RE = re.compile(r"[a-z0-9]+")
CODE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[^\sA-Za-z0-9_]")
N_WORD, N_CODE = 7, 10
DF_MAX, TB_DF_MAX = 30, 2
FILE_CAP = 200_000
SKIP_EXT = {"png", "jpg", "jpeg", "gif", "pdf", "gz", "zip", "tar", "enc", "bin", "so", "o", "pyc", "whl", "parquet",
            "npy", "npz", "pt", "db", "sqlite", "wav", "mp3", "mp4", "ico", "woff", "woff2", "ttf"}


def _texts(d: str) -> str:
    out = []
    if not os.path.isdir(d):
        return ""
    for root, _, files in sorted(os.walk(d)):
        for f in sorted(files):
            if f.rsplit(".", 1)[-1].lower() in SKIP_EXT:
                continue
            b = open(os.path.join(root, f), "rb").read(FILE_CAP)
            if b"\x00" not in b[:4096]:
                out.append(b.decode("utf-8", "replace"))
    return "\n\n".join(out)


def _word_windows(text):
    w = WORD_RE.findall(text.lower())
    return {" ".join(w[i:i + N_WORD]) for i in range(len(w) - N_WORD + 1)}


def _code_windows(text):
    t = CODE_RE.findall(text)
    return {" ".join(t[i:i + N_CODE]) for i in range(len(t) - N_CODE + 1)}


def load_eval(tasks_dir: str):
    """Deterministic order: _scan_shard workers rebuild this and their window ids must match the caller's."""
    windows, owners, index = [], [], {}
    tb_df = collections.Counter()
    per = {}
    for name in sorted(os.listdir(tasks_dir)):
        d = os.path.join(tasks_dir, name)
        if not os.path.isfile(os.path.join(d, "instruction.md")):
            continue
        per[name] = {"instr": _word_windows(open(os.path.join(d, "instruction.md"), errors="replace").read()),
                     "sol": _code_windows(_texts(os.path.join(d, "solution"))),
                     "tests": _code_windows(_texts(os.path.join(d, "tests")))}
        for kind, ws in per[name].items():
            tb_df.update((kind, w) for w in ws)
    for name, kinds in per.items():
        for kind, ws in kinds.items():
            for w in sorted(ws):
                if tb_df[(kind, w)] > TB_DF_MAX:
                    continue
                index[(kind, w)] = len(windows)
                windows.append(w)
                owners.append((name, kind))
    return windows, owners, index


_EVAL = {}


def _scan_shard(args):
    path, ids_path, tasks_dir = args
    if "index" not in _EVAL:
        _EVAL["windows"], _EVAL["owners"], _EVAL["index"] = load_eval(tasks_dir)
    index = _EVAL["index"]
    ids = read_ids(ids_path)
    out = []
    for t in read_shard(path, ids):
        model = "\n".join(x.think + "\n" + x.content for x in t.turns)
        obs = "\n".join(m.get("content") or "" for m in t.messages if m.get("role") != "assistant")
        hit = {}
        for ch, text in (("model", model), ("obs", obs)):
            w, c = _word_windows(text), _code_windows(text)
            got = [index[("instr", x)] for x in w if ("instr", x) in index]
            got += [i for x in c for k in ("sol", "tests") if (i := index.get((k, x))) is not None]
            if got:
                hit[ch] = sorted(set(got))
        if hit:
            out.append((t.trajectory_id, t.instance_id, hit))
    return out


def scan(src: str, ids_path: str | None, tasks_dir: str, out: str, workers: int = 32, top: int = 40) -> dict:
    os.makedirs(out, exist_ok=True)
    windows, owners, _ = load_eval(tasks_dir)
    size = collections.Counter(owners)
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_scan_shard, [(p, ids_path, tasks_dir) for p in shard_paths(src)]):
            rows += r
    n_traces = len(read_ids(ids_path)) if ids_path else None
    df = collections.Counter(i for _, _, h in rows for i in set(h.get("model", []) + h.get("obs", [])))
    boiler = {i for i, c in df.items() if c > DF_MAX}
    eff = collections.Counter(o for i, o in enumerate(owners) if i not in boiler)
    pairs = []
    for tid, inst, h in rows:
        for ch, got in h.items():
            per = collections.defaultdict(list)
            for i in got:
                if i not in boiler:
                    per[owners[i]].append(i)
            for (task, kind), ws in per.items():
                pairs.append({"trajectory_id": tid, "instance_id": inst, "eval_task": task, "kind": kind,
                              "channel": ch, "n": len(ws), "of": eff[(task, kind)],
                              "containment": round(len(ws) / max(eff[(task, kind)], 1), 4),
                              "examples": [windows[i][:160] for i in ws[:3]]})
    pairs.sort(key=lambda p: (-p["containment"], -p["n"]))
    with open(os.path.join(out, "contam_pairs.jsonl"), "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    best = {}
    for p in pairs:
        k = (p["eval_task"], p["kind"], p["channel"])
        if k not in best:
            best[k] = p
    dist = collections.Counter()
    for p in pairs:
        for th in (0.01, 0.05, 0.1, 0.2, 0.5):
            if p["containment"] >= th:
                dist[f"{p['kind']}/{p['channel']}>={th}"] += 1
    summary = {"eval_tasks": len({o[0] for o in owners}), "windows": {f"{k}": v for k, v in
                                                                    collections.Counter(o[1] for o in owners).items()},
               "boilerplate_windows": len(boiler), "traces_scanned": n_traces,
               "traces_with_any_window": len(rows), "pairs_by_threshold": dict(sorted(dist.items())),
               "max_per_kind_channel": {f"{k[1]}/{k[2]}": max((p["containment"] for p in pairs
                                                              if (p["kind"], p["channel"]) == k[1:]), default=0)
                                        for k in {(None, a, b) for a in ("instr", "sol", "tests")
                                                  for b in ("model", "obs")}},
               "top": pairs[:top]}
    json.dump(summary, open(os.path.join(out, "contam_summary.json"), "w"), indent=1, ensure_ascii=False)
    return summary
