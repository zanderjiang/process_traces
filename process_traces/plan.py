"""A whole filtering pipeline in one TOML file: scan, then every round from r0 to the training set.

  [plan]
  root       = "<dir>"                       # relative paths below resolve against it; itself relative to this file
  src        = "<shard dir>"                 # the raw traces, never modified
  start      = "all"                         # r0 = every trace in src; or an ids.txt to start from (+ start_k)
  final      = "r13"                         # the round the SFT set is built from (default: the last round)
  run        = "<run dir>"                   # scan / dedup / contam outputs and judge results (RUN/judge/NAME/)
  filters    = "<filters dir>"               # r<k>_<name>_ids.txt, r<k>_<name>_removed.jsonl, rounds.jsonl
  tokenizer  = "<student tokenizer.json>"    # optional: token counts, len_over_context, student-token check
  max_tokens = 131072
  eval_tasks = "<Harbor tasks dir of the eval>"   # for the full-text contamination scan
  workers    = 32

  [[round]]
  name = "..."; reason = "..."
  k    = 12                 # optional: round number (default: previous round's + 1)
  prev = "r10"              # optional: the round this one filters (default: the round above it in this file)
  note = "..."              # optional, e.g. why a branch is not used
  label = "..."             # optional short text for the funnel table (process_traces tables)
  # criteria (any combination): rules, groups, dedup, contam_min (+ contam_channels), ids_file, tasks_file,
  #   resolved_only, judge (+ judge_select, verdicts, drop_keep_false, drop_unjudged, judge_hints)

Reproducible by construction:
  * every round is recomputed from the raw shards on each run; a round whose files already exist in the filters dir
    must come out with exactly the same ID list ("verified"), else nothing is written ("MISMATCH");
  * only rounds that do not exist yet are written ("new");
  * the scan is redone when a round uses a rule the scan did not run at its current version;
  * dedup and contam are computed on the IDs of the round that uses them, and recomputed when those change;
  * judge rounds read RUN/judge/NAME/judgments.jsonl and never call a judge. If the selection has unjudged traces,
    the rounds before it are published and the exact `process_traces judge` command is printed.
`--check` does all of it and writes nothing.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import tomllib

from .rounds import JudgmentsMissing, apply_round
from .scan import load_flags

ROUND_KEYS = {"name", "reason", "label", "k", "prev", "note", "rules", "groups", "dedup", "contam_min", "contam_channels",
              "ids_file", "tasks_file", "resolved_only", "judge", "judge_select", "verdicts", "drop_keep_false",
              "drop_unjudged", "judge_hints"}
PATH_KEYS = {"plan": ("src", "start", "run", "filters", "tokenizer", "eval_tasks"), "sft": ("tokenizer_dir", "out")}
ROUND_PATH_KEYS = ("ids_file", "tasks_file")


def _resolve_paths(cfg: dict, path: str) -> None:
    def fix(v: str, base: str) -> str:
        v = os.path.expandvars(os.path.expanduser(v))
        return v if os.path.isabs(v) else os.path.normpath(os.path.join(base, v))

    root = fix(cfg["plan"].get("root", "."), os.path.dirname(os.path.abspath(path)))
    cfg["plan"]["root"] = root
    for table, keys in PATH_KEYS.items():
        t = cfg.get(table, {})
        for key in keys:
            if key in t and not (table == "plan" and key == "start" and t[key] == "all"):
                t[key] = fix(t[key], root)
    for r in cfg.get("round", []):
        for key in ROUND_PATH_KEYS:
            if key in r:
                r[key] = fix(r[key], root)


def load_plan(path: str) -> dict:
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    _resolve_paths(cfg, path)
    p = cfg["plan"]
    rounds = cfg.get("round", [])
    if p.get("start", "all") == "all":
        k0, base0 = 0, "r0_all"
    else:
        k0, base0 = int(p["start_k"]), os.path.basename(p["start"]).removesuffix("_ids.txt")
    by_ref = {f"r{k0}": k0, base0: k0}
    bases = {k0: base0}
    last = k0
    for r in rounds:
        bad = set(r) - ROUND_KEYS
        if bad:
            raise SystemExit(f"round {r.get('name')}: unknown keys {sorted(bad)}")
        r["k"] = int(r.get("k", last + 1))
        if r["k"] in bases:
            raise SystemExit(f"round number {r['k']} used twice")
        ref = r.get("prev")
        if ref is None:
            r["prev_k"] = last
        elif ref in by_ref:
            r["prev_k"] = by_ref[ref]
        else:
            raise SystemExit(f"round {r['name']}: prev {ref!r} is not an earlier round")
        r["base"] = f"r{r['k']}_{r['name']}"
        bases[r["k"]] = r["base"]
        by_ref[f"r{r['k']}"] = by_ref[r["name"]] = by_ref[r["base"]] = r["k"]
        last = r["k"]
    final = p.get("final", f"r{last}")
    if final not in by_ref:
        raise SystemExit(f"final {final!r} is not a round")
    cfg["_k0"], cfg["_base0"], cfg["_bases"], cfg["_final_k"] = k0, base0, bases, by_ref[final]
    prev_of = {r["k"]: r["prev_k"] for r in rounds}
    chain, k = [], by_ref[final]
    while True:
        chain.append(k)
        if k == k0:
            break
        k = prev_of[k]
    cfg["_chain"] = chain[::-1]
    return cfg


def ids_path(cfg: dict, k: int) -> str:
    return os.path.join(cfg["plan"]["filters"], cfg["_bases"][k] + "_ids.txt")


def final_ids(cfg: dict) -> str:
    return ids_path(cfg, cfg["_final_k"])


def _sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def _scan_is_current(run: str, rules_used: set[str], start_sha: str | None) -> str | None:
    from .checks import RULES
    mp = os.path.join(run, "meta.json")
    if not os.path.exists(os.path.join(run, "flags.jsonl")) or not os.path.exists(mp):
        return "no scan yet"
    meta = json.load(open(mp))
    if meta.get("ids_sha256") != start_sha:
        return "the scan covered a different start set"
    for name in sorted(rules_used):
        r = RULES.get(name)
        if r is None:
            continue
        m = meta["rules"].get(name)
        if m is None or m["version"] != r.version:
            return f"rule {name} v{r.version} is not in the scan (it has {m and m['version']})"
    return None


def _rules_used(rounds) -> set[str]:
    from .checks import RULES
    used = set()
    for r in rounds:
        used |= set(r.get("rules", ()))
        used |= {n for n, x in RULES.items() if x.group in set(r.get("groups", ()))}
        if r.get("judge_select", "").startswith("rule:"):
            used |= set(r["judge_select"][5:].split(","))
    # a finding name (pe_identity_self_id) maps to the registered rule that emits it (pe_identity)
    return {n if n in RULES else next((k for k in RULES if n.startswith(k)), n) for n in used}


def _cached_step(run: str, step: str, ids_file: str, rescan: bool, fn) -> str:
    out = os.path.join(run, step)
    stamp = os.path.join(out, "input.json")
    want = {"ids_sha256": _sha(ids_file), "n": sum(1 for x in open(ids_file) if x.strip())}
    if not rescan and os.path.exists(stamp) and json.load(open(stamp)) == want:
        return out
    if os.path.exists(out) and not os.path.exists(stamp) and not rescan:
        raise SystemExit(f"{out} exists but has no input.json: computed on unknown ids. Move it away or pass --rescan.")
    fn(out)
    json.dump(want, open(stamp, "w"))
    return out


def run_plan(path: str, dry_run: bool = False, rescan: bool = False, check: bool = False) -> list[dict]:
    cfg = load_plan(path)
    p, rounds = cfg["plan"], cfg.get("round", [])
    run, w, filt = p["run"], int(p.get("workers", 32)), p["filters"]
    check = check or dry_run
    start = p.get("start", "all")
    start_ids = None if start == "all" else start
    why = "--rescan" if rescan else _scan_is_current(run, _rules_used(rounds), _sha(start)[:12] if start_ids else None)
    if why:
        print(f"[plan] scan ({why}); the run dir is a cache, not a result")
        from .scan import scan
        scan(p["src"], run, start_ids, None, w, p.get("tokenizer"), p.get("max_tokens"))
    flags = {r["trajectory_id"]: r for r in load_flags(run)}

    tmp = tempfile.mkdtemp(prefix="process_traces_plan_")
    recs: list[dict] = []
    pending_judge = None
    try:
        k0, base0 = cfg["_k0"], cfg["_base0"]
        paths = {}
        if start == "all":
            ids = sorted(flags)
            paths[k0] = os.path.join(tmp, base0 + "_ids.txt")
            open(paths[k0], "w").write("\n".join(ids) + "\n")
            recs.append({"round": 0, "name": "all", "rule": f"every trace in {os.path.abspath(p['src'])}",
                         "prev": None, "n_in": len(ids), "n_removed": 0, "n_out": len(ids),
                         "resolved_out": sum(1 for i in ids if flags[i].get("resolved") == 1),
                         "tasks_out": len({flags[i]["instance_id"] for i in ids}), "removed_by_reason": {},
                         "rule_status": [], "process_traces_run": os.path.abspath(run)})
            open(os.path.join(tmp, base0 + "_removed.jsonl"), "w").close()
        else:
            paths[k0] = start
        for r in rounds:
            prev = paths[r["prev_k"]]
            contam_dir = None
            if r.get("dedup"):
                from .dedup import dedup
                _cached_step(run, "dedup", prev, rescan, lambda out: print("[plan] dedup:", json.dumps(
                    dedup(p["src"], prev, out, w))))
            if "contam_min" in r:
                from .contam import scan as contam
                contam_dir = _cached_step(run, "contam", prev, rescan, lambda out: print("[plan] contam:", json.dumps(
                    {k: v for k, v in contam(p["src"], prev, p["eval_tasks"], out, w).items() if k != "top"})))
            try:
                rec = apply_round(run, prev, r["k"], r["name"], r["reason"], tmp, rules=r.get("rules", ()),
                                  groups=r.get("groups", ()), dedup=r.get("dedup", False), contam_dir=contam_dir,
                                  contam_min=r.get("contam_min"),
                                  contam_channels=tuple(r.get("contam_channels", ("model",))),
                                  ids_file=r.get("ids_file"), tasks_file=r.get("tasks_file"),
                                  resolved_only=r.get("resolved_only", False), judge=r.get("judge"),
                                  judge_select=r.get("judge_select"),
                                  verdicts=tuple(r.get("verdicts", ("reward_hack",))),
                                  drop_keep_false=r.get("drop_keep_false", False),
                                  drop_unjudged=r.get("drop_unjudged", False), flags=flags, quiet=True)
            except JudgmentsMissing as e:
                pending_judge = (r, e)
                break
            if r.get("note"):
                rec["note"] = r["note"]
            recs.append(rec)
            paths[r["k"]] = os.path.join(tmp, r["base"] + "_ids.txt")
        tmp_lines = {}
        if os.path.exists(os.path.join(tmp, "rounds.jsonl")):
            for line in open(os.path.join(tmp, "rounds.jsonl")):
                tmp_lines[json.loads(line)["round"]] = json.loads(line)
        status = _publish(cfg, path, recs, tmp, tmp_lines, check)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    _print_funnel(cfg, recs, status, check)
    if pending_judge:
        r, e = pending_judge
        within = ids_path(cfg, r["prev_k"])
        print(f"\n[plan] stopped at r{r['k']} {r['name']}: {e}. Run the judge, then this plan again:\n"
              f"  python -I -m process_traces judge --run {run} --judge {r['judge']} --select {r['judge_select']} "
              f"--within {within}{' --hints' if r.get('judge_hints') else ''} [--allow-external]")
        raise SystemExit(2)
    return recs


def _publish(cfg, plan_path, recs, tmp, tmp_lines, check) -> dict:
    filt = cfg["plan"]["filters"]
    existing = set(os.listdir(filt)) if os.path.isdir(filt) else set()
    status, bad = {}, []
    for rec in recs:
        base = cfg["_bases"][rec["round"]]
        new_ids = open(os.path.join(tmp, base + "_ids.txt")).read().split()
        clash = [f for f in existing if f.startswith(f"r{rec['round']}_") and f.endswith("_ids.txt")
                 and f != base + "_ids.txt"]
        if clash:
            status[rec["round"]] = "MISMATCH"
            bad.append(f"r{rec['round']}: the filters dir has {clash[0]} under this number")
        elif base + "_ids.txt" in existing:
            old = open(os.path.join(filt, base + "_ids.txt")).read().split()
            if old == new_ids:
                status[rec["round"]] = "verified"
            else:
                status[rec["round"]] = "MISMATCH"
                a, b = set(old), set(new_ids)
                bad.append(f"r{rec['round']} {base}: existing {len(old)} ids, recomputed {len(new_ids)} "
                           f"(only existing {len(a - b)}, only recomputed {len(b - a)}"
                           f"{', same set, other order' if a == b else ''})")
        else:
            status[rec["round"]] = "new"
    if bad:
        print("[plan] MISMATCH with the filters dir; nothing written:\n  " + "\n  ".join(bad))
        if not check:
            raise SystemExit(1)
        return status
    if check:
        return status
    os.makedirs(filt, exist_ok=True)
    import datetime
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(os.path.join(filt, "rounds.jsonl"), "a") as g:
        for rec in recs:
            if status[rec["round"]] != "new":
                continue
            base = cfg["_bases"][rec["round"]]
            for suf in ("_ids.txt", "_removed.jsonl"):
                shutil.copy(os.path.join(tmp, base + suf), os.path.join(filt, base + suf))
            line = dict(tmp_lines.get(rec["round"], {k: v for k, v in rec.items() if not k.startswith("_")}))
            if rec.get("note"):
                line["note"] = rec["note"]
            line["plan"] = os.path.abspath(plan_path)
            line["time"] = now
            g.write(json.dumps(line, ensure_ascii=False) + "\n")
    return status


def _print_funnel(cfg, recs, status, check):
    chain = set(cfg["_chain"])
    print(f"\n{'round':<34s} {'from':>5s} {'removed':>8s} {'left':>8s} {'tasks':>6s}  {'status':<9s} note")
    for rec in recs:
        k = rec["round"]
        frm = "" if rec["prev"] is None else "r" + rec["prev"].split("_", 1)[0][1:]
        mark = "" if k in chain else "(branch, not in the final chain) "
        print(f"{'r' + str(k) + ' ' + rec['name']:<34s} {frm:>5s} {rec['n_removed']:>8d} {rec['n_out']:>8d} "
              f"{rec['tasks_out']:>6d}  {status.get(k, ''):<9s} {mark}{rec.get('note', '')}")
    fk = cfg["_final_k"]
    done = {r["round"] for r in recs}
    if fk in done:
        n = next(r["n_out"] for r in recs if r["round"] == fk)
        print(f"final: r{fk} ({n} traces) -> {final_ids(cfg)}" + ("  [check: nothing written]" if check else ""))
