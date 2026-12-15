"""process_traces: flag SFT traces with cheap rules, judge the suspicious ones, and turn decisions into ID-list rounds.

  scan    run every rule over traces (CPU, local)                 -> RUN/flags.jsonl, summary.json
  report  per-rule hit counts of a scan
  sample  hits of one rule with context, for reading by hand      -> RUN/samples/RULE.md
  render  what a judge would see for one trace
  judge   run a judge (any backend in judges.toml) on a selection -> RUN/judge/NAME/judgments.jsonl
  contam  full-text scan of traces for eval-task text            -> OUT/contam_summary.json, contam_pairs.jsonl
  dedup   identical traces, identical / near-duplicate tasks      -> OUT/dedup_removed.jsonl, task_groups.jsonl
  plan    one TOML file: scan, then every round from r0 to the final one (existing rounds are verified, new ones written)
  drop    make one filter round by hand from rule hits and/or judge verdicts -> r<k>_<name>_ids.txt (+ rounds.jsonl)
  sft     tokenizer | build | check: the student tokenizer dir, the pretokenized SFT rows of the plan's final round,
          and the renderer checks (needs the `sft` extra)
  tables  every table of the project notes, from the plan's outputs
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cmd_scan(a):
    from .scan import scan
    s = scan(a.src, a.out, a.ids, a.rules.split(",") if a.rules else None, a.workers, a.tokenizer, a.max_tokens)
    _print_summary(s)


def _print_summary(s):
    print(f"traces {s['n_traces']}  flagged {s['n_flagged']} ({s['n_flagged'] / max(s['n_traces'], 1):.1%})")
    print(f"{'rule':38s} {'status':12s} {'hits':>7s} {'share':>7s} {'solo':>6s}")
    for k, v in s["rules"].items():
        print(f"{k:38s} {v['status']:12s} {v['hits']:7d} {v['share']:7.2%} {v['solo']:6d}")
    if s.get("never_fired"):
        print("never fired:", ", ".join(s["never_fired"]))


def cmd_report(a):
    _print_summary(json.load(open(os.path.join(a.run, "summary.json"))))


def cmd_sample(a):
    from .judge.view import render
    from .record import read_shard, shard_paths
    from .scan import load_flags
    meta = json.load(open(os.path.join(a.run, "meta.json")))
    rows = [r for r in load_flags(a.run) if any(x["rule"] == a.rule or x.get("source") == a.rule for x in r["findings"])]
    pick = random.Random(a.seed).sample(rows, min(a.n, len(rows)))
    ids = {r["trajectory_id"] for r in pick}
    traces = {}
    if a.context:
        for p in shard_paths(meta["src"]):
            for t in read_shard(p, ids):
                traces[t.trajectory_id] = t
    os.makedirs(os.path.join(a.run, "samples"), exist_ok=True)
    path = os.path.join(a.run, "samples", f"{a.rule}.md")
    with open(path, "w") as f:
        f.write(f"# {a.rule}: {len(pick)} of {len(rows)} hits (seed {a.seed})\n\n"
                "Label each: TP (the rule is right) / FP, plus a note.\n\n")
        for r in pick:
            for x in r["findings"]:
                if x["rule"] != a.rule and x.get("source") != a.rule:
                    continue
                f.write(f"## {r['trajectory_id']}  ({r['n_turns']} turns)\n\n- rule `{x['rule']}` value {x['value']}"
                        f" threshold {x['threshold']} turn {x['turn']}\n- evidence: `{x['evidence']}`\n- label: \n\n")
                t = traces.get(r["trajectory_id"])
                if t and x["turn"] is not None:
                    lo, hi = max(0, x["turn"] - 1), x["turn"] + 1
                    from copy import copy
                    tt = copy(t)
                    tt._turns = t.turns[lo:hi + 1]
                    f.write("```\n" + render(tt, "compact", out_lines=8, out_chars=1500) + "\n```\n\n")
    print(f"{len(pick)} of {len(rows)} hits -> {path}")


def cmd_render(a):
    from .judge.view import render, task_text
    from .record import read_shard, shard_paths
    for p in shard_paths(a.src):
        for t in read_shard(p, {a.id}):
            print("# TASK\n\n" + task_text(t) + "\n\n# TRAJECTORY\n\n" + render(t, a.view))
            return
    sys.exit(f"{a.id} not found under {a.src}")


def cmd_judge(a):
    from .judge.runner import run
    run(a.run, a.judge, a.judges, a.select, a.audit_frac, a.limit, a.seed, a.view, a.rubric, a.hints,
        a.allow_external, a.concurrency, a.dry_run, a.within)


def cmd_contam(a):
    from .contam import scan
    s = scan(a.src, a.ids, a.eval_tasks, a.out, a.workers, a.top)
    print(json.dumps({k: v for k, v in s.items() if k != "top"}, indent=1))
    for p in s["top"][:a.show]:
        print(f"{p['containment']:.3f} {p['n']:4d}/{p['of']:<5d} {p['kind']:5s} {p['channel']:5s} {p['eval_task']:32s} "
              f"{p['trajectory_id']} | {p['examples'][0][:90]}")


def cmd_drop(a):
    from .rounds import apply_round
    rec = apply_round(a.run, a.prev, a.k, a.name, a.reason, a.filters,
                      rules=a.rules.split(",") if a.rules else (), groups=a.groups.split(",") if a.groups else (),
                      dedup=a.dedup, contam_min=a.contam_min, ids_file=a.ids_file, judge=a.judge,
                      verdicts=tuple(a.verdicts.split(",")), drop_keep_false=a.drop_keep_false, dry_run=a.dry_run)
    if "provisional" in rec["rule_status"]:
        print("note: provisional rules were used; read `process_traces sample` output for them before trusting this round")


def cmd_dedup(a):
    from .dedup import dedup
    print(json.dumps(dedup(a.src, a.ids, a.out, a.workers, a.jaccard), indent=1))


def cmd_plan(a):
    from .plan import run_plan
    run_plan(a.plan, a.dry_run, a.rescan, a.check)


def cmd_sft(a):
    from .plan import final_ids, load_plan
    cfg = load_plan(a.plan)
    s, p = cfg["sft"], cfg["plan"]
    if a.what == "tokenizer":
        from .sft.tokenizer import build
        print(json.dumps(build(s["tokenizer_dir"], a.local_base, a.local_g42), indent=1))
        return
    from .sft.tokenizer import verify
    verify(s["tokenizer_dir"])
    if a.what == "build":
        from .sft.build import build
        out = a.out or s["out"]
        st = build(p["src"], final_ids(cfg), s["tokenizer_dir"], out, int(s.get("max_tokens", 131072)),
                   int(s.get("heldout_pct", 1)), bool(s.get("mask_invalid_json", True)),
                   int(s.get("workers", p.get("workers", 32))), a.limit,
                   extra={"plan": os.path.abspath(a.plan), "final_round": cfg["_bases"][cfg["_final_k"]]})
        print(json.dumps({k: v for k, v in st.items() if k != "files"}, indent=1))
    else:
        from .sft.check import check
        res = check(p["src"], final_ids(cfg), s["tokenizer_dir"], a.n or int(s.get("check_n", 200)), a.seed)
        print(json.dumps(res, indent=1))
        if not res["all_passed"]:
            sys.exit(1)


def cmd_tables(a):
    from .tables import tables
    text = tables(a.plan, a.only.split(",") if a.only else None)
    if a.into:
        begin, end = "<!-- BEGIN process_traces tables -->", "<!-- END process_traces tables -->"
        doc = open(a.into).read()
        if doc.count(begin) != 1 or doc.count(end) != 1:
            sys.exit(f"{a.into} needs exactly one {begin} ... {end} block")
        head, rest = doc.split(begin)
        open(a.into, "w").write(head + begin + "\n" + text + rest[rest.index(end):])
        print(f"-> {a.into} (between the process_traces tables markers)")
    elif a.out:
        open(a.out, "w").write(text)
        print(f"-> {a.out}")
    else:
        print(text)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="process_traces", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("scan")
    p.add_argument("--src", required=True, help="dir of parquet/jsonl shards, a glob, or a file")
    p.add_argument("--ids", help="only these trajectory_ids (one per line), e.g. a filter round's ids.txt")
    p.add_argument("--out", required=True, help="run directory")
    p.add_argument("--rules", help="comma list of rule names or groups (default: all)")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--tokenizer", help="student tokenizer.json, for token counts and len_over_context")
    p.add_argument("--max-tokens", type=int, default=131072)
    p.set_defaults(fn=cmd_scan)

    p = sp.add_parser("report"); p.add_argument("--run", required=True); p.set_defaults(fn=cmd_report)

    p = sp.add_parser("sample")
    p.add_argument("--run", required=True); p.add_argument("--rule", required=True)
    p.add_argument("--n", type=int, default=20); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--context", action="store_true", help="include the offending turns (reads the source shards)")
    p.set_defaults(fn=cmd_sample)

    p = sp.add_parser("render")
    p.add_argument("--src", required=True); p.add_argument("--id", required=True)
    p.add_argument("--view", default="compact", choices=["compact", "think", "full"])
    p.set_defaults(fn=cmd_render)

    p = sp.add_parser("judge")
    p.add_argument("--run", required=True)
    p.add_argument("--judge", required=True, help="a [judges.NAME] table in --judges")
    p.add_argument("--judges", default=os.path.join(HERE, "configs", "judges.toml"))
    p.add_argument("--select", default="flagged:env",
                   help="all | flagged[:GROUPS] | rule:A,B | ids:FILE (default flagged:env)")
    p.add_argument("--within", help="only traces in this ids.txt (e.g. the latest filter round)")
    p.add_argument("--audit-frac", type=float, default=0.0, help="add this share of the unselected, at random")
    p.add_argument("--limit", type=int, help="at most this many (random, seeded)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--view", default="compact", choices=["compact", "think", "full"])
    p.add_argument("--rubric", default="reward_hacking", help="name under judge/rubrics/ or a path")
    p.add_argument("--hints", action="store_true", help="show the judge the rule hits (off: avoids anchoring)")
    p.add_argument("--allow-external", action="store_true", help="permit a judge that sends traces off-site")
    p.add_argument("--concurrency", type=int)
    p.add_argument("--dry-run", action="store_true", help="build requests and estimate tokens; call nothing")
    p.set_defaults(fn=cmd_judge)

    p = sp.add_parser("contam", help="full-text scan of traces for eval-task text (instruction, solution, tests)")
    p.add_argument("--src", required=True); p.add_argument("--ids")
    p.add_argument("--eval-tasks", required=True, help="Harbor tasks dir: <name>/instruction.md, solution/, tests/")
    p.add_argument("--out", required=True); p.add_argument("--workers", type=int, default=32)
    p.add_argument("--top", type=int, default=40); p.add_argument("--show", type=int, default=25)
    p.set_defaults(fn=cmd_contam)

    p = sp.add_parser("drop")
    p.add_argument("--run", required=True); p.add_argument("--prev", required=True, help="previous round ids.txt")
    p.add_argument("--k", type=int, required=True); p.add_argument("--name", required=True)
    p.add_argument("--reason", required=True, help="human-readable rule text for rounds.jsonl")
    p.add_argument("--rules", help="drop traces with any of these rule hits (finding or registered rule names)")
    p.add_argument("--groups", help="drop traces with any hit in these rule groups")
    p.add_argument("--dedup", action="store_true", help="drop the run's identical-trace duplicates (RUN/dedup)")
    p.add_argument("--contam-min", type=float, help="drop traces with a contamination pair >= this (RUN/contam)")
    p.add_argument("--ids-file", help="drop the trajectory ids listed in this file (txt or jsonl)")
    p.add_argument("--judge", help="also use this judge's verdicts")
    p.add_argument("--verdicts", default="reward_hack", help="judge verdicts that drop (comma list)")
    p.add_argument("--drop-keep-false", action="store_true", help="also drop when the judge says keep_for_sft=false")
    p.add_argument("--filters", default=os.path.join(HERE, "..", "tbench-gen", "review", "filters"))
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_drop)

    p = sp.add_parser("dedup", help="identical traces, identical and near-duplicate tasks")
    p.add_argument("--src", required=True); p.add_argument("--ids"); p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=32); p.add_argument("--jaccard", type=float, default=0.5)
    p.set_defaults(fn=cmd_dedup)

    p = sp.add_parser("plan", help="run a TOML plan: scan, dedup, contam, then the drop rounds in order")
    p.add_argument("plan"); p.add_argument("--dry-run", action="store_true", help="same as --check")
    p.add_argument("--check", action="store_true", help="recompute every round and compare with the filters dir; write nothing")
    p.add_argument("--rescan", action="store_true", help="recompute scan/dedup/contam even if present")
    p.set_defaults(fn=cmd_plan)

    p = sp.add_parser("sft", help="the student tokenizer dir, the SFT parquet of the plan's final round, render checks")
    p.add_argument("what", choices=["tokenizer", "build", "check"]); p.add_argument("plan")
    p.add_argument("--limit", type=int, help="build: only the first N ids (a quick look)")
    p.add_argument("--out", help="build: output dir (default: [sft] out)")
    p.add_argument("--n", type=int, help="check: traces to check (default: [sft] check_n or 200)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--local-base", help="tokenizer: local copies of the pinned granite-4.1-3b-base files")
    p.add_argument("--local-g42", help="tokenizer: local copies of the pinned granite-4.2-3b files")
    p.set_defaults(fn=cmd_sft)

    p = sp.add_parser("tables", help="every table of the project notes, from the plan's outputs")
    p.add_argument("plan"); p.add_argument("--only", help="comma list: funnel,judge,behavior,sft")
    p.add_argument("--out", help="write the markdown here")
    p.add_argument("--into", help="replace the block between <!-- BEGIN/END process_traces tables --> in this file")
    p.set_defaults(fn=cmd_tables)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
