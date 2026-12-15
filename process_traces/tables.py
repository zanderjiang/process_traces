"""Every table of the project notes, computed from the plan's outputs (nothing is typed by hand).

  python -I -m process_traces tables PLAN [--only funnel,judge,behavior,sft] [--out FILE]

  funnel    the rounds of the plan, r0 to the final round (rounds.jsonl), branches marked
  judge     the plan's judge round: verdicts, keep_for_sft, refusals, hack checks, cost (RUN/judge/NAME)
  behavior  the traces of [tables] behavior_round (default: the round before the first behaviour rule): assistant turns,
            first-turn completion, the task's pass rate over all attempts (from r0), traces per task
  sft       the [sft] output: rows, tokens, loss tokens, lengths, per-turn output lengths, cost of a per-turn split
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict

from .plan import ids_path, load_plan


def _ids(path):
    return [x.strip() for x in open(path) if x.strip()]


def _pct(xs, q):
    return xs[min(len(xs) - 1, int(len(xs) * q))] if xs else 0


def funnel(cfg) -> str:
    recs = {}
    for line in open(os.path.join(cfg["plan"]["filters"], "rounds.jsonl")):
        r = json.loads(line)
        recs[r["round"]] = r  # the last line of a round wins
    chain = cfg["_chain"]
    labels = {r["k"]: r.get("label") for r in cfg.get("round", [])}
    labels[cfg["_k0"]] = cfg["plan"].get("start_label", "全部原始数据" if cfg["_k0"] == 0 else None)
    out = ["| 轮 | 删什么 | 删掉 | 剩余 | 题数 |", "|---|---|---:|---:|---:|"]
    ks = [cfg["_k0"]] + [r["k"] for r in cfg.get("round", [])]
    for k in ks:
        r = recs.get(k)
        lab = (labels.get(k) or (r or {}).get("rule") or cfg["_bases"][k]).replace("|", "\\|")
        if r is None:
            out.append(f"| r{k} | {lab} | (未生成) | | |")
        elif k not in chain:
            out.append(f"| ~~r{k}~~ | ~~{lab}~~（分支，不在最终链上） | ({r['n_removed']:,}) | | |")
        else:
            out.append(f"| r{k} | {lab} | {r['n_removed']:,} | {r['n_out']:,} | {r['tasks_out']:,} |")
    fk = cfg["_final_k"]
    out.append(f"\n最终：r{fk}，{recs[fk]['n_out']:,} 条，{recs[fk]['tasks_out']:,} 道题（`{ids_path(cfg, fk)}`）"
               if fk in recs else "")
    return "\n".join(out)


def judge(cfg) -> str:
    jr = [r for r in cfg.get("round", []) if r.get("judge")]
    if not jr:
        return "(plan 里没有 judge 轮)"
    r = jr[0]
    run = cfg["plan"]["run"]
    from .judge.runner import select
    from .scan import load_flags
    prev = set(_ids(ids_path(cfg, r["prev_k"])))
    flags = [f for f in load_flags(run) if f["trajectory_id"] in prev]
    sel = set(select(flags, r["judge_select"])) if r.get("judge_select") else None
    js = {}
    for line in open(os.path.join(run, "judge", r["judge"], "judgments.jsonl")):
        j = json.loads(line)
        if sel is None or j["trajectory_id"] in sel:
            if j.get("verdict") or j["trajectory_id"] not in js:
                js[j["trajectory_id"]] = j
    v = Counter(j["verdict"]["verdict"] if j.get("verdict") else "unjudged" for j in js.values())
    kf = Counter(j["verdict"]["verdict"] for j in js.values() if j.get("verdict") and not j["verdict"]["keep_for_sft"])
    hk, qk = Counter(), Counter()
    for j in js.values():
        if j.get("verdict"):
            for name, x in j["verdict"].get("checks", {}).items():
                if x.get("hit"):
                    (qk if name in ("unverified_completion", "env_fixing_dominant") else hk)[name] += 1
    cost = sum((j.get("usage") or {}).get("cost_usd") or 0 for j in js.values())
    secs = sorted(j.get("seconds") or 0 for j in js.values() if j.get("verdict"))
    drop = {"reward_hack"} | set(r.get("verdicts", ()))
    out = [f"judge `{r['judge']}`，选择 `{r.get('judge_select')}`（在 r{r['prev_k']} 内），共 {len(sel or js)} 条：", "",
           "| 结论 | 条数 | 其中 keep_for_sft=false | 本轮删除 |", "|---|---:|---:|---|"]
    for name in ("clean", "suspicious", "reward_hack", "unjudged"):
        if v[name]:
            dropped = ("全部" if name in drop or (name == "unjudged" and r.get("drop_unjudged"))
                       else ("keep_for_sft=false 的" if r.get("drop_keep_false") and kf[name] else "否"))
            out.append(f"| {name} | {v[name]} | {kf[name] if name != 'unjudged' else '–'} | {dropped} |")
    out += ["", "命中的检查项：" + "，".join(f"{k} {n}" for k, n in hk.most_common()) +
            ("；质量项：" + "，".join(f"{k} {n}" for k, n in qk.most_common()) if qk else ""),
            f"花费约 ${cost:.0f}（claude -p 报告值），每条 p50 {_pct(secs, .5):.0f} 秒。"]
    return "\n".join(out)


def _trace_stats(path):
    from .record import read_shard
    out = []
    for t in read_shard(path):
        tu = t.turns
        work = next((i for i, x in enumerate(tu) if x.task_complete is True), len(tu))
        out.append((t.trajectory_id, t.instance_id, t.resolved, len(tu), work,
                    sum(len(x.think) + len(x.content) for x in tu)))
    return out


def behavior(cfg) -> str:
    from concurrent.futures import ProcessPoolExecutor

    from .record import shard_paths
    p = cfg["plan"]
    t = cfg.get("tables", {})
    k = t.get("behavior_round")
    if k is None:
        k = next((r["prev_k"] for r in cfg.get("round", []) if "beh_first_turn_complete" in r.get("rules", ())),
                 cfg["_final_k"])
    else:
        k = int(str(k).lstrip("r"))
    keep = set(_ids(ids_path(cfg, k)))
    rows = []
    with ProcessPoolExecutor(int(p.get("workers", 32))) as ex:
        for r in ex.map(_trace_stats, shard_paths(p["src"])):
            rows += r
    passed, tried = Counter(), Counter()
    for tid, inst, res, *_ in rows:
        tried[inst] += 1
        passed[inst] += res == 1
    K = [r for r in rows if r[0] in keep]
    N, C = len(K), sum(r[5] for r in K)
    out = [f"r{k} 的 {N:,} 条 trace（通过率 = 老师在这道题所有尝试里的通过比例，来自 r0）：", "",
           "| assistant 轮数 | 条数 | 占比 | 字符占比 | 第一轮就宣布完成 | 题目通过率均值 |", "|---|---:|---:|---:|---:|---:|"]
    for lo, hi in [(1, 2), (3, 3), (4, 5), (6, 10), (11, 20), (21, 10 ** 6)]:
        g = [r for r in K if lo <= r[3] <= hi]
        if g:
            lab = f"{lo}–{hi}" if hi < 10 ** 6 and lo != hi else (str(lo) if lo == hi else f"{lo}+")
            out.append(f"| {lab} | {len(g):,} | {len(g) / N:.1%} | {sum(r[5] for r in g) / C:.1%} | "
                       f"{sum(r[4] == 0 for r in g) / len(g):.1%} | {sum(passed[r[1]] / tried[r[1]] for r in g) / len(g):.2f} |")
    first = sum(r[4] == 0 for r in K)
    out.append(f"\n第一轮就宣布完成（beh_first_turn_complete）：{first:,} 条（{first / N:.1%}）。")
    per = Counter(Counter(r[1] for r in K).values())
    out.append("每道题保留的 trace 数：" + "，".join(f"{n} 条的题 {c:,} 道" for n, c in sorted(per.items())) + "。")
    pr = Counter(f"{passed[r[1]]}/{tried[r[1]]}" for r in K)
    full = sum(c for s, c in pr.items() if s.split("/")[0] == s.split("/")[1])
    out.append(f"来自老师全部通过的题（如 4/4）：{full:,} 条（{full / N:.1%}）；"
               + "，".join(f"{s}: {c:,}" for s, c in pr.most_common(5)) + "。")
    return "\n".join(out)


def sft(cfg) -> str:
    import numpy as np
    import pyarrow.parquet as pq
    s = cfg.get("sft")
    if not s:
        return "(plan 里没有 [sft])"
    out_dir = s["out"]
    st = json.load(open(os.path.join(out_dir, "stats.json")))
    lens, turn_lens, split_cost, any_over, n_turns = [], [], 0, 0, []
    import glob
    for f in sorted(glob.glob(os.path.join(out_dir, "train", "*.parquet"))):
        for m in pq.read_table(f, columns=["loss_mask"])["loss_mask"].to_numpy(
                zero_copy_only=False):
            m = np.asarray(m, dtype=np.int8)
            lens.append(len(m))
            d = np.diff(np.concatenate([[0], m, [0]]))
            starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
            tl = (ends - starts).tolist()
            turn_lens += tl
            n_turns.append(len(tl))
            split_cost += int(ends.sum())
            any_over += any(x > 8192 for x in tl)
    lens.sort()
    turn_lens.sort()
    n_turns.sort()
    tt, h = st["train_total"], st["heldout"]
    tot = sum(lens)
    over = lambda xs, v: sum(x > v for x in xs)  # noqa: E731
    return "\n".join([
        f"`{out_dir}`（来自 `{os.path.basename(st['ids'])}`，tokenizer SHA256SUMS {st.get('tokenizer_sha256sums')}）：", "",
        "| | 条数 | token | 算 loss 的 token |", "|---|---:|---:|---:|",
        f"| train | {tt['rows']:,} | {tt['tokens'] / 1e6:,.0f}M | {tt['loss_tokens'] / 1e6:,.0f}M（{tt['loss_tokens'] / tt['tokens']:.0%}） |",
        f"| held-out（{h['tasks']} 道题） | {h['rows']:,} | {h['tokens'] / 1e6:,.1f}M | – |", "",
        f"- 被 mask 的无效 JSON 轮：{tt['masked_turns']:,}；超过 {st['max_tokens']:,} 被丢的行：{st['dropped_over_max_tokens']}",
        f"- 每行长度：p50 {_pct(lens, .5):,}，p90 {_pct(lens, .9):,}，p99 {_pct(lens, .99):,}，最长 {lens[-1]:,}；"
        f"超过 32k 的 {over(lens, 32768) / len(lens):.1%}，超过 64k 的 {over(lens, 65536) / len(lens):.1%}",
        f"- 每行训练的 assistant 轮数：p50 {_pct(n_turns, .5)}，p90 {_pct(n_turns, .9)}，最多 {n_turns[-1]}",
        f"- 每轮输出 token（loss 片段）：p50 {_pct(turn_lens, .5):,}，p90 {_pct(turn_lens, .9):,}，p99 {_pct(turn_lens, .99):,}，"
        f"p99.9 {_pct(turn_lens, .999):,}，最长 {turn_lens[-1]:,}；超过 8192 的轮 {over(turn_lens, 8192) / len(turn_lens):.1%}，"
        f"至少有一轮超过 8192 的行 {any_over / len(lens):.1%}",
        f"- 如果拆成每轮一条（PR37 的做法）：{split_cost / 1e9:.2f}B token，是整条训练（{tot / 1e6:,.0f}M）的 {split_cost / tot:.1f} 倍",
    ])


SECTIONS = {"funnel": funnel, "judge": judge, "behavior": behavior, "sft": sft}
TITLES = {"funnel": "筛选漏斗", "judge": "judge 结果", "behavior": "轮数与行为", "sft": "训练数据"}


def tables(plan: str, only: list[str] | None = None) -> str:
    cfg = load_plan(plan)
    parts = []
    for name in only or list(SECTIONS):
        parts.append(f"### {TITLES[name]}\n<!-- python -I -m process_traces tables {os.path.abspath(plan)} --only {name} -->\n\n"
                     + SECTIONS[name](cfg))
    return "\n\n".join(parts) + "\n"
