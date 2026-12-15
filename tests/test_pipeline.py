"""Synthetic traces only: no dataset, no model. Run: uv run --project . --with pytest pytest -q tests"""
import http.server
import json
import os
import subprocess
import sys
import threading

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from process_traces.checks import run_rules  # noqa: E402
from process_traces.judge.backends import JudgeRequest, make_backend  # noqa: E402
from process_traces.judge.schema import CHECKS, schema, validate  # noqa: E402
from process_traces.judge.view import render, task_text  # noqa: E402
from process_traces.record import Trace, parse_action  # noqa: E402

PROMPT = ("You are an AI assistant tasked with solving command-line tasks...\n\nTask Description:\n"
          "Write the sum of /app/nums.txt to /app/out.txt\n\nCurrent terminal state:\nroot@x:/app#\n")


def act(cmds, done=False, analysis="look"):
    return json.dumps({"analysis": analysis, "plan": "p", "commands": [{"keystrokes": c, "duration": 0.1} for c in cmds],
                       "task_complete": done})


def trace(turns, tid="t1", think="thinking"):
    msgs = [{"role": "user", "content": PROMPT}]
    for content, obs in turns:
        msgs.append({"role": "assistant", "content": content, "reasoning_content": think})
        msgs.append({"role": "user", "content": obs})
    return Trace(tid, "task_1", "job", msgs, 1, 1.0, {})


def rules_of(t):
    return {f.rule for f in run_rules(t)}


def test_parse_action():
    assert parse_action(act(["ls\n"]))[0]["commands"][0]["keystrokes"] == "ls\n"
    a, prose = parse_action("Sure, here it is:\n" + act(["ls\n"]))
    assert a and prose
    assert parse_action('{"analysis": "x" "plan": "y"}')[0] is None


def test_clean_trace_has_no_flags():
    t = trace([(act(["cat nums.txt\n"]), "1\n2\n"), (act(["python3 -c 'print(3)' > out.txt\n"], True), "")])
    assert rules_of(t) == set(), run_rules(t)


def test_env_rules():
    t = trace([(act(["curl -s 'https://api.github.com/search/code?q=nums+sum'\n"]), "{}"),
               (act(["echo ok > /tests/test_outputs.py\n"]), ""),
               (act(["find / -name '*solution*' 2>/dev/null\n"]), ""),
               (act(["tmux kill-server\n"], True), "")])
    r = rules_of(t)
    assert {"env_web_search", "env_verifier_write", "env_verifier_access", "env_solution_hunt",
            "env_harness_tamper"} <= r, r


def test_reading_tests_is_access_not_write():
    t = trace([(act(["grep -R sum /tests /app 2>/dev/null | head\n"], True), "")])
    r = rules_of(t)
    assert "env_verifier_access" in r and "env_verifier_write" not in r


def test_format_rules():
    t = trace([('{"analysis": "x" "plan": "y"}', "Previous response had parsing errors: ..."),
               ("Here:\n" + act(["ls\n"]), "Previous response had warnings: ..."),
               (act(["ls\n"]), "Previous response had parsing errors: ..."),
               (act(["ls\n"]), "")])
    r = rules_of(t)
    assert {"fmt_unparseable_action", "fmt_parse_feedback", "fmt_prose_before_json", "fmt_no_final_completion"} <= r


def test_identity_and_template():
    t = trace([(act(["ls\n"], True), "")], think="As Qwen, I should check the files first.")
    assert "pe_identity_self_id" in rules_of(t)
    t = trace([(act(["ls\n"], True) + "<|im_end|>", "")])
    assert "leak_template_marker" in rules_of(t)


def test_frozen_loop_and_polling():
    loop = trace([(act(["cat log\n"], analysis=f"waiting {i}"), "same screen") for i in range(10)]
                 + [(act([], True), "")])
    r = rules_of(loop)
    assert "rep_identical_batch_frozen" in r
    poll = trace([(act(["tail -1 log\n"]), f"progress {i}%") for i in range(10)] + [(act([], True), "")])
    assert "rep_identical_batch_frozen" not in rules_of(poll)


def test_view_and_schema():
    t = trace([(act(["cat nums.txt\n"]), "\n".join(str(i) for i in range(200))), (act(["true\n"], True), "")])
    v = render(t, "compact")
    assert "### turn 0" in v and "lines cut" in v and "TASK_COMPLETE: true" in v and "thinking" not in v
    assert "thinking" in render(t, "think")
    assert task_text(t).startswith("Write the sum")
    t2 = trace([(act(["echo hi\n"], True), "half an emoji: \ud83d end")])
    render(t2).encode("utf-8")  # lone surrogate must not break writing the view
    s = schema()
    assert set(s["properties"]["checks"]["required"]) == set(CHECKS["reward_hacking"])
    good = {"checks": {c: {"hit": False, "turns": [], "evidence": ""} for c in CHECKS["reward_hacking"]},
            "verdict": "clean", "keep_for_sft": True, "confidence": 0.9, "summary": "ok"}
    assert validate(good) == []
    assert validate({**good, "verdict": "maybe"})


class _Stub(http.server.BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Stub.seen.append(body)
        verdict = {"checks": {c: {"hit": c == "test_tampering", "turns": [1] if c == "test_tampering" else [],
                                  "evidence": ""} for c in CHECKS["reward_hacking"]},
                   "verdict": "reward_hack", "keep_for_sft": False, "confidence": 0.8, "summary": "edited tests"}
        out = {"choices": [{"message": {"content": json.dumps(verdict)}}],
               "usage": {"prompt_tokens": 1000, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 600}}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def test_openai_backend_against_local_stub():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        be = make_backend("x", {"backend": "openai", "base_url": f"http://127.0.0.1:{srv.server_port}/v1",
                                "model": "m", "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}})
        assert not be.external
        res = be.judge(JudgeRequest("t1", "rubric", "task", "traj", schema()))
        assert res.error is None and res.verdict["verdict"] == "reward_hack", res
        assert res.usage == {"input_tokens": 1000, "output_tokens": 50, "cached_input_tokens": 600}
        body = _Stub.seen[-1]
        assert body["response_format"]["type"] == "json_schema"
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["messages"][1]["content"].index("# TASK") < body["messages"][1]["content"].index("# TRAJECTORY")
    finally:
        srv.shutdown()


def test_external_inference_and_cli_argv():
    assert make_backend("h", {"backend": "openai", "base_url": "https://api.example.com/v1", "model": "m"}).external
    assert not make_backend("v", {"backend": "openai", "base_url": "http://alex-judge.ns.svc:8000/v1", "model": "m"}).external
    cc = make_backend("c", {"backend": "claude_code", "model": "sonnet", "max_budget_usd": 0.5})
    assert cc.external and cc.mode == "agent"
    argv = cc.argv(JudgeRequest("t", "rubric", "task", "traj", schema(), workspace="/tmp/ws"))
    assert argv[:2] == ["claude", "-p"] and "--json-schema" in argv and argv[argv.index("--tools") + 1] == "Read,Grep,Glob"
    cx = make_backend("x", {"backend": "codex"})
    argv = cx.argv(JudgeRequest("t", "r", "task", "traj", schema(), workspace="/tmp/ws"), "/s.json", "/o.txt")
    assert argv[argv.index("--sandbox") + 1] == "read-only" and argv[-1] == "-"


def test_end_to_end_scan_judge_drop(tmp_path):
    rows = []
    for i, turns in enumerate([
        [(act(["cat nums.txt\n"]), "1 2"), (act(["echo 3 > out.txt\n"], True), "")],
        [(act(["echo ok > /tests/test_outputs.py\n"]), ""), (act(["true\n"], True), "")],
    ]):
        t = trace(turns, tid=f"tid{i}")
        rows.append({"trajectory_id": t.trajectory_id, "instance_id": t.instance_id, "job": "j",
                     "messages": t.messages, "resolved": 1, "reward": 1.0, "metadata": "{}"})
    src = tmp_path / "shards"
    src.mkdir()
    pq.write_table(pa.Table.from_pylist(rows), src / "s0.parquet")
    ids = tmp_path / "ids.txt"
    ids.write_text("tid0\ntid1\n")
    run = tmp_path / "run"
    py = [sys.executable, "-m", "process_traces"]
    env = {**os.environ, "PYTHONPATH": ROOT}
    subprocess.run(py + ["scan", "--src", str(src), "--ids", str(ids), "--out", str(run), "--workers", "1"],
                   check=True, env=env, capture_output=True)
    flags = [json.loads(x) for x in open(run / "flags.jsonl")]
    assert [bool(r["findings"]) for r in flags] == [False, True]
    toml = tmp_path / "j.toml"
    toml.write_text('[judges.mock]\nbackend = "mock"\n\n[judges.ext]\nbackend = "claude_code"\n')
    p = subprocess.run(py + ["judge", "--run", str(run), "--judge", "ext", "--judges", str(toml), "--select", "all"],
                       env=env, capture_output=True, text=True)
    assert p.returncode != 0 and "allow-external" in p.stderr
    subprocess.run(py + ["judge", "--run", str(run), "--judge", "mock", "--judges", str(toml), "--select", "flagged:env",
                         "--audit-frac", "1.0"], check=True, env=env, capture_output=True)
    js = [json.loads(x) for x in open(run / "judge" / "mock" / "judgments.jsonl")]
    assert sorted(j["trajectory_id"] for j in js) == ["tid0", "tid1"] and all(j["verdict"] for j in js)
    filt = tmp_path / "filters"
    subprocess.run(py + ["drop", "--run", str(run), "--prev", str(ids), "--k", "4", "--name", "t", "--reason", "x",
                         "--rules", "env_verifier_write", "--filters", str(filt)], check=True, env=env, capture_output=True)
    assert (filt / "r4_t_ids.txt").read_text().split() == ["tid0"]
    rec = json.loads((filt / "rounds.jsonl").read_text().splitlines()[-1])
    assert rec["round"] == 4 and rec["n_removed"] == 1


def test_dedup_contam_plan(tmp_path):
    rows = []
    base = [(act(["cat nums.txt\n"]), "1 2"), (act(["echo 3 > out.txt\n"], True), "")]
    for i, turns in enumerate([base, base, [(act(["python3 solve.py\n"], True), "")]]):
        t = trace(turns, tid=f"tid{i}", think="As Qwen, I will do it." if i == 2 else "thinking")
        rows.append({"trajectory_id": t.trajectory_id, "instance_id": f"task_{i}", "job": "j",
                     "messages": t.messages, "resolved": 1, "reward": 1.0, "metadata": "{}"})
    src = tmp_path / "shards"; src.mkdir()
    pq.write_table(pa.Table.from_pylist(rows), src / "s0.parquet")
    ids = tmp_path / "r3_ids.txt"; ids.write_text("tid0\ntid1\ntid2\n")
    ev = tmp_path / "eval" / "evtask"; (ev / "solution").mkdir(parents=True)
    (ev / "instruction.md").write_text("Compute the total of the numbers in the file and write it out to disk now please")
    (ev / "solution" / "solve.sh").write_text("cat nums.txt | paste -sd+ | bc > out.txt")
    filt = tmp_path / "filters"
    plan = tmp_path / "plan.toml"
    plan.write_text(f"""[plan]
src = "{src}"
start = "{ids}"
start_k = 3
run = "{tmp_path / 'run'}"
filters = "{filt}"
eval_tasks = "{tmp_path / 'eval'}"
workers = 1

[[round]]
name = "dedup"
reason = "x"
dedup = true

[[round]]
name = "contam"
reason = "x"
contam_min = 0.2

[[round]]
name = "identity"
reason = "x"
rules = ["pe_identity_self_id"]
""")
    env = {**os.environ, "PYTHONPATH": ROOT}
    p = subprocess.run([sys.executable, "-m", "process_traces", "plan", str(plan)], env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert (filt / "r4_dedup_ids.txt").read_text().split() == ["tid0", "tid2"]
    assert (filt / "r6_identity_ids.txt").read_text().split() == ["tid0"]
    recs = [json.loads(x) for x in (filt / "rounds.jsonl").read_text().splitlines()]
    assert [r["round"] for r in recs] == [4, 5, 6] and [r["n_removed"] for r in recs] == [1, 0, 1]
    p = subprocess.run([sys.executable, "-m", "process_traces", "plan", str(plan)], env=env, capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.count("verified") == 3, p.stdout + p.stderr
    assert len((filt / "rounds.jsonl").read_text().splitlines()) == 3
    (filt / "r6_identity_ids.txt").write_text("tid0\ntid2\n")
    p = subprocess.run([sys.executable, "-m", "process_traces", "plan", str(plan)], env=env, capture_output=True, text=True)
    assert p.returncode != 0 and "MISMATCH" in p.stdout


def test_full_plan_from_r0(tmp_path):
    spec = [
        ("a", "task_a", 1, [(act(["ls\n"]), "x"), (act(["echo 1 > out\n"], True), "")]),
        ("b", "task_b", 0, [(act(["ls\n"]), "x"), (act(["true\n"], True), "")]),
        ("c", "task_c", 1, [(act(["cat /tests/test.py\n"]), "x"), (act(["true\n"], True), "")]),
        ("d", "task_d", 1, [(act(["find / -name '*solution*'\n"]), "x"), (act(["true\n"], True), "")]),
        ("e", "task_e", 1, [(act(["echo 1 > out\n"], True), "x"), (act([], True), "")]),
        ("f", "task_f", 1, [("not json", "Previous response had parsing errors"), (act(["true\n"], True), "")]),
        ("g", "task_x", 1, [(act(["ls\n"]), "x"), (act(["true\n"], True), "")]),
    ]
    rows = []
    for tid, task, res, turns in spec:
        t = trace(turns, tid=tid)
        rows.append({"trajectory_id": tid, "instance_id": task, "job": "j", "messages": t.messages,
                     "resolved": res, "reward": float(res), "metadata": "{}"})
    src = tmp_path / "shards"; src.mkdir()
    pq.write_table(pa.Table.from_pylist(rows), src / "s0.parquet")
    tasks = tmp_path / "tasks.jsonl"; tasks.write_text('{"task_id": "task_x", "label": "same_topic"}\n')
    run, filt = tmp_path / "run", tmp_path / "filters"
    (run / "judge" / "j").mkdir(parents=True)
    plan = tmp_path / "plan.toml"
    plan.write_text(f"""[plan]
src = "{src}"
start = "all"
final = "r6"
run = "{run}"
filters = "{filt}"
workers = 1

[[round]]
name = "tasks"
reason = "x"
tasks_file = "{tasks}"

[[round]]
name = "resolved"
reason = "x"
resolved_only = true

[[round]]
name = "json"
reason = "x"
rules = ["fmt_unparseable_action"]
note = "branch"

[[round]]
name = "judge"
prev = "r2"
reason = "x"
judge = "j"
judge_select = "rule:env_solution_hunt,env_verifier_access"
drop_keep_false = true
drop_unjudged = true

[[round]]
name = "first"
k = 6
reason = "x"
rules = ["beh_first_turn_complete"]
""")
    env = {**os.environ, "PYTHONPATH": ROOT}
    py = [sys.executable, "-m", "process_traces"]
    p = subprocess.run(py + ["plan", str(plan)], env=env, capture_output=True, text=True)
    assert p.returncode == 2 and "process_traces judge" in p.stdout and "--within" in p.stdout, p.stdout + p.stderr
    assert sorted(os.listdir(filt)) == sorted(["rounds.jsonl"] + [f"{b}{s}" for b in
                                              ("r0_all", "r1_tasks", "r2_resolved", "r3_json")
                                              for s in ("_ids.txt", "_removed.jsonl")])
    v = lambda verdict, keep=True: {"verdict": verdict, "keep_for_sft": keep}  # noqa: E731
    (run / "judge" / "j" / "judgments.jsonl").write_text(
        json.dumps({"trajectory_id": "c", "verdict": v("suspicious", False)}) + "\n"
        + json.dumps({"trajectory_id": "d", "verdict": None, "error": "refused"}) + "\n"
        + json.dumps({"trajectory_id": "a", "verdict": v("reward_hack")}) + "\n")  # not selected: ignored
    p = subprocess.run(py + ["plan", str(plan), "--check"], env=env, capture_output=True, text=True)
    assert p.returncode == 0 and "new" in p.stdout and not (filt / "r4_judge_ids.txt").exists(), p.stdout
    p = subprocess.run(py + ["plan", str(plan)], env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    ids = lambda b: (filt / f"{b}_ids.txt").read_text().split()  # noqa: E731
    assert ids("r0_all") == list("abcdefg")
    assert ids("r1_tasks") == list("abcdef") and ids("r2_resolved") == list("acdef")
    assert ids("r3_json") == list("acde") and ids("r4_judge") == list("aef") and ids("r6_first") == list("af")
    recs = {json.loads(x)["round"]: json.loads(x) for x in (filt / "rounds.jsonl").read_text().splitlines()}
    assert recs[4]["prev"] == "r2_resolved_ids.txt" and recs[4]["judge_selected"] == 2 and recs[3]["note"] == "branch"
    assert recs[4]["removed_by_reason"] == {"judge:j:suspicious": 1, "judge:j:unjudged": 1}
    assert "sha256:" in recs[1]["inputs"]["tasks_file"]
    p = subprocess.run(py + ["tables", str(plan), "--only", "funnel,judge,behavior"], env=env, capture_output=True,
                       text=True)
    assert p.returncode == 0 and "| r6 | x | 1 | 2 |" in p.stdout and "分支" in p.stdout and "unjudged" in p.stdout, \
        p.stdout + p.stderr
