"""Checks of the renderer on real traces (the role of PR 42's check_render42.py, aimed at train/eval agreement).

Per trace:
  roundtrip    decode(input_ids) == the rendered text
  targets      the trained spans, decoded, are exactly "<reasoning>\n</think>\n<content><|im_end|>" of each unmasked
               assistant turn (or "<content><|im_end|>" without reasoning), in order; masked turns carry no loss
  history      every earlier turn's reasoning is in the context of later turns
  eval_prefix  for every assistant turn k: tokenizing the whole generation prompt at once (what vLLM does at eval)
               gives exactly the training row's tokens before target k
"""
from __future__ import annotations

import random

from .build import valid_action
from .render import Renderer, normalize


def check(src: str, ids_file: str, tokenizer_dir: str, n: int = 200, seed: int = 0) -> dict:
    import pyarrow.parquet as pq

    from ..record import shard_paths
    ids = [x.strip() for x in open(ids_file) if x.strip()]
    want = set(random.Random(seed).sample(ids, min(n, len(ids))))
    r = Renderer(tokenizer_dir)
    tok = r.tok
    ok = {"roundtrip": 0, "targets": 0, "history": 0, "eval_prefix": 0}
    done = turns = masked_total = 0
    bad = []
    for f in shard_paths(src):
        for row in pq.read_table(f, columns=["trajectory_id", "messages"]).to_pylist():
            if row["trajectory_id"] not in want:
                continue
            done += 1
            msgs = row["messages"]
            norm = normalize(msgs)
            asst = [m for m in norm if m["role"] == "assistant"]
            masked = {k for k, m in enumerate(asst) if not valid_action(m["content"])}
            masked_total += len(masked)
            segs = r.render_text(msgs, masked)
            ids_, mask = r.render(msgs, masked)
            text = "".join(s for s, _ in segs)
            res = {"roundtrip": tok.decode(ids_) == text}
            spans, cur = [], []
            for i, m in zip(ids_, mask):
                if m:
                    cur.append(i)
                elif cur:
                    spans.append(cur)
                    cur = []
            if cur:
                spans.append(cur)
            want_t = [(f"{m['reasoning_content']}\n</think>\n{m['content']}<|im_end|>" if m["reasoning_content"]
                       else f"{m['content']}<|im_end|>") for k, m in enumerate(asst) if k not in masked]
            res["targets"] = [tok.decode(s) for s in spans] == want_t
            res["history"] = all(m["reasoning_content"][:200] in text for m in asst[:-1] if m["reasoning_content"])
            good, pos, starts = True, 0, []
            for s, _ in segs:
                pos += len(tok(s, add_special_tokens=False)["input_ids"])
                starts.append(pos)
            k = 0
            for i, m in enumerate(norm):
                if m["role"] != "assistant":
                    continue
                prompt = r._t(norm[:i], gen=True, thinking=bool(m["reasoning_content"]))
                whole = tok(prompt, add_special_tokens=False)["input_ids"]
                if ids_[:len(whole)] != whole or starts[2 * k] != len(whole):
                    good = False
                k += 1
            res["eval_prefix"] = good
            turns += len(asst)
            for key, v in res.items():
                ok[key] += v
            if not all(res.values()) and len(bad) < 5:
                bad.append((row["trajectory_id"], [k_ for k_, v in res.items() if not v]))
    return {"traces": done, "assistant_turns": turns, "masked_turns": masked_total, "passed": ok, "failures": bad,
            "all_passed": all(v == done for v in ok.values())}
