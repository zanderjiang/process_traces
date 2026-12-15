"""Pretokenized SFT rows from a plan's final round, adapted from trainstation-project/torchtitan PR 42
scripts/granite_sft_tt/build_render42.py (same output format: uuid, input_ids int32, loss_mask int8, zstd parquet).

  * one row per trajectory, every assistant turn trained (render.py)
  * assistant turns whose content is not a valid Terminus JSON action stay in context with loss 0 (mask_invalid_json)
  * rows longer than max_tokens are dropped, never truncated (PR 36's loader would cut them silently)
  * held-out: tasks with crc32(instance_id) % 100 < heldout_pct go to heldout.parquet; no task is in both splits
  * output, in the layout of PR 36's pretokenized loader (<dir>/<split>/*.parquet):
    train/train-NNNNN.parquet (one per source shard with rows), heldout/heldout.parquet, manifest.jsonl
    (uuid, instance_id, split, n_tokens, n_loss_tokens, masked_turns), stats.json (with the inputs' hashes)
"""
from __future__ import annotations

import json
import os
import zlib
from multiprocessing import Pool

_r = None


def valid_action(content: str) -> bool:
    """Terminus-2 accepts a JSON object, possibly with text around it (that gets a warning, not an error)."""
    s = (content or "").strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return False
    try:
        return isinstance(json.loads(s[i:j + 1]), dict)
    except ValueError:
        return False


def _init(tokenizer_dir):
    global _r
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from .render import Renderer
    _r = Renderer(tokenizer_dir)


def _one(args):
    tid, inst, messages, mask_invalid = args
    turns = [m for m in messages if m["role"] == "assistant"]
    masked = [k for k, m in enumerate(turns) if mask_invalid and not valid_action(m.get("content"))]
    ids, mask = _r.render(messages, set(masked))
    return tid, inst, ids, mask, masked


def _write(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    tab = pa.table({"uuid": pa.array([r[0] for r in rows], type=pa.string()),
                    "input_ids": pa.array([r[2] for r in rows], type=pa.list_(pa.int32())),
                    "loss_mask": pa.array([r[3] for r in rows], type=pa.list_(pa.int8()))})
    pq.write_table(tab, path + ".tmp", compression="zstd")
    os.replace(path + ".tmp", path)


def build(src: str, ids_file: str, tokenizer_dir: str, out: str, max_tokens: int = 131072, heldout_pct: int = 1,
          mask_invalid_json: bool = True, workers: int = 32, limit: int | None = None, extra: dict | None = None) -> dict:
    import pyarrow.parquet as pq

    from ..record import shard_paths
    from ..rounds import sha256_file
    if os.path.exists(out) and os.listdir(out):
        raise SystemExit(f"{out} exists and is not empty; not overwriting (remove it or set another [sft] out)")
    ids = [x.strip() for x in open(ids_file) if x.strip()]
    if limit:
        ids = ids[:limit]
    want = set(ids)
    os.makedirs(os.path.join(out, "train"), exist_ok=True)
    os.makedirs(os.path.join(out, "heldout"), exist_ok=True)
    held, files, n_shard, over = [], {}, 0, []
    with open(os.path.join(out, "manifest.jsonl"), "w") as manifest, \
            Pool(workers, initializer=_init, initargs=(tokenizer_dir,)) as pool:
        for f in shard_paths(src):
            t = pq.read_table(f, columns=["trajectory_id", "instance_id", "messages"])
            rows = [(r["trajectory_id"], r["instance_id"], r["messages"], mask_invalid_json)
                    for r in t.to_pylist() if r["trajectory_id"] in want]
            if not rows:
                continue
            train = []
            for o in pool.imap(_one, rows, chunksize=8):
                tid, inst, ids_, mask, masked = o
                split = "heldout" if zlib.crc32(inst.encode()) % 100 < heldout_pct else "train"
                if len(ids_) > max_tokens:
                    over.append(tid)
                    split = "dropped_over_max"
                manifest.write(json.dumps({"uuid": tid, "instance_id": inst, "split": split, "n_tokens": len(ids_),
                                           "n_loss_tokens": sum(mask), "masked_turns": masked}) + "\n")
                if split == "train":
                    train.append(o)
                elif split == "heldout":
                    held.append(o)
            name = f"train/train-{n_shard:05d}.parquet"
            _write(os.path.join(out, name), train)
            files[name] = {"source": os.path.basename(f), "rows": len(train), "tokens": sum(len(o[2]) for o in train),
                           "loss_tokens": sum(sum(o[3]) for o in train), "masked_turns": sum(len(o[4]) for o in train)}
            print(f"\r[sft] {name} <- {os.path.basename(f)}: {len(train)} rows", end="", flush=True)
            n_shard += 1
    print()
    _write(os.path.join(out, "heldout", "heldout.parquet"), held)
    sums = os.path.join(tokenizer_dir, "SHA256SUMS")
    stats = {"train_total": {k: sum(s[k] for s in files.values()) for k in ("rows", "tokens", "loss_tokens",
                                                                          "masked_turns")},
             "heldout": {"rows": len(held), "tasks": len({o[1] for o in held}), "tokens": sum(len(o[2]) for o in held)},
             "ids": os.path.abspath(ids_file), "ids_sha256": sha256_file(ids_file)[:16], "n_ids": len(ids),
             "limit": limit, "dropped_over_max_tokens": len(over), "max_tokens": max_tokens,
             "heldout_pct": heldout_pct, "mask_invalid_json": mask_invalid_json,
             "tokenizer_dir": os.path.abspath(tokenizer_dir),
             "tokenizer_sha256sums": sha256_file(sums)[:16] if os.path.exists(sums) else None,
             "source": os.path.abspath(src), **(extra or {}), "files": files}
    json.dump(stats, open(os.path.join(out, "stats.json"), "w"), indent=1)
    return stats
