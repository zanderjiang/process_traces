# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Re-render a chat dataset of scripts/granite_reasoning_sft (rows with ``messages``; the assistant message carries
``reasoning_content``) with the Granite 4.2 chat template, into pretokenized rows (``input_ids``, ``loss_mask``)
in the format of the IF data. One output file per input file; rows longer than --max-tokens are dropped.

    build_render42.py <model dir> <in dir> <out dir> [--max-tokens 32768] [--workers 48]
"""
import argparse, glob, json, os
from multiprocessing import Pool

import pyarrow as pa
import pyarrow.parquet as pq

_r = None


def _init(model_dir):
    global _r
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from render42 import Renderer

    _r = Renderer(model_dir)


def _one(row):
    uuid, messages = row
    ids, mask = _r.render(messages, messages[-1].get("reasoning_content"))
    return uuid, ids, mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    p.add_argument("in_dir")
    p.add_argument("out_dir")
    p.add_argument("--max-tokens", type=int, default=32768)
    p.add_argument("--workers", type=int, default=48)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    stats = {}
    with Pool(a.workers, initializer=_init, initargs=(a.model_dir,)) as pool:
        for f in sorted(glob.glob(os.path.join(a.in_dir, "*.parquet"))):
            t = pq.read_table(f, columns=["uuid", "messages", "n_tokens"])
            rows = list(zip(t["uuid"].to_pylist(), t["messages"].to_pylist()))
            out = pool.map(_one, rows, chunksize=64)
            keep = [o for o in out if len(o[1]) <= a.max_tokens]
            tab = pa.table(
                {
                    "uuid": pa.array([o[0] for o in keep]),
                    "input_ids": pa.array(
                        [o[1] for o in keep], type=pa.list_(pa.int32())
                    ),
                    "loss_mask": pa.array(
                        [o[2] for o in keep], type=pa.list_(pa.int8())
                    ),
                }
            )
            name = os.path.basename(f)
            pq.write_table(
                tab, os.path.join(a.out_dir, name + ".tmp"), compression="zstd"
            )
            os.replace(
                os.path.join(a.out_dir, name + ".tmp"), os.path.join(a.out_dir, name)
            )
            s = {
                "rows_in": len(out),
                "rows": len(keep),
                "tokens": sum(len(o[1]) for o in keep),
                "loss_tokens": sum(sum(o[2]) for o in keep),
                "tokens_original_format": int(sum(t["n_tokens"].to_pylist())),
            }
            stats[name] = s
            print(name, s, flush=True)
    tot = {
        k: sum(s[k] for n, s in stats.items() if n.startswith("train-"))
        for k in next(iter(stats.values()))
    }
    json.dump(
        {
            "files": stats,
            "train_total": tot,
            "max_tokens": a.max_tokens,
            "source": a.in_dir,
        },
        open(os.path.join(a.out_dir, "stats.json"), "w"),
        indent=1,
    )
    print("train total", tot)


if __name__ == "__main__":
    main()
