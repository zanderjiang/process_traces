# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Check render42 against the IF training file: text rows re-rendered must equal the stored rows token for token.
    check_render42.py <model dir> <sample json: [{pos, arm, messages, reasoning}]> <data.parquet>"""
import collections, json, sys

import datasets
from render42 import Renderer

r = Renderer(sys.argv[1])
sample = json.load(open(sys.argv[2]))
ds = datasets.load_dataset("parquet", data_files=sys.argv[3], split="train")
ok = collections.Counter()
bad = []
for s in sample:
    ids, mask = r.render(s["messages"], s["reasoning"])
    row = ds[s["pos"]]
    same = ids == list(row["input_ids"]) and mask == [int(x) for x in row["loss_mask"]]
    ok[(s["arm"], same)] += 1
    if not same and len(bad) < 2:
        bad.append(
            (
                s["arm"],
                s["pos"],
                len(ids),
                len(row["input_ids"]),
                sum(mask),
                sum(row["loss_mask"]),
            )
        )
print(dict(ok))
print("mismatches:", bad)
