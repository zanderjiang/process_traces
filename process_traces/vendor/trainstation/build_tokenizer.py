# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tokenizer files for SFT of granite-4.1-3b-base in Granite 4.2's chat format.

Takes the BASE tokenizer (its pre-tokenizer is the one the base model was pretrained with) and renames the two special
tokens that Granite 4.2 repurposes for ChatML, keeping their ids:
    100256 <|pad|>         -> <|im_start|>   (4.2: <|im_start|> = 100256)
    100257 <|end_of_text|> -> <|im_end|>     (4.2: <|im_end|>   = 100257, also its eos)
Everything else in the base tokenizer is unchanged. The chat template is granite-4.2-3b's chat_template.jinja, verbatim.

Why not copy 4.2's tokenizer.json: its pre-tokenizer differs (GPT-2 ByteLevel regex vs the base's cl100k-style split,
e.g. digits in groups of 3), so 126/204 sample texts tokenize differently.

Usage: python -I build_tokenizer.py BASE_DIR G42_DIR OUT_DIR
  BASE_DIR: granite-4.1-3b-base @ dacb9cb9 files (tokenizer.json, tokenizer_config.json, special_tokens_map.json,
            vocab.json, merges.txt, config.json, generation_config.json)
  G42_DIR:  granite-4.2-3b @ 4e9c275e files (chat_template.jinja, granite_thinking_parser.py)
"""
import json
import shutil
import sys
from pathlib import Path

RENAME = {100256: ("<|pad|>", "<|im_start|>"), 100257: ("<|end_of_text|>", "<|im_end|>")}
EOS = "<|im_end|>"
EOS_ID = 100257


def main(base: Path, g42: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)

    tj = json.loads((base / "tokenizer.json").read_text())
    for at in tj["added_tokens"]:
        if at["id"] in RENAME:
            old, new = RENAME[at["id"]]
            assert at["content"] == old, (at["id"], at["content"])
            at["content"] = new
    voc = tj["model"]["vocab"]
    for i, (old, new) in RENAME.items():
        assert voc.pop(old) == i and new not in voc
        voc[new] = i
    (out / "tokenizer.json").write_text(json.dumps(tj, ensure_ascii=False, indent=2) + "\n")

    vj = json.loads((base / "vocab.json").read_text())
    for i, (old, new) in RENAME.items():
        assert vj.pop(old) == i and new not in vj
        vj[new] = i
    (out / "vocab.json").write_text(json.dumps(vj, ensure_ascii=False) + "\n")

    tc = json.loads((base / "tokenizer_config.json").read_text())
    for i, (old, new) in RENAME.items():
        assert tc["added_tokens_decoder"][str(i)]["content"] == old
        tc["added_tokens_decoder"][str(i)]["content"] = new
    tc.update(bos_token=EOS, eos_token=EOS, pad_token=EOS, add_bos_token=False)
    tc.pop("chat_template", None)
    (out / "tokenizer_config.json").write_text(json.dumps(tc, ensure_ascii=False, indent=2) + "\n")

    sm = json.loads((base / "special_tokens_map.json").read_text())
    for k in ("bos_token", "eos_token", "pad_token"):
        sm[k]["content"] = EOS
    (out / "special_tokens_map.json").write_text(json.dumps(sm, indent=2) + "\n")

    cfg = json.loads((base / "config.json").read_text())
    cfg.update(bos_token_id=EOS_ID, eos_token_id=EOS_ID, pad_token_id=EOS_ID)  # architecture fields untouched
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    gc = json.loads((base / "generation_config.json").read_text())
    gc.update(bos_token_id=EOS_ID, eos_token_id=EOS_ID, pad_token_id=EOS_ID)
    (out / "generation_config.json").write_text(json.dumps(gc, indent=2) + "\n")

    shutil.copy(base / "merges.txt", out / "merges.txt")
    shutil.copy(g42 / "chat_template.jinja", out / "chat_template.jinja")
    shutil.copy(g42 / "granite_thinking_parser.py", out / "granite_thinking_parser.py")
    print(f"wrote tokenizer/config files to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
