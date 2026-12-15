# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Render chat rows with the Granite 4.2 chat template and tokenize them for SFT, the way the IF data was built
(scripts/skyrl/sft_if_data.md): the reasoning goes on the last assistant message as ``reasoning_content``,
``enable_thinking`` is whether there is reasoning, and the loss covers
``template(messages)[len(template(messages[:-1], add_generation_prompt=True)):]`` up to and including the final
``<|im_end|>``. No BOS; the row ends with ``<|im_end|>``.

    Renderer(model_dir).render(messages, reasoning) -> (input_ids, loss_mask)

``model_dir`` is the starting checkpoint of scripts/skyrl/make_model_dir.sh (base tokenizer with ids
100256/100257 named <|im_start|>/<|im_end|>, granite-4.2-3b chat template).
"""
from transformers import AutoTokenizer

END = "<|im_end|>"


class Renderer:
    def __init__(self, model_dir: str) -> None:
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.end_id = self.tok.convert_tokens_to_ids(END)

    def render(
        self, messages: list[dict], reasoning: str | None = None
    ) -> tuple[list[int], list[int]]:
        messages = [{"role": m["role"], "content": m["content"]} for m in messages]
        assert messages[-1]["role"] == "assistant"
        thinking = bool(reasoning and reasoning.strip())
        if thinking:
            messages[-1]["reasoning_content"] = reasoning
        full = self.tok.apply_chat_template(
            messages, tokenize=False, enable_thinking=thinking
        )
        prompt = self.tok.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        assert full.startswith(prompt), "the prompt is not a prefix of the full render"
        full = full[: full.rindex(END) + len(END)]
        p = self.tok(prompt, add_special_tokens=False)["input_ids"]
        t = self.tok(full[len(prompt) :], add_special_tokens=False)["input_ids"]
        assert t[-1] == self.end_id
        return p + t, [0] * len(p) + [1] * len(t)
