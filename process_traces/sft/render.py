"""Multi-turn renderer for Terminus-2 agent traces, adapted from trainstation-project/torchtitan PR 42
scripts/granite_sft_tt/render42.py (unmodified copy in process_traces/vendor/trainstation/).

render42 trains the LAST assistant turn: loss = template(messages)[len(template(messages[:-1], gen_prompt)):]. Here
the same cut is made at EVERY assistant turn of one sequence, so a whole trajectory is one training row:

    [prompt_0][target_0][obs_1 + gen prompt][target_1] ... [target_T-1]
     mask 0    mask 1    mask 0              mask 1          mask 1

  * chat template: the model dir's (Granite 4.2, verbatim), rendered with truncate_history_thinking=False, so the
    reasoning of every earlier assistant turn stays in the history. The template's default (True) would replace it
    with <think></think> on every turn before the last user message, i.e. every turn but the current one, because
    each Terminus terminal output is a user message. Eval must pass the same kwarg (CHAT_TEMPLATE_KWARGS).
  * target_i = "<reasoning>\n</think>\n<content><|im_end|>": what the model generates after the generation prompt
    "<|im_start|>assistant\n<think>\n". A turn without reasoning gets enable_thinking=False for its prompt
    ("<think></think>") and target "<content><|im_end|>", exactly as the template renders it in history.
  * normalization: reasoning and content are stripped of surrounding whitespace. Qwen's parser returned
    reasoning "R\n" and content "\n\nC" (99.9% of turns), which would render as "R\n\n</think>\n\n\nC".
  * mask_turns: assistant turns kept in context but not trained on (loss 0), e.g. turns whose action is not valid
    JSON. The trajectory still teaches what happens next (the harness's parse-error feedback and the fix).
  * segments are tokenized separately with add_special_tokens=False (no BOS), like render42's prompt/target split,
    so every target starts at the same token boundary as at inference.
"""
from __future__ import annotations

END = "<|im_end|>"


def normalize(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        role = m["role"]
        if role == "assistant":
            out.append({"role": "assistant", "content": (m.get("content") or "").strip(),
                        "reasoning_content": (m.get("reasoning_content") or "").strip()})
        else:
            out.append({"role": role, "content": m.get("content") or ""})
    return out


class Renderer:
    def __init__(self, model_dir: str) -> None:
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.end_id = self.tok.convert_tokens_to_ids(END)
        self.kw = {"truncate_history_thinking": False}

    def _t(self, messages, gen: bool, thinking: bool = True) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=gen,
                                            enable_thinking=thinking, **self.kw)

    def render_text(self, messages: list[dict], mask_turns=()) -> list[tuple[str, int]]:
        msgs = normalize(messages)
        full = self._t(msgs, gen=False)
        segs, pos, k = [], 0, 0
        for i, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            prompt = self._t(msgs[:i], gen=True, thinking=bool(m["reasoning_content"]))
            assert full.startswith(prompt), f"turn {k}: the generation prompt is not a prefix of the full render"
            end = full.index(END, len(prompt)) + len(END)
            segs.append((full[pos:len(prompt)], 0))
            segs.append((full[len(prompt):end], 0 if k in mask_turns else 1))
            pos, k = end, k + 1
        return [s for s in segs if s[0]]

    def render(self, messages: list[dict], mask_turns=()) -> tuple[list[int], list[int]]:
        ids, mask = [], []
        for text, trained in self.render_text(messages, mask_turns):
            t = self.tok(text, add_special_tokens=False)["input_ids"]
            ids += t
            mask += [trained] * len(t)
        assert ids and ids[-1] == self.end_id
        return ids, mask
