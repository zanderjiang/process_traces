"""Size: turns and student-tokenizer tokens. Length alone is not a defect (process_entry's position); the only flag
here is a trace that does not fit the training context at all."""
from __future__ import annotations

from ..record import Trace
from .base import Finding, rule

PER_MESSAGE_ALLOWANCE = 12   # role / think markers of the SFT chat template, which is not fixed yet
_TOK = None
MAX_TOKENS = 131072


def configure(tokenizer_json: str | None, max_tokens: int | None = None):
    global _TOK, MAX_TOKENS
    if tokenizer_json:
        from tokenizers import Tokenizer
        _TOK = Tokenizer.from_file(tokenizer_json)
    if max_tokens:
        MAX_TOKENS = int(max_tokens)


def n_tokens(t: Trace) -> int | None:
    if _TOK is None:
        return None
    texts = [(m.get("content") or "") + (m.get("reasoning_content") or "") for m in t.messages]
    return sum(len(e.ids) for e in _TOK.encode_batch(texts, add_special_tokens=False)) + PER_MESSAGE_ALLOWANCE * len(texts)


@rule("len_over_context", "length", "provisional", "the whole trace in student tokens exceeds the training context "
                                                    "(needs --tokenizer)")
def over(t: Trace):
    n = n_tokens(t)
    if n is not None and n > MAX_TOKENS:
        return Finding("len_over_context", n, MAX_TOKENS, None, "")
