# Tokenizer and chat format of the three-domain model

For anyone who trains on top of `mix-tt`
([trainstation-project/granite-4.1-3b-base-maths_code_if-11.1B](https://huggingface.co/trainstation-project/granite-4.1-3b-base-maths_code_if-11.1B))
or of the instruction-following run: what the model saw in training, token for token, and what differs from
Granite 4.2. The files in the released model are the ones described here, byte for byte.

## What the tokenizer is

The tokenizer of `ibm-granite/granite-4.1-3b-base` @ `dacb9cb9` with two special tokens renamed. The ids, the
vocabulary of ordinary tokens, the merges, the normalizer and the pre-tokenizer are the base model's.

| id | base name | name here | role here |
|---|---|---|---|
| 100256 | `<\|pad\|>` | `<\|im_start\|>` | opens a turn |
| 100257 | `<\|end_of_text\|>` | `<\|im_end\|>` | closes a turn; EOS, BOS and padding token |

`scripts/skyrl/make_model_dir.sh <dir>` builds the folder (`build_tokenizer.py` does the edit). File by file,
against the base model:

| File | Change |
|---|---|
| `tokenizer.json` | the two names, in `added_tokens` and in `model.vocab`; nothing else |
| `vocab.json` | the two names |
| `tokenizer_config.json` | the two names in `added_tokens_decoder`; `bos_token`, `eos_token`, `pad_token` = `<\|im_end\|>`; `add_bos_token` false; no inline `chat_template` |
| `special_tokens_map.json` | `bos_token`, `eos_token`, `pad_token` = `<\|im_end\|>` |
| `config.json`, `generation_config.json` | `bos_token_id`, `eos_token_id`, `pad_token_id` = 100257; architecture fields untouched |
| `merges.txt` | unchanged |
| `chat_template.jinja`, `granite_thinking_parser.py` | copied from `ibm-granite/granite-4.2-3b` @ `4e9c275e` |
| weights | unchanged at the start; the embedding matrix keeps its 100,352 rows and stays tied to the output head |

The folder's `SHA256SUMS` file hashes to `9427a53d0616b7671f2f3b430cb9235f33105fa8331db44eceb7d3d382cb0cd5`.
The export copies these files next to the trained weights and `scripts/skyrl/finalize_export.py` checks them.

## How the training text was made

`render42.py` (the rule of `scripts/skyrl/sft_if_data.md`, applied to all three domains):

1. The reasoning goes on the last assistant message as `reasoning_content`; `enable_thinking` is whether
   there is reasoning.
2. The text is `chat_template.jinja` applied to the messages, cut after the final `<|im_end|>`. No BOS.
3. The loss covers the part after `template(messages[:-1], add_generation_prompt=True)`: the reasoning inside
   `<think>` ... `</think>`, the answer, and the closing `<|im_end|>`. Everything before it is context only.

What the template writes, with `Q`, `R`, `A` for the user message, the reasoning and the answer (the part in
brackets is the loss span):

```
with reasoning:     <|im_start|>system\n<|im_end|>\n<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>\n[R\n</think>\nA<|im_end|>]
without reasoning:  <|im_start|>system\n<|im_end|>\n<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think></think>[A<|im_end|>]
```

The template always writes a system turn; it is empty when the row has no system message. Math and code rows
carry reasoning; the IF data has rows of both kinds.

## Which special tokens the model was trained on

Four, in all 976,162 training rows (`count_special.py` counts every id): `<|im_start|>` (100256),
`<|im_end|>` (100257), `<think>` (100274) and `</think>` (100275). They have the same ids and names in Granite 4.2. No other id from
100256 up occurs in the data, so every other special token is untrained as an input: its embedding row was
only ever updated as an output class that never occurs. The model was not trained on tool calls, tool results
or documents.

## Differences from Granite 4.2's tokenizer

`check_tokenizer.py <this folder> ibm-granite/granite-4.2-3b <label>=<parquet> ...` prints all of this.

1. **The pre-tokenizer.** Granite 4.2's `tokenizer.json` splits ordinary text differently (for example a
   newline after punctuation is its own token there, and one token with the punctuation here). The same text
   therefore becomes different ids: a 37-token chat prompt becomes 38 tokens, and of 900 sampled training rows
   (300 per domain) 6 re-encode to the ids they were trained with. Granite 4.2's `tokenizer.json` with these
   weights changes what the model sees on ordinary text.
2. **15 special tokens have other names at the same ids.** None occurs in the training data.

   | id | here (Granite 4.1) | Granite 4.2 |
   |---|---|---|
   | 100264 | `<\|start_of_role\|>` | `<\|unused_11\|>` |
   | 100265 | `<\|end_of_role\|>` | `<\|unused_12\|>` |
   | 100266 | `<\|unused_1\|>` | `<\|unused_13\|>` |
   | 100267 | `<\|start_of_plugin\|>` | `<\|unused_14\|>` |
   | 100268 | `<\|end_of_plugin\|>` | `<\|unused_15\|>` |
   | 100269 | `<\|unk\|>` | `<unk>` |
   | 100276 | `<think_on>` | `[INST]` |
   | 100277 | `<think_off>` | `[/INST]` |
   | 100278 | `<schema>` | `[AVAILABLE_TOOLS]` |
   | 100279 | `</schema>` | `[/AVAILABLE_TOOLS]` |
   | 100280 | `<tools>` | `[TOOL_RESULTS]` |
   | 100281 | `</tools>` | `[/TOOL_RESULTS]` |
   | 100282 | `<documents>` | `[TOOL_CALLS]` |
   | 100283 | `</documents>` | `<s>` |
   | 100284 | `<\|unused_15\|>` | `</s>` |

3. **Tool prompts.** The Granite 4.2 chat template writes tool definitions between the literal strings
   `<tools>` and `</tools>`. With this tokenizer each is one special token (100280, 100281); with Granite 4.2's
   they are ordinary text. The strings Granite 4.2 uses as special tokens (`[TOOL_CALLS]`, `[AVAILABLE_TOOLS]`,
   ...) are ordinary text here.
4. **The same in both:** the chat template, the reasoning parser, `<|im_start|>`, `<|im_end|>`, `<think>`,
   `</think>` and their ids, the EOS id, the vocabulary size.

## Options for post-training that needs Granite 4.2's special tokens

The weights are the same in every case; these are choices about tokenizer files, each with a cost.

- **Keep these files.** Nothing changes for the model. Tool markup uses this tokenizer's `<tools>` /
  `</tools>` special tokens, and Granite 4.2's bracket tokens are plain text, which differs from how
  Granite 4.2 itself tokenizes tool prompts.
- **This pre-tokenizer with Granite 4.2's special-token table.** Ordinary text keeps its training ids (899 of
  the 900 sampled rows re-encode identically; the exception contains the literal text `<unk>`, which becomes a
  special token), and tool markup tokenizes as in Granite 4.2. The 15 renamed ids start from embeddings that
  were never trained as inputs, under either name.
- **Granite 4.2's `tokenizer.json` as it is.** Matches Granite 4.2 everywhere, but ordinary text no longer
  tokenizes as it did in the 11.1B training tokens (point 1).

Whichever tokenizer is used for post-training is the one to ship and serve with.
