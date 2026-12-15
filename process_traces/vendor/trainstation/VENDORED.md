Unmodified copies from trainstation-project/torchtitan (Apache-2.0 / BSD headers as in each file), fetched 2026-12-15:
- build_tokenizer.py, make_model_dir.sh: PR 37 (branch skyrl/sft-if-granite4p1-3b) @ e3186945de50af86651e4d94d43f0fb347c9dbd5, scripts/skyrl/
- render42.py, build_render42.py, check_render42.py, TOKENIZER.md: PR 42 (branch charlie/granite-sft-tt-mix) @ cddbec4839a21fb73618b95fa4d48c4bdfe33562, scripts/granite_sft_tt/

process_traces imports only `build_tokenizer.py`, and only for its `main(base, g42, out)` function: see
`process_traces/sft/tokenizer.py`. The multi-turn renderer in `process_traces/sft/render.py` is adapted from `render42.py`, and the
builder and the checks are adapted from `build_render42.py` and `check_render42.py`. The other files are kept for
reference. `SHA256SUMS` hashes the copies as fetched.
