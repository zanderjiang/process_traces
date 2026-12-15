#!/usr/bin/env bash
# Build the SFT starting checkpoint: granite-4.1-3b-base weights + config (unchanged architecture) with the base
# tokenizer, ids 100256/100257 renamed to <|im_start|>/<|im_end|>, and granite-4.2-3b's chat template.
# Downloads ~6.8 GB of weights. Prints sha256 of every output file.
#
#   scripts/skyrl/make_model_dir.sh OUT_DIR
set -euo pipefail

OUT=${1:?usage: make_model_dir.sh OUT_DIR}
BASE_REPO=ibm-granite/granite-4.1-3b-base
BASE_REV=dacb9cb9157bec98e99b09f285c92a4d58405c96
G42_REPO=ibm-granite/granite-4.2-3b
G42_REV=4e9c275e232f10211ec88644d106a1f6a1b60e06
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${PY:-python3}

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/base" "$TMP/g42" "$OUT"

fetch() {  # repo rev file dest
    curl -fsSL --retry 5 -o "$4" "https://huggingface.co/$1/resolve/$2/$3"
}
for f in config.json generation_config.json merges.txt special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json; do
    fetch "$BASE_REPO" "$BASE_REV" "$f" "$TMP/base/$f"
done
for f in chat_template.jinja granite_thinking_parser.py; do
    fetch "$G42_REPO" "$G42_REV" "$f" "$TMP/g42/$f"
done
for f in model.safetensors.index.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
    [ -s "$OUT/$f" ] || fetch "$BASE_REPO" "$BASE_REV" "$f" "$OUT/$f"
done

"$PY" -I "$HERE/build_tokenizer.py" "$TMP/base" "$TMP/g42" "$OUT"
cat > "$OUT/PROVENANCE.txt" <<EOF
weights, config architecture: $BASE_REPO@$BASE_REV
tokenizer: $BASE_REPO@$BASE_REV with ids 100256/100257 renamed to <|im_start|>/<|im_end|> (build_tokenizer.py)
chat_template.jinja, granite_thinking_parser.py: $G42_REPO@$G42_REV
EOF
(cd "$OUT" && find . -maxdepth 1 -type f ! -name SHA256SUMS -printf "%f\n" | LC_ALL=C sort | xargs sha256sum | tee SHA256SUMS)
