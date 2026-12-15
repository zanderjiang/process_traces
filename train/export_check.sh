#!/bin/bash
# After a run: export checkpoint step N to an HF folder (PR 42 export_native.py + finalize_export.py), serve it with the
# image's vLLM 0.33 using PR 32's granite flags on one GPU, and check the serving side against the training data:
#   1. the server's chat template renders the first held-out trace's prompt to exactly the training tokens
#   2. one generated turn: reasoning (<think>) and the reply, and whether the reply parses as Terminus-2 JSON
#   SFT_ROOT=/mnt/shared/alex/sft-tmax bash export_check.sh <run> [step=20] [gpu=0]
set -uo pipefail
export SFT_ROOT=${SFT_ROOT:-/mnt/shared/alex/sft-tmax}
RUN=${1:?usage: export_check.sh RUN [STEP] [GPU]}; STEP=${2:-20}; GPU=${3:-0}
S=$SFT_ROOT/torchtitan/scripts/granite_sft_tt
A=$SFT_ROOT/models/granite-4.1-3b-base-chatml
OUT=$SFT_ROOT/exports/$RUN/step-$STEP
DATA=$SFT_ROOT/data/${DATA:-r13_granite42}
PORT=$((8100 + GPU)); NAME=alex-$RUN-$STEP
mkdir -p "$(dirname "$OUT")"
if [ ! -f "$OUT/config.json" ]; then
  rm -rf "$OUT.tmp"
  (. "$S/env.sh" && ROCR_VISIBLE_DEVICES= python "$S/export_native.py" "$SFT_ROOT/runs/$RUN/checkpoint/step-$STEP" "$OUT.tmp" "$A" --template keep) \
    && python3 -I "$SFT_ROOT/torchtitan/scripts/skyrl/finalize_export.py" "$OUT.tmp" "$A" && mv "$OUT.tmp" "$OUT" \
    || { echo "export failed"; exit 1; }
fi
echo "export: $OUT"
LOG=$SFT_ROOT/logs/vllm-$NAME.log
env VLLM_ROCM_USE_AITER=1 HIP_VISIBLE_DEVICES="$GPU" vllm serve "$OUT" --served-model-name "$NAME" \
  --host 127.0.0.1 --port "$PORT" --max-model-len 131072 --gpu-memory-utilization 0.9 \
  --reasoning-parser granite_thinking_parser > "$LOG" 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
for _ in $(seq 1 120); do curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && break; kill -0 $VPID 2>/dev/null || { tail -20 "$LOG"; exit 1; }; sleep 5; done
python3 -I - "$PORT" "$NAME" "$A/tokenizer.json" "$DATA" <<'PY'
import glob, json, re, sys, urllib.request
import pyarrow.parquet as pq
from tokenizers import Tokenizer

port, name, tok_file, data = sys.argv[1:5]
url = f"http://127.0.0.1:{port}"
kwargs = {"enable_thinking": True, "truncate_history_thinking": False}

def post(path, body):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)

tok = Tokenizer.from_file(tok_file)
row = pq.read_table(sorted(glob.glob(f"{data}/heldout/*.parquet"))[0], columns=["input_ids"]).slice(0, 1).to_pylist()[0]
ids = row["input_ids"]
start = tok.token_to_id("<|im_start|>")
asst = tok.encode("<|im_start|>assistant\n<think>\n", add_special_tokens=False).ids
cut = next(i for i in range(len(ids)) if ids[i:i + len(asst)] == asst) + len(asst)
prefix = ids[:cut]
text = tok.decode(prefix, skip_special_tokens=False)
messages = [{"role": r, "content": c} for r, c in re.findall(r"<\|im_start\|>(\w+)\n(.*?)<\|im_end\|>", text, re.S)]
print(f"held-out row 0: {len(ids)} tokens; prompt {len(prefix)} tokens, roles {[m['role'] for m in messages]}")

served = post("/tokenize", {"model": name, "messages": messages, "add_generation_prompt": True,
                            "chat_template_kwargs": kwargs})["tokens"]
# training rows start with BOS through the tokenizer; a chat server may not (PR 42 export_native.py --template note)
same = served == prefix or served == prefix[1:] or [*prefix[:1], *served] == prefix
first_diff = next((i for i, (a, b) in enumerate(zip(served, prefix)) if a != b), min(len(served), len(prefix)))
print(f"1. template: served prompt {len(served)} tokens vs training {len(prefix)}: "
      + ("IDENTICAL" if same else f"DIFFERS at {first_diff}: {tok.decode(served[first_diff:first_diff+20], skip_special_tokens=False)!r} vs {tok.decode(prefix[first_diff:first_diff+20], skip_special_tokens=False)!r}"))

out = post("/v1/chat/completions", {"model": name, "messages": messages, "max_tokens": 8192, "temperature": 1.0,
                                    "top_p": 0.95, "chat_template_kwargs": kwargs})
msg, fin = out["choices"][0]["message"], out["choices"][0]["finish_reason"]
reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
content = msg.get("content") or ""
try:
    parsed = json.loads(content.strip().removeprefix("```json").removesuffix("```").strip())
    shape = sorted(parsed) if isinstance(parsed, dict) else type(parsed).__name__
except Exception as e:
    shape = f"not JSON ({type(e).__name__})"
print(f"2. reply: finish={fin}, completion {out['usage']['completion_tokens']} tokens, reasoning {len(reasoning)} chars, "
      f"content {len(content)} chars, content JSON keys: {shape}")
print("   reasoning head:", reasoning[:300].replace("\n", " | "))
print("   content head:  ", content[:500].replace("\n", " | "))
PY
