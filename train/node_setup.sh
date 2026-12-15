#!/bin/bash
# Once per node (idempotent), inside the alex-sft pod: the trainer checkout, its venv, the starting model folder,
# and a check of the copied SFT data. Everything lives under $SFT_ROOT (persistent shared disk).
#   SFT_ROOT=/mnt/shared/alex/sft-tmax bash node_setup.sh
set -euo pipefail
export SFT_ROOT=${SFT_ROOT:-/mnt/shared/alex/sft-tmax}
TT_COMMIT=cddbec4839a21fb73618b95fa4d48c4bdfe33562      # trainstation-project/torchtitan PR 42
MODEL_SUMS=9427a53d0616b7671f2f3b430cb9235f33105fa8331db44eceb7d3d382cb0cd5   # PR 42 TOKENIZER.md: the team's model dir
T=$SFT_ROOT/torchtitan
mkdir -p "$SFT_ROOT"/{models,data,runs,logs,venvs}
log() { echo "[setup $(date -u +%H:%M:%S)] $*"; }

log "1/5 torchtitan @ ${TT_COMMIT:0:8}"
[ -d "$T/.git" ] || git clone -q --filter=blob:none https://github.com/trainstation-project/torchtitan "$T"
git -C "$T" fetch -q origin "$TT_COMMIT" && git -C "$T" checkout -q "$TT_COMMIT"
ln -sfn "$SFT_ROOT/tmax_tt" "$T/scripts/granite_sft_tt/tmax_tt"   # next to granite_tt, so it is on env.sh's PYTHONPATH

log "2/5 venv (torch nightly of requirements.lock.txt)"
[ -x "$SFT_ROOT/venvs/tt216/bin/python" ] && [ -f "$SFT_ROOT/venvs/tt216/freeze.txt" ] \
  || bash "$T/scripts/granite_sft_tt/env/setup_env.sh" "$SFT_ROOT/venvs/tt216" > "$SFT_ROOT/logs/setup_env.log" 2>&1
tail -1 "$SFT_ROOT/logs/setup_env.log" 2>/dev/null || true

log "3/5 model dir (PR 37 make_model_dir.sh: base weights + ChatML tokenizer + Granite 4.2 template)"
M=$SFT_ROOT/models/granite-4.1-3b-base-chatml
[ -f "$M/SHA256SUMS" ] || bash "$T/scripts/skyrl/make_model_dir.sh" "$M" > "$SFT_ROOT/logs/make_model_dir.log" 2>&1
got=$(sha256sum "$M/SHA256SUMS" | cut -d" " -f1)
[ "$got" = "$MODEL_SUMS" ] && log "model dir matches the team's ($got)" || { log "model dir SHA256SUMS $got != $MODEL_SUMS"; exit 1; }

log "4/5 SFT data"
for d in "$SFT_ROOT"/data/*/; do
  n=$(basename "$d"); [ -f "$SFT_ROOT/data/$n.sha256" ] || continue
  (cd "$d" && sha256sum -c --quiet "../$n.sha256") && log "data $n: all files match"
done

log "5/5 HipKittens library"
HK=$SFT_ROOT/lib/pt_ext/primus_turbo/pytorch/_C.cpython-312-x86_64-linux-gnu.so
[ -f "$HK" ] && log "found $HK (FAST=1 possible)" || log "no HipKittens library: train with FAST=0 SFT_FAST=0 (stock attention)"
log "done"
