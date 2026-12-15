#!/bin/bash
# 20-step smoke test on one node, with the full run's LR schedule (SFT_STEPS of 3 epochs) and two segments:
# steps 1-10 (checkpoint at 10), then a restart that must resume from step 10 and run to 20.
#   SFT_ROOT=/mnt/shared/alex/sft-tmax DATA=r13_granite42 [FAST=0 SFT_FAST=0 SFT_NO_AC_LAYERS=0] bash smoke.sh [RUN]
set -uo pipefail
export SFT_ROOT=${SFT_ROOT:-/mnt/shared/alex/sft-tmax}
RUN=${1:-smoke-$(date -u +%m%d-%H%M)}
S=$SFT_ROOT/torchtitan/scripts/granite_sft_tt
export SFT_ASSETS=$SFT_ROOT/models/granite-4.1-3b-base-chatml
export SFT_TMAX_DIR=$SFT_ROOT/data/${DATA:-r13_granite42}
export SFT_CKPT_INTERVAL=${SFT_CKPT_INTERVAL:-10} SFT_VAL_FREQ=${SFT_VAL_FREQ:-10} SFT_KEEP_CKPTS=${SFT_KEEP_CKPTS:-0}
export FAST=${FAST:-0} SFT_FAST=${SFT_FAST:-0} SFT_NO_AC_LAYERS=${SFT_NO_AC_LAYERS:-0}
export SFT_SCRATCH=${SFT_SCRATCH:-/mnt/nvme/scratch/alex-sft}
echo "run $RUN: FAST=$FAST SFT_FAST=$SFT_FAST SFT_NO_AC_LAYERS=$SFT_NO_AC_LAYERS data=$SFT_TMAX_DIR"
SFT_STOP_AT_STEP=10 bash "$S/run.sh" "$RUN" tmax_tt:granite_3b_tmax_sft; echo "segment 1 exit $?"
SFT_STOP_AT_STEP=20 bash "$S/run.sh" "$RUN" tmax_tt:granite_3b_tmax_sft; echo "segment 2 exit $?"
echo "log: $SFT_ROOT/logs/$RUN.log"
