#!/usr/bin/env bash
# One fold with step_probe.py loaded before the CLI, through ab.sh (booking, card flock, AICLK log). On qb2.
#   bash step_probe.sh OUT CHIP OWNER CASE SEED [STEPS [HOST_DIT_FROM]]      grade: python -I step_grade.py OUT/probe
# HOST_DIT_FROM=K runs the fp32 host DiT from step K on (pass STEPS="" to skip the per-step compare); grade the
# finished fold with grade.sh.
set -euo pipefail
OUT=${1:?out}; CHIP=${2:?chip}; OWNER=${3:?owner}; CASE=${4:?case}; SEED=${5:?seed}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
# predict folds in a spawned worker: sitecustomize loads the probe in every interpreter, worker included.
export PYTHONPATH=$HERE/probe_site${PYTHONPATH:+:$PYTHONPATH} PROBE_OUT=$OUT/probe PROBE_STEPS=${6-100,150,180,195,199} PROBE_HOST_DIT_FROM=${7:-100000}
exec bash "$HERE/ab.sh" "$OUT" "$CHIP" "$OWNER" "$CASE" "$SEED" p=none
