#!/usr/bin/env bash
# OpenDDE v2 TT arm for the quality grade: perf/mol1_quality/run_tt.sh with OpenDDE v2's upstream recipe (base checkpoint,
# 10 cycles and 200 steps by tt-bio's opendde-v2 defaults, 5 samples). Runs on the host that holds the inputs (qb2).
#   bash tt_arm.sh A|G|B OUT "SEEDS" CHIP [CHIP ...]
# A: the 14 opendde-v2-ref feature jobs (~/conf/opendde-v2/ref/inputs, recipe from its flags.json), graded by featpair.py
#    against the CPU goldens (seeds 0 1) and fair-gpu's A100 CIFs. B: the FoldBench cases (~/mol1-quality/inputs,
#    QUALITY-PLAN.md), graded by kq_grade.py. Extra run_tt.sh flags (--book, --reverse, --cases) go through $RUN_FLAGS.
set -euo pipefail
TIER=${1:?A|G|B}; OUT=${2:?out}; SEEDS=${3:?seeds}; shift 3
K=$HOME/conf/opendde-v2
HERE=$(cd "$(dirname "$0")" && pwd)
export PATH=$K/ref/tools/kalign/build/src:$PATH  # kalign for the template feature (opendde-v2-ref built it)
# TT_BIO_TREE: the engine tree the CLI imports (default the venv's editable $K/tt-bio). A second host whose $K/tt-bio
# sits on another commit points it at a worktree of the arm's commit, so one graded arm never mixes engine trees.
TREE=${TT_BIO_TREE:-$K/tt-bio}
[ -n "${TT_BIO_TREE:-}" ] && export PYTHONPATH=$TREE${PYTHONPATH:+:$PYTHONPATH}
export TT_BIO=${TT_BIO:-$K/ttbio-venv/bin/tt-bio} TT_BIO_LEASE_HOLDER=${TT_BIO_LEASE_HOLDER:-worker:opendde-v2-quality}
umask 077; mkdir -p "$OUT"; git -C "$TREE" rev-parse HEAD > "$OUT/code_sha"
if [ "$TIER" = A ]; then
  IN=$K/quality/tierA; mkdir -p "$IN"
  python3 "$HERE/tierA_inputs.py" "$K/ref/inputs" "$IN"
elif [ "$TIER" = G ]; then  # the gated 256/512/1024 inputs, graded against fair-gpu's A100 CIFs at its seeds 101..
  IN=$K/quality/tierG; mkdir -p "$IN"; cp -a "$K/fairgpu/inputs/inputs/." "$IN/"
  python3 -c 'import json, sys; json.dump({"cases": {k: k + ".json" for k in sys.argv[2:]}}, open(sys.argv[1], "w"), indent=1)' \
    "$IN/INDEX.json" k256_5sak k512_9fm7 k1024_7wux
else
  IN=$HOME/mol1-quality/inputs
fi
exec bash "$HERE/../../mol1_quality/run_tt.sh" ${RUN_FLAGS:-} --model opendde-v2 \
  --args "--diffusion_samples 5 --checkpoint $K/drop/opendde_v2_rc_bf16.pt" "$IN" "$OUT" "$SEEDS" "$@"
