#!/usr/bin/env bash
# bxf-hostlap: served-loop ABBA (prefetch 0,1,1,0) for one model on one chip, one tree.
# Usage: served33.sh <chip> <model> <sha>. The tree is `git worktree add` at <sha>.
# FAST=1 runs fast mode; LEGS overrides the leg list. Threads: set by the caller (THREADS); the prefetch child takes PF_THREADS of them.
set -u
CHIP=$1 MODEL=$2 SHA=$3
B=${BXF_ROOT:-$PWD}; T=${TREE_DIR:-$B/hostlap-trees/$SHA}; PY=${PY:-python3}
[ -d "$T" ] || git -C "${SRC_REPO:-$B}" worktree add --detach "$T" "$SHA" >/dev/null
O=$T/artifacts/bxf-hostlap/served; mkdir -p "$O"; L=$O/lane-c$CHIP.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-hostlap
export TT_BIO_CACHE=${TT_BIO_CACHE:-$HOME/.cache/tt-bio} BOLTZ_CACHE=${BOLTZ_CACHE:-${TT_BIO_CACHE:-$HOME/.cache/tt-bio}}
if [ -n "${TT_BIO_OPENDDE_V2:-}" ]; then export TT_BIO_OPENDDE_V2; fi
export TT_METAL_CACHE=${METAL_CACHE_DIR:-$B/.metal-cache-c$CHIP} PYTHONPATH=$T
TH=${THREADS:-8}; export OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH NUMEXPR_NUM_THREADS=$TH
export TT_BIO_PREFETCH_THREADS=${PF_THREADS:-4}
IN=${IN:-9TH6_512,9W89_512,9LLG_512,9LV4_512,9PCQ_512,9TY2_512,9W3L_512}
cd "$T" || exit 1
echo "$(date -u +%FT%TZ) chip $CHIP $MODEL tree $(git rev-parse --short HEAD) start pid $$ load=$(cut -d' ' -f1 /proc/loadavg)" >> "$L"
for leg in ${LEGS:-0:a1 1:b1 1:b2 0:a2}; do
  pf=${leg%%:*} tag=${leg#*:}
  timeout 3600 "$PY" perf/bxf_hostlap/served_rate.py --tree "$T" --model "$MODEL" --prefetch "$pf" --card "$CHIP" ${FAST:+--fast} \
    --data "${DATA_DIR:-$B/spd-data}" --inputs "$IN" --out "$O/$MODEL-$tag.json" > "$O/$MODEL-$tag.out" 2>&1
  echo "$(date -u +%FT%TZ) leg $tag rc=$? $(grep '^\[served\]' "$O/$MODEL-$tag.out")" >> "$L"
done
echo "$(date -u +%FT%TZ) SERVED DONE" >> "$L"
