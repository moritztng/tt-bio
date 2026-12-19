#!/usr/bin/env bash
# bxf-mol1: per-family device-time A/B of ws_hsplit_equal on the campaign's own page fixture.
# The fold-level A/B resolves ~1 % with difficulty; pairmixer_448.trans_z is 1.42 s of the fold and
# the lever either takes a third of that or it does not, which this reads directly.
# usage: mol1_hseq_sub.sh <chip>
set -u
CHIP="${1:?chip}"
TREE=/home/ttuser/bxf/bxf-mol1-hseq
OUT=$TREE/artifacts/bxf-mol1/hseqsub_c$CHIP
PY=/home/ttuser/bzg/env/bin/python3
TDP=/home/ttuser/bzg/bzg-powercap-160w/tdpbuild/build/tdp
mkdir -p "$OUT"
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export HUGGINGFACE_HUB_CACHE=/home/ttuser/bzg/cache/hf
export TT_METAL_CACHE=$TREE/.metal-cache-c$CHIP
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export PYTHONPATH=$TREE OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd "$TREE" || exit 2
flock -w 20 /tmp/bzg-reset.lock timeout 30 "$TDP" "$CHIP" telem > "$OUT/tdp_before.txt" 2>&1
leg() {
  local tag=$1 lev=$2
  echo "$(date -u +%FT%TZ) START $tag load1=$(cut -d' ' -f1 /proc/loadavg)" >> "$OUT/run.log"
  timeout 5400 "$PY" perf/bxf_mol1/subprof.py --out "$OUT/$tag.json" --size 512 --target cdk2x2 \
      --levers "$lev" > "$OUT/$tag.log" 2>&1
  echo "$(date -u +%FT%TZ) END $tag rc=$?" >> "$OUT/run.log"
}
leg a1 ""
leg b1 "+ws_hsplit_equal"
leg b2 "+ws_hsplit_equal"
leg a2 ""
flock -w 20 /tmp/bzg-reset.lock timeout 30 "$TDP" "$CHIP" telem > "$OUT/tdp_after.txt" 2>&1
echo "=== done $(date -u +%FT%TZ) ===" >> "$OUT/run.log"
touch "$OUT/DONE"
