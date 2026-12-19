#!/usr/bin/env bash
# bxf-mol1: the in-fold A/B the `ws_hsplit_equal` lever owes. c_z 448's shipped hidden chunking is
# ragged, so pairmixer_448.trans_z never reaches the hsplit kernel; the lever makes it [8]x7 and the
# production entry reads 1.36-1.37x standalone. This asks the FOLD what that is worth, A/B/B/A within
# one chip, both arms on ONE tree, AICLK sampled in each rep, normal mode.
# Usage: mol1_hseq_abba.sh <chip> <input>
set -u
CHIP="${1:?chip}"
INPUT="${2:-9TH6_512}"
TREE=/home/ttuser/bxf/bxf-mol1-hseq
OUT=$TREE/artifacts/bxf-mol1/hseq_${INPUT}_c$CHIP
PY=/home/ttuser/bzg/env/bin/python3
CHIPOWN=/home/ttuser/bxf/galaxy-fill/chipown.py
TDP=/home/ttuser/bzg/bzg-powercap-160w/tdpbuild/build/tdp
mkdir -p "$OUT"
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export HUGGINGFACE_HUB_CACHE=/home/ttuser/bzg/cache/hf
export TT_METAL_CACHE=$TREE/.metal-cache-c$CHIP
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export PYTHONPATH=$TREE OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$TT_METAL_CACHE"
cd "$TREE" || exit 2
# law 1219A: read this chip's own power cap before and after, never assume the campaign's
flock -w 20 /tmp/bzg-reset.lock timeout 30 "$TDP" "$CHIP" telem > "$OUT/tdp_before.txt" 2>&1
PGID=$(ps -o pgid= -p $$ | tr -d " ")
claimed() { case " $($PY "$CHIPOWN" claimed --exclude-pgid "$PGID" 2>/dev/null) " in *" $CHIP "*) return 0;; *) return 1;; esac; }
leg() {
  local name="$1" arm="$2"
  if claimed; then echo "$(date -u +%FT%TZ) REFUSED $name: chip $CHIP claimed" >> "$OUT/run.log"; return 3; fi
  echo "$(date -u +%FT%TZ) START $name load1=$(cut -d' ' -f1 /proc/loadavg)" >> "$OUT/run.log"
  timeout 5400 "$PY" perf/spd/bench.py --model mol1 --out "$OUT/$name" --chip "$CHIP" \
    --arm "$arm" --inputs "$INPUT" --seed 101 --warm 2 \
    --data /home/ttuser/bxf/spd-data > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "$(date -u +%FT%TZ) END $name rc=$rc folds=$(wc -l < "$OUT/$name/bench.jsonl" 2>/dev/null || echo 0)" >> "$OUT/run.log"
}
leg a1 "a1:L="
leg b1 "b1:L=+ws_hsplit_equal"
leg b2 "b2:L=+ws_hsplit_equal"
leg a2 "a2:L="
flock -w 20 /tmp/bzg-reset.lock timeout 30 "$TDP" "$CHIP" telem > "$OUT/tdp_after.txt" 2>&1
echo "=== done $(date -u +%FT%TZ) ===" >> "$OUT/run.log"
touch "$OUT/DONE"
