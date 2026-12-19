#!/usr/bin/env bash
# opm_grid1 on Mol-1: does the output move, and does the fold get faster?
#
# The lever only changes which program config the OPM's single-tile contraction gets; with K one
# tile the bits cannot move (perf/bxf_mol1/opm_grid_bitexact.py, four shapes bit-equal), so the
# coords digest must be IDENTICAL on and off. A/B/B/A on one chip, same input and seed, through
# perf/spd/bench.py, which records the digest, pLDDT and the AICLK sampled during each rep.
#
# Usage: opmgrid_ab.sh [chip] [input]    (Galaxy .33, clean tree at the lever's commit)
set -u
CHIP="${1:-7}"
INPUT="${2:-9TH6_512}"
TREE=${TREE:-/home/ttuser/bxf/bxf-mol1-og}
OUT=$TREE/artifacts/bxf-mol1/opmgrid_ab_c$CHIP
PY=/home/ttuser/bzg/env/bin/python3
CHIPOWN=/home/ttuser/bxf/galaxy-fill/chipown.py
A="+trimul_t1b8_near"
B="+trimul_t1b8_near+opm_grid1"

mkdir -p "$OUT"
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export HUGGINGFACE_HUB_CACHE=/home/ttuser/bzg/cache/hf
export TT_METAL_CACHE=$TREE/.metal-cache-c$CHIP
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export PYTHONPATH=$TREE
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$TT_METAL_CACHE"
cd "$TREE" || exit 2
PGID=$(ps -o pgid= -p $$ | tr -d " ")
claimed() { case " $($PY "$CHIPOWN" claimed --exclude-pgid "$PGID" 2>/dev/null) " in *" $CHIP "*) return 0;; *) return 1;; esac; }

leg() {  # <name> <lever string>
  local name="$1" levers="$2"
  if claimed; then echo "$(date -u +%FT%TZ) REFUSED $name: chip $CHIP is claimed" >> "$OUT/run.log"; return 3; fi
  echo "$(date -u +%FT%TZ) START $name load1=$(cut -d' ' -f1 /proc/loadavg)" >> "$OUT/run.log"
  timeout 3600 "$PY" perf/spd/bench.py --model mol1 --out "$OUT/$name" --chip "$CHIP" \
    --arm "$name:L=$levers" --inputs "$INPUT" --seed 101 --warm 2 \
    --data /home/ttuser/bxf/spd-data > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "$(date -u +%FT%TZ) END $name rc=$rc folds=$(wc -l < "$OUT/$name/bench.jsonl" 2>/dev/null || echo 0)" >> "$OUT/run.log"
  return $rc
}

leg a1 "$A"; leg b1 "$B"; leg b2 "$B"; leg a2 "$A"
echo "=== done $(date -u +%FT%TZ) ===" >> "$OUT/run.log"
