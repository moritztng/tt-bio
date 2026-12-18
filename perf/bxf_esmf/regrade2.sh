#!/usr/bin/env bash
# bxf-esmf: re-grade a REPAIRED Blackhole normal set against the g0 legs already on pc.
#
# The 2026-12-18T21:43Z attempt is void: `grade18/leg.sh` was already folding into the same out dir
# with a BARE `g2` arm (leg.sh only expands a lever spec for g0, every other arm name is passed
# through verbatim), it held the chip, the correctly armed `regrade.sh` run died at device open
# rc=1, and the leg finished with 55 reps of the BRANCH DEFAULT. bench.jsonl is append-mode and
# grade.py scores a directory, so the report read g2 vs g0 and was really g1 vs g0, digest for
# digest. Two guards here: one out dir per arm, never reused, and a refusal to write into a dir
# that already holds reps of a different arm.
set -u
CHIP="$1"; SET="$2"; ARM="$3"      # ARM is the full bench.py spec, e.g. g2b:L=-trimul_sig_lut2
WT=/home/ttuser/bzg/bxf-esmf/wt12
OUT=/home/ttuser/bzg/bxf-esmf/grade18
DATA=/home/ttuser/bzg/spd-data
source /home/ttuser/bzg/env/bin/activate
export HUGGINGFACE_HUB_CACHE=/home/ttuser/bzg/cache/hf
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH="$WT"
cd "$WT"
tsv=perf/pfm_accuracy/set512.tsv; [ "$SET" = full ] && tsv=perf/pfm_accuracy/set.tsv
inputs=$(awk "NR>1{printf \"%s,\", \$1}" "$tsv" | sed "s/,\$//")
name=${ARM%%:*}
dir="$OUT/${SET}-normal-${name}"
if [ -s "$dir/bench.jsonl" ]; then
  other=$(python3 -c "
import json,sys
arms={json.loads(l).get(\"arm\") for l in open(sys.argv[1]) if json.loads(l).get(\"ev\")==\"rep\"}
print(\",\".join(sorted(a for a in arms if a and a != sys.argv[2])))" "$dir/bench.jsonl" "$ARM")
  [ -z "$other" ] || { echo "=== REFUSE $dir already holds reps of arm(s) [$other], not [$ARM] ==="; exit 2; }
  n=$(python3 -c "
import json,sys
print(sum(1 for l in open(sys.argv[1]) if json.loads(l).get(\"kind\")==\"warm\"))" "$dir/bench.jsonl")
  [ "$n" -lt 44 ] || { echo "=== SKIP complete $dir ($n warm) ==="; exit 0; }
fi
echo "=== REGRADE2 $(date -u +%FT%TZ) chip=$CHIP $SET normal arm=$ARM ==="
timeout 21600 python3 perf/spd/bench.py --out "$dir" --chip "$CHIP" --model esmfold2-fast \
  --data "$DATA" --arm "$ARM" --inputs "$inputs" --warm 4 --seed 101 --samples 5
echo "=== REGRADE2 rc=$? $(date -u +%FT%TZ) $SET $ARM ==="
