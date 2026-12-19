#!/usr/bin/env bash
# Does the FULL shape-collapse stack stop the ttnn program cache clearing between served targets?
# The msabucket1219 chain varied the MSA bucket ALONE, with the atom axis still varying, so the cache
# still cleared between targets and the +0 question stayed unanswered. Here the atom stack is armed in
# BOTH arms and only OF3_MSA_ROW_BUCKET differs. Program counts are load-independent; wall times here
# are NOT quotable (no benchlock).
set -u
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
cd "$WT" || exit 3
export PYTHONPATH="$WT"
OUT=artifacts/bxf-of3/stackprog1219
mkdir -p "$OUT"
for _ in $(seq 1 120); do
  grep -q "CHAIN DONE" artifacts/bxf-of3/msabucket1219/chain.log 2>/dev/null && break
  sleep 30
done
export TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bxf-of3 TT_VISIBLE_DEVICES=0
T=28VJ_512,9DBP_512,9W3L_512
ATOM=OF3_ATOM_BUCKET=8,OF3_ATOM_PAD_NP=1
leg() {
  echo "=== $1 start $(date -u +%FT%TZ)" >> "$OUT/chain.log"
  timeout 4000 "$PY" perf/spd/bench.py --out "$OUT/$1" --chip 0 --model openfold3 \
      --inputs "$T" --warm 1 --samples 1 --arm "$2" > "$OUT/$1.log" 2>&1
  rc=$?
  reps=$(grep -c '"ev": "rep"' "$OUT/$1/bench.jsonl" 2>/dev/null || echo 0)
  echo "=== $1 rc=$rc reps=$reps $(date -u +%FT%TZ)" >> "$OUT/chain.log"
}
leg atom_only "atom:$ATOM:fast"
leg atom_msa  "stack:$ATOM,OF3_MSA_ROW_BUCKET=2048:fast"
leg atom_msa_n "stackn:$ATOM,OF3_MSA_ROW_BUCKET=2048"
echo "STACKPROG DONE $(date -u +%FT%TZ)" >> "$OUT/chain.log"
