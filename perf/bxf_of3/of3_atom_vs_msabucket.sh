#!/usr/bin/env bash
# Is the MSA row bucket worth its grade risk, on top of the atom stack?
# The atom stack (OF3_ATOM_BUCKET=8 + OF3_ATOM_PAD_NP=1) is bit-exact on the page cell; the MSA row
# bucket is NOT (28VJ pLDDT 0.602762 -> 0.595695) and it pads real compute. So price them apart on the
# SHIPPED path (cache clear left on), six served targets, A/B/B/A, one lock hold, one process a leg.
set -u
# One copy only: the fleet tick relaunches this lane whenever it cannot see a process carrying
# it, and an ssh that fails (a rebooting box) looks exactly like that, so a second copy is a
# question of when, not if. flock makes the duplicate exit instead of interleaving legs into
# one abba.log.
exec 9>/tmp/bxf-of3-atomvsmsa.lock
flock -n 9 || { echo "another copy holds the lane lock $(date -u +%FT%TZ)" >&2; exit 0; }
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
cd "$WT" || exit 3
export PYTHONPATH="$WT"
OUT=artifacts/bxf-of3/atomvsmsa1219
mkdir -p "$OUT"
export TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bxf-of3 TT_VISIBLE_DEVICES=0
T=28VJ_512,9DBP_512,9HL2_512,9LLG_512,9LV4_512,9PCQ_512
leg() {  # <name> <msa bucket step, 0 = off>
  echo "=== $1 start $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/abba.log"
  env OF3_ATOM_BUCKET=8 OF3_ATOM_PAD_NP=1 OF3_MSA_ROW_BUCKET="$2" \
    timeout 3000 "$PY" perf/bxf_of3/served_timeline.py --tree "$WT" --data /home/ttuser/spd-data \
    --fast --samples 1 --inputs "$T" --out "$OUT/$1/res.json" > "$OUT/$1.log" 2>&1
  rc=$?
  echo "=== $1 rc=$rc $(date -u +%FT%TZ)" >> "$OUT/abba.log"
}
leg a1_atom 0
leg b1_msa  2048
leg b2_msa  2048
leg a2_atom 0
echo "ALL DONE $(date -u +%FT%TZ)" >> "$OUT/abba.log"
