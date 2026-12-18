#!/bin/bash
# bxf-of3 pass 25: REDO the NORMAL atom-batching ABBA. The pass-24 normal window lost legs
# n_A1 and n_B1 to a 120 s device-lease timeout while spd-shipflow held qb2 card 0, so the
# normal delta rested on a single B/A pairing. Lease wait is raised above a neighbour job
# (row lesson 4), so a busy card is waited out instead of failing the leg.
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
O=$WT/artifacts/bxf-of3/atomb_norm
mkdir -p $O
cd $WT || exit 3
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_LEASE_TIMEOUT=3600
P=perf/bxf_of3/unshared_cond.py
B="--samples 4 --member-cond --stack cl_pad,plm,zij --unshared"
A="--samples 4 --member-cond --stack zij --unshared --atom-loop"

lane() {
  local n=$1; shift
  timeout 3000 $PY $P "$@" --out $O/$n.json > $O/$n.log 2>&1
  echo "rc=$? $(date -u +%FT%TZ)" >> $O/$n.log
}
export -f lane; export PY P O B A

~/.coworker/scripts/benchlock.sh bxf-of3 -- bash -c '
  echo "benchlock acquired $(date -u +%FT%TZ) load $(cut -d" " -f1-3 /proc/loadavg)" > $O/lock_normal.txt
  lane n_A1 $A; lane n_B1 $B; lane n_B2 $B; lane n_A2 $A'
echo "normal benchlock rc=$?" >> $O/lock_normal.txt
touch $O/DONE
