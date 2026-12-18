#!/bin/bash
# bxf-of3 pass 24: price the atom legs BATCHED across members (one encoder/decoder call over a
# member axis of cl_pad/plm) against the looped atom legs that _denoise_members runs today.
# qb2 physical card 0 (this row's grant). Functional leg unlocked, timed ABBA legs under benchlock.
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
O=$WT/artifacts/bxf-of3/atomb
mkdir -p $O
cd $WT || exit 3
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bxf-of3
P=perf/bxf_of3/unshared_cond.py
B="--samples 4 --member-cond --stack cl_pad,plm,zij --unshared"
A="--samples 4 --member-cond --stack zij --unshared --atom-loop"

lane() {  # name, extra args...
  local n=$1; shift
  timeout 1500 $PY $P "$@" --out $O/$n.json > $O/$n.log 2>&1
  rc=$?
  echo "rc=$rc $(date -u +%FT%TZ)" >> $O/$n.log
  return $rc
}

# 1) parity, unlocked, same card: members are COPIES of one target, so stacking cl_pad/plm must
# return the shared arm's pLDDT bit for bit. func_bf (full B shape) already ran: 0.624241.
lane par_sh --fast --samples 4 --reps 1
lane par_cl --fast --samples 4 --member-cond --stack cl_pad,plm --reps 1
lane par_al --fast $A --reps 1

# 2) timed ABBA, one benchlock window per mode
export -f lane; export PY P O B A
~/.coworker/scripts/benchlock.sh bxf-of3 -- bash -c '
  echo "benchlock acquired $(date -u +%FT%TZ) load $(cut -d" " -f1-3 /proc/loadavg)" > $O/lock_fast.txt
  lane f_A1 --fast $A; lane f_B1 --fast $B; lane f_B2 --fast $B; lane f_A2 --fast $A'
echo "fast benchlock rc=$?" >> $O/lock_fast.txt
~/.coworker/scripts/benchlock.sh bxf-of3 -- bash -c '
  echo "benchlock acquired $(date -u +%FT%TZ) load $(cut -d" " -f1-3 /proc/loadavg)" > $O/lock_normal.txt
  lane n_A1 $A; lane n_B1 $B; lane n_B2 $B; lane n_A2 $A'
echo "normal benchlock rc=$?" >> $O/lock_normal.txt
touch $O/DONE
