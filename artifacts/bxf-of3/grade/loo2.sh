#!/bin/bash
# bxf-of3 pass 11: the fast stack's 9HL2 pose loss is carried by the TRUNK stack, not the DiT levers
# (pc score cache: refmemo top DockQ 0.672, trunkonly 0.046, full 0.054, no_lut2 0.046, no_hifi2 0.055).
# This leg splits the trunk stack three ways and then drops each of its 17 levers one at a time.
# One seed is enough: the flip is 0.67 vs 0.05 and reproduced on all 5 samples of every arm.
G=/home/ttuser/.coworker/wt/bxf-of3/artifacts/bxf-of3/loo2
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
G1="+triatt_sdpa_tail,+triatt_sdpa_f32s,+triatt_k1,+triatt_tail_t_pipe"
G2="+pair_trans_pb,+ws_resid,+transition_b8,+pair_ln"
G3="-trimul_t2cm,+pair_x8t,+trimul_x8,+trimul_t1_psig,+trimul_t2_psig,+trimul_t1_hrr,+trimul_bres_bh,+trimul_gin_hifi2_sn,+opm_b8"
T="+ref_memo,$G1,$G2,$G3"
log() { echo "$(date -u +%FT%TZ) loo2: $*" >> $WT/artifacts/bxf-of3/grade/coord.log; }
cd $WT || exit 3
mkdir -p $G
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bxf-of3 TT_BIO_LEASE_TIMEOUT=1800
log "start, tree $(git rev-parse --short HEAD)"
run() {
  [ -d "$G/$1/struct_9HL2_s101" ] && { log "$1 already present, skipped"; return; }
  PYTHONPATH=$WT $PY perf/spd/bench.py --model openfold3 --out "$G/$1" --chip 2 \
      --arm "$1:fast:L=$2" --inputs 9HL2 --seed 101 --warm 0 >> "$G/loo2.log" 2>&1
  log "$1 rc=$?"
}
run noG1   "+ref_memo,$G2,$G3"
run noG2   "+ref_memo,$G1,$G3"
run noG3   "+ref_memo,$G1,$G2"
run onlyG1 "+ref_memo,$G1"
run onlyG2 "+ref_memo,$G2"
run onlyG3 "+ref_memo,$G3"
# single-lever drops from the whole trunk stack
IFS=',' read -ra L <<< "$T"
for lv in "${L[@]}"; do
  [ "$lv" = "+ref_memo" ] && continue
  name="d_${lv#[+-]}"
  arm=$(echo "$T" | sed "s/,$(echo $lv | sed 's/[+-]/\\&/')\b//")
  run "$name" "$arm"
done
log "LOO2 DONE"
