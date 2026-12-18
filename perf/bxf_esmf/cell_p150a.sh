#!/usr/bin/env bash
# bxf-esmf: the quotable p150a cell. Both models, both modes, A-B-B-A in ONE lane on one qb1 card.
# A = what main ships on Blackhole today (the branch set minus everything this row added).
# B = the branch default. probe_arm1 records levers_live, so each leg states the set it folded under.
# AICLK is sampled DURING every fold; the bars (ESMFold2 7.45/6.69, ESMFold2-Fast 4.82/4.41) are p150a.
set -u
WT=/home/ttuser/.coworker/wt/bxf-esmf
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT=$WT/artifacts/bxf-esmf/cell
LOG=$OUT/cell.log
mkdir -p "$OUT"
cd "$WT" || exit 1
# qb1 maps TT_VISIBLE_DEVICES n -> /dev/tenstorrent/(n+1) (checked against the holders env).
# CARD overridable: card 1 is the grant, but it is often held by spd-gapboard; the queue takes a
# genuinely free sibling and widens the lease on that one command (ALWAYS-ON card fanout).
CARD=${CARD:-1}
export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=1,$CARD TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH="$WT"
SUB="-ef2_bh_knobs-ef2_dev_pair_state-ef2_dev_lm_dropout-ef2_conf_flat-trimul_t2_psig-trimul_sig_lut2-dit_shoist-dit_w8-dit_hifi2-adaln_at-dit_gres-dit_gres_n3-dit_gres_m2-dit_shoist_mm"
SUB_N="${SUB}-ws_lut2-trimul_t1b8-trimul_t1b8_il16-trimul_t1g8-trimul_bres_hifi2"
echo "=== CELL start $(date -u +%FT%TZ) pid=$$ head=$(git rev-parse --short HEAD) card=$TT_VISIBLE_DEVICES ===" >> "$LOG"
for model in esmfold2-fast esmfold2; do
  for mode in fast normal; do
    flag=""; sub="$SUB"
    [ "$mode" = normal ] && { flag="--normal"; sub="$SUB_N"; }
    for leg in a1 b1 b2 a2; do
      case $leg in a1|a2) lev="$sub";; *) lev="";; esac
      label="${model}-${mode}-${leg}"
      echo "=== LEG $label $(date -u +%FT%TZ) levers=[${lev:-default}] ===" >> "$LOG"
      timeout 3600 "$PY" perf/bxf_esmf/probe_arm1.py --model "$model" $flag --repeat 4 \
        --label "$label" --levers="$lev" --out "$OUT/$label.json" >> "$LOG" 2>&1
      echo "=== LEG rc=$? $label $(date -u +%FT%TZ) ===" >> "$LOG"
    done
  done
done
echo "=== CELL DONE $(date -u +%FT%TZ) ===" >> "$LOG"
