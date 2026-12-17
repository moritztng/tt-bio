#!/bin/bash
# One device queue on card 2 for everything bzx-precision-graded still owes, in decision order. Replaces the three
# chained waiters (screen4.sh remainder, screen5.sh, grade_fast.sh) after screen4's base arm S_r1 ran co-tenanted
# (benchlock proceeded at load 10.96, warm folds 17.1 / 12.2 / 23.0 s) and so cannot price anything.
#   1. clean base S (normal + S14), shared by screen4 and screen5 (same spec)
#   2. screen5 round 1: the two new trunk bfp8 levers, the open question
#   3. screen4 round 1 remainder
#   4. 44-fold fast grade of fast - acc_off (accuracy only, untimed)
#   5. round 2 of every timed arm, reversed
# Every timed arm keeps its own benchlock log; an arm whose lock proceeded with a warning is flagged by chain_sum.py.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
CARD=2
S14="+trimul_t1+ws_l1dest+dit_shoist+adaln_at"
cd $WT
[ -n "${WAIT_PID:-}" ] && while kill -0 $WAIT_PID 2>/dev/null; do sleep 30; done
# finish the bookkeeping of the arm the old driver left running
[ -s $P/screen4/S+opm_b8_r1/S+opm_b8_r1.json ] && [ ! -s $P/screen4/S+opm_b8_r1.json ] && \
  cp $P/screen4/S+opm_b8_r1/S+opm_b8_r1.json $P/screen4/S+opm_b8_r1.json
run(){ # screen dir, label, extra spec, round
  local out=$P/$1 label=$2 extra=$3 r=$4
  local tag=${label}_r$r
  [ -s $out/$tag.json ] && return
  mkdir -p $out/$tag
  echo "$(date -u +%FT%TZ) start $1/$tag spec=$S14$extra"
  TT_BIO_LEVERS=$S14$extra TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
  /home/ttuser/.coworker/scripts/benchlock.sh bzx-precision-graded -- \
    timeout 1200 /home/ttuser/tt-bio-dev/env/bin/python perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree $WT \
      --size 512 --trace --repeat 3 --label $tag --out $out/$tag/$tag.json > $out/$tag/run.log 2>&1
  echo "$(date -u +%FT%TZ) end $1/$tag rc=$?"
  grep -h '^benchlock: WARNING' $out/$tag/run.log
  [ -s $out/$tag/$tag.json ] && cp $out/$tag/$tag.json $out/$tag.json
}
link_base(){ # screen5 shares screen4's base arm for round $1
  [ -s $P/screen4/S_r$1.json ] && [ ! -e $P/screen5/S_r$1.json ] && \
    ln -s ../screen4/S_r$1 $P/screen5/S_r$1 && ln -s ../screen4/S_r$1.json $P/screen5/S_r$1.json
}
S4="S+sdpa:+dit_sdpa+atom_sdpa S+ie_dev:+ie_dev S+lnb8:+triatt_ln_b8+triatt_ln_b8g"
S4ALL="S+fh2:+dit_chunk+dit_fc123g+dit_hifi2+dit_mask8+dit_shard+small_mm S+transition_b8:+transition_b8 S+opm_b8:+opm_b8 $S4"
S5="S+t1b8:+trimul_t1b8 S+t1g8:+trimul_t1g8 S+t1b8g8:+trimul_t1b8+trimul_t1g8"
run screen4 S "" 1; link_base 1
for a in $S5; do run screen5 ${a%%:*} "${a#*:}" 1; done
for a in $S4; do run screen4 ${a%%:*} "${a#*:}" 1; done
echo "$(date -u +%FT%TZ) start grade_fast"
WAIT_PID= bash $P/grade_fast.sh
echo "$(date -u +%FT%TZ) end grade_fast rc=$?"
for a in $(echo $S5 | tr " " "\n" | tac); do run screen5 ${a%%:*} "${a#*:}" 2; done
for a in $(echo $S4ALL | tr " " "\n" | tac); do run screen4 ${a%%:*} "${a#*:}" 2; done
run screen4 S "" 2; link_base 2
echo "$(date -u +%FT%TZ) chain done"
