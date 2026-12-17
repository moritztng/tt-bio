#!/bin/bash
# 44-fold BH normal grade for the BZX stacks: 11 ground-truth complexes x 4 seeds (101 cold, 102-104 warm),
# plus l512 (a deep-MSA 512 crop with no truth) as the no-truth control. One arm per process, card 2, shipped
# trace default. Graded on pc with perf/spd/grade.py (--base n0 --test <arm> --mode normal).
#   n0 = Boltz-2 BH normal as shipped; s1 = +trimul_t1+ws_l1dest; s3 = +triatt_sdpa_tail; s4 = +dit_shoist+adaln_at
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
RUN=${RUN:-$WT/perf/bzx_precision/run1}
ARMS=${ARMS:-"n0 s1:L=+trimul_t1+ws_l1dest s3:L=+triatt_sdpa_tail s4:L=+dit_shoist+adaln_at"}
IN=${IN:-9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512}
cd $WT
WAIT_PID=${WAIT_PID:-}
[ -n "$WAIT_PID" ] && while kill -0 $WAIT_PID 2>/dev/null; do sleep 60; done
for arm in $ARMS; do
  name=${arm%%:*}
  [ -s $RUN/$name/c2/done ] && continue
  echo "$(date -u +%FT%TZ) start $arm"
  PYTHONPATH=$WT TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
    timeout 10800 /home/ttuser/tt-bio-dev/env/bin/python perf/spd/bench.py --model boltz2 --out $RUN/$name/c2 \
      --chip 2 --arm "$arm" --inputs $IN --seed 101 --warm 3
  rc=$?
  echo "$(date -u +%FT%TZ) end $arm rc=$rc"
  [ $rc -eq 0 ] && date -u +%FT%TZ > $RUN/$name/c2/done
done
echo "$(date -u +%FT%TZ) all arms finished"
