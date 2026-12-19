#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: time the fast stack S3 = S2 WITHOUT trimul_gin, chained behind chip 22's screen-2 lane.
# Why: S2 passed the s512 grade, but its TM delta is -0.0154 with a 95 % CI of [-0.0332, -0.0008] (excludes
# zero on the WORSE side), docking fell 26 -> 24/44 and the same-seed top-pose deviation is 2.367 A against a
# 1.729 A A/A seed floor, i.e. the stack moves the structure MORE than a seed change does. Of S2's four
# arithmetic movers, trimul_gin moved pLDDT the most (0.5979 -> 0.5791) for the least wall (-0.058 s alone),
# so it is the worst ratio in the stack. Sub-additivity means S3 must be TIMED, never subtracted from S2.
set -u
CHIP=22
WT=/home/ttuser/bxf/bxf-of3
S3="+adaln_at,+dit_tl1,+dit_w8,+dit_sdpa_rd,+trimul_t1_il4,+dit_shoist,+pair_trans_pb,+pair_ln"
L=$WT/artifacts/bxf-of3/glx33stk/chain-s3-c$CHIP.log; mkdir -p $(dirname $L)
echo "$(date -u +%FT%TZ) chain c$CHIP fast S3 waiting on screen 2" >> $L
for i in $(seq 240); do
  grep -q "SCR LANE DONE\|STOP" $WT/artifacts/bxf-of3/glx33scr2/c$CHIP.log 2>/dev/null && break
  sleep 30
done
echo "$(date -u +%FT%TZ) screen2 done (i=$i), starting S3 ABBA" >> $L
bash $WT/perf/bxf_of3/of3_glx33_stk.sh $CHIP fast "$S3" s3
rc=$?; echo "$(date -u +%FT%TZ) S3 CHAIN DONE rc=$rc" >> $L
