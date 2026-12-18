#!/bin/bash
# bxf-trimul: base pricing on .33. One chain per chip: launch_base.sh <chip> <job>
#   t1   in_t1.py at every c_z this row prices, real T1 then ABL 4 (no [a|b] matmul) and 96 (no gather, no writes)
#   t2   t2cm.py at every c_z
#   fold probe_arm1.py ESMFold2-Fast base, warm median of 4
set -u
D=/home/ttuser/bzg; W=$D/bxf-trimul; CHIP=$1; JOB=$2
exec >>"$W/base-$JOB-c$CHIP.log" 2>&1
echo "=== $JOB chip $CHIP start $(date -u +%FT%TZ) pid=$$ sha=$(git -C $W/wt rev-parse --short HEAD) ==="
cd "$W/wt" || exit 1
export PATH="$D/env/bin:$PATH" TT_BIO_CACHE="$D/cache" PYTHONPATH="$W/wt" TMPDIR="$W/tmp" PYTHONUNBUFFERED=1
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-trimul
R="timeout 1800 python perf/bxf_trimul/clk_run.py"
case "$JOB" in
  t1) for c in 256 320 448 512; do echo "--- c=$c $(date -u +%FT%TZ)"
        $R perf/spd_trimul/in_t1.py --c $c --hidden $c --ns 256,512 --reps 10 --abl 4,96 --out $W/t1_c$c.jsonl; echo "rc=$?"; done;;
  t2) for c in 256 320 448 512; do echo "--- c=$c $(date -u +%FT%TZ)"
        $R perf/spd_trimul/t2cm.py --c $c --ns 256,512 --reps 10 --out $W/t2_c$c.jsonl; echo "rc=$?"; done;;
  fold) timeout 3600 python perf/bxf_esmf/probe_arm1.py --out $W/fold_base.json --label base --repeat 4; echo "rc=$?";;
esac
echo "=== done $(date -u +%FT%TZ) ==="
