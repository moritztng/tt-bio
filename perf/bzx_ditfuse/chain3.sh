#!/bin/bash
set -u
WT=/home/ttuser/.coworker/wt/bzx-dit-fuse
cd "$WT" || exit 1
OUTD="$WT/perf/bzx_ditfuse/out/final_bench"
mkdir -p "$OUTD"
PY=/home/ttuser/tt-bio-dev/env/bin/python
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-dit-fuse

export BENCHLOCK_LOAD_WAIT_S=2400
export BENCHLOCK_WAIT_S=2400
/home/ttuser/.coworker/scripts/benchlock.sh worker:bzx-dit-fuse -- "$WT/perf/bzx_ditfuse/chain3_inner.sh"
rc_bench=$?
echo "=== benchlock exited rc=$rc_bench $(date -u +%FT%TZ) ==="

echo "=== Multi-size bit-exact + no-OOM smoke (S=256, S=768, S=1024) $(date -u +%FT%TZ) ==="
for S in 256 768 1024; do
  timeout 600 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size "$S" \
    --target cdk2x2 --trace --ab-lever "dit_gres_m2,dit_act_l1_tok,dit_cond_l1_b1" --repeat 1 \
    --label "smoke_s${S}_stack13" --out "$OUTD/smoke_s${S}_stack13.json"
  echo "rc=$? smoke_s${S}_stack13 $(date -u +%FT%TZ)"
done

echo "=== Fresh Tracy step profile on origin/main 901ce25a1 $(date -u +%FT%TZ) ==="
( export TT_METAL_HOME=/home/ttuser/tt-metal-b2z
  export PYTHONPATH=$WT:$TT_METAL_HOME/ttnn:$TT_METAL_HOME/tools:$TT_METAL_HOME
  unset LD_LIBRARY_PATH
  export PATH=/home/ttuser/tt-bio-dev/env/bin:$PATH
  rm -rf "$OUTD/prof_main901"
  timeout 1800 $PY -m tracy -r --no-op-info-cache --op-support-count 60000 -o "$OUTD/prof_main901" -- \
    perf/bzx_d3/step_census.py --mode profile --reps 3 --warm-steps 4 --recycles 0 --out "$OUTD/prof_main901.json" )
echo "rc=$? prof_main901 $(date -u +%FT%TZ)"
env PYTHONPATH=$WT $PY perf/bzx_d3/step_report.py "$OUTD/prof_main901" --reps 3 --out "$OUTD/split_main901.json" \
  > "$OUTD/split_main901.txt" 2>&1
echo "rc=$? split_main901 $(date -u +%FT%TZ)"

date -u +%FT%TZ > "$OUTD/DONE"
echo "=== chain3 ALL DONE rc_bench=$rc_bench $(date -u +%FT%TZ) ==="
