#!/bin/bash
set -u
WT=/home/ttuser/.coworker/wt/bzx-dit-fuse
cd "$WT" || exit 1
export TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 TT_BIO_LEASE_HOLDER=worker:bzx-dit-fuse
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/home/ttuser/tt-bio-dev/env/bin/python
OUTD="$WT/perf/bzx_ditfuse/out/final_bench_b184"
mkdir -p "$OUTD"

load1=$(cut -d" " -f1 /proc/loadavg)
echo "=== chain4_inner start $(date -u +%FT%TZ) host=$(hostname) card=$TT_VISIBLE_DEVICES head=$(git rev-parse --short HEAD) loadavg=$(cut -d" " -f1-3 /proc/loadavg) ==="
if ! awk -v l="$load1" "BEGIN{exit !(l+0 <= 2.5)}"; then
  echo "ABORT: loadavg=$load1 > 2.5 after benchlock wait; refusing contaminated measurement"
  exit 76
fi

run_leg() {
  local tag="$1"; shift
  echo "=== $tag start $(date -u +%FT%TZ) loadavg=$(cut -d" " -f1-3 /proc/loadavg) ==="
  flock /home/ttuser/spd_qb2_chip1.lock "$@"
  local rc=$?
  echo "=== $tag done rc=$rc $(date -u +%FT%TZ) loadavg=$(cut -d" " -f1-3 /proc/loadavg) ==="
  return $rc
}

# STEP0 + 2a/2b dropped 2026-12-18T09:3xZ: the stack leg A arm (levers off, same tree) IS the cell re-time,
# and per-lever deltas come from traced microbenches; one leg keeps the lock short for bxf-esmf.
run_leg "STEP2c_stack_13_g8_n8" \
  timeout 1800 "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
    --target cdk2x2 --trace --ab-lever "dit_gres_m2,dit_act_l1_tok,dit_cond_l1_b1" --repeat 8 \
    --label tr_stack_13_g8_n8 --out "$OUTD/tr_stack_13_g8_n8.json"

echo "=== chain4_inner done $(date -u +%FT%TZ) ==="
