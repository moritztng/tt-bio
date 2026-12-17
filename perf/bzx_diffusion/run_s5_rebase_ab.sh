#!/bin/bash
# Rebased S5 (03f7342cb on origin/main a0e02dee4) traced A/B on qb2 card 0 under benchlock:
[ "${1:-}" = --inner ] && exec bash /home/ttuser/.coworker/wt/bzx-s5-rebase/perf/bzx_diffusion/s5_inner2.sh #--------
#   Leg 2 (tr_s5_rebase_stack_c0, 6 pairs): full S5 stack (dit_gres,dit_shard,dit_fc123g,atom_mod) on BH_LEVERS_NORMAL.
WT=/home/ttuser/.coworker/wt/bzx-s5-rebase
cd "$WT" || exit 1
OUT=perf/bzx_diffusion/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
CARD=${CARD:-0}
export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bzx-s5-rebase
export PYTHONPATH="$WT"
unset TT_BIO_LEVERS

run_legs() {
  set -u
  load1=$(cut -d" " -f1 /proc/loadavg)
  if ! awk -v a="$load1" "BEGIN{exit !(a+0 <= 3.0)}"; then
    echo "ABORT: loadavg=$load1 > 3.0 on entry; refusing contaminated timing."
    return 75
  fi
  rm -rf "$OUT/tr_s5_rebase_m_c0" "$OUT/tr_s5_rebase_stack_c0" "$OUT/tr_s5_rebase.done"
  echo "=== LEG 1: marginal atom_mod v2 on rebased main a0e02dee4 (8 pairs, 413 -> 371) === $(date -u +%FT%TZ) load=$load1"
  timeout 1800 "$PY" perf/of3_4xpd/xmodel_ab.py \
    --model boltz2 --tree "$WT" --size 512 --target cdk2x2 --trace --ab-lever atom_mod --repeat 8 \
    --label tr_s5_rebase_m_c0 --out "$OUT/tr_s5_rebase_m_c0/ab.json"
  rc1=$?
  echo "LEG 1 rc=$rc1 $(date -u +%FT%TZ) load=$(cut -d" " -f1 /proc/loadavg)"
  [ -s "$OUT/tr_s5_rebase_m_c0/ab.json" ] && "$PY" perf/bzx_diffusion/ab_report.py "$OUT/tr_s5_rebase_m_c0/ab.json"

  echo "=== LEG 2: full S5 stack on rebased main a0e02dee4 (6 pairs) === $(date -u +%FT%TZ) load=$(cut -d" " -f1 /proc/loadavg)"
  timeout 1800 "$PY" perf/of3_4xpd/xmodel_ab.py \
    --model boltz2 --tree "$WT" --size 512 --target cdk2x2 --trace --ab-lever dit_gres,dit_shard,dit_fc123g,atom_mod \
    --repeat 6 --label tr_s5_rebase_stack_c0 --out "$OUT/tr_s5_rebase_stack_c0/ab.json"
  rc2=$?
  echo "LEG 2 rc=$rc2 $(date -u +%FT%TZ) load=$(cut -d" " -f1 /proc/loadavg)"
  [ -s "$OUT/tr_s5_rebase_stack_c0/ab.json" ] && "$PY" perf/bzx_diffusion/ab_report.py "$OUT/tr_s5_rebase_stack_c0/ab.json"

  rc=$((rc1 | rc2))
  [ "$rc" -eq 0 ] && date -u +%FT%TZ > "$OUT/tr_s5_rebase.done"
  return "$rc"
}

if [ "${1:-}" = "--inner2" ];then
  run_legs
  exit $?
fi

echo "s5-rebase A/B queued $(date -u +%FT%TZ) on card $CARD"
BENCHLOCK_WAIT_S=14400 BENCHLOCK_LOAD_WAIT_S=7200 "$BL" bzx-s5-rebase -- bash "$WT/perf/bzx_diffusion/run_s5_rebase_ab.sh" --inner
rc=$?
echo "s5-rebase A/B done rc=$rc $(date -u +%FT%TZ)"
exit $rc
