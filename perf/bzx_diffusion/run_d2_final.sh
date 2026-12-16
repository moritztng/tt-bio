#!/bin/bash
# Row D2 final traced A/Bs on card 0 under one quiet benchlock acquisition:
#   Leg 1 (tr_p3m_c0, 8 pairs): enhanced P3 (atom_mod: atom AdaLN + atom transition gate memo + addcmul residual,
#     48 real device programs/step removed) on TOP of P1+P2.
#   Leg 2 (tr_p123v2_c0, 6 pairs): full row D2 stack (P1+P2+enhanced P3, 192 real programs/step) vs S1+S4 baseline.
WT=/home/ttuser/.coworker/wt/bzx-diffusion-fuse
cd "$WT" || exit 1
OUT=perf/bzx_diffusion/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
CARD=${CARD:-0}
export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bzx-diffusion-fuse

run_legs() {
  set -u
  echo "=== LEG 1: P3 marginal on top of P1+P2 (8 pairs) === $(date -u +%FT%TZ)"
  TT_BIO_LEVERS="+dit_gres,dit_shard,dit_fc123g" timeout 1800 "$PY" perf/of3_4xpd/xmodel_ab.py \
    --model boltz2 --tree "$WT" --size 512 --target cdk2x2 --trace --ab-lever atom_mod --repeat 8 \
    --label tr_p3m_c0 --out "$OUT/tr_p3m_c0/ab.json"
  rc1=$?
  echo "LEG 1 rc=$rc1 $(date -u +%FT%TZ)"
  [ -s "$OUT/tr_p3m_c0/ab.json" ] && "$PY" perf/bzx_diffusion/ab_report.py "$OUT/tr_p3m_c0/ab.json"

  echo "=== LEG 2: P1+P2+P3 vs S1+S4 baseline (6 pairs) === $(date -u +%FT%TZ)"
  unset TT_BIO_LEVERS
  timeout 1800 "$PY" perf/of3_4xpd/xmodel_ab.py \
    --model boltz2 --tree "$WT" --size 512 --target cdk2x2 --trace --ab-lever dit_gres,dit_shard,dit_fc123g,atom_mod \
    --repeat 6 --label tr_p123v2_c0 --out "$OUT/tr_p123v2_c0/ab.json"
  rc2=$?
  echo "LEG 2 rc=$rc2 $(date -u +%FT%TZ)"
  [ -s "$OUT/tr_p123v2_c0/ab.json" ] && "$PY" perf/bzx_diffusion/ab_report.py "$OUT/tr_p123v2_c0/ab.json"
  return $((rc1 | rc2))
}

if [ "${1:-}" = "--inner" ]; then
  run_legs
  exit $?
fi

echo "D2 final queued $(date -u +%FT%TZ) on card $CARD"
BENCHLOCK_WAIT_S=14400 BENCHLOCK_LOAD_WAIT_S=3600 "$BL" bzx-diffusion-fuse -- bash "$WT/perf/bzx_diffusion/run_d2_final.sh" --inner
echo "D2 final done rc=$? $(date -u +%FT%TZ)"
