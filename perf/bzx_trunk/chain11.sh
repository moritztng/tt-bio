#!/bin/bash
# Step 11 (TF5 close): chain 10's sweep ran outside Boltz-2's lever scope, so its "served" pair was the bare
# ladder's (q512, k256). The page cell folds under BH_LEVERS_NORMAL, which carries triatt_k1, whose ladder offers
# (q512, k512) first. This A/B toggles triatt_k1 inside the fold: it proves which pair the fold serves
# (sdpa_k_chunk_stats / sdpa_picks in the json) and prices the one-k rung at the page cell in seconds.
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-fusion
OUT=$WT/perf/bzx_trunk/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-fusion
export BENCHLOCK_WAIT_S=10800
cd "$WT" || exit 1
mkdir -p "$OUT/keep"

step () {   # step <name> <levers-env> <args...>
  local name=$1 lv=$2; shift 2
  [ -f "$OUT/$name.done" ] && { echo "[chain11] skip $name"; return 0; }
  echo "[chain11] $name start $(date -u +%FT%TZ)"
  rm -f "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif
  TT_BIO_LEVERS="$lv" bash "$BL" bzx-trunk-fusion -- "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 \
     --tree "$WT" --size 512 --label "$name" --out "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "[chain11] $name rc=$rc $(date -u +%FT%TZ)"
  [ $rc -eq 0 ] && touch "$OUT/$name.done"
  for f in "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif; do
    [ -f "$f" ] && cp "$f" "$OUT/keep/${name}_$(basename "$f")"
  done
}
step c11_k1 "" --repeat 4 --trace --ab-lever triatt_k1
echo "[chain11] done $(date -u +%FT%TZ)"
