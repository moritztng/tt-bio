#!/bin/bash
# bzx-trunk-roof chain4: R1c retry of trimul_t2cm (chain3 died at device open, sysmem TT_THROW, before any fold), A/B'd ON TOP of the S1 stack
# (trimul_t1 + ws_l1dest), traced like the page cell, 5 ABBA pairs each, benchlock, AICLK during every fold.
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-roof
OUT=$WT/perf/bzx_roof/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-roof
cd "$WT" || exit 1
mkdir -p "$OUT/keep"

step () {   # step <name> <levers-env> <args...>
  local name=$1 lv=$2; shift 2
  [ -f "$OUT/$name.done" ] && { echo "[chain4] skip $name"; return 0; }
  echo "[chain4] $name start $(date -u +%FT%TZ)"
  rm -f "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif
  TT_BIO_LEVERS="$lv" bash "$BL" worker:bzx-trunk-roof -- "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 \
     --tree "$WT" --size 512 --label "$name" --out "$OUT/$name.json" --trace "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "[chain4] $name rc=$rc $(date -u +%FT%TZ)"
  [ $rc -eq 0 ] && touch "$OUT/$name.done"
  for f in "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif; do
    [ -f "$f" ] && cp "$f" "$OUT/keep/${name}_$(basename "$f")"
  done
}
step r1c_t2cm "+trimul_t1,+ws_l1dest" --repeat 5 --ab-lever trimul_t2cm
echo "[chain4] done $(date -u +%FT%TZ)"
