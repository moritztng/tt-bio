#!/bin/bash
# Step 9: re-read the S1 stack levers with the diffusion trace forced on (--trace), as the page cell
# and CLI run on Blackhole. Every earlier arm folded at trace=None (shipped default).
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-fusion
OUT=$WT/perf/bzx_trunk/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-fusion
cd "$WT" || exit 1
mkdir -p "$OUT/keep"

:

step () {   # step <name> <levers-env> <args...>
  local name=$1 lv=$2; shift 2
  [ -f "$OUT/$name.done" ] && { echo "[chain9] skip $name"; return 0; }
  echo "[chain9] $name start $(date -u +%FT%TZ)"
  rm -f "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif
  TT_BIO_LEVERS="$lv" bash "$BL" bzx-trunk-fusion -- "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 \
     --tree "$WT" --size 512 --label "$name" --out "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "[chain9] $name rc=$rc $(date -u +%FT%TZ)"
  [ $rc -eq 0 ] && touch "$OUT/$name.done"
  for f in "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif; do
    [ -f "$f" ] && cp "$f" "$OUT/keep/${name}_$(basename "$f")"
  done
}

step c9_t1_trace ""           --repeat 4 --trace --ab-lever trimul_t1
step c9_ws_trace "+trimul_t1"  --repeat 4 --trace --ab-lever ws_l1dest
echo "[chain9] done $(date -u +%FT%TZ)"
