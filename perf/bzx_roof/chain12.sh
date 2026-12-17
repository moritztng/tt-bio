#!/bin/bash
# bzx-trunk-roof chain12 (card 2): R2a op recheck with the depth rule, then fold A/B of triatt_tail_t_pipe on the S1 stack.
# traced, 5 ABBA pairs, benchlock, AICLK during every fold. Runs after chain11.
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-roof
OUT=$WT/perf/bzx_roof/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-roof
cd "$WT" || exit 1
mkdir -p "$OUT/keep"
while kill -0 2542654 2>/dev/null; do sleep 20; done
rm -f $OUT/r2a_tailt2.jsonl
bash "$BL" worker:bzx-trunk-roof -- timeout 900 "$PY" perf/bzx_roof/r2a_tailt.py $OUT/r2a_tailt2.jsonl > $OUT/r2a_tailt2.log 2>&1
echo "[chain12] r2a op recheck rc=$? $(date -u +%FT%TZ)"

step () {   # step <name> <levers-env> <args...>
  local name=$1 lv=$2; shift 2
  [ -f "$OUT/$name.done" ] && { echo "[chain12] skip $name"; return 0; }
  echo "[chain12] $name start $(date -u +%FT%TZ)"
  rm -f "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif
  TT_BIO_LEVERS="$lv" bash "$BL" worker:bzx-trunk-roof -- "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 \
     --tree "$WT" --size 512 --label "$name" --out "$OUT/$name.json" --trace "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "[chain12] $name rc=$rc $(date -u +%FT%TZ)"
  [ $rc -eq 0 ] && touch "$OUT/$name.done"
  for f in "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif; do
    [ -f "$f" ] && cp "$f" "$OUT/keep/${name}_$(basename "$f")"
  done
}
step r2a_pipe "+trimul_t1,+ws_l1dest" --repeat 5 --ab-lever triatt_tail_t_pipe
echo "[chain12] done $(date -u +%FT%TZ)"
