#!/bin/bash
# bzx-trunk-roof chain13 (card 0): triatt_tail_t_pipe fold A/B at 9 pairs, then triatt_tail_pg graded on top of it.
# traced, benchlock, AICLK during every fold. CA RMSD of the pg arms vs off into out/r2a_pg_rmsd.json.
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
  [ -f "$OUT/$name.done" ] && { echo "[chain13] skip $name"; return 0; }
  echo "[chain13] $name start $(date -u +%FT%TZ)"
  rm -f "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif
  TT_BIO_LEVERS="$lv" bash "$BL" worker:bzx-trunk-roof -- "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 \
     --tree "$WT" --size 512 --label "$name" --out "$OUT/$name.json" --trace "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "[chain13] $name rc=$rc $(date -u +%FT%TZ)"
  [ $rc -eq 0 ] && touch "$OUT/$name.done"
  for f in "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif; do
    [ -f "$f" ] && cp "$f" "$OUT/keep/${name}_$(basename "$f")"
  done
}
# t_pipe again at 9 pairs (5 pairs read -0.032 s with 0.09 s spread), then pg graded on top of t_pipe.
step r2a_pipe9 "+trimul_t1,+ws_l1dest" --repeat 9 --ab-lever triatt_tail_t_pipe
step r2a_pg "+trimul_t1,+ws_l1dest,+triatt_tail_t_pipe" --repeat 5 --ab-lever triatt_tail_pg
"$PY" -I perf/bzx_roof/ca_rmsd.py "$OUT/keep" r2a_pg > "$OUT/r2a_pg_rmsd.json" 2>&1
echo "[chain13] done $(date -u +%FT%TZ)"
