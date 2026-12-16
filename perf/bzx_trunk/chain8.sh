#!/bin/bash
# Step 8: TF2, the trimul channel-chunk width on the DRAM path (`trimul_dram_chunk`, new in this
# branch). At 512 aa the trimul runs above TRIANGLE_MULT_L1_MAX_SEQ (352), so the chunk loop is
# pinned at width 32 and runs four iterations per trimul; the lever widens it to 128 (one
# iteration) under a 128 MiB DRAM footprint bound. Bit-exact by construction: the width is a
# partition of an independent-channel sum. Identical CIFs on and off are the check, not a null.
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-fusion
OUT=$WT/perf/bzx_trunk/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-fusion
cd "$WT" || exit 1
mkdir -p "$OUT/keep"

# wait for chain7 to finish its last step, so only one arm holds the card
while pgrep -f 'bash perf/bzx_trunk/chain7.sh' > /dev/null; do sleep 60; done

step () {   # step <name> <levers-env> <args...>
  local name=$1 lv=$2; shift 2
  [ -f "$OUT/$name.done" ] && { echo "[chain8] skip $name"; return 0; }
  echo "[chain8] $name start $(date -u +%FT%TZ)"
  rm -f "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif
  TT_BIO_LEVERS="$lv" bash "$BL" bzx-trunk-fusion -- "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 \
     --tree "$WT" --size 512 --label "$name" --out "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "[chain8] $name rc=$rc $(date -u +%FT%TZ)"
  [ $rc -eq 0 ] && touch "$OUT/$name.done"
  for f in "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif; do
    [ -f "$f" ] && cp "$f" "$OUT/keep/${name}_$(basename "$f")"
  done
}

step c8_dram_chunk  ""                        --repeat 5 --ab-lever trimul_dram_chunk
step c8_dram_chunk_stack "+trimul_t1,+ws_l1dest" --repeat 5 --ab-lever trimul_dram_chunk
echo "[chain8] done $(date -u +%FT%TZ)"
