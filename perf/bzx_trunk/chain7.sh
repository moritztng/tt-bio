#!/bin/bash
# Step 7: confirm the three screens that read a possible win at 4+ clean pairs (pair 0 carries the
# kernel compile, so --repeat 5 and read pairs 1-4), then a guarded per-op split with the
# trimul_t1 + ws_l1dest stack on, to see where the trunk time sits once both fused kernels serve.
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-fusion
OUT=$WT/perf/bzx_trunk/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-fusion
cd "$WT" || exit 1
mkdir -p "$OUT/keep"

step () {   # step <name> <levers-env> <args...>
  local name=$1 lv=$2; shift 2
  [ -f "$OUT/$name.done" ] && { echo "[chain7] skip $name"; return 0; }
  echo "[chain7] $name start $(date -u +%FT%TZ)"
  rm -f "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif
  TT_BIO_LEVERS="$lv" bash "$BL" bzx-trunk-fusion -- "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 \
     --tree "$WT" --size 512 --label "$name" --out "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "[chain7] $name rc=$rc $(date -u +%FT%TZ)"
  [ $rc -eq 0 ] && touch "$OUT/$name.done"
  for f in "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif; do
    [ -f "$f" ] && cp "$f" "$OUT/keep/${name}_$(basename "$f")"
  done
}

PH=tt_bio.tenstorrent:TriangleMultiplication._multiply,tt_bio.tenstorrent:TriangleAttention._attend_pair,tt_bio.tenstorrent:Transition._transition,tt_bio.tenstorrent:Transition._weight_stationary,tt_bio.tenstorrent:AttentionPairBias.__call__,tt_bio.tenstorrent:OuterProductMean.__call__

step c7_head_groups ""             --repeat 5 --ab-lever triatt_head_groups
step c7_sdpa_tail   ""             --repeat 5 --ab-lever triatt_sdpa_tail
step c7_ln_resid    "+ws_l1dest"   --repeat 5 --ab-lever ws_ln_resid
step c7_split_base  ""             --repeat 2 --phases "$PH"
step c7_split_stack "+trimul_t1,+ws_l1dest" --repeat 2 --phases "$PH"
echo "[chain7] done $(date -u +%FT%TZ)"
