#!/bin/bash
# Step 10 (TF5): time every (q_chunk, k_chunk) rung of the triangle-attention SDPA at the page cell,
# against the pair the production ladder actually serves there.
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-fusion
OUT=$WT/perf/bzx_trunk/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-fusion
export BENCHLOCK_WAIT_S=10800
cd "$WT" || exit 1
mkdir -p "$OUT"

step () {   # step <name> <levers-env> <args...>
  local name=$1 lv=$2; shift 2
  [ -f "$OUT/$name.done" ] && { echo "[chain10] skip $name"; return 0; }
  echo "[chain10] $name start $(date -u +%FT%TZ)"
  TT_BIO_LEVERS="$lv" bash "$BL" bzx-trunk-fusion -- "$PY" perf/bzx_trunk/sdpa_chunk_sweep.py \
     --out "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "[chain10] $name rc=$rc $(date -u +%FT%TZ)"
  [ $rc -eq 0 ] && touch "$OUT/$name.done"
}

# the page cell's triangle attention: 512 aa, 4 heads, head_dim 32, bf16
step c10_sdpa_sweep "" --n 512 --heads 4 --head-dim 32 --reps 7
# the same sweep with the S1 stack's levers set, in case they move the ladder's pick
step c10_sdpa_sweep_s1 "+trimul_t1,+ws_l1dest" --n 512 --heads 4 --head-dim 32 --reps 7
echo "[chain10] done $(date -u +%FT%TZ)"
