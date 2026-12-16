#!/bin/bash
# bzx-trunk-roof chain14 (card 0): R1b op probe. T1 at Boltz-2 key (c_z 128, masked, bf16 weights) at 512 tokens:
# stage ablation to name the binding stage, then each built T1 knob alone (bit-equality + time). Runs after chain13.
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-roof
OUT=$WT/perf/bzx_roof/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-roof TT_BIO_LEVERS="+trimul_t1,+ws_l1dest"
cd "$WT" || exit 1
while kill -0 3920515 2>/dev/null; do sleep 20; done
rm -f $OUT/r1b_t1.jsonl
# ABL: 1 LN, 2 g_out mm, 4 [a|b] mm, 8 gate, 16 z reads, 32 gather, 64 writes, 512 sigmoid; 112 = every DRAM stage, 15 = every compute stage
bash "$BL" worker:bzx-trunk-roof -- timeout 1500 "$PY" perf/spd_trimul/in_t1.py --ns 512 --reps 20 --out $OUT/r1b_t1.jsonl \
  --abl 1,2,4,8,16,32,64,512,112,15,6 \
  --ab T1_SPLIT=1,T1_MCAST=1,GIN_MOVE_NB=4,GIN_MOVE_NB=8,T1_RB=4,T1_RB=16,T1_ROWS=16,T1_ROWS=8,T1_PSIG=1,T1_ZPRE=4,T1_WFL=1 \
  > $OUT/r1b_t1.log 2>&1
echo "[chain14] r1b_t1 rc=$? $(date -u +%FT%TZ)"
