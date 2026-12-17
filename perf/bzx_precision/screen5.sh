#!/bin/bash
# New bfp8 trunk levers on the normal set, on top of S14 (trimul_t1, ws_l1dest, dit_shoist, adaln_at):
#   trimul_t1b8  T1 writes a and b bfp8, so the triangle einsum reads half the bytes (il == 32 at Boltz-2's
#                (4, 8, 4) key, t1_plan, so it engages unmodified)
#   trimul_t1g8  T1 writes g_out bfp8 and the tail reads it so; needed Boltz-2's key in T1_G8_KEYS
# One process per arm (both are read when the kernel plans), 2 rounds, the second reversed, 3 warm folds, traced,
# benchlocked, card 2. An arm whose CIF is byte-identical to S did not engage.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
OUT=$WT/perf/bzx_precision/screen5
CARD=${CARD:-2}
S14="+trimul_t1+ws_l1dest+dit_shoist+adaln_at"
mkdir -p $OUT; cd $WT
[ -n "${WAIT_PID:-}" ] && while kill -0 $WAIT_PID 2>/dev/null; do sleep 60; done
ARMS=${ARMS:-"S: S+t1b8:+trimul_t1b8 S+t1g8:+trimul_t1g8 S+t1b8g8:+trimul_t1b8+trimul_t1g8"}
run(){ # label, extra spec, round
  local label=$1 extra=$2 r=$3
  local tag=${label}_r$r
  [ -s $OUT/$tag.json ] && return
  echo "$(date -u +%FT%TZ) start $tag spec=$S14$extra"
  TT_BIO_LEVERS=$S14$extra TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
  /home/ttuser/.coworker/scripts/benchlock.sh bzx-precision-graded -- \
    timeout 1200 /home/ttuser/tt-bio-dev/env/bin/python perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree $WT \
      --size 512 --trace --repeat 3 --label $tag --out $OUT/$tag/$tag.json
  echo "$(date -u +%FT%TZ) end $tag rc=$?"
  [ -s $OUT/$tag/$tag.json ] && cp $OUT/$tag/$tag.json $OUT/$tag.json
}
for a in $ARMS; do run ${a%%:*} "${a#*:}" 1; done
for a in $(echo $ARMS | tr " " "\n" | tac); do run ${a%%:*} "${a#*:}" 2; done
echo "$(date -u +%FT%TZ) screen5 done"
