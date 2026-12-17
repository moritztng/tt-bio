#!/bin/bash
# What is left in --fast once the normal set takes S1+S4 (trimul_t1, ws_l1dest, dit_shoist, adaln_at)?
# Base arm S = normal + S14. Every other arm is S plus one fast-only candidate, one process per arm
# (levers read at build), 2 rounds, the second reversed, 3 warm folds an arm, traced, benchlocked.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
OUT=$WT/perf/bzx_precision/screen4
CARD=${CARD:-2}
S14="+trimul_t1+ws_l1dest+dit_shoist+adaln_at"
mkdir -p $OUT; cd $WT
[ -n "${WAIT_PID:-}" ] && while kill -0 $WAIT_PID 2>/dev/null; do sleep 60; done
ARMS=${ARMS:-"S: S+fh2:+dit_chunk+dit_fc123g+dit_hifi2+dit_mask8+dit_shard+small_mm S+transition_b8:+transition_b8
S+opm_b8:+opm_b8 S+sdpa:+dit_sdpa+atom_sdpa S+ie_dev:+ie_dev S+lnb8:+triatt_ln_b8+triatt_ln_b8g"}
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
echo "$(date -u +%FT%TZ) screen4 done"
