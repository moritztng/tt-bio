#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: after a sampscaletr lane on this chip says LANE DONE, split the served fold
# by stage (fold_timeline.py: stage-edge synchronize only, never inside the trace capture) at S=1 and
# S=<S>, so the sample-scaling delta is assigned to the sampler vs the confidence head vs the write.
# Usage: of3_timeline_chain.sh <chip> <fast|normal> <S> <lane log to wait on> [rep suffix] [order, default "1 S"]
# A replicate run passes a suffix and an A/B/B/A order such as "1 4 4 1" so the two sample counts see matched host load.
set -u
CHIP=$1 MODE=$2 S=$3 WAIT=$4 REP=${5:-} ORDER=${6:-"1 $3"}
WT=/home/ttuser/bxf/bxf-of3
PY=/home/ttuser/bzg/env/bin/python3
GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/timelineS
mkdir -p "$O"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
unset TT_BIO_LEVERS OF3_DIFFUSION_TRACE
[ "$MODE" = fast ] && F=--fast || F=
L=$O/c$CHIP-$MODE$REP.log
cd "$WT" || exit 3
until grep -q "LANE DONE\|STOP" "$WAIT" 2>/dev/null; do sleep 30; done
echo "$(date -u +%FT%TZ) chip $CHIP $MODE S=1,$S tree $(git rev-parse --short HEAD)" >> "$L"
i=0
for N in $ORDER; do
  i=$((i+1))
  g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
  [ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> "$L"; exit 4; }
  tag=${MODE:0:1}_n${N}_c$CHIP$REP${REP:+_$i}
  echo "$(date -u +%FT%TZ) start $tag" >> "$L"
  timeout 2400 $PY perf/bxf_of3/fold_timeline.py $F --reps 3 --samples $N --out "$O/$tag.json" > "$O/$tag.log" 2>&1
  echo "$(date -u +%FT%TZ) end $tag rc=$?" >> "$L"
done
echo "$(date -u +%FT%TZ) CHAIN DONE" >> "$L"
