#!/bin/bash
# opendde-v2-fair-tt galaxy_wh gated leader, runs inside ~/spd/galaxy/gang.sh on 8 lent chips of this box ($CHIPS).
# One gang = one short session = one size: one OpenDDE v1 512 control round, OpenDDE v2 at the first of 256 512 1024
# without out/DONE-<s> for KR rounds into opendde-v2-<s>-pool, one control round again (PROTOCOL s10). A lent gang lasts
# ~26 min between recalls, shorter than 5 rounds at 1024, so verdict.py pools the sessions, each charged the drift of
# its own two controls (D-ko-100). DONE-<s> once the sessions on this tree with both controls hold NEED clean rounds.
# A JapanFold recall ends the round (users first); the leader then requeues up to gang MAXG (env, default 60; a second
# Galaxy numbers its gangs from 101 so the collected session paths stay distinct).
# `wh.sh <G> solo` is for a chip set JapanFold will not recall (a reserve, or chips flocked by hand): each session runs
# all NEED rounds between its two controls and the leader runs the next size itself instead of queueing a gang. WH_SIZES
# limits which sizes this box runs (default all three).
# TIMING=stream (D-ko-327, PROTOCOL s10 "Free-running rate") times the OpenDDE v2 leg free-running: run.py --stream, each
# chip folds >= 5 predictions back to back, one line per chip; a size is DONE-<s>[-solo]-stream once one session on this
# tree has every chip clean. The controls stay lockstep rounds; they only measure the box's drift.
# `wh.sh <G> requeue` only queues gang G+1: job.tmpl calls it once when gang G gave up short of chips (gang.sh rc 4),
# which never starts this leader; without it the chain died silently on 11-14 (g62).
# Measured tree = gate/tree (or gate/tree.<size>), a shallow git clone of conf/opendde-v2 (its sha goes on every line).
# Harness = gate/harness when staged (run.py from a newer conf/opendde-v2, e.g. --stream over a pinned older tree;
# run.py records the sha of the tt_bio it imports, never its own), else the measured tree's own perf/.
# Files 700 (embargo).
set -u
K=$HOME/conf/opendde-v2/fair-tt/gate T=$K/tree O=$K/out G=$1 MODE=${2:-} MAXG=${MAXG:-60}
SOLO=; [ "$MODE" = solo ] && SOLO=solo
SIZES=${WH_SIZES:-256 512 1024}  # a box can be given a subset (a 2-chip reserve per size, 11-12)
# A solo leg keeps its own DONE-<s>-solo marker and counts only rounds of its own chip count: on 11-13 a 2-chip
# reserve sharing out/ with the 8-chip pool wrote DONE-1024 from its 7 rounds and stopped the pool chain.
ST=; [ "${TIMING:-lockstep}" = stream ] && ST=--stream
X=${SOLO:+-solo}${ST:+-stream} NC=$(echo ${CHIPS:-} | tr , " " | wc -w)
mkdir -p $O
# A staged tree-new (a depth-1 clone of a newer conf/opendde-v2) replaces the tree between gangs, never under a run;
# the sizes measured on the old tree are re-run on the new one (verdict.py keeps the newest sha per size).
if [ -d $K/tree-new ] && ! pgrep -f "$K/(tree|harness)/perf" >/dev/null; then
  old=$(git -C $T rev-parse --short HEAD)
  mv $T $K/tree-$old && mv $K/tree-new $T && chmod 700 $T
  for d in $O/DONE-256 $O/DONE-512 $O/DONE-1024; do [ -f $d ] && mv $d $d.$old; done
  echo "$(date -u +%FT%TZ) g$G tree $old -> $(git -C $T rev-parse --short HEAD), DONE markers moved aside" >> $O/wh.log
fi
say() { echo "$(date -u +%FT%TZ) g$G $*" >> $O/wh.log; }
next_gang() {
  left=; for x in $SIZES; do [ -f $O/DONE-$x$X ] || left="$left $x"; done
  if [ -n "$left" ] && [ $G -lt $MAXG ] && [ -n "$SOLO" ]; then
    say "solo: next size$left"; exec bash "$0" $((G+1)) solo
  elif [ -n "$left" ] && [ $G -lt $MAXG ]; then
    n=$((G+1)); case "${left# }" in 1024) mem=48 cap=18000 ;; *) mem=32 cap=10800 ;; esac
    # A 1024 session (~38 min) outlasts a JST-daytime lend (recalls at 19-29 min, 11-12), so a 1024 gang queued
    # between 23:00Z and 09:00Z (JST 08-18) is held in $K/held and moved into the pool queue at 09:00Z.
    q=$HOME/spd/pool/queue h=$(date -u +%-H) wait=0
    # gate/hold-until (an epoch, set by the row) replaces that window: hold until then, no night hold after it.
    if [ -f $K/hold-until ]; then wait=$(( $(cat $K/hold-until) - $(date +%s) ))
    else [ "${left# }" = 1024 ] && { [ $h -ge 23 ] || [ $h -lt 9 ]; } && wait=$(( $(date -u -d "$([ $h -ge 23 ] && echo tomorrow) 09:00" +%s) - $(date +%s) )); fi
    [ $wait -gt 0 ] && q=$K/held && mkdir -p $q
    for k in 1 2 3 4 5 6 7 8; do
      sed -e "s/@ID@/opendde_v2wh-g$n/" -e "s/@G@/$n/g" -e "s/@MEM@/$mem/" -e "s/@CAP@/$cap/" $K/job.tmpl \
        > $q/1-opendde-v2-fair-tt-opendde_v2wh-g$n-k$k.sh
    done
    if [ $wait -gt 0 ]; then
      setsid nohup bash -c "sleep $wait; mv $q/1-opendde-v2-fair-tt-opendde_v2wh-g$n-k*.sh $HOME/spd/pool/queue/" >/dev/null 2>&1 &
      say "held g$n for$left until $(date -u -d "+$wait sec" +%FT%TZ), timer pid $!"
    else
      say "queued g$n for$left"
    fi
  else
    [ -n "$left" ] && say "gang cap: g$G reached MAXG=$MAXG with$left still owed; raise MAXG in job.tmpl and queue g$((G+1))" || say "end, left: none"
    touch $O/END
  fi
}
[ "$MODE" = requeue ] && { say "gang gave up short of chips"; next_gang; exit 0; }
s=; for x in $SIZES; do [ -f $O/DONE-$x$X ] || { s=$x; break; }; done
[ -n "$s" ] || { say "nothing left"; exit 0; }
# A size can be pinned to its own tree: gate/tree.<size> -> tree-<sha> (D-ko-193: 1024 on a dfree tree while the
# 256/512 cells keep the tree they were measured on). Its lines carry that sha, and pooled() counts only those.
[ -e $K/tree.$s ] && T=$(readlink -f $K/tree.$s)
[ "$(stat -c %s $K/opendde_v2_rc_bf16.pt)" = 2043741899 ] || { say "checkpoint incomplete"; exit 4; }
S=$O/g$G; mkdir -p $S
say "start size $s chips $CHIPS tree $(git -C $T rev-parse --short HEAD) session $S"
cd $K/inputs
run() {  # model input size timeout out [extra...]
  local m=$1 f=$2 z=$3 tmo=$4 out=$5; shift 5
  local h=$T; [ -d $K/harness/perf ] && h=$K/harness
  TT_BIO_OPENDDE_V2_CONFORMERS=$K/ccd_table.npz PYTHONPATH=$T timeout $tmo python $h/perf/mol1/fair/run.py --model $m \
    --input $f --size $z --chips "$CHIPS" --part wh --firmware "$(cat $K/fw)" \
    --frozen-msa --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 --out $out "$@" >> $out.log 2>&1
}
f=$(ls k${s}_*.json); c=$(ls k512_*.json) sha=$(git -C $T rev-parse HEAD) NEED=6
case $s in 256) KR=5 ;; 512) KR=2 ;; *) KR=1 ;; esac
[ $s = 1024 ] && TMO=4000 || TMO=2400
# solo 1024 = cold + NEED rounds: 1355 + 6 x 1291 s on .112 (11-12, fp32 diffusion), 8400 s cut the 6th round
[ -n "$SOLO" ] && { KR=$NEED; [ $s = 1024 ] && TMO=10200 || TMO=4200; }
[ -n "$ST" ] && { KR=5 NEED=$NC; [ $s = 1024 ] && TMO=10200 || TMO=4200; }  # cold + 5 folds per chip, one session
# clean pooled rounds of size $1 on this tree in sessions whose two controls both measured
pooled() { python3 - "$O" "$1" "$sha" "$NC" "${ST:+stream}" <<'PY'
import json, sys
from pathlib import Path
o, s, sha, nc, tm = sys.argv[1:]
def lines(p):
    p = Path(p, "runs.jsonl")
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
n = 0
for k in Path(o).glob(f"g*/opendde-v2-{s}-pool"):
    ctl = [any(r.get("phase") == "measure" for r in lines(k.parent / f"opendde-512-{x}")) for x in "ab"]
    n += all(ctl) * sum(r.get("phase") == "measure" and r.get("sha") == sha and r.get("chips") == int(nc)
                        and r.get("timing", "lockstep") == (tm or "lockstep") and "discard" not in r for r in lines(k))
print(n)
PY
}
run opendde $c 512 1200 $S/opendde-512-a --rounds 1 --max-attempts 2; ra=$?
if [ $ra = 0 ] && grep -q '"phase": "measure"' $S/opendde-512-a/runs.jsonl 2>/dev/null; then
  run opendde-v2 $f $s $TMO $S/opendde-v2-$s-pool --rounds $KR --max-attempts $((KR+1)) --checkpoint $K/opendde_v2_rc_bf16.pt $ST; rk=$?
  if [ $rk = 6 ]; then  # run.py: chips stopped reporting mid-round (g401, 11-21); a control would open the hung chips
    say "size $s chip hang: $(grep -o '"chips_silent": \[[^]]*\]' $S/opendde-v2-$s-pool/runs.jsonl | tail -1), they need a reset; stopping"
    touch $O/END; exit 6
  fi
  run opendde $c 512 1200 $S/opendde-512-b --rounds 1 --max-attempts 2; rb=$?
  n=$(pooled $s)
  say "size $s rc control-a $ra opendde-v2 $rk control-b $rb, pooled rounds $n of $NEED"
  [ "$n" -ge $NEED ] && touch $O/DONE-$s$X
else
  say "control-a rc $ra without a measure round"
  # a control that fails outright (not a recall) is a harness fault: stop, the row reads it next pass
  [ $ra = 130 ] || [ $ra = 143 ] || { say "stopping: control cannot run"; touch $O/END; exit 5; }
fi
next_gang
