#!/bin/bash
# opendde-v2-fair-tt BH re-time: retime.sh CARD FIX TAG [JOB...]. Books CARD (plus CARDS=a,b,c when the neighbours must sit
# idle so their load cannot sag the clock, D-wc-99), waits for the window and for every booked card to be free, checks
# conf/opendde-v2 carries FIX, runs the jobs (default: the three control-bracketed gate cells) through qb2arm.sh on
# conf/opendde-v2 as it then is, logs to retime_TAG.log ("arm rc" line = done, read by tick.d/collect_on_done.sh on pc)
# and drops the booking. Jobs may pin a conf commit (model:input@sha); WT= picks the harness.
# WAITFIX=1: do not book until conf/opendde-v2 carries FIX (polled every 5 min, gives up after WAITFIX_S, default 24 h).
# Clean rule (D-wc-99): a OpenDDE v2 leg whose warm rounds dip below MINCLK MHz (default 1200) or carry more than MAXFOREIGN
# foreign cores (default 1) is an artifact. It moves to $F/artifact-<session>/ so the verdict never reads it, and the
# leg reruns with a trailing control, at most RERUN times (default 2); a leg still dirty after that is not written.
C=$1 FIX=$2 TAG=$3; shift 3
J=(${@:-opendde:k512_9fm7.json opendde-v2:k512_9fm7.json opendde:k512_9fm7.json opendde-v2:k256_5sak.json opendde:k512_9fm7.json opendde-v2:k1024_7wux.json opendde:k512_9fm7.json})
F=/home/ttuser/conf/opendde-v2/fair; export WT=${WT:-/home/ttuser/.coworker/wt/opendde-v2-fair-tt}
B="python3 /home/ttuser/spd/feed/book.py"; O_=fleet-opendde-v2-fair-tt; CS=${CARDS:-$C}
exec >> $F/retime_$TAG.log 2>&1
echo "waiter pid $$ card $C cards $CS fix $FIX $(date -u +%FT%TZ)"
carries() { git -C $WT fetch -q conf && git -C $WT merge-base --is-ancestor $FIX conf/opendde-v2; }
if [ -n "$WAITFIX" ]; then
  end=$(( $(date +%s) + ${WAITFIX_S:-86400} ))
  until carries; do
    [ $(date +%s) -lt $end ] || { echo "conf/opendde-v2 still lacks $FIX after ${WAITFIX_S:-86400} s, abort"; exit 3; }
    echo "wait fix $(date -u +%FT%TZ): conf/opendde-v2 $(git -C $WT rev-parse --short conf/opendde-v2) lacks $FIX"; sleep 300
  done
  echo "conf/opendde-v2 $(git -C $WT rev-parse --short conf/opendde-v2) carries $FIX $(date -u +%FT%TZ)"
fi
# NOTBEFORE=epoch: sleep without booking until then, so a quiet-box slot is not held idle (and lapsed) for hours.
while [ $(date +%s) -lt ${NOTBEFORE:-0} ]; do sleep 60; done
# A taker re-runs `add` while it waits (book.py docstring): the start only moves earlier, and a window that lapsed
# while someone else held the card is re-booked instead of waited on forever (03:38Z 11-16 window lost that way).
D=${DUR:-9600}; N="opendde-v2-fair-tt BH re-time $FIX ($TAG)"
busy() { local c; for c in ${CS//,/ }; do
  $B active $c --except $O_ >/dev/null || fuser /dev/tenstorrent/$c >/dev/null 2>&1 && return 0; done; return 1; }
# TAKEN=1 (D-wc-100): OWNER already holds CARDS through `book.py take` (an orchestrator-arbitrated window); do not re-add,
# which would requeue it behind every booking the take moved. Only wait for the folds in flight to leave the cards.
if [ -n "$TAKEN" ]; then while busy; do echo "wait cards $CS $(date -u +%FT%TZ): taken window, folds in flight"; sleep 60; done; else
while :; do
  s=$($B add $O_ $CS $D --note "$N" | cut -d' ' -f1)
  [ -n "$s" ] || { echo "book.py add failed, abort"; exit 2; }
  if [ $(date +%s) -ge $s ] && ! busy; then break; fi
  echo "wait cards $CS $(date -u +%FT%TZ): booking $(date -u -d @$s +%FT%TZ)"; sleep 60
done; fi
git -C $WT fetch -q conf
if [[ " ${J[*]}" == *@* ]]; then  # jobs pin their own conf commit (@sha): FIX only has to exist
  git -C $WT cat-file -e $FIX^{commit} || { echo "no commit $FIX in conf, abort"; exit 3; }
else carries || { echo "conf/opendde-v2 $(git -C $WT rev-parse --short conf/opendde-v2) lacks $FIX, abort"; exit 3; }; fi
O=$F/gate-p300c-c$C-$(date -u +%Y%m%dT%H%MZ); echo "launch $O on conf/opendde-v2 $(git -C $WT rev-parse --short conf/opendde-v2) $(date -u +%FT%TZ)"
bash $F/qb2arm.sh $C $O "${J[@]}"; rc=$?
# dirty LEG: prints "<job> <why>" for each OpenDDE v2 leg dir in $O whose warm rounds break the clean rule
dirty() { python3 - "$O" ${MINCLK:-1200} ${MAXFOREIGN:-1} <<'EOF'
import json, pathlib, sys
o, lo, hi = pathlib.Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
for r in sorted(o.glob("opendde-v2-*/runs.jsonl")):
    w = [json.loads(l) for l in r.read_text().splitlines() if '"warm"' in l]
    w = [x for x in w if x.get("kind") == "warm"]
    if not w:
        continue
    clk = min(x.get("aiclk_min_mhz") or x.get("aiclk_mhz") or 0 for x in w)
    fc = max(x.get("foreign_cores_median") or 0 for x in w)
    if clk < lo or fc > hi:
        print(r.parent.name, f"{w[0]['input']} min_aiclk={clk} foreign={fc}")
EOF
}
# A rerun keeps the leg's pin: runs.jsonl names only the input file, so map it back to its job (model:input@sha).
declare -A PIN; for j in "${J[@]}"; do [[ $j == opendde-v2:* ]] && { k=${j#opendde-v2:}; PIN[${k%@*}]=$j; }; done
for n in $(seq ${RERUN:-2}); do
  bad=$(dirty); [ -n "$bad" ] || break
  mkdir -p $F/artifact-$(basename $O); rj=()
  while read -r leg inp why; do
    echo "artifact $leg ($why), rerun $n $(date -u +%FT%TZ)"
    mv $O/$leg $O/$leg.log $F/artifact-$(basename $O)/ 2>/dev/null; rj+=("${PIN[$inp]:-opendde-v2:$inp}")
  done <<< "$bad"
  bash $F/qb2arm.sh $C $O "${rj[@]}" opendde:k512_9fm7.json; rc=$?
done
bad=$(dirty)  # still dirty after the last rerun: kept out of the verdict too, the cell stays on its older line
[ -n "$bad" ] && { mkdir -p $F/artifact-$(basename $O); echo "still dirty after ${RERUN:-2} reruns, not written: $bad"
  while read -r leg _; do mv $O/$leg $O/$leg.log $F/artifact-$(basename $O)/ 2>/dev/null; done <<< "$bad"; }
echo "arm rc $rc $(date -u +%FT%TZ)"; $B rm $O_
