#!/usr/bin/env bash
# bxf-of3: the fold_timeline.py stage split on qb1 card 1, the card this row's bar is quoted on.
#
# Run only by qb1_timeline_guard.sh, which holds benchlock and has already checked the box is
# quiet. The guard's wait is the whole point: a qb1 cell taken at load 8-13 read 8.72 s against
# 5.60 s for its neighbours and had to be thrown out (pass 39).
#
# bxf-orchestrator's condition, 09:0xZ: sample the clock DURING the fold. A split taken at the
# 800 MHz idle clock is not the bar's box, and qb1's p150a only reaches 1350 MHz under load, so
# the clock trace is part of the result rather than a label on it.
set -u
CARD=${CARD:-1}
WT=/home/ttuser/.coworker/wt/bxf-of3
TREE=${TREE:-/home/ttuser/tt-bio-dev}
PY=$TREE/env/bin/python3
O=$WT/artifacts/bxf-of3/qb1timeline
mkdir -p "$O"; L=$O/lane.log
[ -f "$WT/perf/bxf_of3/fold_timeline.py" ] || { echo "REFUSED: harness absent"; exit 2; }

LK=/tmp/bxf-of3-qb1-card$CARD.lock
exec 9>"$LK"
flock -n 9 || { echo "$(date -u +%FT%TZ) REFUSED: card $CARD already has a lane" >> "$L"; exit 7; }

export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_METAL_CACHE=$WT/.metal-cache-qb1-c$CARD OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
unset TT_BIO_LEVERS OF3_ATOM_PAD_NP OF3_ATOM_BUCKET OF3_MSA_ROW_BUCKET OF3_DIFFUSION_TRACE

# On qb1, UMD id and /dev/tenstorrent node coincide (4 cards, one board each) -- unlike .33, where
# UMD 16-23 are nodes 24-31 and UMD 24-31 are nodes 16-23 (GALAXY-CHIPS.md). Not assumed: recorded,
# so the trace can be checked against the device it claims.
CLKNODE=/sys/class/tenstorrent/tenstorrent!$CARD/tt_aiclk
echo "$(date -u +%FT%TZ) qb1 card $CARD tree=$(git -C $TREE rev-parse --short HEAD 2>/dev/null || echo unknown) clk_idle=$(cat $CLKNODE 2>/dev/null) load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$L"

clocks() {  # sample until told to stop; the fold is seconds long, so 0.25 s is plenty
  while [ -e "$O/.sampling" ]; do
    printf '%s %s\n' "$(date -u +%FT%T.%3NZ)" "$(cat $CLKNODE 2>/dev/null || echo NA)" >> "$O/aiclk-$1.tsv"
    sleep 0.25
  done
}

for mode in normal fast; do
  F=; [ "$mode" = fast ] && F=--fast
  : > "$O/aiclk-$mode.tsv"; touch "$O/.sampling"
  clocks "$mode" &
  SAMP=$!
  echo "$(date -u +%FT%TZ) start $mode" >> "$L"
  ( cd "$TREE" && PYTHONPATH=$TREE timeout 3600 $PY "$WT/perf/bxf_of3/fold_timeline.py" $F \
      --reps 3 --samples 1 --out "$O/$mode.json" ) > "$O/$mode.log" 2>&1
  rc=$?   # before any command substitution (rc_lint 1219n)
  rm -f "$O/.sampling"; wait $SAMP 2>/dev/null
  echo "$(date -u +%FT%TZ) end $mode rc=$rc" >> "$L"
  [ $rc -ne 0 ] && { echo "$(date -u +%FT%TZ) STOP $mode failed" >> "$L"; exit 6; }
  awk -v m="$mode" '$2!="NA"{v[n++]=$2; s+=$2; if(min==""||$2<min)min=$2; if($2>max)max=$2}
    END{if(n){asort(v); printf "%s AICLK n=%d min=%s median=%s max=%s mean=%.1f\n", m, n, min, v[int((n+1)/2)], max, s/n}
        else print m" AICLK no samples"}' "$O/aiclk-$mode.tsv" >> "$L" 2>/dev/null \
    || $PY - "$O/aiclk-$mode.tsv" "$mode" >> "$L" <<'PYEOF'
import sys, statistics
vals = [int(l.split()[1]) for l in open(sys.argv[1]) if len(l.split()) == 2 and l.split()[1].isdigit()]
print("%s AICLK n=%d min=%d median=%d max=%d" % (sys.argv[2], len(vals), min(vals), statistics.median(vals), max(vals)) if vals else "%s AICLK no samples" % sys.argv[2])
PYEOF
done

$PY - "$O" >> "$L" 2>&1 <<'PYEOF'
import json, statistics as st, sys
from pathlib import Path
O = Path(sys.argv[1])
for mode in ("normal", "fast"):
    f = O / ("%s.json" % mode)
    if not f.is_file():
        continue
    d = json.load(open(f))
    runs = d["synced_runs"]
    wall = st.median([r["wall_s"] for r in runs])
    out = d.get("outside_fold_s")
    print("== qb1 %s  synced wall %.3f  outside_fold %.3f" % (mode, wall, out))
    for k in runs[0]["stages"]:
        if k == "model.fold":
            continue
        s = st.median([r["stages"][k]["synced_s"] for r in runs])
        h = st.median([r["stages"][k]["host_s"] for r in runs])
        print("   %-22s synced %6.3f (host %6.3f) %5.1f%%" % (k, s, h, 100 * s / wall))
    print("   %-22s synced %6.3f %21.1f%%" % ("outside_fold", out, 100 * out / wall))
PYEOF
echo "$(date -u +%FT%TZ) LANE DONE" >> "$L"
