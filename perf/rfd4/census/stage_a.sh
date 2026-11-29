#!/bin/bash
# Whole-design split of one RFD4 design per size on one booked QuietBox chip: design.py (the unsynced truth, with
# the cold engine build), host_split.py (synced proportions), then fair/run.py at a fixed batch and lane width.
#   stage_a.sh TREE CARD OUT [SECONDS] [SIZES]      detach it; it books the chip, waits for the window, logs to OUT/chain.log
set -u
TREE=$(realpath "${1:?tree}"); CARD=${2:?card}; OUT=$(realpath -m "${3:?out}"); SECS=${4:-5400}; SIZES=${5:-128 256 352 512}
PY=${PY:-$HOME/scratch/shipflow/venv312-69dab5fb807c/bin/python}
W=${W:-$HOME/rfd4-bundle}; IN=${IN:-$HOME/rfn-census/inputs}; BOOK="python3 $HOME/spd/feed/book.py"; OWNER=rfn-census
declare -A BATCH=([128]="32 32" [256]="8 4" [352]="8 2" [512]="16 1")   # 10-24 verdict rungs; 352 has none, b8 lane 2
mkdir -p "$OUT"; exec >>"$OUT/chain.log" 2>&1
stamp() { echo "$(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg) $*"; }
stamp "pid $$ tree $(cat "$TREE/.sha") card $CARD"
while :; do   # re-adding pulls the window earlier when the work ahead ends early
  read -r S E < <($BOOK add $OWNER "$CARD" "$SECS" --note "rfn-census RFD4 whole-design split 128-512, timing, one chip")
  [ -n "${S:-}" ] || { stamp "no window (card blocked or book down), retry in 60 s"; sleep 60; continue; }
  now=$(date +%s); [ "$S" -le "$now" ] && break
  stamp "window $(date -u -d @"$S" +%H:%MZ)-$(date -u -d @"$E" +%H:%MZ)"; sleep $(( S - now < 60 ? S - now : 60 ))
done
exec 9>"$HOME/spd_qb2_chip$CARD.lock"; flock -w 1200 9 || { stamp "lock timeout"; $BOOK rm $OWNER; exit 1; }
export PYTHONPATH=$TREE TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:rfn-census
cd "$TREE"
left() { echo $(( E - $(date +%s) )); }
for s in $SIZES; do
  for tool in design host_split; do
    [ "$(left)" -lt 300 ] && { stamp "window short, stop before $tool $s"; break 2; }
    timeout 1500 "$PY" perf/rfd4/e2e/$tool.py --spec "$IN/pdl1-$s.yaml" --weights "$W" --out "$OUT/$tool-$s" --designs 4 \
      > "$OUT/$tool-$s.log" 2>&1
    stamp "$tool $s rc=$?"
  done
done
for s in $SIZES; do
  read -r b l <<<"${BATCH[$s]}"
  [ "$(left)" -lt 600 ] && { stamp "window short, stop before batch $s"; break; }
  timeout "$(( $(left) - 60 ))" "$PY" perf/rfd4/fair/run.py --spec "$IN/pdl1-$s.yaml" --weights "$W" --out "$OUT/batch-$s" \
    --part p300c --shared-box --batch "$b" --lane-width "$l" --batches 3 --max-attempts 3 --quiet-timeout 60 > "$OUT/batch-$s.log" 2>&1
  stamp "batch $s b$b lane $l rc=$?"
done
$BOOK rm $OWNER
stamp ALLDONE
