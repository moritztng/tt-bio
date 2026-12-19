#!/usr/bin/env bash
# bxf-of3 COMPOSITE cell (orchestrator directive 2026-12-19T02:4xZ): what has BXF bought OpenFold3
# end to end, in one served cell with one protocol?
#
#   Arm A = the pre-BXF tree (main 287dc05c5, the SPD gapboard baseline), width 1, stock defaults.
#   Arm B = today's main (e7e289f5f), width $BWIDTH, stock defaults.
#
# 2026-12-19 06:0xZ: the orchestrator withdrew batched OpenFold3 in BOTH modes (per-target structure
# deviation up to 2.20 A normal / 4.39 A fast against the 0.60 A bar), so a width-6 arm B measures a
# configuration that cannot ship. BWIDTH defaults to 6 for the archived run; the live cell sets
# BWIDTH=1 and COMPOSITE_TAG to its own directory.
#
# Same six served targets, same chip, same process shape, A/B/B/A, two passes a leg and only pass 2
# (fully warm) is read. Both arms are read over the SAME six folds: rate.py's own rate_s drops job 1
# at width 1 but keeps all six at width 6, so the scorer sums pass-2 folds instead.
# Nothing from wk/bxf-of3 is armed: this measures what a user gets, not what is proposed.
# Each leg takes benchlock itself, so the lane never holds the box-wide lock while it waits for its booking.
set -u
exec 9>/tmp/bxf-of3-composite.lock
flock -n 9 || { echo "another copy holds the composite lane"; exit 0; }
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
TREES=/home/ttuser/bxf-of3-trees
A_SHA=287dc05c5 B_SHA=e7e289f5f
CARD=${CARD:-0}
OUT=$WT/artifacts/bxf-of3/${COMPOSITE_TAG:-composite1219}
BWIDTH=${BWIDTH:-6}
T=28VJ_512,9DBP_512,9HL2_512,9LLG_512,9LV4_512,9PCQ_512
mkdir -p "$OUT"
cd "$WT" || exit 3
export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH=
L=$OUT/abba.log

leg() {  # <mode fast|normal> <tag> <arm A|B> <width>
  local mode=$1 tag=$2 arm=$3 w=$4 sha cache f name rc n
  [ "$arm" = A ] && sha=$A_SHA || sha=$B_SHA
  cache=$TREES/.cache-$sha
  f=""; [ "$mode" = fast ] && f=--fast
  name=$mode-$tag
  mkdir -p "$cache"
  echo "$(date -u +%FT%TZ) start $name arm=$arm sha=$sha width=$w load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$L"
  for try in 1 2 3; do  # a foreign device open is waited out, never scored as a leg
    TT_METAL_CACHE=$cache /home/ttuser/.coworker/scripts/benchlock.sh bxf-of3-composite -- timeout 3000 "$PY" "$WT/perf/bxf_of3/rate.py" --tree "$TREES/$sha" \
      --data /home/ttuser/spd-data $f --width "$w" --passes 2 --samples 1 --inputs "$T" \
      --out "$OUT/$name.json" > "$OUT/$name.out" 2>&1
    rc=$?
    grep -q DeviceInUseError "$OUT/$name.out" || break
    echo "$(date -u +%FT%TZ) $name try $try: card busy, $(grep -o 'in use by [^ ]*' "$OUT/$name.out" | head -1)" >> "$L"
  done
  n=$("$PY" - "$OUT/$name.json" <<'PYEOF'
import json,sys
try:
    d=json.load(open(sys.argv[1]))
    print(sum(len(p.get("folds",[])) for p in d["passes"]))
except Exception:
    print(0)
PYEOF
)
  echo "$(date -u +%FT%TZ) end $name rc=$rc records=$n" >> "$L"
}

# Book the card through the box arbiter first. The 12-19 02:42Z run skipped this, so the SPD feed took
# card 0 between two legs (02:54Z) and every later arm-A leg died on DeviceInUseError. Re-running `add`
# each minute only moves the start earlier, and the feed starts nothing that would cross the window.
BOOK="python3 /home/ttuser/spd/feed/book.py"
while :; do
  start=$($BOOK add bxf-of3-composite "$CARD" 4800 --note "of3 composite A/B/B/A" | cut -d' ' -f1)
  [ -n "$start" ] && [ "$start" -le "$(date +%s)" ] && break
  echo "$(date -u +%FT%TZ) waiting for the card $CARD booking, starts $(date -u -d @"${start:-0}" +%TZ)" >> "$L"
  sleep 60
done
trap '$BOOK rm bxf-of3-composite >/dev/null 2>&1' EXIT
echo "$(date -u +%FT%TZ) booked card $CARD" >> "$L"

for mode in fast normal; do
  leg "$mode" a1 A 1
  leg "$mode" b1 B "$BWIDTH"
  leg "$mode" b2 B "$BWIDTH"
  leg "$mode" a2 A 1
done
echo "$(date -u +%FT%TZ) COMPOSITE LANE DONE" >> "$L"
