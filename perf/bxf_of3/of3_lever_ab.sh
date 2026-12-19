#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: price ONE Blackhole lever that OpenFold3's sets do NOT arm, against the
# shipped set, on the page cell (512-aa cdk2x2, hostprof warm median of 4, AICLK sampled in-fold).
#   A = shipped set, B = shipped set + the arm, run A/B/B/A, one process per leg, one chip per lane.
# A lever is a DECLINE until reach proves it fired (campaign ruling 2026-12-18T11:4xZ), so the lane
# refuses to start unless every named lever resolves into the effective set, logs the resolved spec
# for each leg, and keeps hostprof's per-fold pLDDT beside the wall. Reach/latch stats come from
# reach_screen.py; this script only prices.
# Usage: of3_lever_ab.sh <chip> <fast|normal> <armname> <+lever[,+lever...]>
set -u
CHIP=$1 MODE=$2 ARM=$3 SPEC=$4
WT=/home/ttuser/bxf/bxf-of3
PY=/home/ttuser/bzg/env/bin/python3
GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/leverab
mkdir -p "$O"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p "$TT_METAL_CACHE"
[ "$MODE" = fast ] && F=--fast || F=
L=$O/c$CHIP-$ARM-$MODE.log
echo "$(date -u +%FT%TZ) chip $CHIP $MODE arm=$ARM spec=$SPEC tree $(cd $WT && git rev-parse --short HEAD)" >> "$L"

# The arm has to BE in the set before a timing means anything: a name that does not resolve scores
# as its own control and reads as a flat null.
cd "$WT" || exit 3
$PY - "$MODE" "$SPEC" >> "$L" 2>&1 <<'PYEOF'
import os, sys
os.environ.pop("TT_BIO_LEVERS", None)   # the base leg must resolve WITHOUT the arm in the env
import tt_bio.openfold3_fold as O, tt_bio.tenstorrent as T
mode, spec = sys.argv[1], sys.argv[2]
normal, fast = O.BH_MODEL_LEVERS["openfold3"]
T._FAST_MODE = (mode == "fast")          # model_levers picks the mode off this global, not an argument
base, armed = T.model_levers(normal, fast, spec=None), T.model_levers(normal, fast, spec=spec)
want = [p.lstrip("+") for p in spec.split(",") if p.startswith("+")]
missing = [w for w in want if w not in armed]
print("RESOLVED mode=%s base=%d armed=%d added=%s missing=%s"
      % (mode, len(base), len(armed), sorted(set(armed) - set(base)), missing))
sys.exit(5 if missing or not set(armed) - set(base) else 0)
PYEOF
rc=$?
[ $rc -ne 0 ] && { echo "$(date -u +%FT%TZ) STOP arm does not resolve rc=$rc" >> "$L"; exit 5; }

for leg in a1 b1 b2 a2; do
  g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
  [ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> "$L"; exit 4; }
  case $leg in a*) LV="";; *) LV="$SPEC";; esac
  tag=${MODE:0:1}_${ARM}_${leg}_c$CHIP
  echo "$(date -u +%FT%TZ) start $tag TT_BIO_LEVERS='$LV'" >> "$L"
  TT_BIO_LEVERS="$LV" timeout 2400 $PY perf/bxf_of3/hostprof.py --tree "$WT" --repeat 4 $F \
      --label "$tag" --out "$O/$tag.json" > "$O/$tag.log" 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end $tag rc=$rc" >> "$L"
done
echo "$(date -u +%FT%TZ) LANE DONE" >> "$L"
