#!/usr/bin/env bash
# bxf-of3: is the fast batch-vs-solo deviation a property of the CARD rather than the code?
#
# 2026-12-19. bxf-of3 reads 5.4388 A on qb2 card 1; bxf-orchestrator reads 0.4498 A on Galaxy .33
# chip 19, same tree, same members, same seed, same sampling steps. Running the ORCHESTRATOR's own
# harness verbatim on qb2 card 1 reproduced 5.4388426184534735 A to the last digit, so the harness
# is not the axis. What is left is the card/box and the metal cache. This runs one leg per
# (card, cache) so the two can be told apart: a fresh cache on the same card prices the cache, a
# second card on the same box prices the chip.
#
# Usage: of3_crossbox.sh <card> <fresh|reuse> <tag> [force_grid|native] [lever spec]
set -u
CARD=$1; CACHE=$2; TAG=$3; GRID=${4:-native}; LEVERS=${5:-}
LAND=/home/ttuser/.coworker/wt/bxf-of3-land
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=${PY:-/home/ttuser/tt-bio-dev/env/bin/python3}
O=$WT/artifacts/bxf-of3/crossharness1219
mkdir -p "$O"
L=$O/$TAG.log
exec 9>/tmp/bxf-of3-crossbox-$CARD.lock
flock -n 9 || { echo "another copy holds card $CARD"; exit 0; }
if [ "$CACHE" = fresh ]; then
  MC=$(mktemp -d /tmp/of3-mc-$TAG-XXXX)
else
  MC=$LAND/.metal-cache-c$CARD
fi
# Card 1 is this row's grant; a sibling card is a deliberate fanout, widened on this command only.
export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=1,$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_METAL_CACHE=$MC PYTHONPATH=
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export OF3_ATOM_PAD_NP=1 OF3_ATOM_BUCKET=8
if [ "$GRID" != native ]; then export TT_BIO_FORCE_GRID="$GRID"; fi
cd "$LAND" || exit 3

# The interpreter is a variable now: qb2 carries a python 3.10 env whose _ttnn.so is byte-identical
# to the Galaxy build. Record the build, and prove the probe imports THIS tree and no other tt_bio.
TTB=$(PYTHONPATH=$LAND "$PY" -c 'import tt_bio;print(tt_bio.__file__)' 2>/dev/null)
case "$TTB" in
  "$LAND"/*) ;;
  *) echo "$(date -u +%FT%TZ) $TAG ABORT tt_bio resolves to ${TTB:-nothing}, not $LAND" >> "$L"; exit 8 ;;
esac
TTNND=$("$PY" -c 'import ttnn,os;print(os.path.dirname(ttnn.__file__))' 2>/dev/null)
echo "$(date -u +%FT%TZ) $TAG interpreter=$("$PY" -V 2>&1) ttnn_dir=$TTNND ttnn_so_md5=$(md5sum "$TTNND"/_ttnn*.so 2>/dev/null | head -1 | cut -d" " -f1)" >> "$L"
echo "$(date -u +%FT%TZ) start $TAG card=$CARD grid=$GRID levers=${LEVERS:-none} cache=$CACHE($MC) tree=$(git rev-parse --short HEAD) load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$L"
ARGS=(--tree "$LAND" --data /home/ttuser/spd-data
      --a 28VJ_512 --b 9DBP_512 9HL2_512 9LLG_512 9LV4_512 9PCQ_512
      --fast --out "$O/$TAG.json")
[ -n "$LEVERS" ] && ARGS+=("--levers=$LEVERS")
timeout 3600 "$PY" "$O/of3_batch6_lever.py" "${ARGS[@]}" >> "$L" 2>&1
rc=$?
SUM=$("$PY" - "$O/$TAG.json" <<'PYEOF' 2>/dev/null
import json, sys
d = json.load(open(sys.argv[1]))
print(d.get("verdict"), d.get("aligned_rmsd_A"), d.get("max_dev_A"))
PYEOF
)
echo "$(date -u +%FT%TZ) end $TAG rc=$rc $SUM" >> "$L"
touch "$O/DONE-$TAG"
