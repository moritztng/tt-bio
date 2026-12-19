#!/usr/bin/env bash
# bxf-of3 on qb1: split BOARD TYPE from PYTHON/TTNN BUILD for the B=6 fast disagreement.
#
# 2026-12-19. The batch-vs-solo deviation on 28VJ_512 at B=6, --fast, is deterministic per box and
# differs 12x between boxes: qb2 (p300c, python 3.12) reads 5.4388426184534735 A across two
# harnesses, two chips, two cache states and three core grids; .33 (galaxy-blackhole, python 3.10)
# reads 0.44977854801011485 A across two chips, a pinned 11x10 grid and Tensix dispatch. Harness,
# SHA, inputs, cache, chip, core grid and arch are all closed. What is left is confounded: board
# type AND interpreter/ttnn build both differ.
#
# qb1 breaks the confound: p150a (a THIRD board type) running python 3.10 like the Galaxy.
#   reads ~0.45  -> it groups by BUILD, and the board is not the axis.
#   reads ~5.44  -> it groups by box family, and the build is not the axis.
#
# Runs under benchlock so it can never contaminate a timed window: qb1 held one for bzx when this
# was written, and this row has contaminated one before.
set -u
CARD=${1:-2}
BASE=/home/ttuser/bxf-of3-crossbox
TREE=$BASE/tree
PY=/home/ttuser/tt-bio-dev/env/bin/python3
LAND_SHA=fef91a4ac
HARNESS_SHA=e3b16a4750
mkdir -p "$BASE/logs" "$BASE/out"
L=$BASE/logs/qb1-c$CARD.log
exec 9>/tmp/bxf-of3-qb1.lock
flock -n 9 || { echo "another copy holds this lane"; exit 0; }

if [ ! -d "$TREE/.git" ]; then
  echo "$(date -u +%FT%TZ) cloning" >> "$L"
  # Seed from the shared checkout for speed, then take the exact branch from origin. --no-hardlinks
  # so nothing this lane does can reach the shared repo's objects.
  git clone --no-hardlinks -q /home/ttuser/tt-bio-dev "$TREE" >> "$L" 2>&1 || exit 4
  git -C "$TREE" remote set-url origin https://github.com/moritztng/tt-bio.git >> "$L" 2>&1
fi
git -C "$TREE" fetch -q origin wk/bxf-of3-land wk/bxf-orchestrator >> "$L" 2>&1 || exit 5
git -C "$TREE" checkout -q --detach "$LAND_SHA" >> "$L" 2>&1 || exit 6
git -C "$TREE" show "$HARNESS_SHA:perf/bxf_orch/of3_batch6_lever.py" > "$BASE/of3_batch6_lever.py" 2>> "$L" || exit 7

export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_METAL_CACHE=$BASE/.metal-cache-c$CARD PYTHONPATH=
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export OF3_ATOM_PAD_NP=1 OF3_ATOM_BUCKET=8
cd "$TREE" || exit 3
echo "$(date -u +%FT%TZ) start qb1-c$CARD board=$(cat /sys/class/tenstorrent/tenstorrent!$CARD/tt_card_type 2>/dev/null) py=$("$PY" -V 2>&1) tree=$(git rev-parse --short HEAD) load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$L"
timeout 7200 /home/ttuser/.coworker/scripts/benchlock.sh bxf-of3-qb1-b6 -- \
  timeout 3600 "$PY" "$BASE/of3_batch6_lever.py" --tree "$TREE" --data /home/ttuser/spd-data \
    --a 28VJ_512 --b 9DBP_512 9HL2_512 9LLG_512 9LV4_512 9PCQ_512 \
    --fast --out "$BASE/out/qb1-c$CARD.json" >> "$L" 2>&1
rc=$?
SUM=$("$PY" - "$BASE/out/qb1-c$CARD.json" <<'PYEOF' 2>/dev/null
import json, sys
d = json.load(open(sys.argv[1]))
print(d.get("verdict"), d.get("aligned_rmsd_A"), d.get("max_dev_A"))
PYEOF
)
echo "$(date -u +%FT%TZ) end qb1-c$CARD rc=$rc $SUM" >> "$L"
touch "$BASE/DONE-qb1-c$CARD"
