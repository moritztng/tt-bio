#!/bin/bash
# opendde-v2-wc-precision warm e2e A/B on qb2 (from opendde-v2-bfp8pair's chain): frozen PROTOCOL inputs, one tree, one
# process per arm, same seeds. Tree = a conf commit, extracted from the bare repo so no worktree is shared.
#   base = the tree's own BH normal set (opendde.BH_NORMAL_LEVERS)
#   ph3  = base + pair_hifi3 (refiner, expander and confidence Pairformers at HiFi3)
#   dh2  = base + dit_hifi2 (the fp32 DiT's bf16-operand linears at HiFi2)
# Waits for its qb2 booking (book.py add re-run each minute, so the start only moves earlier).
# Re-runnable: an arm whose runs.jsonl already holds a clean summary is skipped, a failed one is moved aside.
# Never opens a card someone else holds: before each arm it waits until book.py shows no other owner on the card
# and fuser shows no process on its device node.
# ARMS (optional) is the run order, e.g. "base-256 x8b8-256 base-256.2 x8b8-256.2": a ".N" suffix repeats an arm in its
# own directory, so interleaving cancels host-load drift between arms (qb2 10-11 load 43 voided a blocked 256 A/B).
# TAG (env, optional) names a second chain on the same tree: its own booking owner and out dir, e.g. a timed chain on
# a full-clock card beside a numerics-only one on a clamped card.
# Usage: [TAG=t] ab.sh CARD SHA [ROUNDS] [ARMS]
set -u
card=$1; sha=$2; rounds=${3:-3}
arms=${4:-"base-512 ph3-512 base-512.2 ph3-512.2 base-1024 ph3-1024"}
C=/home/ttuser/conf/opendde-v2
PY=$C/ttbio-venv/bin/python
IN=$C/fairgpu/inputs/inputs
CK=$C/drop/opendde_v2_rc_bf16.pt
T=$C/work/wcprec/tree-${sha:0:9}
OUT=$C/work/wcprec/ab-${sha:0:9}${TAG:+-$TAG}
OWNER=fleet-opendde-v2-wc-precision${TAG:+-$TAG}
BOOK="python3 /home/ttuser/spd/feed/book.py"
mkdir -p "$T" "$OUT"
[ -f "$T/tt_bio/__init__.py" ] || git --git-dir=/home/ttuser/conf-git/tt-bio-opendde-v2.git archive "$sha" | tar -x -C "$T" || exit 1
clean() { grep -q "\"kind\": \"summary\", \"clean\": $rounds," "$OUT/$1/runs.jsonl" 2>/dev/null; }
todo=0  # seconds owed: a 256 arm (compile + 3 warm rounds) takes ~4 min, a 512 arm ~6.5, booked at 1.5x
for a in $arms; do clean $a || case $a in *-256*) todo=$((todo + 360));; *-1024*) todo=$((todo + 2700));; *) todo=$((todo + 600));; esac; done
[ $todo -eq 0 ] && { echo ALLDONE >> "$OUT/done.txt"; exit 0; }
while :; do
  read -r start end < <($BOOK add $OWNER "$card" $((todo + 300)) --note "wcprec e2e A/B" | tail -1)
  now=$(date +%s); [ "${start:-0}" -le "$now" ] && break
  echo "$(date -u +%FT%TZ) waiting for booking start $start" >> "$OUT/chain.log"; sleep 60
done
echo "$(date -u +%FT%TZ) start card $card tree $sha" >> "$OUT/chain.log"
export TT_BIO_OPENDDE_V2_CONFORMERS=$C/fair/ccd_table.npz PYTHONPATH=$T
BH=$(cd "$T" && $PY -c "from tt_bio import opendde as o; print(','.join(sorted(o.BH_NORMAL_LEVERS)))")
cd "$IN" || exit 1
for run in $arms; do
  arm=${run%%-*}; rest=${run#*-}; sz=${rest%%.*}; f=$(ls k${sz}_*.json | head -1)
  case $arm in base) L=$BH;; ph3) L="$BH+pair_hifi3";; dh2) L="$BH+dit_hifi2";; *) exit 2;; esac
  echo "$L" > "$OUT/levers-$arm.txt"
  clean "$run" && continue
  while [ -n "$($BOOK active "$card" --except $OWNER 2>/dev/null)" ] || fuser "/dev/tenstorrent/$card" >/dev/null 2>&1; do
    echo "$(date -u +%FT%TZ) card $card held by another owner, waiting" >> "$OUT/chain.log"; sleep 60
  done
  [ -e "$OUT/$run" ] && mv "$OUT/$run" "$OUT/$run.void-$(date +%s)"
  TT_BIO_LEVERS="$L" TT_VISIBLE_DEVICES=$card TT_BIO_LEASE_CARDS=$card TT_BIO_LEASE_HOLDER=worker:opendde-v2-wc-precision \
    timeout 5400 $PY "$T/perf/mol1/fair/run.py" --model opendde-v2 --input "$f" --size "$sz" --chips "$card" --part dev \
    --arm "wcprec-$arm" --out "$OUT/$run" --rounds "$rounds" --max-attempts 7 --firmware 19.11.0.0 \
    --checkpoint "$CK" --frozen-msa --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 \
    > "$OUT/$run.log" 2>&1
  echo "$run rc=$?" >> "$OUT/done.txt"
done
$BOOK rm $OWNER
echo ALLDONE >> "$OUT/done.txt"
