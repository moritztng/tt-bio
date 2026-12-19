#!/usr/bin/env bash
# bxf-orchestrator B=6 REPRODUCE leg: <chip> <name> <mode> <seed> <atomenv 1|0> <a> <b...>
set -u
CHIP="$1"; NAME="$2"; MODE="$3"; SEED="$4"; ATOM="$5"; A="$6"; shift 6
WT=/home/ttuser/bxf/orch-b6/tree
export TT_VISIBLE_DEVICES="$CHIP" TT_BIO_LEASE_CARDS="$CHIP" TT_BIO_LEASE_HOLDER=worker:bxf-orchestrator
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache HUGGINGFACE_HUB_CACHE=/home/ttuser/bzg/cache/hf
export PYTHONPATH="$WT" TT_METAL_CACHE="$WT/.metal-cache-c$CHIP"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
if [ "$ATOM" = 1 ]; then export OF3_ATOM_PAD_NP=1 OF3_ATOM_BUCKET=8; else unset OF3_ATOM_PAD_NP OF3_ATOM_BUCKET; fi
L=/home/ttuser/bxf/orch-b6/logs; O=/home/ttuser/bxf/orch-b6/out
mkdir -p "$L" "$O"
cd "$WT" || exit 1
ARGS=(--tree "$WT" --data /home/ttuser/bxf/spd-data --a "$A" --b "$@" --seed "$SEED" --out "$O/$NAME.json")
[ "$MODE" = --fast ] && ARGS+=(--fast)
timeout 7200 /home/ttuser/bzg/env/bin/python3 /home/ttuser/bxf/orch-b6/of3_batch6_lever.py "${ARGS[@]}" > "$L/$NAME.log" 2>&1
rc=$?
echo "rc=$rc $(date -u +%FT%TZ) $NAME chip=$CHIP mode=$MODE seed=$SEED atom=$ATOM a=$A" >> "$L/ledger.txt"
