#!/usr/bin/env bash
# bxf-orchestrator: the leg bxf-of3 owes before the atom stack lands.
# Same card, nothing armed: origin/main merge-base cd2366d73 vs branch f55b34c18.
set -u
CHIP="$1"; TARGET="$2"; MODE="$3"
PY=/home/ttuser/bzg/env/bin/python3
O=/home/ttuser/bxf/orchgate
export TT_VISIBLE_DEVICES="$CHIP" TT_BIO_LEASE_CARDS="$CHIP" TT_BIO_LEASE_HOLDER=worker:bxf-orchestrator
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache HUGGINGFACE_HUB_CACHE=/home/ttuser/bzg/cache/hf
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
FAST=""; [ "$MODE" = fast ] && FAST="--fast"
for ARM in base branch base branch; do
  case $ARM in
    base)   T=/home/ttuser/bxf/orch-of3base ;;
    branch) T=/home/ttuser/bxf/bxf-of3 ;;
  esac
  N="c${CHIP}.${TARGET}.${MODE}.${ARM}"
  I=1; while [ -e "$O/out/$N.$I.json" ]; do I=$((I+1)); done
  PYTHONPATH=$T TT_METAL_CACHE=$O/.mc-c$CHIP-$ARM \
    timeout 1800 $PY /home/ttuser/bxf/solo_card.py --tree $T --data /home/ttuser/bxf/spd-data \
    --target "$TARGET" $FAST --seed 101 --out "$O/out/$N.$I.json" >> "$O/logs/$N.log" 2>&1
  echo "rc=$? $(date -u +%FT%TZ) $N.$I clk=$(tt-smi -s 2>/dev/null | grep -i aiclk | head -1)" >> "$O/logs/ledger.txt"
done
