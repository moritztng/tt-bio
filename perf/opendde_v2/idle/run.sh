#!/bin/bash
# Unprofiled stage split of warm OpenDDE v2 folds, one chip: split.py per size (cold + warm timed + sync-probe folds).
# usage: run.sh CHIP OUT [SIZES]   SIZES default "256:k256_5sak.json 1024:<1024 input>"; inputs from $INP
set -u
CHIP=$1; OUT=$2; SIZES=${3:-"256:k256_5sak.json"}
TREE=$(cd "$(dirname "$0")/../../.." && pwd)
PY=${PY:-$HOME/conf/opendde-v2/ttbio-venv/bin/python}
CKPT=${OPENDDE_V2_CKPT:-$HOME/conf/opendde-v2/drop/opendde_v2_rc_bf16.pt}
INP=${INP:-$HOME/conf/opendde-v2/fairgpu/inputs/inputs}
umask 077; mkdir -p "$OUT"
say(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/run.log"; }
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=${TT_BIO_LEASE_HOLDER:-worker:opendde-v2-wc-idle}
export TT_BIO_OPENDDE_V2_CONFORMERS=${TT_BIO_OPENDDE_V2_CONFORMERS:-$HOME/conf/opendde-v2/fair/ccd_table.npz}
exec 9> "$HOME/spd/locks/chip$CHIP.lock"
flock -w 900 9 || { say "chip$CHIP.lock busy after 900 s, not running"; exit 4; }
say "start chip $CHIP tree $(cat "$TREE/.sha" 2>/dev/null || git -C "$TREE" rev-parse --short HEAD) sizes $SIZES"
cd "$INP" || exit 3
for sz in $SIZES; do
  S=${sz%%:*}; J=${sz#*:}; R=$OUT/$S
  W=${WARM_OVERRIDE:-2}; [ -z "${WARM_OVERRIDE:-}" ] && [ "$S" -ge 1024 ] && W=1
  say "$S start load $(cut -d' ' -f1-3 /proc/loadavg)"
  PYTHONPATH=$TREE timeout 7200 "$PY" "$TREE/perf/opendde_v2/idle/split.py" "$R" --model opendde-v2 --input "$J" \
    --chip "$CHIP" --checkpoint "$CKPT" --warm $W --probe ${PROBE:-1} > "$R.log" 2>&1
  say "$S rc=$?"
done
