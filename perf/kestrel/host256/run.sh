#!/bin/bash
# Kestrel-only host excess at 256: warm folds of Kestrel and the v1 control on ONE chip, back to back, in the order
# kestrel, v1, kestrel (the last is the load control the first must agree with), py-spy over warm fold 2 of each.
# usage: run.sh CHIP OUT [SIZES]   SIZES default "256:k256_5sak.json"; inputs from $INP
set -u
CHIP=$1; OUT=$2; SIZES=${3:-"256:k256_5sak.json"}
TREE=$(cd "$(dirname "$0")/../../.." && pwd)
PY=${PY:-$HOME/conf/kestrel/ttbio-venv/bin/python}
CKPT=${KESTREL_CKPT:-$HOME/conf/kestrel/drop/opendde_v2_rc_bf16.pt}
INP=${INP:-$HOME/conf/kestrel/fairgpu/inputs/inputs}
ARMS=${ARMS:-"opendde-v2 opendde opendde-v2"}
SPY=${SPY:-$HOME/conf/kestrel/host256/pyspy/bin/py-spy}
umask 077; mkdir -p "$OUT"
say(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/run.log"; }
[ -x "$SPY" ] || { python3 -m venv "$(dirname "$(dirname "$SPY")")" && "$(dirname "$SPY")/pip" -q install py-spy; } >> "$OUT/run.log" 2>&1
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=${TT_BIO_LEASE_HOLDER:-worker:kestrel-host256}
export TT_BIO_KESTREL_CONFORMERS=${TT_BIO_KESTREL_CONFORMERS:-$HOME/conf/kestrel/fair/ccd_table.npz}
exec 9> "$HOME/spd/locks/chip$CHIP.lock"
flock -w 900 9 || say "chip$CHIP.lock busy after 900 s, running on the card grant anyway"
say "start chip $CHIP tree $(git -C "$TREE" rev-parse --short HEAD) arms $ARMS py-spy $("$SPY" --version 2>&1)"
cd "$INP" || exit 3
n=0
for sz in $SIZES; do for arm in $ARMS; do
  S=${sz%%:*}; J=${sz#*:}; n=$((n + 1)); R=$OUT/$S-$n-$arm
  ck=(); [ "$arm" = opendde-v2 ] && ck=(--checkpoint "$CKPT")
  say "$S $arm start load $(cut -d' ' -f1-3 /proc/loadavg)"
  PYTHONPATH=$TREE timeout 3600 "$PY" "$TREE/perf/kestrel/host256/warm_profile.py" "$R" --model $arm --input "$J" \
    --chip $CHIP --pyspy "$SPY" "${ck[@]}" > "$R.log" 2>&1
  say "$S $arm rc=$?"
done; done
PYTHONPATH=$TREE python3 "$TREE/perf/kestrel/host256/reduce.py" "$OUT" > "$OUT/reduce.log" 2>&1
say "DONE reduce rc=$?"
