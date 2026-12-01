#!/bin/bash
# OpenDDE-v2-WC S3 digest smoke: one 1024 fold (cold + 1 warm; head groups serve only at the 1024 refiner shape) on the
# S3 tree with the s3reach counters, so the record says which of the five levers served. Not a timing.
# usage: s3_smoke.sh CARD TREE      (card 0-2; books it through ~/spd/feed/book.py)
set -u
[ "$1" = 3 ] && { echo "card 3 refused (800 MHz node)" >&2; exit 2; }
C=$1; T=$2; OUT=$HOME/conf/opendde-v2/wc-trunk/s3smoke-$(date -u +%m%dT%H%M)
OWNER=fleet-opendde-v2-wc-trunk-s3smoke; BOOK="python3 $HOME/spd/feed/book.py"
INP=$HOME/conf/opendde-v2/fairgpu/inputs/inputs; PY=$HOME/tt-bio-dev/env/bin/python
umask 077; mkdir -p "$OUT/reach" "$OUT/run/msa"; echo "$OUT" > $HOME/conf/opendde-v2/wc-trunk/LATEST_S3SMOKE
say(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/run.log"; }
while :; do
  st=$($BOOK add $OWNER $C 2700 --note "wc-trunk S3 digest smoke 1024 (numerics + lever reach, no timing)" | awk '{print $1}')
  if [ -n "$st" ] && [ "$st" -le "$(date +%s)" ] && ! fuser /dev/tenstorrent/$C >/dev/null 2>&1; then break; fi
  sleep 60
done
exec 8> "$HOME/spd_qb2_chip$C.lock"; flock 8
say "start card $C tree $T"
export TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:opendde-v2-wc-trunk
export OPENDDE_CKPT=$HOME/conf/opendde-v2/drop/opendde_v2_rc_bf16.pt S3REACH_OUT=$OUT/reach
cd "$INP" || exit 1
PYTHONPATH=$T/perf/opendde_v2/wctrunk/s3reach:$T timeout 2400 "$PY" "$T/perf/mol1/fair/run.py" --input k1024_7wux.json \
  --chips $C --part dev --out "$OUT/run" --model opendde --arm wctrunk-s3 --rounds 1 --size 1024 \
  --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 --cli-extra --diffusion_samples 5 \
  --msa_cache_only --msa_dir "$OUT/run/msa" > "$OUT/run.out" 2>&1
say "rc=$?"
$BOOK rm $OWNER >/dev/null 2>&1; say DONE
