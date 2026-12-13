#!/bin/bash
# opendde-v2-triatt512 warm e2e A/B on one qb2 chip: frozen PROTOCOL inputs, BH normal set, base tree vs lever tree,
# one process per arm, 5 warm rounds, arms interleaved per size. Same seeds both arms (run.py: seed + round), so the
# structures pair by seed. The lever arm logs the first 8 one-program tails against float64 (TT_BIO_TRIATT_TAIL_CHECK).
# Both arms append triatt_ln's served/declined counts per process to OUT/stats-<arm>-<size>.jsonl (perf/opendde_v2/triatt_stats).
# Books the card through ~/spd/feed/book.py and waits for its window. Usage: triatt512_e2e.sh CARD BASE_TREE ON_TREE OUT [SIZES]
set -u
card=$1; base=$2; on=$3; OUT=$4; SIZES=${5:-256 512}
OWNER=fleet-opendde-v2-triatt512; BOOK="python3 $HOME/spd/feed/book.py"
PY=$HOME/conf/opendde-v2/ttbio-venv/bin/python
IN=$HOME/conf/opendde-v2/fairgpu/inputs/inputs
CK=$HOME/conf/opendde-v2/drop/opendde_v2_rc_bf16.pt
umask 077; mkdir -p "$OUT"
say(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/chain.log"; }
while :; do
  read -r start _ < <($BOOK add $OWNER "$card" 4800 --note "triatt e2e A/B $(basename $OUT)")
  [ "${start:-9999999999}" -le "$(date +%s)" ] && [ -z "$($BOOK active "$card" --except $OWNER)" ] && break
  sleep 60
done
say "window open on card $card"
exec 9> "$HOME/spd/locks/chip$card.lock"; flock -w 900 9 || say "chip$card.lock busy after 900 s, running on the booking"
export TT_BIO_OPENDDE_V2_CONFORMERS=$HOME/conf/opendde-v2/fair/ccd_table.npz
cd "$IN" || exit 1
for sz in $SIZES; do
  f=$(ls k${sz}_*.json | head -1)
  for arm in base on; do
    T=$base; [ $arm = on ] && T=$on
    chk=(); [ $arm = on ] && chk=(TT_BIO_TRIATT_TAIL_CHECK=8 TT_BIO_TRIATT_TAIL_CHECK_LOG=$OUT/tailcheck-$sz.jsonl)
    say "$arm-$sz start tree $(cat "$T/SHA") load $(cut -d' ' -f1-3 /proc/loadavg)"
    env "${chk[@]}" TRIATT_STATS_LOG=$OUT/stats-$arm-$sz.jsonl PYTHONPATH="$on/perf/opendde_v2/triatt_stats:$T" TT_VISIBLE_DEVICES="$card" TT_BIO_LEASE_CARDS="$card" \
      TT_BIO_LEASE_HOLDER=worker:opendde-v2-triatt512 \
      timeout 5400 $PY "$T/perf/mol1/fair/run.py" --model opendde-v2 --input $f --size "$sz" --chips "$card" --part dev \
      --arm triatt512-$arm --out "$OUT/$arm-$sz" --rounds 5 --max-attempts 7 --firmware 19.11.0.0 --checkpoint $CK \
      --frozen-msa --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 > "$OUT/$arm-$sz.log" 2>&1
    say "$arm-$sz rc=$?"
  done
done
$BOOK rm $OWNER >/dev/null
say ALLDONE
