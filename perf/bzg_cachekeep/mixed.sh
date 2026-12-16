#!/bin/bash
# Mixed-shape stream for the kept Boltz-2 program cache (row bzg-cachekeep-grade, state/bzg/CACHEKEEP.md).
# Chip $STREAM folds the 11-complex release set in ONE process, sizes alternating small/large, each complex twice
# back to back (the second fold reuses the kept cache, the next complex clears it). Chips $REFS fold every complex
# once in its own fresh process. Same seed (101), same arm (shipped default), 5 samples: every stream digest must
# equal its fresh-process digest. compare.py reads the result.
#   ROW=/home/ttuser/bzg/bzg-cachekeep-grade setsid nohup bash perf/bzg_cachekeep/mixed.sh > $ROW/mixed.log 2>&1 &
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-cachekeep-grade}
TREE=$ROW/tt-bio; PY=/home/ttuser/bzg/env/bin/python; DATA=$ROW/spd-data; RUN=${RUN:-$ROW/mixed}
STREAM=${STREAM:-0}; REFS=(${REFS:-1 2 3})
IN=${IN:-9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ}
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PATH=/home/ttuser/bzg/env/bin:$PATH
. $TREE/perf/bzg_precision/pod_lib.sh
CLAIM_N0=$(wc -l < $CLAIM)
log() { echo "$(date -u +%FT%TZ) $*"; }
why=$(foreign) && { log "NOT LAUNCHING: $why"; echo "$why" > $RUN.STOPPED; exit 3; }
mkdir -p $RUN; cd $TREE || exit 1

ORDER=$("$PY" - "$DATA" "$IN" <<'PYEOF'
import sys, yaml, pathlib
data, names = pathlib.Path(sys.argv[1]), sys.argv[2].split(",")
size = {n: sum(len(next(iter(s.values())).get("sequence", "") or "") or 1
               for s in yaml.safe_load((data / "inputs" / f"{n}.yaml").read_text())["sequences"]) for n in names}
s = sorted(names, key=size.get)
alt = [s.pop(0) if i % 2 == 0 else s.pop() for i in range(len(names))]
print(",".join(f"{n},{n}" for n in alt))
print(" ".join(f"{n}:{size[n]}" for n in alt), file=sys.stderr)
PYEOF
) || { log "ordering failed"; exit 2; }
log "stream order: $ORDER"

run() {   # chip out inputs
  local k=$1 out=$2 ins=$3
  mkdir -p $out $RUN/mcache
  [ -d $RUN/mcache/c$k ] || cp -a /home/ttuser/bzg/census/metal-cache $RUN/mcache/c$k 2>/dev/null || mkdir -p $RUN/mcache/c$k
  ( exec 8>/tmp/bzg-chip-$k.lock; flock -w 600 8 || { log "chip $k lock busy"; exit 6; }
    PYTHONPATH=$TREE TT_METAL_CACHE=$RUN/mcache/c$k TT_VISIBLE_DEVICES=$k TT_BIO_LEASE_CARDS=$k \
      TT_BIO_LEASE_HOLDER=worker:bzg-cachekeep-grade timeout 14400 taskset -c $k,$((k+32)) \
      "$PY" perf/spd/bench.py --model boltz2 --data $DATA --out $out --chip $k --arm n0 --inputs $ins \
      --seed 101 --warm 0 > $out/bench.log 2>&1; echo "rc=$?" > $out/rc )
}

P=()
run $STREAM $RUN/stream $ORDER & P+=($!)
names=(${IN//,/ })
for j in "${!REFS[@]}"; do
  ( for i in "${!names[@]}"; do
      [ $((i % ${#REFS[@]})) = $j ] || continue
      run ${REFS[$j]} $RUN/ref/${names[$i]} ${names[$i]}
    done ) & P+=($!)
done
while :; do
  alive=0; for p in "${P[@]}"; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break
  sleep 300
  why=$(foreign) && { log "FOREIGN: $why"; echo "$why" > $RUN.STOPPED
    pkill -INT -f "bench.py .*--out $RUN/"; sleep 30; pkill -KILL -f "bench.py .*--out $RUN/"; exit 4; }
done
log "end"; date -u +%FT%TZ > $RUN/done
