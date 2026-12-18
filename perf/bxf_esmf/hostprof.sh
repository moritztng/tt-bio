#!/bin/bash
# bxf-esmf: py-spy the host threads DURING a steady-state rate run. Attaches after warmup so model
# load is out of the profile. CPU attribution, so a co-tenanted box is acceptable here.
set -u
cd /home/ttuser/.coworker/wt/bxf-esmf
OUT=artifacts/bxf-esmf/hostprof
mkdir -p "$OUT"
PY=/home/ttuser/tt-bio-dev/env/bin/python3
SPY=/home/ttuser/.local/bin/py-spy
MODE=${1:-normal}; CARD=${2:-1}; DUR=${3:-100}; SPYFLAGS=${4:-}
flag=""; [ "$MODE" = fast ] && flag="--fast"
export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
LOG=$OUT/rate-$MODE.log
$PY perf/bxf_esmf/rate.py --model esmfold2-fast $flag --duration-s $((DUR + 60)) --warmup 2 \
  --label hostprof-$MODE --out "$OUT/rate-$MODE.json" > "$LOG" 2>&1 &
RPID=$!
for i in $(seq 1 120); do grep -q "steady 0" "$LOG" 2>/dev/null && break; sleep 5; done
echo "attach $(date -u +%FT%TZ) rate pid $RPID" >> "$OUT/run.log"
$SPY record -p $RPID -d "$DUR" -f speedscope -o "$OUT/spy-$MODE.json" --threads $SPYFLAGS \
  >> "$OUT/run.log" 2>&1
echo "spy rc=$? $(date -u +%FT%TZ)" >> "$OUT/run.log"
wait $RPID
echo "rate rc=$? $(date -u +%FT%TZ)" >> "$OUT/run.log"
$PY perf/bxf_esmf/spy_agg.py "$OUT/spy-$MODE.json" --top 30 > "$OUT/agg-$MODE.txt" 2>&1
echo ALLDONE >> "$OUT/run.log"
