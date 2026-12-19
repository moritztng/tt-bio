#!/usr/bin/env bash
# bxf-mol1: host-attribution census on one qb2 card (CARD, default 0) (profile, not a cell).
# The rate2 cells showed the fold is host-thread bound (43.1 s main-thread CPU inside a
# 47.2 s B=4 fold), so this asks WHERE that host time goes.
# It still takes benchlock.sh: it folds continuously, which would contaminate anyone
# else's timed window, and the host-time fractions it reports are only readable on a
# box that is not fighting another row for cores.
#   1) py-spy speedscope profile of warm B=1 folds, sliced to the steady window
#   2) same at B=4 (predict_many, the best rate width)
#   3) per-block census
#   4) Wave-2 float64 parity (ms/call numbers are load-sensitive; the parity is not)
set -u
WT=/home/ttuser/.coworker/wt/bxf-mol1
PY=/home/ttuser/tt-bio-dev/env/bin/python3
PYSPY=/home/ttuser/.local/bin/py-spy
RUN="${RUN:-hostprof1}"; export RUN
OUT="$WT/artifacts/bxf-mol1/$RUN"
LOG="$OUT/run.log"
: "${CARD:=0}"
CHIPLOCK=/home/ttuser/spd_qb2_chip$CARD.lock
BL=/home/ttuser/.coworker/scripts/benchlock.sh
cd "$WT" || exit 1
mkdir -p "$OUT"

export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$WT"

if [ "${1:-}" != "--inner" ]; then
  echo "=== $RUN START $(date -u +%FT%TZ) pid=$$ sha=$(git rev-parse --short HEAD) ===" >> "$LOG"
  BENCHLOCK_WAIT_S=10800 "$BL" worker:bxf-mol1 -- \
    flock "$CHIPLOCK" bash "$WT/perf/bxf_mol1/run_hostprof.sh" --inner >> "$LOG" 2>&1
  echo "=== $RUN ALL_DONE rc=$? $(date -u +%FT%TZ) ===" >> "$LOG"
  exit 0
fi

prof_leg() {           # name  width  warmup  steady  timeout
  local name="$1" width="$2" warm="$3" steady="$4" tmo="$5"
  echo "=== LEG $name START $(date -u +%FT%TZ) ==="
  timeout "$tmo" "$PYSPY" record --format speedscope --rate 100 --idle --threads \
      -o "$OUT/$name.speedscope.json" -- \
      "$PY" "$WT/perf/bxf_mol1/hostprof.py" --width "$width" --warmup "$warm" \
      --steady "$steady" --label "$name" --out "$OUT/$name.meta.json" > "$OUT/$name.log" 2>&1
  echo "=== LEG $name DONE rc=$? $(date -u +%FT%TZ) ==="
  grep -E "^\[(cold|warm|steady|hostprof)" "$OUT/$name.log" | tail -6
  if [ -s "$OUT/$name.speedscope.json" ] && [ -s "$OUT/$name.meta.json" ]; then
    "$PY" "$WT/perf/bxf_mol1/prof_summarize.py" "$OUT/$name.speedscope.json" \
        "$OUT/$name.meta.json" --out "$OUT/$name.summary.json" 2>&1 | head -45
  fi
}

prof_leg b1 1 1 2 1500
prof_leg b4 4 0 1 2100

echo "=== CENSUS START $(date -u +%FT%TZ) ==="
timeout 900 "$PY" "$WT/perf/bxf_mol1/census.py" --out "$OUT/census_normal.json" \
    > "$OUT/census_normal.log" 2>&1
echo "=== CENSUS DONE rc=$? $(date -u +%FT%TZ) ==="

echo "=== WAVE2 START $(date -u +%FT%TZ) ==="
timeout 1800 "$PY" "$WT/perf/bxf_mol1/bench_wave2.py" > "$OUT/bench_wave2.log" 2>&1
echo "=== WAVE2 DONE rc=$? $(date -u +%FT%TZ) ==="
tail -20 "$OUT/bench_wave2.log"
