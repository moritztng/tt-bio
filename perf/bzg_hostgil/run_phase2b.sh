#!/bin/bash
# Guarded Phase 2b final mirrored 300 s cell1.py --width 16 ABBA on Equinix Galaxy .33.
# All 4 booked chips (3, 4, 10, 11) run concurrently at 160 W under shared /tmp/bzg-timing.lock (LOCK_SH):
#   Chip 3  (main #82 PR):       thread -> process(default) -> process(default) -> thread
#   Chip 4  (main #82 PR):       process(default) -> thread -> thread -> process(default)
#   Chip 10 (census82 + PR):     thread -> process(default) -> process(default) -> thread
#   Chip 11 (census82 + PR):     process(default) -> thread -> thread -> process(default)
set -euo pipefail

R=/home/ttuser/bzg/bzg-hostgil
G=/home/ttuser/bzg/census/guard.sh
TDP=/home/ttuser/bzg/bzg-powercap-160w/tdpbuild/build/tdp
PY=/home/ttuser/bzg/env/bin/python
OUT=$R/out/p2b
mkdir -p "$OUT" "$R/metal-cache" "$R/metal-cache-c82" "$R/work/p2b"

# Pre-flight pod guard
g=$(bash "$G") || { echo "$(date -u +%FT%TZ) REFUSED: $g" > "$R/ALERT"; exit 3; }
echo "[preflight] guard: $g"

set_160w() {
  local chip=$1
  local out telem
  out=$(flock -w 300 /tmp/bzg-reset.lock timeout 30 "$TDP" "$chip" set 160 2>&1 | tail -1)
  telem=$(flock -w 300 /tmp/bzg-reset.lock timeout 30 "$TDP" "$chip" telem 2>&1 | tail -1)
  echo "[tdp chip=$chip] set: $out | telem: $telem"
  echo "$telem" | grep -q "tdp_limit 160 " || { echo "FAIL: chip $chip not at 160 W: $telem"; return 1; }
}

if [ "${DO_RESET:-0}" = "1" ]; then
  echo "[preflight] resetting chips 3,4,10,11..."
  env -u TT_VISIBLE_DEVICES flock -w 300 /tmp/bzg-reset.lock tt-smi -r 3,4,10,11 > "$OUT/preflight_reset.log" 2>&1 || true
fi
for c in 3 4 10 11; do
  set_160w "$c"
done

run_guarded_chip() {
  local name=$1 chip=$2 mcache=$3
  shift 3
  local log=$OUT/${name}.log status=$OUT/${name}.status
  mkdir -p "$mcache"
  (
    set -euo pipefail
    export PATH=/home/ttuser/bzg/env/bin:$PATH
    export TT_VISIBLE_DEVICES=$chip
    export TT_BIO_CACHE=/home/ttuser/bzg/cache
    export BOLTZ_CACHE=/home/ttuser/bzg/cache
    export TT_METAL_CACHE=$mcache
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

    echo "start $(date -u +%FT%TZ) chip=$chip" > "$status"
    setsid flock -w 900 "/tmp/bzg-chip-$chip.lock" \
      taskset -c "$chip,$((chip + 32))" \
      timeout 5400 bash -c "$*" >> "$log" 2>&1 < /dev/null &
    local J=$!
    echo "pid $J" >> "$status"

    while kill -0 "$J" 2>/dev/null; do
      for _ in $(seq 60); do
        sleep 5
        kill -0 "$J" 2>/dev/null || break
      done
      kill -0 "$J" 2>/dev/null || break
      if ! g=$(bash "$G"); then
        echo "$(date -u +%FT%TZ) $g" >> "$R/ALERT"
        kill -INT -"$J" 2>/dev/null || true
        sleep 20
        kill -9 -"$J" 2>/dev/null || true
        echo "killed-foreign $(date -u +%FT%TZ)" >> "$status"
        exit 4
      fi
    done
    set +e
    wait "$J"
    local rc=$?
    set -e
    local t_end
    t_end=$(flock -w 300 /tmp/bzg-reset.lock timeout 30 "$TDP" "$chip" telem 2>&1 | tail -1 || true)
    echo "[tdp-end chip=$chip] $t_end" >> "$log"
    echo "rc=$rc end $(date -u +%FT%TZ)" >> "$status"
    exit "$rc"
  ) &
  echo "[launched] $name chip=$chip wrapper_pid=$!"
}

C82_ENV="TT_METAL_RUNTIME_ROOT=/home/ttuser/.cache/tt_bio/metal_overlay/553d38b351926d9a SFPI_PATH=/home/ttuser/bzg/sfpi-7.35.3/sfpi"
COMMON="--width 16 --warmup 2 --duration-s 300 --threads 2 --timing-lock /tmp/bzg-timing.lock --timing-lock-mode sh"

# Chip 3: main #82 PR — thread -> process(default) -> process(default) -> thread
run_guarded_chip main_c3 3 "$R/metal-cache/c3" \
  "cd $R/tt-bio && $PY -u perf/bzg_cell1/cell1.py $COMMON --host-mode thread --work-dir $R/work/p2b/c3_t0 --out $OUT/c3_main_thread_0.json && \
   cd $R/tt-bio && $PY -u perf/bzg_cell1/cell1.py $COMMON --work-dir $R/work/p2b/c3_p0 --out $OUT/c3_main_proc_0.json && \
   cd $R/tt-bio && $PY -u perf/bzg_cell1/cell1.py $COMMON --work-dir $R/work/p2b/c3_p1 --out $OUT/c3_main_proc_1.json && \
   cd $R/tt-bio && $PY -u perf/bzg_cell1/cell1.py $COMMON --host-mode thread --work-dir $R/work/p2b/c3_t1 --out $OUT/c3_main_thread_1.json"

# Chip 4: main #82 PR (mirrored) — process(default) -> thread -> thread -> process(default)
run_guarded_chip main_c4 4 "$R/metal-cache/c4" \
  "cd $R/tt-bio && $PY -u perf/bzg_cell1/cell1.py $COMMON --work-dir $R/work/p2b/c4_p0 --out $OUT/c4_main_proc_0.json && \
   cd $R/tt-bio && $PY -u perf/bzg_cell1/cell1.py $COMMON --host-mode thread --work-dir $R/work/p2b/c4_t0 --out $OUT/c4_main_thread_0.json && \
   cd $R/tt-bio && $PY -u perf/bzg_cell1/cell1.py $COMMON --host-mode thread --work-dir $R/work/p2b/c4_t1 --out $OUT/c4_main_thread_1.json && \
   cd $R/tt-bio && $PY -u perf/bzg_cell1/cell1.py $COMMON --work-dir $R/work/p2b/c4_p1 --out $OUT/c4_main_proc_1.json"

# Chip 10: stacked on full census82 (e213e6cef6) — thread -> process(default) -> process(default) -> thread
run_guarded_chip c82_c10 10 "$R/metal-cache-c82/c10" \
  "cd $R/tt-bio-c82 && $C82_ENV $PY -u perf/bzg_cell1/cell1.py $COMMON --host-mode thread --work-dir $R/work/p2b/c10_t0 --out $OUT/c10_c82_thread_0.json && \
   cd $R/tt-bio-c82 && $C82_ENV $PY -u perf/bzg_cell1/cell1.py $COMMON --work-dir $R/work/p2b/c10_p0 --out $OUT/c10_c82_proc_0.json && \
   cd $R/tt-bio-c82 && $C82_ENV $PY -u perf/bzg_cell1/cell1.py $COMMON --work-dir $R/work/p2b/c10_p1 --out $OUT/c10_c82_proc_1.json && \
   cd $R/tt-bio-c82 && $C82_ENV $PY -u perf/bzg_cell1/cell1.py $COMMON --host-mode thread --work-dir $R/work/p2b/c10_t1 --out $OUT/c10_c82_thread_1.json"

# Chip 11: stacked on full census82 (e213e6cef6, mirrored) — process(default) -> thread -> thread -> process(default)
run_guarded_chip c82_c11 11 "$R/metal-cache-c82/c11" \
  "cd $R/tt-bio-c82 && $C82_ENV $PY -u perf/bzg_cell1/cell1.py $COMMON --work-dir $R/work/p2b/c11_p0 --out $OUT/c11_c82_proc_0.json && \
   cd $R/tt-bio-c82 && $C82_ENV $PY -u perf/bzg_cell1/cell1.py $COMMON --host-mode thread --work-dir $R/work/p2b/c11_t0 --out $OUT/c11_c82_thread_0.json && \
   cd $R/tt-bio-c82 && $C82_ENV $PY -u perf/bzg_cell1/cell1.py $COMMON --host-mode thread --work-dir $R/work/p2b/c11_t1 --out $OUT/c11_c82_thread_1.json && \
   cd $R/tt-bio-c82 && $C82_ENV $PY -u perf/bzg_cell1/cell1.py $COMMON --work-dir $R/work/p2b/c11_p1 --out $OUT/c11_c82_proc_1.json"

wait
echo "ALL_DONE $(date -u +%FT%TZ)" > "$OUT/phase2b.done"
