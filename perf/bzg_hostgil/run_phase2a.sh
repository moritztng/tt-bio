#!/bin/bash
# Guarded Phase 2a launcher for bzg-hostgil on Equinix Galaxy .33 (chips 3, 4, 10, 11).
# Runs all 4 booked chips in parallel at 160 W under shared /tmp/bzg-timing.lock (LOCK_SH),
# respecting bzg-census82's LOCK_EX legs while testing worker tuning + full census82 stacking.
set -euo pipefail

R=/home/ttuser/bzg/bzg-hostgil
G=/home/ttuser/bzg/census/guard.sh
TDP=/home/ttuser/bzg/bzg-powercap-160w/tdpbuild/build/tdp
PY=/home/ttuser/bzg/env/bin/python
OUT=$R/out/p2a
mkdir -p "$OUT" "$R/metal-cache" "$R/metal-cache-c82" "$R/work/p2a"

# Pre-flight pod guard
g=$(bash "$G") || { echo "$(date -u +%FT%TZ) REFUSED: $g" > "$R/ALERT"; exit 3; }
echo "[preflight] guard: $g"

# Rebuild gilprof.so if needed
gcc -O2 -shared -fPIC -o "$R/gilprof.so" "$R/tt-bio/perf/bzg_hostgil/gilprof.c" -ldl -lpthread
echo "[preflight] built $R/gilprof.so"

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
      timeout 3600 bash -c "$*" >> "$log" 2>&1 < /dev/null &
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

# Chip 3: worker scheduling & thread tune on clean main (#82)
run_guarded_chip tune_main_c3 3 "$R/metal-cache/c3" \
  "cd $R/tt-bio && $PY -u perf/bzg_hostgil/probe_phase1.py --mode tune --width 16 --rounds 2 --threads 2 --timing-lock /tmp/bzg-timing.lock --timing-lock-mode sh --work-dir $R/work/p2a/tune_main_c3 --out $OUT/tune_main_c3.json"

# Chip 4: worker scheduling & thread tune ON TOP OF full census82 (e213e6cef6)
run_guarded_chip tune_c82_c4 4 "$R/metal-cache-c82/c4" \
  "cd $R/tt-bio-c82 && $C82_ENV $PY -u perf/bzg_hostgil/probe_phase1.py --mode tune --width 16 --rounds 2 --threads 2 --timing-lock /tmp/bzg-timing.lock --timing-lock-mode sh --work-dir $R/work/p2a/tune_c82_c4 --out $OUT/tune_c82_c4.json"

# Chip 10: per-thread GIL hold/wait profile ON TOP OF full census82 (e213e6cef6)
run_guarded_chip gil_c82_c10 10 "$R/metal-cache-c82/c10" \
  "cd $R/tt-bio-c82 && $C82_ENV LD_PRELOAD=$R/gilprof.so $PY -u perf/bzg_hostgil/probe_phase1.py --mode gil --width 16 --rounds 2 --threads 2 --timing-lock /tmp/bzg-timing.lock --timing-lock-mode sh --work-dir $R/work/p2a/gil_c82_c10 --out $OUT/gil_c82_c10.json"

# Chip 11: end-to-end cell1.py --width 16 ABBA ON TOP OF full census82 (180 s legs, thread -> proc -> proc -> thread)
run_guarded_chip cell1_c82_c11 11 "$R/metal-cache-c82/c11" \
  "cd $R/tt-bio-c82 && $C82_ENV $PY -u perf/bzg_cell1/cell1.py --width 16 --warmup 2 --duration-s 180 --threads 2 --host-mode thread --timing-lock /tmp/bzg-timing.lock --timing-lock-mode sh --work-dir $R/work/p2a/c11_c82_t0 --out $OUT/c11_c82_thread_0.json && \
   cd $R/tt-bio-c82 && $C82_ENV $PY -u perf/bzg_cell1/cell1.py --width 16 --warmup 2 --duration-s 180 --threads 2 --host-mode process --host-nice 10 --host-threads 1 --timing-lock /tmp/bzg-timing.lock --timing-lock-mode sh --work-dir $R/work/p2a/c11_c82_p0 --out $OUT/c11_c82_proc_0.json && \
   cd $R/tt-bio-c82 && $C82_ENV $PY -u perf/bzg_cell1/cell1.py --width 16 --warmup 2 --duration-s 180 --threads 2 --host-mode process --host-nice 10 --host-threads 1 --timing-lock /tmp/bzg-timing.lock --timing-lock-mode sh --work-dir $R/work/p2a/c11_c82_p1 --out $OUT/c11_c82_proc_1.json && \
   cd $R/tt-bio-c82 && $C82_ENV $PY -u perf/bzg_cell1/cell1.py --width 16 --warmup 2 --duration-s 180 --threads 2 --host-mode thread --timing-lock /tmp/bzg-timing.lock --timing-lock-mode sh --work-dir $R/work/p2a/c11_c82_t1 --out $OUT/c11_c82_thread_1.json"

wait
echo "ALL_DONE $(date -u +%FT%TZ)" > "$OUT/phase2a.done"
