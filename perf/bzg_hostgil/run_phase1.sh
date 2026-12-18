#!/bin/bash
# Guarded Phase 1 launcher for bzg-hostgil on Equinix Galaxy .33 (chips 3, 4, 10, 11).
# Runs all 4 booked chips in parallel at 160 W with census guard every 5 min.
set -euo pipefail

R=/home/ttuser/bzg/bzg-hostgil
G=/home/ttuser/bzg/census/guard.sh
TDP=/home/ttuser/bzg/bzg-powercap-160w/tdpbuild/build/tdp
PY=/home/ttuser/bzg/env/bin/python
OUT=$R/out/p1
mkdir -p "$OUT" "$R/metal-cache" "$R/work/p1"

# Pre-flight pod guard
g=$(bash "$G") || { echo "$(date -u +%FT%TZ) REFUSED: $g" > "$R/ALERT"; exit 3; }
echo "[preflight] guard: $g"

# Build gilprof.so on .33
gcc -O2 -shared -fPIC -o "$R/gilprof.so" "$R/tt-bio/perf/bzg_hostgil/gilprof.c" -ldl -lpthread
echo "[preflight] built $R/gilprof.so"

set_160w() {
  local chip=$1
  local out
  out=$(flock -w 300 /tmp/bzg-reset.lock timeout 30 "$TDP" "$chip" set 160 2>&1 | tail -1)
  local telem
  telem=$(flock -w 300 /tmp/bzg-reset.lock timeout 30 "$TDP" "$chip" telem 2>&1 | tail -1)
  echo "[tdp chip=$chip] set: $out | telem: $telem"
  echo "$telem" | grep -q "tdp_limit 160 " || { echo "FAIL: chip $chip not at 160 W: $telem"; return 1; }
}

# Reset all 4 chips cleanly in one pass (if NO_RESET!=1) and enforce 160 W before launching workers
if [ "${NO_RESET:-0}" != "1" ]; then
  echo "[preflight] resetting chips 3,4,10,11..."
  env -u TT_VISIBLE_DEVICES flock -w 300 /tmp/bzg-reset.lock tt-smi -r 3,4,10,11 > "$OUT/preflight_reset.log" 2>&1 || true
fi
for c in 3 4 10 11; do
  set_160w "$c"
done

run_guarded_chip() {
  local name=$1 chip=$2
  shift 2
  local log=$OUT/${name}.log status=$OUT/${name}.status
  (
    set -euo pipefail
    export PATH=/home/ttuser/bzg/env/bin:$PATH
    export TT_VISIBLE_DEVICES=$chip
    export TT_BIO_CACHE=/home/ttuser/bzg/cache
    export BOLTZ_CACHE=/home/ttuser/bzg/cache
    export TT_METAL_CACHE=$R/metal-cache
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

    echo "start $(date -u +%FT%TZ) chip=$chip cmd=$*" > "$status"
    setsid flock -w 600 "/tmp/bzg-chip-$chip.lock" \
      taskset -c "$chip,$((chip + 32))" \
      timeout 2400 bash -c "$*" >> "$log" 2>&1 < /dev/null &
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

# Chip 3: Per-thread GIL hold/wait profile under LD_PRELOAD=gilprof.so (width-16, 2 rounds)
run_guarded_chip gil_c3 3 \
  "cd $R/tt-bio && LD_PRELOAD=$R/gilprof.so $PY perf/bzg_hostgil/probe_phase1.py --mode gil --width 16 --rounds 2 --threads 2 --work-dir $R/work/p1/gil_c3 --out $OUT/gil_c3.json"

# Chip 4: Clean bare interleaved ABBA (plain, cell_thread, cell_mp_n0, cell_mp_n10), width-16, 2 rounds
run_guarded_chip abba_c4 4 \
  "cd $R/tt-bio && $PY perf/bzg_hostgil/probe_phase1.py --mode abba --width 16 --rounds 2 --threads 2 --work-dir $R/work/p1/abba_c4 --out $OUT/abba_c4.json"

# Chip 10: Clean bare interleaved ABBA ON TOP of census82 fast to_mmcif (plain, cell_thread, cell_mp_n10)
run_guarded_chip fastcif_c10 10 \
  "cd $R/tt-bio-fastcif && $PY perf/bzg_hostgil/probe_phase1.py --mode abba --width 16 --rounds 2 --threads 2 --work-dir $R/work/p1/fastcif_c10 --out $OUT/fastcif_c10.json"

# Chip 11: End-to-end cell1.py --width 16 ABBA (thread -> process -> process -> thread, 120 s legs)
run_guarded_chip cell1_abba_c11 11 \
  "cd $R/tt-bio && \
   $PY perf/bzg_cell1/cell1.py --width 16 --warmup 2 --duration-s 120 --threads 2 --host-mode thread --work-dir $R/work/p1/c11_t0 --out $OUT/c11_thread_0.json && \
   $PY perf/bzg_cell1/cell1.py --width 16 --warmup 2 --duration-s 120 --threads 2 --host-mode process --host-nice 10 --work-dir $R/work/p1/c11_p0 --out $OUT/c11_proc_0.json && \
   $PY perf/bzg_cell1/cell1.py --width 16 --warmup 2 --duration-s 120 --threads 2 --host-mode process --host-nice 10 --work-dir $R/work/p1/c11_p1 --out $OUT/c11_proc_1.json && \
   $PY perf/bzg_cell1/cell1.py --width 16 --warmup 2 --duration-s 120 --threads 2 --host-mode thread --work-dir $R/work/p1/c11_t1 --out $OUT/c11_thread_1.json"

wait
echo "ALL_DONE $(date -u +%FT%TZ)" > "$OUT/phase1.done"
