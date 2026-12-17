#!/bin/bash
# Detached smoke + 48-fold BH normal accuracy grade + 20-CIF xcheck + B=8 xchip + locked B=8 ABBA
# for bzg-census-main64 (pair_trans_pb HiFi2 & LoFi) on Galaxy .33 (booked chips 11,16,17,18,19,28,29).
# NEVER runs tt-smi -r / glx_reset. Checks guard.sh before every launch and every 5 min.
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=${TREE:-$ROOT/tt-bio}
RUN=${RUN:-$ROOT/out/grade_ptpb1}
DATA=${DATA:-/home/ttuser/bzg/bzg-precision-graded/spd-data}
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
IN=${IN:-9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512}
WATCH_S=${WATCH_S:-300}

export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
mkdir -p "$RUN"
cd "$TREE" || exit 1
log() { echo "$(date -u +%FT%TZ) $*"; }

bash "$GUARD" || { log "NOT LAUNCHING: guard failed"; echo "guard failed" > "$RUN/STOPPED"; exit 3; }

# --- Phase 1: Multi-size HW smoke on chip 16 (~1 min) ---
if [ ! -s "$RUN/smoke.done" ]; then
    log "Phase 1: multi-size HW smoke on chip 16"
    mkdir -p "$RUN/mcache/c16"
    flock /tmp/bzg-chip-16.lock \
        taskset -c 16,48 \
        env PYTHONPATH="$TREE" TT_METAL_CACHE="$RUN/mcache/c16" \
            TT_VISIBLE_DEVICES=16 TT_BIO_LEASE_CARDS=16 \
            TT_BIO_LEASE_HOLDER=worker:bzg-census-main64 \
            timeout 600 "$PY" perf/bzg_census_main64/smoke_ptpb_hw.py \
            > "$RUN/smoke.log" 2>&1
    rc=$?
    if [ "$rc" != 0 ]; then
        log "FAIL: Phase 1 smoke exited $rc (see $RUN/smoke.log)"
        echo "smoke failed rc=$rc" > "$RUN/FAILED"
        exit 1
    fi
    date -u +%FT%TZ > "$RUN/smoke.done"
    log "Phase 1 smoke PASS"
fi

# --- Phase 2: 48-fold BH normal grade (c17=n0, c18=ptpb, c19=ptpb_lofi) + 20-CIF xcheck (c28, c29) + B=8 xchip (c11) ---
bash "$GUARD" || { log "STOP: guard failed before Phase 2"; echo "guard failed" > "$RUN/STOPPED"; exit 3; }

CHIPS=(17 18 19 28 29)
ARMS=(
    "n0"
    "ptpb:L=+pair_trans_pb"
    "ptpb_lofi:L=+pair_trans_pb+pair_trans_pb_lofi"
    "x_ptpb:L=+pair_trans_pb"
    "x_lofi:L=+pair_trans_pb+pair_trans_pb_lofi"
)
INPUTS=("$IN" "$IN" "$IN" "9TH6,9HL2" "9TH6,9HL2")
WARMS=(3 3 3 1 1)
PIDS=()

for i in "${!CHIPS[@]}"; do
    chip=${CHIPS[$i]}
    arm=${ARMS[$i]}
    name=${arm%%:*}
    inp=${INPUTS[$i]}
    warm=${WARMS[$i]}
    out=$RUN/$name/c$chip
    [ -s "$out/done" ] && { log "skip $name c$chip: already done"; continue; }
    mkdir -p "$out" "$RUN/mcache/c$chip"
    (
        flock "/tmp/bzg-chip-$chip.lock" \
            taskset -c "$chip,$((chip + 32))" \
            env PYTHONPATH="$TREE" TT_METAL_CACHE="$RUN/mcache/c$chip" \
                TT_VISIBLE_DEVICES="$chip" TT_BIO_LEASE_CARDS="$chip" \
                TT_BIO_LEASE_HOLDER=worker:bzg-census-main64 \
                timeout 14400 "$PY" perf/spd/bench.py --model boltz2 \
                --data "$DATA" --out "$out" --chip "$chip" --arm "$arm" \
                --inputs "$inp" --seed 101 --warm "$warm" > "$out/bench.log" 2>&1 \
            && date -u +%FT%TZ > "$out/done"
        log "end $name c$chip done=$([ -s "$out/done" ] && echo 1 || echo 0)"
    ) &
    PIDS+=($!)
    log "start $name c$chip pid=$! arm=$arm"
done

# Chip 11: B=8 xchip determinism + serve counter verification for both HiFi2 and LoFi
if [ ! -s "$RUN/xchip_c11.done" ]; then
    mkdir -p "$RUN/mcache/c11_h2" "$RUN/mcache/c11_lofi"
    (
        flock /tmp/bzg-chip-11.lock \
            taskset -c 11,43 \
            env PYTHONPATH="$TREE" TT_METAL_CACHE="$RUN/mcache/c11_h2" \
                TT_VISIBLE_DEVICES=11 TT_BIO_LEASE_CARDS=11 \
                TT_BIO_LEASE_HOLDER=worker:bzg-census-main64 \
                TT_BIO_LEVERS="+pair_trans_pb" \
                timeout 1800 "$PY" perf/bzg_census_main64/abba_b8.py \
                --mode xchip --repo "$TREE" --arm ptpb --batch 8 \
                --out "$RUN/xchip_ptpb_c11.json" > "$RUN/xchip_ptpb_c11.log" 2>&1 \
        && flock /tmp/bzg-chip-11.lock \
            taskset -c 11,43 \
            env PYTHONPATH="$TREE" TT_METAL_CACHE="$RUN/mcache/c11_lofi" \
                TT_VISIBLE_DEVICES=11 TT_BIO_LEASE_CARDS=11 \
                TT_BIO_LEASE_HOLDER=worker:bzg-census-main64 \
                TT_BIO_LEVERS="+pair_trans_pb+pair_trans_pb_lofi" \
                timeout 1800 "$PY" perf/bzg_census_main64/abba_b8.py \
                --mode xchip --repo "$TREE" --arm ptpb_lofi --batch 8 \
                --out "$RUN/xchip_ptpb_lofi_c11.json" > "$RUN/xchip_ptpb_lofi_c11.log" 2>&1 \
        && date -u +%FT%TZ > "$RUN/xchip_c11.done"
        log "end xchip c11 done=$([ -s "$RUN/xchip_c11.done" ] && echo 1 || echo 0)"
    ) &
    PIDS+=($!)
    log "start xchip c11 pid=$!"
fi

while :; do
    alive=0
    for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    [ "$alive" = 1 ] || break
    sleep "$WATCH_S" &
    wait $!
    if ! bash "$GUARD" >/dev/null 2>&1; then
        log "STOP: guard tripped during Phase 2"
        echo "guard tripped" > "$RUN/STOPPED"
        pkill -INT -f "perf/spd/bench.py.*--out $RUN/|abba_b8.py.*$RUN/" || true
        sleep 30
        pkill -KILL -f "perf/spd/bench.py.*--out $RUN/|abba_b8.py.*$RUN/" || true
        exit 3
    fi
    log "watch ok (Phase 2)"
done

log "Phase 2 grade + xchip finished"
date -u +%FT%TZ > "$RUN/GRADE_DONE"

# --- Phase 3: Locked 4-pair B=8 cfcb_512 ABBA on chip 16 (warms outside lock, holds lock ~32s/leg at loadavg < 10) ---
if bash "$GUARD" >/dev/null 2>&1; then
    for mode in ptpb ptpb_lofi; do
        [ -s "$RUN/abba_${mode}.done" ] && continue
        if [ "$mode" = "ptpb" ]; then
            LV="+pair_trans_pb"
        else
            LV="+pair_trans_pb+pair_trans_pb_lofi"
        fi
        log "Phase 3: locked 4-pair B=8 cfcb_512 ABBA ($mode) on chip 16"
        "$PY" perf/bzg_census_main64/abba_b8.py \
            --mode abba --repo-a "$TREE" --repo-b "$TREE" \
            --chip 16 --cores 16,48 --batch 8 --pairs 4 \
            --max-load 10.0 --quiet-wait 1200 --guard "$GUARD" \
            --levers "$LV" --out "$RUN/abba_${mode}.json" \
            > "$RUN/abba_${mode}.log" 2>&1 \
            && date -u +%FT%TZ > "$RUN/abba_${mode}.done"
        log "Phase 3 ABBA $mode done=$([ -s "$RUN/abba_${mode}.done" ] && echo 1 || echo 0)"
        bash "$GUARD" >/dev/null 2>&1 || { log "STOP: guard tripped after ABBA $mode"; echo "guard tripped" > "$RUN/STOPPED"; exit 3; }
    done
fi

log "ALL PHASES FINISHED"
date -u +%FT%TZ > "$RUN/ALL_DONE"
