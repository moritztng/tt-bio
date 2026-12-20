#!/usr/bin/env bash
# Fresh census + paired lever screens + whole-design batch/lane/trace/heads probes on qb1 card 3.
# Runs inside our booked qb1 card 3 window (BOOK_START..BOOK_END) with flock protection and hard stop margin.
set -uo pipefail

CARD="${CARD:-3}"
BOOK_START="${BOOK_START:-1797549758}"
BOOK_END="${BOOK_END:-1797555158}"
STOP_AT=$((BOOK_END - 120))

TREE="/home/ttuser/scratch/rfn-bh-small/tree"
OUT="/home/ttuser/scratch/rfn-bh-small/out"
PY="/home/ttuser/rfd4-fair/env/bin/python"
WEIGHTS="/home/ttuser/rfd4-fair/bundle"
SPEC128="/home/ttuser/rfd4-fair/inputs/pdl1-128.yaml"
SPEC256="/home/ttuser/rfd4-fair/inputs/pdl1-256.yaml"

mkdir -p "$OUT"
export TT_VISIBLE_DEVICES="$CARD"
export PYTHONPATH="$TREE"
export TT_BIO_RFD4_WEIGHTS="$WEIGHTS"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" >&2; }

now=$(date +%s)
if (( now < BOOK_START )); then
    wait_s=$((BOOK_START - now + 3))
    log "Waiting ${wait_s}s for booking start ($(date -u -d @${BOOK_START} +%H:%M:%SZ)) on qb1 card $CARD"
    sleep "$wait_s"
fi

# Wait until no foreign process holds /dev/tenstorrent/$CARD (polite handoff)
while fuser "/dev/tenstorrent/$CARD" >/dev/null 2>&1; do
    if (( $(date +%s) >= STOP_AT )); then
        log "ABORT: stop deadline reached while waiting for card $CARD to clear"
        exit 1
    fi
    log "Card $CARD still busy; waiting 5s..."
    sleep 5
done

# Hold flock while using card $CARD
exec 9>"/tmp/spd_qb1_card${CARD}.lock"
if ! flock -w 60 9; then
    log "ABORT: could not acquire /tmp/spd_qb1_card${CARD}.lock"
    exit 1
fi

check_time() {
    local left=$((STOP_AT - $(date +%s)))
    if (( left < 90 )); then
        log "STOP_AT margin reached (${left}s left); stopping cleanly."
        return 1
    fi
    return 0
}

run_step() {
    local name="$1"; shift
    check_time || return 1
    local tlim="$1"; shift
    local left=$((STOP_AT - $(date +%s)))
    if (( tlim > left )); then tlim="$left"; fi
    log "=== START $name (timeout ${tlim}s, left ${left}s) ==="
    timeout "$tlim" "$@"
    local rc=$?
    log "=== END $name (rc=$rc) ==="
    return 0
}

log "Starting rfn-bh-small census+screen on qb1 card $CARD, commit $(cd "$TREE" && git rev-parse --short HEAD 2>/dev/null || echo snapshot)"

# ==============================================================================
# PHASE 1: Fresh per-op census + eager vs traced pass timing across widths
# ==============================================================================
for pair in "128 32" "128 64" "128 128" "256 8" "256 16" "256 32"; do
    read -r N B <<<"$pair"
    run_step "census_${N}_b${B}" 360 \
        "$PY" "$TREE/perf/rfd4/g2small/census.py" \
        --weights "$WEIGHTS" --n "$N" --batch "$B" --reps 12 \
        --out "$OUT/census_${N}_b${B}.json" || break
done

# ==============================================================================
# PHASE 2: Paired traced-trunk A/B lever screens (stack_ab.py, 16 reps)
# ==============================================================================
for pair in "128 32" "256 8"; do
    read -r N B <<<"$pair"
    # 2a. Bit-exact T1 opts from bzg-kl-t1 (all together first, then splits if it wins)
    run_step "ab_${N}_b${B}_t1_opts" 240 \
        "$PY" "$TREE/perf/rfd4/bfp8/stack_ab.py" \
        --weights "$WEIGHTS" --n "$N" --batch "$B" --reps 16 \
        --base-set "trimul_tail.T1_LN_BATCH=True;trimul_tail.T1_PSIG_NOSTALL=True;trimul_tail.T1_GATH_WR=True;trimul_tail.T1_Q_ORDER=4;trimul_tail.T1_WFL=1;trimul_tail.T1_H_OUTER=True" \
        --out "$OUT/ab_${N}_b${B}_t1_opts.json" || break

    # 2b. T1 LUT2Z sigmoid (+trimul_t1_lut2z)
    run_step "ab_${N}_b${B}_t1_lut2z" 240 \
        "$PY" "$TREE/perf/rfd4/bfp8/stack_ab.py" \
        --weights "$WEIGHTS" --n "$N" --batch "$B" --reps 16 \
        --levers "+trimul_t1_lut2z" \
        --out "$OUT/ab_${N}_b${B}_t1_lut2z.json" || break

    # 2c. T2 batched LN + ZW + NOC pacing (bit-exact)
    run_step "ab_${N}_b${B}_t2_ln_batch" 240 \
        "$PY" "$TREE/perf/rfd4/bfp8/stack_ab.py" \
        --weights "$WEIGHTS" --n "$N" --batch "$B" --reps 16 \
        --base-set "trimul_tail.T2_LN_BATCH=True" \
        --out "$OUT/ab_${N}_b${B}_t2_ln_batch.json" || break

    run_step "ab_${N}_b${B}_t2_zw" 240 \
        "$PY" "$TREE/perf/rfd4/bfp8/stack_ab.py" \
        --weights "$WEIGHTS" --n "$N" --batch "$B" --reps 16 \
        --base-set "trimul_tail.T2_ZW=True" \
        --out "$OUT/ab_${N}_b${B}_t2_zw.json" || break

    run_step "ab_${N}_b${B}_t2_pace" 240 \
        "$PY" "$TREE/perf/rfd4/bfp8/stack_ab.py" \
        --weights "$WEIGHTS" --n "$N" --batch "$B" --reps 16 \
        --base-set "trimul_tail.T2_GPACE=2;trimul_tail.T2_WPACE=4" \
        --out "$OUT/ab_${N}_b${B}_t2_pace.json" || break

    # 2d. T2 packer sigmoid (+trimul_t2_psig)
    run_step "ab_${N}_b${B}_t2_psig" 240 \
        "$PY" "$TREE/perf/rfd4/bfp8/stack_ab.py" \
        --weights "$WEIGHTS" --n "$N" --batch "$B" --reps 16 \
        --levers "+trimul_t2_psig" \
        --out "$OUT/ab_${N}_b${B}_t2_psig.json" || break
done

# ==============================================================================
# PHASE 3: Whole-design probes on today's main (--shared-box, 2 warm batches)
# ==============================================================================
BASE_LEVERS=$("$PY" -c "from tt_bio.rfd4.trunk import NORMAL_LEVERS; print(','.join(sorted(NORMAL_LEVERS)))")
TRACE_LEVERS="${BASE_LEVERS},trunk_trace"

run_fair() {
    local tag="$1" spec="$2" b="$3" lw="$4" extra="$5" levers="$6"
    check_time || return 1
    local tlim=600
    local left=$((STOP_AT - $(date +%s)))
    if (( tlim > left )); then tlim="$left"; fi
    log "=== START fair_${tag} (timeout ${tlim}s, left ${left}s) ==="
    if [[ -n "$levers" ]]; then
        TT_BIO_LEVERS="$levers" timeout "$tlim" "$PY" "$TREE/perf/rfd4/fair/run.py" \
            --spec "$spec" --weights "$WEIGHTS" --part p150a-dev --batch "$b" --lane-width "$lw" \
            --batches 2 --shared-box --max-foreign-cores 64 --quiet-timeout 0 $extra \
            --out "$OUT/fair_${tag}"
    else
        timeout "$tlim" "$PY" "$TREE/perf/rfd4/fair/run.py" \
            --spec "$spec" --weights "$WEIGHTS" --part p150a-dev --batch "$b" --lane-width "$lw" \
            --batches 2 --shared-box --max-foreign-cores 64 --quiet-timeout 0 $extra \
            --out "$OUT/fair_${tag}"
    fi
    local rc=$?
    log "=== END fair_${tag} (rc=$rc) ==="
    return 0
}

# 128 whole-design probes: baseline b32, +trace, +heads+trace, 2-lane b64l32, wide b64l64, wide b128l128
run_fair "128_b32_base"       "$SPEC128" 32  32  ""                ""              || true
run_fair "128_b32_trace"      "$SPEC128" 32  32  ""                "$TRACE_LEVERS" || true
run_fair "128_b32_trace_hoc"  "$SPEC128" 32  32  "--heads-on-card" "$TRACE_LEVERS" || true
run_fair "128_b64_l32_trace"  "$SPEC128" 64  32  "--heads-on-card" "$TRACE_LEVERS" || true
run_fair "128_b64_l64_trace"  "$SPEC128" 64  64  "--heads-on-card" "$TRACE_LEVERS" || true
run_fair "128_b128_l64_trace" "$SPEC128" 128 64  "--heads-on-card" "$TRACE_LEVERS" || true
run_fair "128_b128_l128_tr"   "$SPEC128" 128 128 "--heads-on-card" "$TRACE_LEVERS" || true

# 256 whole-design probes: baseline b8, +trace, 2-lane b16l8, wide b16l16, wide b32l16
run_fair "256_b8_base"        "$SPEC256" 8   8   ""                ""              || true
run_fair "256_b8_trace"       "$SPEC256" 8   8   ""                "$TRACE_LEVERS" || true
run_fair "256_b16_l8_trace"   "$SPEC256" 16  8   ""                "$TRACE_LEVERS" || true
run_fair "256_b16_l16_trace"  "$SPEC256" 16  16  ""                "$TRACE_LEVERS" || true
run_fair "256_b32_l16_trace"  "$SPEC256" 32  16  ""                "$TRACE_LEVERS" || true

log "ALLDONE rfn-bh-small census+screen"
