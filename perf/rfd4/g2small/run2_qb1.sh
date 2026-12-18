#!/usr/bin/env bash
# Detached Run 2B on qb1 card 0 (booked 01:47Z-03:17Z, locking /home/ttuser/spd_qb1_card0.lock).
set -euo pipefail

CARD="${1:-0}"
TREE="/home/ttuser/scratch/rfn-bh-small/tree"
OUT="/home/ttuser/scratch/rfn-bh-small/out2b"
PY="/home/ttuser/rfd4-fair/env/bin/python"
W="/home/ttuser/rfd4-fair/bundle"
SPEC128="/home/ttuser/rfd4-fair/inputs/pdl1-128.yaml"
SPEC256="/home/ttuser/rfd4-fair/inputs/pdl1-256.yaml"
LOCK="/home/ttuser/spd_qb1_card${CARD}.lock"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/rfd4-fair/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export PYTHONPATH="$TREE"
export TT_BIO_LEASE_HOLDER="rfn-bh-small"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

exec 9>"$LOCK"
flock -w 60 9 || { echo "$(stamp) FAILED to acquire $LOCK"; exit 1; }

echo "$(stamp) === RUN 2B START card=$CARD tt-smi=$(command -v tt-smi || echo missing) load=$(cut -d' ' -f1-3 /proc/loadavg) ==="

echo "$(stamp) [1] Traced lever, T2_SBW4, T2CM_BATCH, bmm_res, LoFi & ablation probes (128:32, 256:8, 128:64, 256:16)"
timeout -s INT -k 60 1800 "$PY" "$TREE/perf/rfd4/g2small/probe_levers.py" \
  --weights "$W" --cases 128:32,256:8,128:64,256:16 --reps 14 --out-dir "$OUT" \
  || echo "$(stamp) [1] WARN rc=$?"

BASE_LEVERS=$("$PY" -c "from tt_bio.rfd4.trunk import NORMAL_LEVERS; print(','.join(sorted(NORMAL_LEVERS)))")
NEAR_LEVERS="${BASE_LEVERS},trimul_t1b8_near"

echo "$(stamp) [2] Whole-design G2 wider-batch with trimul_t1b8_near (128 b32/b64, 256 b8/b16)"
TT_BIO_LEVERS="$NEAR_LEVERS" timeout -s INT -k 60 600 "$PY" "$TREE/perf/rfd4/fair/run.py" \
  --spec "$SPEC128" --weights "$W" --part p150a-dev --batch 64 --lane-width 64 --batches 2 \
  --shared-box --max-foreign-cores 64 --quiet-timeout 0 --out "$OUT/fair_128_b64_near" \
  || echo "$(stamp) [2a] WARN rc=$?"

TT_BIO_LEVERS="$NEAR_LEVERS" timeout -s INT -k 60 600 "$PY" "$TREE/perf/rfd4/fair/run.py" \
  --spec "$SPEC128" --weights "$W" --part p150a-dev --batch 64 --lane-width 64 --batches 2 \
  --heads-on-card --shared-box --max-foreign-cores 64 --quiet-timeout 0 --out "$OUT/fair_128_b64_near_hoc" \
  || echo "$(stamp) [2b] WARN rc=$?"

TT_BIO_LEVERS="$NEAR_LEVERS" timeout -s INT -k 60 600 "$PY" "$TREE/perf/rfd4/fair/run.py" \
  --spec "$SPEC256" --weights "$W" --part p150a-dev --batch 16 --lane-width 16 --batches 2 \
  --shared-box --max-foreign-cores 64 --quiet-timeout 0 --out "$OUT/fair_256_b16_near" \
  || echo "$(stamp) [2c] WARN rc=$?"

echo "$(stamp) === RUN 2B ALLDONE ==="
