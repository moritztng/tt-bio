#!/usr/bin/env bash
# Detached Run 2 on qb1 card 1 (holding /home/ttuser/spd_qb1_card1.lock + tt-smi in PATH).
set -euo pipefail

CARD="${1:-1}"
TREE="/home/ttuser/scratch/rfn-bh-small/tree"
OUT="/home/ttuser/scratch/rfn-bh-small/out2"
PY="/home/ttuser/rfd4-fair/env/bin/python"
W="/home/ttuser/rfd4-fair/bundle"
LOCK="/home/ttuser/spd_qb1_card${CARD}.lock"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/rfd4-fair/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export PYTHONPATH="$TREE"
export TT_BIO_LEASE_HOLDER="rfn-bh-small"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

exec 9>"$LOCK"
flock -w 60 9 || { echo "$(stamp) FAILED to acquire $LOCK"; exit 1; }

echo "$(stamp) === RUN 2 START card=$CARD tt-smi=$(command -v tt-smi || echo missing) load=$(cut -d' ' -f1-3 /proc/loadavg) ==="

echo "$(stamp) [1] Per-op census with AICLK (128:32, 256:8, 128:64, 256:16)"
timeout -s INT -k 60 480 "$PY" "$TREE/perf/rfd4/g2small/census.py" \
  --weights "$W" --cases 128:32,256:8,128:64,256:16 --reps 8 --out-dir "$OUT" \
  || echo "$(stamp) [1] WARN rc=$?"

echo "$(stamp) [2] Traced lever & stage-ablation probes (128:32, 256:8, 128:64, 256:16)"
timeout -s INT -k 60 1500 "$PY" "$TREE/perf/rfd4/g2small/probe_levers.py" \
  --weights "$W" --cases 128:32,256:8,128:64,256:16 --reps 8 --out-dir "$OUT" \
  || echo "$(stamp) [2] WARN rc=$?"

echo "$(stamp) [3] Whole-design G2 wider-batch with trimul_t1b8_near (128 b64, 256 b16)"
TT_BIO_LEVERS="+trimul_t1b8_near" timeout -s INT -k 60 600 "$PY" "$TREE/perf/rfd4/fair/run.py" \
  --weights "$W" --length 128 --batch 64 --lane-width 64 --batches 2 --shared-box \
  --out "$OUT/fair_128_b64_near.json" \
  || echo "$(stamp) [3a] WARN rc=$?"

TT_BIO_LEVERS="+trimul_t1b8_near,-trunk_trace" timeout -s INT -k 60 600 "$PY" "$TREE/perf/rfd4/fair/run.py" \
  --weights "$W" --length 256 --batch 16 --lane-width 16 --batches 2 --shared-box \
  --out "$OUT/fair_256_b16_l16_near.json" \
  || echo "$(stamp) [3b] WARN rc=$?"

echo "$(stamp) === RUN 2 ALLDONE ==="
