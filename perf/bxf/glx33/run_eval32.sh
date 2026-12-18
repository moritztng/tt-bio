#!/usr/bin/env bash
# Add the oracle-free `design` metric columns to the 32-design timed-configuration pool. The first
# grade of pool32 had only the five columns quality.py computes itself (Rg, bond outlier, clash frac,
# non-finite coords, missing chain) because nothing had run `evaluate` over it. The `design` tag is
# CPU-only: no refold, no device, so it costs nothing a timing window cares about.
set -u
BASE=/home/ttuser/bxf/bxf-rfd4
OUT="$BASE/gradestack"
LOG="$OUT/logs/eval32.log"
echo $$ > "$OUT/logs/eval32.pid"
exec >> "$LOG" 2>&1
export PATH="/home/ttuser/bzg/env/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
export TT_BIO_CACHE="/home/ttuser/bzg/cache" PYTHONUNBUFFERED=1
WT="$BASE/wt-bxf"
export PYTHONPATH="$WT:$WT/perf"
cd "$WT" || exit 1
for arm in ref tt; do
  echo "=== $(date -u +%FT%TZ) evaluate $arm (design tag, no oracle) ==="
  nice -n 15 python3 -m tt_bio.main evaluate --model rfd4 "$OUT/pool32/$arm" \
    --metrics_tags design --out_dir "$OUT/eval32_$arm"
  RC=$?; echo "=== evaluate $arm rc=$RC ==="
done
echo "=== $(date -u +%FT%TZ) regrade with the design columns ==="
nice -n 15 python3 perf/rfd4/quality.py grade --feature binder \
  --tt "$OUT/pool32/tt" --tt "$OUT/eval32_tt" \
  --ref "$OUT/pool32/ref" --ref "$OUT/eval32_ref" \
  --allow-no-oracle --allow-no-floor --allow-unbound \
  --label "bxf-rfd4 TIMED STACK 32 + design columns: rfn-bh-small 535a83538 V6_LOFI+V6_TOK+fgmask+stats at sample width 8, b16, vs main b16 auto width, S336, 32 paired designs, .33" \
  --out "$OUT/quality-stack32-design.json"
RC=$?; echo "=== grade rc=$RC done $(date -u +%FT%TZ) ==="
