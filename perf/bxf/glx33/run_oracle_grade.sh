#!/usr/bin/env bash
set -u
BASE=/home/ttuser/bxf/bxf-rfd4
LOG="$BASE/refold/logs/oracle_grade.log"
echo $$ > "$BASE/refold/logs/oracle_grade.pid"
exec >> "$LOG" 2>&1
export PATH="/home/ttuser/bzg/env/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
export TT_BIO_CACHE="/home/ttuser/bzg/cache" PYTHONUNBUFFERED=1
WT="$BASE/wt-bxf"          # the tree whose perf harness is repaired (trunk_clock, grade CLI)
export PYTHONPATH="$WT:$WT/perf"
cd "$WT" || exit 1
# `binder_refolding` is NOT a tag: the oracle PPI columns come from `ppi_refolding`.
# An unknown tag is dropped in silence, and the grade then reads ORACLE_MISSING.
for arm in ref tt; do
  echo "=== $(date -u +%FT%TZ) evaluate $arm with ppi_refolding ==="
  nice -n 10 python3 -m tt_bio.main evaluate --model rfd4 "$BASE/refold/pool-stack/$arm" \
    --metrics_tags design,ppi_refolding --out_dir "$BASE/refold/eval_$arm"
  RC=$?; echo "=== evaluate $arm rc=$RC ==="
done
echo "=== $(date -u +%FT%TZ) oracle-bound binder grade, 4-lever trimul stack ==="
nice -n 10 python3 perf/rfd4/quality.py grade --feature binder \
  --tt "$BASE/refold/pool-stack/tt" --tt "$BASE/refold/eval_tt" \
  --ref "$BASE/refold/pool-stack/ref" --ref "$BASE/refold/eval_ref" \
  --allow-unbound --allow-no-floor \
  --label "bxf-rfd4 4-lever trimul stack vs base (oracle OF3 refold, S336, 32 seeds, wk/bxf-rfd4@6e84f39c5)" \
  --out "$BASE/refold/quality-oracle.json"
RC=$?; echo "=== grade rc=$RC done $(date -u +%FT%TZ) ==="
