#!/bin/bash
# opendde-v2-whperf2 pool job: round-2 WH 1024 census on one chip. Phase L = unprofiled 1 cold + 1 warm (the A/B baseline,
# AICLK sampled in-fold by the fair harness), then phase B = one Tracy-profiled warm fold + analyze.py + families.py.
# Resumable: a phase whose output is complete is skipped, so a recall costs only the phase it interrupted.
# usage (pool job body): W=<box dir> TREE=<tree dir> OUT=<out dir> bash census.sh       files under ~/conf/opendde-v2 (700)
set -u
: "${W:?}" "${TREE:?}" "${OUT:?}"
done_(){ python3 -c "import json,sys; sys.exit(0 if any(json.loads(l).get('round')==int(sys.argv[2]) for l in open(sys.argv[1])) else 1)" "$1/runs.jsonl" "$2" 2>/dev/null; }
mkdir -p "$OUT"; echo "$(date -u +%FT%TZ) chip $CHIP pass" >> "$OUT/passes.log"
export K=$HOME/conf/opendde-v2/fair-tt/gate TT_BIO_LEASE_HOLDER=opendde-v2-whperf2
if ! done_ "$OUT/base/L-1024" 1; then
  rm -rf "$OUT/base/L-1024" "$OUT/base/L-1024.log"
  SIZES_L="1024:k1024_7wux.json" ARM=whperf2-base bash "$TREE/perf/opendde_v2/census/wh_pool.sh" "$OUT/base" L
fi
if ! grep -q "B 1024 census rc=0" "$OUT/census/run.log" 2>/dev/null; then
  rm -rf "$OUT/census"
  SIZES="1024:k1024_7wux.json" ARM=whperf2-census bash "$TREE/perf/opendde_v2/census/wh_pool.sh" "$OUT/census" B
fi
