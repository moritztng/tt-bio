#!/bin/bash
# Submit ONE prio-1 lend-pool job for rfn-wh-t2-post-lut2 Stage 1c screen3b (strictly <= 1 queued/running job).
# Usage: bash perf/rfd4/wh_t2_post_lut2/submit_screen3b_pool.sh <sha10>
set -eu
SHA=${1:?sha10}
BOX=${BOX:-ubuntu@172.16.102.103}
ROW=rfn-wh-t2-post-lut2

live=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" \
  "ls ~/spd/pool/queue/*-${ROW}-* 2>/dev/null || true; ps -ef | grep -E '${ROW}-' | grep -v grep || true")
if [ -n "$live" ]; then
  echo "ABORT: $ROW already has a queued or running job on $BOX:" >&2
  echo "$live" >&2
  exit 1
fi

TMP=$(mktemp /tmp/1-${ROW}-screen3b.XXXXXX.sh)
trap 'rm -f "$TMP"' EXIT
cat > "$TMP" <<EOF
# rfn-wh-t2-post-lut2: WH 352 b4 bfp8 t2pk screen3b (hang-free HiFi3 MM, LN HiFi3, PSIG=0, pacing, mb=4 xcp), tree t$SHA
# mem: 16
# cap: 1500
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/rfn/$ROW
T=\$R/trees/t$SHA
[ -f "\$R/out/screen3b/ALL_DONE" ] && exit 0
TREE=\$T CHIP=\$CHIP bash "\$T/perf/rfd4/wh_t2_post_lut2/run_screen3b_pool.sh"
EOF
chmod +x "$TMP"
scp -o BatchMode=yes -o ConnectTimeout=10 "$TMP" "$BOX:spd/pool/queue/1-${ROW}-screen3b.sh"
echo "$(date -u +%FT%TZ) queued 1-${ROW}-screen3b.sh (tree t$SHA) on $BOX"
