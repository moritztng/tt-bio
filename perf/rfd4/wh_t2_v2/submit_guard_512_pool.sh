#!/bin/bash
# Submit ONE prio-1 lend-pool job for rfn-wh-t2-v2 bf16-z guard re-check + 512 b1 ABBA.
# Usage: BOX=ubuntu@172.16.102.103 bash perf/rfd4/wh_t2_v2/submit_guard_512_pool.sh <sha10>
set -eu
SHA=${1:?sha10}
BOX=${BOX:-ubuntu@172.16.102.103}
ROW=rfn-wh-t2-v2

live=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" \
  "ls ~/spd/pool/queue/*-${ROW}-* 2>/dev/null || true; ps -ef | grep -E '${ROW}-' | grep -v grep || true")
if [ -n "$live" ]; then
  echo "ABORT: $ROW already has a queued or running job on $BOX:" >&2
  echo "$live" >&2
  exit 1
fi

TMP=$(mktemp /tmp/1-${ROW}-guard-512.XXXXXX.sh)
trap 'rm -f "$TMP"' EXIT
cat > "$TMP" <<EOF
# rfn-wh-t2-v2: re-check bf16-z guard + 512 b1 ABBA, tree t$SHA
# mem: 24
# cap: 1800
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/rfn/$ROW
T=\$R/trees/t$SHA
[ -f "\$R/out/guard_512/ALL_DONE" ] && exit 0
TREE=\$T CHIP=\$CHIP bash "\$T/perf/rfd4/wh_t2_v2/run_guard_and_512_pool.sh"
EOF
chmod +x "$TMP"
scp -o BatchMode=yes -o ConnectTimeout=10 "$TMP" "$BOX:spd/pool/queue/1-${ROW}-guard-512.sh"
echo "$(date -u +%FT%TZ) queued 1-${ROW}-guard-512.sh (tree t$SHA) on $BOX"
