#!/bin/bash
# Submit ONE prio-1 .108/.103 lend-pool ABBA job for rfn-wh-bmm-res (<= 1 queued/running job).
# Usage: bash perf/rfd4/wh_bmm_res/submit_abba_pool.sh <sha10> [abba_tag] [cfg_json_on_remote]
set -eu
SHA=${1:?sha10}
TAG=${2:-abba_v1}
CFG_JSON=${3:-}
BOX=${BOX:-ubuntu@172.16.102.108}
ROW=rfn-wh-bmm-res

live=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" \
  "ls ~/spd/pool/queue/*-${ROW}-* 2>/dev/null || true; ps -ef | grep -E '${ROW}-(sweep|abba)' | grep -v grep || true")
if [ -n "$live" ]; then
  echo "ABORT: $ROW already has a queued or running job on $BOX:" >&2
  echo "$live" >&2
  exit 1
fi

TMP=$(mktemp /tmp/1-${ROW}-abba.XXXXXX.sh)
trap 'rm -f "$TMP"' EXIT
cat > "$TMP" <<EOF
# rfn-wh-bmm-res: WH 336 b4 D-rfn-252 3-pair ABBA ($TAG), tree t$SHA
# mem: 24
# cap: 2400
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/rfn/$ROW
T=\$R/trees/t$SHA
[ -f "\$R/out/$TAG/ALL_DONE" ] && exit 0
ABBA_TAG=$TAG CFG_JSON="$CFG_JSON" TREE=\$T CHIP=\$CHIP bash "\$T/perf/rfd4/wh_bmm_res/run_abba_pool.sh"
EOF
chmod +x "$TMP"
scp -o BatchMode=yes -o ConnectTimeout=10 "$TMP" "$BOX:spd/pool/queue/1-${ROW}-abba.sh"
echo "$(date -u +%FT%TZ) queued 1-${ROW}-abba.sh (tree t$SHA, tag=$TAG) on $BOX"
