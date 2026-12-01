#!/usr/bin/env bash
# Ship this tree to a Galaxy and queue one pool job per WH lever arm (wh_job.sh).
#   bash wh_queue.sh BOX CASE SEED ARM=DROP [ARM=DROP ...]    DROP: comma names off the WH normal set, or ALL
set -euo pipefail
BOX=${1:?box}; CASE=${2:?case}; SEED=${3:?seed}; shift 3
HERE=$(cd "$(dirname "$0")" && pwd); SHA=$(git -C "$HERE" rev-parse --short=9 HEAD)
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10 "ubuntu@172.16.102.$BOX")
ROOT=$(git -C "$HERE" rev-parse --show-toplevel)  # archive the whole tree, not this directory
git -C "$ROOT" archive --format=tar HEAD | "${SSH[@]}" "umask 077; D=~/conf/opendde-v2/diffprec/tree-$SHA; mkdir -p \$D && chmod 700 ~/conf/opendde-v2/diffprec && tar -x -C \$D"
for spec in "$@"; do
  arm=${spec%%=*}; drop=${spec#*=}
  { echo "# opendde-v2-diffprec WH arm $arm: 7zj4-class radial bond A/B, one fold. Codename only; files under ~/conf/opendde-v2 (700)."
    echo "# mem: 24"; echo "# cap: 5600"
    echo "ARM=$arm DROP='${drop//,/ }' CASE=$CASE SEED=$SEED TREE=$SHA"
    cat "$HERE/wh_job.sh"; } | "${SSH[@]}" "cat > ~/spd/pool/queue/.in.$arm.$$ && mv ~/spd/pool/queue/.in.$arm.$$ ~/spd/pool/queue/1-opendde-v2-diffprec-$arm.sh"
  echo "queued .$BOX 1-opendde-v2-diffprec-$arm.sh"
done
