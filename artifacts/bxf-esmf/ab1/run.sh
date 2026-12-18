#!/bin/bash
# bxf-esmf pass 3: unwired-lever A/B screen, one lever per process, ABBA paired in-process.
# usage: run.sh <card> <grant> <arm> [<arm> ...]   arm = NAME[,NAME]:mode   mode = normal|fast
set -u
WT=/home/ttuser/.coworker/wt/bxf-esmf
PY=/home/ttuser/tt-bio-dev/env/bin/python3
CARD=$1; GRANT=$2; shift 2
OUT=$WT/artifacts/bxf-esmf/ab1
cd "$WT" || exit 1
for spec in "$@"; do
  levers=${spec%:*}; mode=${spec##*:}
  tag=$(echo "$levers" | tr , +)-$mode
  fastflag=""; [ "$mode" = fast ] && fastflag="--fast"
  mkdir -p "$OUT/$tag"
  echo "=== $(date -u +%FT%TZ) card $CARD arm $tag" >> "$OUT/card$CARD.log"
  TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$GRANT TT_BIO_LEASE_HOLDER=worker:bxf-esmf \
    timeout 3000 "$PY" perf/of3_4xpd/xmodel_ab.py --model esmfold2-fast --tree "$WT" \
      --size 512 --repeat 4 --label "$tag" $fastflag --ab-lever "$levers" \
      --out "$OUT/$tag/result.json" >> "$OUT/card$CARD.log" 2>&1
  echo "=== rc=$? $(date -u +%FT%TZ) $tag" >> "$OUT/card$CARD.log"
done
echo "ALL DONE card $CARD $(date -u +%FT%TZ)" >> "$OUT/card$CARD.log"
