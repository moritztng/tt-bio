#!/bin/bash
# bxf-of3 pass 1: unwired-lever A/B screen on OpenFold3, one lever (or stack) per process,
# ABBA paired in-process by perf/of3_4xpd/xmodel_ab.py --ab-lever.
# usage: run.sh <card> <grant> <arm> [<arm> ...]   arm = NAME[+NAME]:mode   mode = normal|fast
set -u
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
CARD=$1; GRANT=$2; shift 2
OUT=$WT/artifacts/bxf-of3/ab1
cd "$WT" || exit 1
for spec in "$@"; do
  arms=${spec%:*}; mode=${spec##*:}
  levers=$(echo "$arms" | tr + ,)
  tag=$arms-$mode
  fastflag=""; [ "$mode" = fast ] && fastflag="--fast"
  mkdir -p "$OUT/$tag"
  echo "=== $(date -u +%FT%TZ) card $CARD arm $tag" >> "$OUT/card$CARD.log"
  if [ "$arms" = reach ]; then
    TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$GRANT TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      timeout 3000 "$PY" "$OUT/reach.py" "$OUT/reach-$mode.json" "$mode" >> "$OUT/card$CARD.log" 2>&1
  else
    TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$GRANT TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      timeout 3000 "$PY" perf/of3_4xpd/xmodel_ab.py --model openfold3 --tree "$WT" \
        --size 512 --repeat 4 --label "$tag" $fastflag --ab-lever "$levers" \
        --out "$OUT/$tag/result.json" >> "$OUT/card$CARD.log" 2>&1
  fi
  echo "=== rc=$? $(date -u +%FT%TZ) $tag" >> "$OUT/card$CARD.log"
done
echo "ALL DONE card $CARD $(date -u +%FT%TZ)" >> "$OUT/card$CARD.log"
