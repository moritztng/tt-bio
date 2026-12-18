#!/bin/bash
# bxf-of3 pass 2b: inside the Pairformer, which is 3.18 s of the 7.8 s fold (cen1).
#
# PHS2  the three sub-block classes a Pairformer layer is built from, wrapped at the CLASS
#       so the figure aggregates all 48 blocks x 4 cycles. They are shared classes: the MSA
#       module and the template stack call them too, which inflates each total by at most
#       their own phase figures from cen1 (0.41 s and 0.18 s), both wrapped here again so
#       the inflation is bounded rather than guessed. Syncs on both sides of ~1000 calls
#       cost overlap, so this is a SPLIT and not a wall.
# INS   --instrument: tt_baseline brackets the fold into host / device / transfer with NO
#       added sync. cen1 left ~1.1 s of the fold outside every named stage; this says
#       whether that residue is host work (overlappable) or device work.
# usage: run.sh <card> <grant>
set -u
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
CARD=$1; GRANT=$2
OUT=$WT/artifacts/bxf-of3/cen2
LOG=$OUT/card$CARD.log
cd "$WT" || exit 1

P2=tt_bio.tenstorrent:PairformerLayer.__call__,tt_bio.tenstorrent:TriangleMultiplication.__call__,tt_bio.tenstorrent:TriangleAttention.__call__,tt_bio.tenstorrent:Transition.__call__,tt_bio.openfold3_msa_embedder:MSAModule.__call__,tt_bio.openfold3_template:TemplateEmbedder.__call__,tt_bio.openfold3_trunk:OF3Trunk.__call__,tt_bio.openfold3_sample_diffusion:OF3SampleDiffusion.__call__

run () {
  tag=$1; mode=$2; rep=$3; shift 3
  fastflag=""; [ "$mode" = fast ] && fastflag="--fast"
  mkdir -p "$OUT/$tag"
  echo "=== $(date -u +%FT%TZ) card $CARD arm $tag" >> "$LOG"
  TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$GRANT TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
    timeout 3600 "$PY" perf/of3_4xpd/xmodel_ab.py --model openfold3 --tree "$WT" \
      --size 512 --repeat "$rep" --label "$tag" $fastflag "$@" \
      --out "$OUT/$tag/result.json" >> "$LOG" 2>&1
  echo "=== rc=$? $(date -u +%FT%TZ) $tag" >> "$LOG"
}

run phs2-n normal 2 --phases "$P2"
run phs2-f fast   2 --phases "$P2"
run ins-n  normal 3 --instrument
run ins-f  fast   3 --instrument
echo "ALL DONE card $CARD $(date -u +%FT%TZ)" >> "$LOG"
