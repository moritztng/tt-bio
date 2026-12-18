#!/bin/bash
# bxf-of3 pass 2: where the OpenFold3 512 aa fold spends its 7.4 s.
#
# Two instruments, because neither alone is honest:
#  ABL  loop ablation. Vary the two loop counts (recycles, sampling steps) and read the
#       PLAIN fold wall. No instrument between the clock and the work, so the walls are
#       real; the per-cycle and per-step costs come from differences. Over-determined
#       (4 points, 3 unknowns) so the fit has a residual to check.
#  PHS  --phases: each top-level stage wrapped in a device sync on both sides. The syncs
#       cost pipeline overlap, so a PHS fold is SLOWER than a plain one. Read it as a
#       split of the fold, never as a wall. Inner diffusion stages are deliberately NOT
#       wrapped: the rollout replays a captured trace, so a wrapper inside it would see
#       the one capture, not the 200 replays.
# usage: run.sh <card> <grant>
set -u
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
CARD=$1; GRANT=$2
OUT=$WT/artifacts/bxf-of3/cen1
LOG=$OUT/card$CARD.log
cd "$WT" || exit 1

PHASES=tt_bio.openfold3_trunk:OF3Trunk.__call__,tt_bio.openfold3_template:TemplateEmbedder.__call__,tt_bio.openfold3_msa_embedder:MSAModule.__call__,tt_bio.tenstorrent:Pairformer.__call__,tt_bio.openfold3_sample_diffusion:OF3SampleDiffusion.__call__,tt_bio.openfold3_fold:OpenFold3._confidence

run () {  # run <tag> <mode> <repeat> [extra args...]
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

# ABL, normal: the baseline first so a drifting box shows up against it at the end.
run abl-n-r3s200 normal 3 --recycles 3 --steps 200
run abl-n-r0s200 normal 3 --recycles 0 --steps 200
run abl-n-r3s50  normal 3 --recycles 3 --steps 50
run abl-n-r0s50  normal 3 --recycles 0 --steps 50
# ABL, fast: the two corners, enough to say whether fast moves the SPLIT or only the rate.
run abl-f-r3s200 fast 3 --recycles 3 --steps 200
run abl-f-r0s50  fast 3 --recycles 0 --steps 50
# PHS: the split inside the fold, both modes.
run phs-n normal 2 --phases "$PHASES"
run phs-f fast   2 --phases "$PHASES"
# ABL baseline again: if this differs from the first by more than the fit residual, the
# box drifted under the census and the fit is not readable.
run abl-n-r3s200-end normal 3 --recycles 3 --steps 200
echo "ALL DONE card $CARD $(date -u +%FT%TZ)" >> "$LOG"
