#!/bin/bash
# Fetch the diffusion-stage ABBA legs from .33 and score them pooled across chips.
set -u
WT=/home/moritz/.coworker/wt/bzg-kl-sdpadiff
DEST=$WT/perf/bzg_kl_sdpadiff/results/legs
mkdir -p "$DEST"
/home/moritz/.coworker/scripts/glx33.sh \
  'cd /home/ttuser/bzg/bzg-kl-sdpadiff/out && tar cf - abba_diff8_c*_legs abba_diff8_c*.status 2>/dev/null | base64 -w0' \
  | base64 -d | tar xf - -C "$DEST"
python3 "$WT/perf/bzg_kl_sdpadiff/score_diff_abba.py" "$DEST"/abba_diff8_c*_legs
