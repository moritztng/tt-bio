#!/bin/bash
# bxf-of3 pass 12: is an OpenFold3 512-token normal fold reproducible run to run on one card and tree?
# Why: two grade arms built on the SAME engine (s512-nbase-c3, 07:39-07:58Z, and s512-nbaspre-c3 with
# the pre-9462d4b1a atom transformer overlaid, 09:45-10:06Z, both card 3, both seeds 101-104) differ in
# 195 of 220 cifs, while a PRE-fix arm against a POST-fix arm (s512-nbase-c3b) differs in only 90. More
# divergence between identical engines than across the change means cif bytes carry no signal, and the
# open question is whether the variation is per-fold or per-chunk-position.
#   A1, A2: 9TH6_512 alone, two separate processes  -> per-fold reproducibility
#   B:      9TH6_512,9W89_512 in one process        -> does a fold depend on what ran before it
# Accuracy only, untimed, no clock claim. Waits for the fbase3 lane so it does not share the card.
G=$HOME/.coworker/wt/bxf-of3/artifacts/bxf-of3/det
WT=$HOME/.coworker/wt/bxf-of3
PY=$HOME/tt-bio-dev/env/bin/python3
C=$HOME/.coworker/wt/bxf-of3/artifacts/bxf-of3/grade/coord.log
log(){ echo "$(date -u +%FT%TZ) det: $*" >> "$C"; }
mkdir -p "$G"
cd $WT || exit 3
for i in $(seq 1 60); do grep -q "fill\[s11-fbase3 c2\]: FILL DONE" "$C" && break; sleep 30; done
log "start, tree $(git rev-parse --short HEAD)"
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bxf-of3 TT_BIO_LEASE_TIMEOUT=1800
run(){ PYTHONPATH=$WT $PY perf/spd/bench.py --model openfold3 --out "$G/$1" --chip 2 --arm nbase \
         --inputs "$2" --seed 101 --warm 0 >> "$G/det.log" 2>&1; log "$1 rc=$?"; }
run A1 9TH6_512
run A2 9TH6_512
run B  9TH6_512,9W89_512
for p in A2 B; do
  n=0; d=0
  for f in $(cd $G/A1 && find . -name "9TH6*.cif" | sort); do
    [ -f "$G/$p/$f" ] || continue
    if cmp -s "$G/A1/$f" "$G/$p/$f"; then n=$((n+1)); else d=$((d+1)); fi
  done
  log "A1 vs $p: identical=$n differing=$d"
done
log "DET DONE"
