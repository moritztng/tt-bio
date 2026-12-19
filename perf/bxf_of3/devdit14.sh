#!/bin/bash
# Diffusion-step device floor (trunk_devtime.py --diffusion) of the unarmed OF3-read levers adaln_mod / atom_sdpa
# on the NEW default sets, after tl14, qb2 card 3 (replay floor; attribution, clock rough).
WT=/home/ttuser/.coworker/wt/bxf-of3; cd $WT; O=artifacts/bxf-of3/devdit14; mkdir -p $O
until grep -q "TL14 DONE" artifacts/bxf-of3/tl14/run.log 2>/dev/null; do sleep 15; done
run () { tag=$1; L=$2; m=$3
  echo "$(date -u +%FT%TZ) start $tag" >> $O/run.log
  TT_VISIBLE_DEVICES=3 TT_BIO_LEASE_CARDS=3 TT_BIO_LEASE_HOLDER=worker:bxf-of3 TT_BIO_LEVERS="+of3_trunk_trace$L" TT_BIO_TRACE_REGION_MB=192 \
    timeout 600 /home/ttuser/tt-bio-dev/env/bin/python3 perf/bxf_of3/trunk_devtime.py $m --n 3 --diffusion \
    --out $O/$tag.json > $O/$tag.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end $tag rc=$rc" >> $O/run.log; }
run f_base "" --fast
run f_adaln ",+adaln_mod" --fast
run f_atomsdpa ",+atom_sdpa" --fast
run f_both ",+adaln_mod,+atom_sdpa" --fast
run n_base "" ""
run n_both ",+adaln_mod,+atom_sdpa" ""
run f_base2 "" --fast
echo "$(date -u +%FT%TZ) DEVDIT14 DONE" >> $O/run.log
