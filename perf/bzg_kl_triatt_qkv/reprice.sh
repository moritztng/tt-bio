#!/bin/bash
# R4a re-price (bzg-kl-triatt-qkv): how much of triangle attention's time is the q/k/v DRAM round trip between
# triatt_ln and triatt_sdpa_tail, on the shipping kernels. Run on .33 from a tt-bio tree at wk/bzg-kl-sdpa2
# (9191072a3) with reprice.patch applied (bench-only CORE_ABL reader knob for the tail, plus the probe arms).
#   tail: default (shipped LoFi) vs skip k+v reads (CORE_ABL 2), skip q/k/v reads (3), skip all dataflow (pure compute)
#   ln:   shipped triatt_ln vs no writes (ABL 4), no reads (ABL 8), compute only (ABL 28), dataflow only (ABL 3)
# The R4a ceiling is bounded by (ln - ln_no_writes) + (tail - tail_no_kv): R4a still has to write and read the normed x
# and moves the k/v projection into the tail instead of deleting it.
set -euo pipefail
R=/home/ttuser/bzg/bzg-kl-triatt-qkv
bash "$R/leg.sh" tail_c22 22 22,54 perf/bzg_kl_sdpa2/probe.py \
  --configs default,ship_no_kv,ship_no_qkv,ship_nodf,hifi2_ref,h2_no_kv,h2_nodf --passes 3 --out "$R/out/tail_c22.json" &
bash "$R/leg.sh" ln_c23 23 23,55 perf/bzg_kl_triattln/sweep.py \
  --suite verify --configs branch_default,abl4_default,abl8_default,abl28_default,abl3_default --passes 3 \
  --out "$R/out/ln_c23.json" &
wait
