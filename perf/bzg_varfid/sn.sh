#!/bin/bash
# bzg-variant-fidelity: verify the node-scoped arm is actually scoped, then grade it on the 88-fold cropped-512 set.
#
# `triatt_lofi_sn` runs the fused triangle-attention SDPA at LoFi for the STARTING-node variant and at HiFi2
# for the ending-node one, in every recycling cycle. It is the second half of the lx split: lx cut the final
# cycle (a quarter of the calls) and recovered nothing on TM, so this cuts the other axis instead.
#
# Step 1 proves two things on one B=8 fold, before any chip-hours go into the grade:
#   - main as shipped still folds to af065a13bb15657e, i.e. the `ending` plumbing is a no-op when the lever is
#     off, so the lofi and n0 runs already on disk stay comparable with the sn folds;
#   - the sn arm serves LoFi and HiFi2 1:1 (half the 4480 triangle-attention calls a fold) and folds to its own digest.
# Step 2 runs grade.sh with ARMS=sn, which folds runA/runB for sn and grades sn vs n0 and sn vs lofi.
set -u
R=/home/ttuser/bzg/bzg-variant-fidelity
T=$R/tt-bio
PY=/home/ttuser/bzg/env/bin/python
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
V=$R/out/sn_verify.json
log() { echo "$(date -u +%FT%TZ) $*"; }

# leg.sh is a python-script launcher, so this chain runs on its own: check the campaign foreign-use guard
# here, and grade.sh's own guard covers the long part (every 10 min, stops within 60 s).
g=$(bash /home/ttuser/bzg/census/guard.sh) || { log "refused: $g"; exit 3; }

log "verify start on chip 28"
( cd $T/perf/bzg_varfid && env TT_VISIBLE_DEVICES=28 TT_BIO_LEASE_CARDS=28 \
  TT_BIO_LEASE_HOLDER=worker:bzg-variant-fidelity TT_METAL_CACHE=$R/mcache/c28 PYTHONPATH=$T \
  timeout 5400 $PY ab_b8_fold.py --a '' --b=-triatt_lofi+triatt_lofi_sn --pairs 0 --quiet-wait 0 \
  --out $V ) >> $R/out/sn_verify.log 2>&1
log "verify rc=$?"

$PY - "$V" <<'EOF' || { log "verify FAILED, no grade"; exit 3; }
import json, sys
v = json.load(open(sys.argv[1]))
a, b = v["warm_a"], v["warm_b"]
assert a["digest"] == "af065a13bb15657e", f"shipped digest moved: {a['digest']} (the ending plumbing is not a no-op)"
assert b["digest"] not in ("af065a13bb15657e", "34ce5241de6778a9", "9fd5a1152fbbb88c"), b["digest"]
lo, hi = b["triatt"].get("LoFi", 0), b["triatt"].get("HiFi2", 0)
assert lo and hi and abs(lo - hi) <= 0.05 * (lo + hi), f"not a 1:1 node split: LoFi {lo}, HiFi2 {hi}"
assert b["tail_served_declined"][1] == 0, b["tail_served_declined"]
print(f"verified: sn digest {b['digest']}, LoFi {lo} / HiFi2 {hi}, shipped digest unchanged")
EOF

log "grade start, ARMS=sn"
ARMS=sn CHIPS="28 29 30" bash $T/perf/bzg_varfid/grade.sh
log "sn chain rc=$? DONE"
