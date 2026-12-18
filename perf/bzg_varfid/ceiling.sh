#!/bin/bash
# bzg-variant-fidelity step 1 (CEILING.md: price the arm before building a grade).
#
# Two variant-scoped arms on top of the shipped cell, timed strictly serially on ONE chip so the three
# deltas are comparable and share a JIT cache:
#   verify   one B=8 fold per arm, off and on, to prove the scoping is 1:1 and that the plumbing is a
#            no-op with every lever off (the shipped digest must not move)
#   gh2sn    main as shipped vs +trimul_gin_hifi2_sn   -- is the starting-node half of the T1 lever
#            worth >= 0.03 s/fold? The unscoped lever is worth -0.0716 (KLJOULES.md).
#   tlsn     main as shipped vs +triatt_lofi_sn        -- PR #79 took triatt_lofi OUT of Blackhole normal,
#            so the already-graded sn arm is now an ADD to the shipped set, not a swap. bzg-triatt-lx
#            measured it -0.0545 s/fold against `-triatt_lofi`, which is what the shipped set now is.
#   gh2sn_vs_gh2  +trimul_gin_hifi2 vs +trimul_gin_hifi2_sn -- what the scoping gives back in speed.
# Every leg takes /tmp/bzg-timing.lock and waits for load < 24 (triatt-lx: a 6-pair ABBA on a loaded host
# cannot resolve 0.02-0.05 s/fold).
set -u
R=/home/ttuser/bzg/bzg-variant-fidelity
T=$R/tt-bio
PY=/home/ttuser/bzg/env/bin/python
C=${CHIP:-14}
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
log() { echo "$(date -u +%FT%TZ) $*"; }

# leg.sh launches a python script, so this bash chain carries its own guard call (triatt-lx lesson).
g=$(bash /home/ttuser/bzg/census/guard.sh) || { log "refused: $g"; exit 3; }

log "verify start on chip $C"
( cd $T/perf/bzg_varfid && env TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C \
  TT_BIO_LEASE_HOLDER=worker:bzg-variant-fidelity TT_METAL_CACHE=$R/mcache/c$C PYTHONPATH=$T \
  timeout 5400 $PY ab_b8_fold.py --a '' --b=+trimul_gin_hifi2_sn --pairs 0 --quiet-wait 0 \
  --out $R/out/verify_gh2sn.json ) >> $R/out/verify.log 2>&1
log "verify rc=$?"

$PY - "$R/out/verify_gh2sn.json" <<'EOF' || { log "verify FAILED, no pricing"; exit 3; }
import json, sys
v = json.load(open(sys.argv[1]))
a, b = v["warm_a"], v["warm_b"]
assert a["digest"] != b["digest"], f"the sn arm changed nothing: {a['digest']}"
hi, tr = b["triatt"].get("trimul_HiFi2", 0), b["triatt"].get("trimul_trunk", 0)
assert hi and tr and abs(hi - tr) <= 0.05 * (hi + tr), f"not a 1:1 node split: HiFi2 {hi}, trunk {tr}"
assert a["triatt"].get("trimul_HiFi2", 0) == 0, a["triatt"]
print(f"verified: shipped {a['digest']}, sn {b['digest']}, trimul HiFi2 {hi} / trunk {tr}")
EOF

for job in "gh2sn  --a= --b=+trimul_gin_hifi2_sn" \
           "tlsn   --a= --b=+triatt_lofi_sn" \
           "gh2sn_vs_gh2  --a=+trimul_gin_hifi2 --b=+trimul_gin_hifi2_sn"; do
  set -- $job
  name=$1; shift
  g=$(bash /home/ttuser/bzg/census/guard.sh) || { log "refused: $g"; exit 3; }
  log "$name start"
  bash $T/perf/bzg_varfid/leg.sh $name $C perf/bzg_varfid/ab_b8_fold.py \
    --pairs 6 "$@" --max-load 24 --out $R/out/abba_$name.json
  log "$name rc=$?"
done
log "CEILING DONE"
