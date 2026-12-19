#!/usr/bin/env bash
# Cross-box / cp312 leg of law 1219w: same tree fef91a4ac1, same seed/target/mode, width 1,
# nothing armed. .33 gave ONE sha across all 24 chips (b8ed5549 for 28VJ_512 normal).
# If qb2 cp312 reproduces b8ed5549, box AND python tag are both dead as explanations at width 1.
set -u
B=/home/ttuser/bxf/abicut; WT=$B/tree; CHIP=3
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-orchestrator
export PYTHONPATH="$WT" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TT_METAL_CACHE="$WT/.metal-cache-c3"
unset TT_BIO_LEVERS OF3_ATOM_PAD_NP OF3_ATOM_BUCKET OF3_MSA_ROW_BUCKET TT_BIO_BH_ETH_DISPATCH
mkdir -p "$TT_METAL_CACHE"
cd "$WT" || exit 1
for arm in a b; do
  for tgt in 28VJ_512 9LLG_512; do
    N="qb2cut_${tgt}_normal_$arm"
    [ -f "$B/out/$N.json" ] && continue
    timeout 7200 /home/ttuser/tt-bio-dev/env/bin/python3 "$B/solo_card.py" --tree "$WT" \
      --data /home/ttuser/spd-data --target "$tgt" --seed 101 --out "$B/out/$N.json" \
      > "$B/logs/$N.log" 2>&1
    echo "rc=$? $(date -u +%FT%TZ) $N" >> "$B/logs/ledger.txt"
  done
done
