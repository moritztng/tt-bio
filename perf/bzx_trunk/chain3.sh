#!/bin/bash
# Step 3: with trimul_t1 ON (TT_BIO_LEVERS=+trimul_t1 over the BH normal set), A/B the gate sigmoid:
# ON arm = metal sigmoid (SIGPOLY 0, exact-ish), OFF arm = the degree-8 polynomial T1 ships (max |err| 3e-4).
# Prices T1s precision knob: what the exact sigmoid costs in seconds, and whether it shrinks T1s 0.347 A move.
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-fusion
OUT=$WT/perf/bzx_trunk/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-fusion
export TT_BIO_LEVERS="+trimul_t1"
cd "$WT" || exit 1
name=t1_sigpoly
[ -f "$OUT/$name.done" ] && { echo "[chain3] skip $name"; exit 0; }
echo "[chain3] $name start $(date -u +%FT%TZ)"
bash /home/ttuser/.coworker/scripts/benchlock.sh bzx-trunk-fusion -- "$PY" perf/of3_4xpd/xmodel_ab.py \
   --model boltz2 --tree "$WT" --size 512 --repeat 4 --label "$name" \
   --ab-attr tt_bio.trimul_tail:SIGPOLY=0/1 --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1
rc=$?
echo "[chain3] $name rc=$rc $(date -u +%FT%TZ)"
[ $rc -eq 0 ] && touch "$OUT/$name.done"
mkdir -p "$OUT/keep"
for f in "$OUT"/warm*-on_cdk2x2_512.cif "$OUT"/warm*-off_cdk2x2_512.cif; do
  [ -f "$f" ] && cp "$f" "$OUT/keep/sig_$(basename "$f")"
done
