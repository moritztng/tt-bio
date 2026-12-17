#!/usr/bin/env bash
# run14: finish the landing proof run13 could not. run13 asked for the plain-normal arm as `nnew:L=`, and an empty
# L= spec crashed bench.py (IndexError in lever_set), so the landed default was never folded. Arm name only here
# (no L=), which is the grammar for "fold the shipped default"; bench.py now also maps `L=` to that instead of
# exporting TT_BIO_LEVERS="" (which would have folded with NO levers at all).
# Proof: card 1 (the card that graded n_w8), 28VJ seeds 102-104 warm, plain normal on the landed tree must give the
# same digests as normal with the three levers spelled out (run13/nw8fp) and as the graded n_w8 arm.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
PY=/home/ttuser/tt-bio-dev/env/bin/python
CARD=1
cd "$WT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
out="$P/run14/nnew/c$CARD"; rm -rf "$out"; mkdir -p "$out"
echo "$(date -u +%FT%TZ) start nnew (plain normal, landed tree $(git rev-parse --short HEAD))"
PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD \
  TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
  timeout 3600 "$PY" "$WT/perf/spd/bench.py" --model boltz2 --out "$out" \
    --chip $CARD --arm nnew --inputs 28VJ --seed 101 --warm 3
rc=$?
echo "$(date -u +%FT%TZ) end nnew rc=$rc"

/usr/bin/python3 -I - "$P" <<"PYEOF" > "$P/run14_digests.txt"
import json, pathlib, sys
P = pathlib.Path(sys.argv[1])
d = {}
for root in (P / "run14", P / "run13", P / "run6" / "n_w8"):
    for f in root.rglob("bench.jsonl"):
        for line in f.open():
            r = json.loads(line)
            if r.get("ev") == "rep" and r.get("kind") == "warm" and r["input"] == "28VJ":
                d.setdefault(r["arm"], {})[r["seed"]] = r["digest"]
for arm in sorted(d):
    for s in sorted(d[arm]):
        print(arm, s, d[arm][s])
def cmp(a, b):
    if a not in d or b not in d: return f"SKIP {a} vs {b}"
    k = sorted(set(d[a]) & set(d[b]))
    return ("MATCH" if k and all(d[a][s] == d[b][s] for s in k) else "MISMATCH") + f" {a} vs {b} ({len(k)} seeds)"
print(cmp("nnew", "nw8fp"))
print(cmp("nnew", "n_w8"))
PYEOF
cat "$P/run14_digests.txt"
date -u +%FT%TZ > "$P/run14.done"
