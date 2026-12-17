#!/usr/bin/env bash
# run10: prove the landed BH_LEVERS_FAST reproduces the graded f_prec arm exactly. Same card, same input, same
# seeds: arm `fastnew` is the plain --fast flag path on the patched tree, arm `fprefp` is --fast plus the three
# levers spelled out (what run7/f_prec graded). Equal digests = the edit added exactly those three and nothing else.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
RUN=$P/run10
CARD=3
PY=/home/ttuser/tt-bio-dev/env/bin/python
cd "$WT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for spec in "fastnew:fast" "fprefp:fast:L=+triatt_lofi+dit_w8+dit_qkvf_h2"; do
  name="${spec%%:*}"; out="$RUN/$name/c$CARD"; rm -rf "$out"; mkdir -p "$out"
  echo "$(date -u +%FT%TZ) start $spec"
  PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD \
    TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
    timeout 3600 "$PY" "$WT/perf/spd/bench.py" --model boltz2 --out "$out" \
      --chip $CARD --arm "$spec" --inputs 28VJ --seed 101 --warm 2
  echo "$(date -u +%FT%TZ) end $name rc=$?"
done
/usr/bin/python3 - "$RUN" <<"PYEOF" > "$P/run10_digests.txt"
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
d = {}
for f in root.rglob("bench.jsonl"):
    for line in f.open():
        r = json.loads(line)
        if r.get("ev") == "rep" and r.get("kind") == "warm":
            d.setdefault(r["arm"], {})[(r["input"], r["seed"])] = r["digest"]
for arm, v in sorted(d.items()):
    for k in sorted(v):
        print(arm, k, v[k])
arms = sorted(d)
if len(arms) == 2:
    a, b = d[arms[0]], d[arms[1]]
    keys = sorted(set(a) & set(b))
    print("MATCH" if keys and all(a[k] == b[k] for k in keys) else "MISMATCH", len(keys), "pairs")
PYEOF
cat "$P/run10_digests.txt"
date -u +%FT%TZ > "$P/run10.done"
