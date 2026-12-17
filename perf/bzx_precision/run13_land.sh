#!/usr/bin/env bash
# run13: land n_w8 (dit_hifi2 + dit_mask8 + dit_w8) in BH_LEVERS_NORMAL, then prove the landed default reproduces
# the graded arm. The patch is applied only AFTER run12 finishes: run12's n_lofi arm composes +triatt_lofi on top
# of whatever BH_LEVERS_NORMAL is at process start, so editing the set mid-run would silently turn the remaining
# chunks into n_prec. Proof: on card 1 (the card that graded n_w8), plain normal on the patched tree vs normal with
# the three levers spelled out, same input and seeds; equal digests = the edit added exactly those three.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
PY=/home/ttuser/tt-bio-dev/env/bin/python
CARD=1
cd "$WT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

for i in $(seq 1 120); do [ -s "$P/run12.done" ] && break; sleep 60; done
[ -s "$P/run12.done" ] || { echo "run12 never finished; not landing"; exit 1; }
echo "$(date -u +%FT%TZ) run12 done, applying patch"

git apply --check /home/ttuser/land_n_w8.patch || { echo "patch does not apply"; exit 1; }
git apply /home/ttuser/land_n_w8.patch
PYTHONPATH="$WT" "$PY" -m pytest -q tests/test_precision_levers.py > "$P/run13_pytest.log" 2>&1 || {
  echo "pytest FAILED, reverting"; git checkout -- tt_bio/boltz2.py tests/test_precision_levers.py; exit 1; }
echo "$(date -u +%FT%TZ) pytest ok: $(tail -1 "$P/run13_pytest.log")"

for spec in "nnew:L=" "nw8fp:L=+dit_hifi2+dit_mask8+dit_w8"; do
  name="${spec%%:*}"; out="$P/run13/$name/c$CARD"; rm -rf "$out"; mkdir -p "$out"
  echo "$(date -u +%FT%TZ) start $spec"
  PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD \
    TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
    timeout 3600 "$PY" "$WT/perf/spd/bench.py" --model boltz2 --out "$out" \
      --chip $CARD --arm "$spec" --inputs 28VJ --seed 101 --warm 3
  echo "$(date -u +%FT%TZ) end $name rc=$?"
done

/usr/bin/python3 - "$P" <<"PYEOF" > "$P/run13_digests.txt"
import json, pathlib, sys
P = pathlib.Path(sys.argv[1])
d = {}
for root in (P / "run13", P / "run6" / "n_w8"):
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
cat "$P/run13_digests.txt"

git add tt_bio/boltz2.py tests/test_precision_levers.py
git commit -q -F - <<'MSGEOF'
perf(boltz2): land the token-DiT bfp8 set in Blackhole normal (dit_hifi2, dit_mask8, dit_w8)

44-fold BH normal grade on qb2 (11 complexes x seeds 101-104, 5 samples, run9/n_w8 vs run6/m62, 0 failed or
non-finite): PASS. DockQ -0.0039 [-0.0150, +0.0044], CA-lDDT -0.0023 [-0.0061, +0.0027], pLDDT -0.0018 (worst
complex -0.006), ipTM +0.0462, docking 24/44 both arms, same-seed top pose 1.276 A against a 1.564 A A/A seed
floor. Worth -0.246 s of 200-step diffusion replay on cdk2x2_512 at AICLK 1331-1350 MHz.

triatt_lofi stays fast-only: stacked on top of this set it is what pushed the normal grade off the bar
(run7/n_prec, DockQ CI [-0.0176, -0.0001], pose median 1.587 A). BH_LEVERS_FAST is unchanged in content because
it composes over BH_LEVERS_NORMAL.
MSGEOF
git push -q origin wk/bzx-precision-graded && echo "$(date -u +%FT%TZ) pushed $(git log --oneline -1)"
date -u +%FT%TZ > "$P/run13.done"
echo "$(date -u +%FT%TZ) run13 ALL DONE"
