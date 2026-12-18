#!/usr/bin/env python3
"""bxf-esmf: read a normal-mode screen arm as a pLDDT delta against the stored g0 grade leg.

    python3 read19.py <screen dir> [<g0 bench.jsonl> ...]

With only the screen dir it prints each arm's per-fold pLDDT as JSON (run it on the Galaxy, where the
arms live). With a g0 leg beside it, it prints the delta an arm carries against main's set: the arm that
cancels the drop names the lever that costs the confidence. pLDDT comes out of bench.jsonl samples_conf,
so nothing has to be fetched or scored.
"""
import glob, json, os, statistics, sys


def load(p):
    d = {}
    for line in open(p):
        try:
            r = json.loads(line)
        except ValueError:
            continue  # a run still appending can leave a half-written tail
        if r.get("ev") == "rep" and r.get("samples_conf") and not r.get("err"):
            d[r["input"] + "|" + str(r["seed"])] = statistics.mean(c["plddt"] for c in r["samples_conf"])
    return d


arms = {os.path.basename(os.path.dirname(f)): load(f)
        for f in sorted(glob.glob(os.path.join(sys.argv[1], "*/bench.jsonl")))}
if len(sys.argv) < 3:
    print(json.dumps(arms))
    raise SystemExit
ref = {}
for f in sys.argv[2:]:
    ref.update(load(f))
for name, d in sorted(arms.items()):
    ks = [k for k in d if k in ref]
    # An arm is 3 complexes x 5 seeds, of which 12 are warm; test what it can reach, not the rep total.
    if len(ks) < 12:
        print(f"{name:10s} incomplete {len(ks)}/15")
        continue
    per = sorted({k.split("|")[0] for k in ks})
    print(f"{name:10s} n={len(ks):2d} dplddt={statistics.mean(d[k] - ref[k] for k in ks):+.4f}  " +
          " ".join(f"{c}={statistics.mean([d[k] - ref[k] for k in ks if k.startswith(c)]):+.4f}" for c in per))
