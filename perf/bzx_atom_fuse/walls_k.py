"""Warm-fold wall deltas across the S7 grade arms. Same read as perf/bzx_precision/walls.py, but this
run dir is chunked as <arm>/k<i>/ (one chunk of inputs a dir), not <arm>/c<chip>/. Seed 101 is the cold
compile rep and is dropped. Sequential arms, so this is a supporting read, not the ABBA measurement."""
import glob, json, sys, statistics as st

run = sys.argv[1] if len(sys.argv) > 1 else "perf/bzx_atom_fuse/run_s7"
arms = (sys.argv[2] if len(sys.argv) > 2 else "n0,af").split(",")
d = {}
for a in arms:
    for path in sorted(glob.glob(f"{run}/{a}/*/bench.jsonl")):
        for line in open(path):
            r = json.loads(line)
            if r.get("ev") == "rep" and r["seed"] != 101:
                clk = next(iter(r["aiclk"].values()))
                d[(a, r["input"], r["seed"])] = (r["fold_s"], clk["median"], clk["min"])
base = arms[0]
for a in arms[1:]:
    dl, rel, clk = [], [], []
    for (aa, i, s), (f, c, cm) in d.items():
        if aa == a and (base, i, s) in d and not i.startswith("l512"):
            b = d[(base, i, s)][0]
            dl.append(f - b); rel.append(b / f); clk.append(c)
    if dl:
        print(f"{a} vs {base}: n={len(dl)} median delta {st.median(dl):+.3f} s/fold (5 samples), "
              f"mean {st.mean(dl):+.3f}, median speedup {st.median(rel):.4f}x, "
              f"AICLK median {st.median(clk)} (min of medians {min(clk)})")
bc = [v[1] for k, v in d.items() if k[0] == base]
if bc:
    print(f"{base} AICLK medians during the fold: min {min(bc)}, median {st.median(bc)}, max {max(bc)}")
