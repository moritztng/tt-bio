"""readab.py TAG...  (run on the Galaxy box)  warm seconds per arm of mkab.sh cells, per cell and pooled.

The first call of each process pays the program build and is dropped. Prints the median warm design_s, the calls
counted, the lowest AICLK sampled during them and the digest of each seed, so two arms can be compared for equality."""
import glob, json, os, statistics, sys

R = os.path.expanduser("~/spd/rfn-batchhang/out")
for tag in sys.argv[1:]:
    pooled = {}
    for cell in sorted(glob.glob(f"{R}/{tag}-*")):
        chip = open(f"{cell}/chip").read().strip() if os.path.exists(f"{cell}/chip") else "?"
        row = []
        for arm in sorted(os.listdir(cell)):
            p = f"{cell}/{arm}/calls.jsonl"
            if not os.path.exists(p):
                continue
            done = [json.loads(l) for l in open(p) if '"done"' in l]
            warm = [d for d in done if d["phase"] == "warm"]
            hung = os.path.exists(f"{cell}/{arm}/hang")
            pooled.setdefault(arm, []).extend(warm)
            if warm:
                row.append(f"{arm} {statistics.median(d['design_s'] for d in warm):.2f}s n={len(warm)} "
                           f"clk>={min(d['aiclk_min_mhz'] or 0 for d in warm):.0f}" + (" HUNG" if hung else ""))
            else:
                row.append(f"{arm} no warm call" + (" HUNG" if hung else ""))
        print(f"{os.path.basename(cell)} chip {chip}: " + " | ".join(row))
    for arm, warm in sorted(pooled.items()):
        if not warm:
            continue
        s = sorted(d["design_s"] for d in warm)
        dig = sorted({(d["seed"], d["digest"][:10]) for d in warm})
        print(f"  {tag} {arm}: median {statistics.median(s):.2f} s, min {s[0]:.2f}, max {s[-1]:.2f}, n={len(s)}, "
              f"AICLK median {statistics.median(d['aiclk_mhz'] or 0 for d in warm):.0f} MHz; digests {dig}")
