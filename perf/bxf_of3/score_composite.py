import json, glob, os, sys
d0 = sys.argv[1] if len(sys.argv) > 1 else "."
rows = {}
for f in sorted(glob.glob(os.path.join(d0, "*.json"))):
    d = json.load(open(f))
    p = d["passes"][-1]
    fl = p["folds"]
    tot = sum(x["wall_s"] for x in fl)
    n = sum(len(x["members"]) if "members" in x else 1 for x in fl)
    tag = os.path.basename(f)[:-5]
    rows[tag] = (len(d["passes"]) - 1, len(fl), n, tot, tot / n, p["aiclk"]["median"], p.get("loadavg"))
    print("%-14s pass%d folds=%d targets=%d total=%7.3f per-target=%6.3f aiclk=%s load=%s" % ((tag,) + rows[tag]))
for mode in ("fast", "normal"):
    A = [rows[k][4] for k in rows if k.startswith(mode + "-a")]
    B = [rows[k][4] for k in rows if k.startswith(mode + "-b")]
    if A and B:
        a, b = sum(A) / len(A), sum(B) / len(B)
        print("%s COMPOSITE: A(pre-BXF w1) %.3f s/fold  B(today w6) %.3f s/fold  ratio %.3fx  (legs A=%d B=%d)"
              % (mode, a, b, a / b, len(A), len(B)))
