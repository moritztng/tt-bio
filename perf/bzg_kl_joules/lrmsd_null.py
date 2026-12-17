"""How often does grade.py's signed-CI test on LRMSD fail when NOTHING changed but the seed?

The native 11-set graded `trimul_gin_hifi2` FAIL on LRMSD alone. LRMSD is read off the top-ranked sample of 5
and six of the eleven complexes are mis-docked in BOTH arms (19-100 A), where it is a jump metric: the base arm
itself swings 41.8-84.3 A across seeds on 9TH6. This builds the null of the same statistic from the BASE ARM
ALONE - split its seeds into two disjoint halves, call one half 'test', run grade.py's per-complex mean +
percentile bootstrap - and reports how often that null reaches the observed delta and how often its CI excludes 0.

A 2-vs-2 split carries twice the variance of the real 4 paired folds, so the raw null is wider than the real
test; the scaled column divides each per-complex delta by sqrt(2) to match the real statistic's variance.

    python3 perf/bzg_kl_joules/lrmsd_null.py GRADE_SET_DIR --data SPD_DATA [--metric lrmsd]
"""
import argparse, itertools, json, random, statistics
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("set_dir", type=Path)
ap.add_argument("--base", default="n0")
ap.add_argument("--test", default="gh2")
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--metric", default="lrmsd")
ap.add_argument("--draws", type=int, default=400)
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
random.seed(7)

cache = json.JSONDecoder().raw_decode((a.data / "grade_cache.json").read_text())[0]
top = {}
for f in a.set_dir.rglob("bench.jsonl"):
    for line in f.read_text().splitlines():
        r = json.loads(line)
        if r.get("ev") != "rep" or r["arm"] not in (a.base, a.test) or r["err"] or not r.get("samples_conf"):
            continue
        sd = Path(r["struct_dir"])
        sd = sd if sd.exists() else f.parent / sd.name
        c = str(sd / f"{r['input']}.cif")  # rank 0 = the sample a user keeps
        if c in cache:
            top[(r["arm"], r["input"], r["seed"])] = cache[c][a.metric]

pdbs = sorted({k[1] for k in top})
B = {(p, s): v for (arm, p, s), v in top.items() if arm == a.base}
T = {(p, s): v for (arm, p, s), v in top.items() if arm == a.test}

def boot_ci(per_complex, n):
    m = [statistics.mean(random.choices(per_complex, k=len(per_complex))) for _ in range(n)]
    m.sort()
    return m[int(0.025 * n)], m[int(0.975 * n) - 1]

real = [statistics.mean([T[(p, s)] - B[(p, s)] for s in sorted({q[1] for q in T if q[0] == p})
                         if (p, s) in B]) for p in pdbs]
lo, hi = boot_ci(real, 20000)
real_mean = statistics.mean(real)
print(f"{a.metric}: real {a.test}-{a.base} mean over {len(pdbs)} complexes {real_mean:+.3f} A, "
      f"95 % CI [{lo:+.3f}, {hi:+.3f}], CI excludes 0: {lo > 0 or hi < 0}")

splits = {}  # per complex: every ordered 2-vs-2 seed split of the base arm
for p in pdbs:
    ss = sorted(s for q, s in B if q == p)
    half = len(ss) // 2
    d = []
    for grp in itertools.combinations(ss, half):
        rest = [s for s in ss if s not in grp]
        if len(rest) != half:
            continue
        x = statistics.mean(B[(p, s)] for s in rest) - statistics.mean(B[(p, s)] for s in grp)
        d += [x, -x]
    splits[p] = d

for scale, label in ((1.0, "raw 2v2"), (2 ** -0.5, "variance-matched")):
    means, excl, reached = [], 0, 0
    for _ in range(a.draws):
        d = [random.choice(splits[p]) * scale for p in pdbs]
        m = statistics.mean(d)
        means.append(m)
        l, h = boot_ci(d, a.boot)
        excl += (l > 0 or h < 0)
        reached += abs(m) >= abs(real_mean)
    means.sort()
    print(f"null ({label}, {a.draws} draws): mean {statistics.mean(means):+.3f} A, "
          f"sd {statistics.pstdev(means):.3f}, 5-95 % [{means[a.draws // 20]:+.3f}, {means[-a.draws // 20]:+.3f}], "
          f"CI excludes 0 in {100 * excl / a.draws:.0f} % of draws, |mean| >= |real| in {100 * reached / a.draws:.0f} %")
