"""False-fail rate of the pooled fold bar at n seeds a side: upstream graded against itself on disjoint seed subsets.
   python perf/opendde_v2/features_selfnull.py GOLDENS_DIR JOB N"""
import sys, os, itertools, numpy as np
from pathlib import Path
wt = str(Path(__file__).resolve().parents[2]); sys.path[:0] = [wt + "/tests", wt + "/perf/mol1_quality"]
os.environ.setdefault("OPENDDE_V2_FEATURE_RUNS", "x"); os.environ.setdefault("OPENDDE_V2_FEATURE_REF", "x")
import test_opendde_v2_features as T
from grade import atoms, rmsd
ref, job, n = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
f = T._folds(ref, job); seeds = sorted(f)
A = {s: [atoms(c) for _k, (c, _j) in sorted(f[s].items())] for s in seeds}
cache = {}
def r(a, b):
    k = (min(a, b), max(a, b))
    if k not in cache: cache[k] = rmsd(A[k[0][0]][k[0][1]], A[k[1][0]][k[1][1]])
    return cache[k]
idx = lambda S: [(s, i) for s in S for i in range(len(A[s]))]
fails = tot = 0; worst = 0
for G in itertools.combinations(seeds, n):
    rest = [s for s in seeds if s not in G]
    for X in itertools.combinations(rest, n):
        g, x = idx(G), idx(X)
        gg = np.median([r(a, b) for a, b in itertools.combinations(g, 2)])
        tt = np.median([r(a, b) for a, b in itertools.combinations(x, 2)])
        gt = np.median([r(a, b) for a in g for b in x])
        m = max(tt, gt) / gg; worst = max(worst, m); tot += 1; fails += m > T.SPREAD_SLACK
print(f"{job} n={n}: upstream-vs-upstream fails the {T.SPREAD_SLACK}x bar in {fails}/{tot} subset pairs, worst ratio {worst:.2f}")
