"""How often does a grading rule FAIL an arm that IS upstream? Measured on real upstream folds, not assumed.

    python3 sim_null.py ROWS.json [--draws 200] [--seeds 3] [--targets N] [--boot 2000]

ROWS.json: grader rows with two upstream arms on disjoint seeds (Mol-1's qb2 ~/mol1-quality/work/rows.json: gpu on
42/66/101/2024/8888, gpu_self on 7/13/77/1234/9999, same bf16 upstream). Per draw, each case's ten upstream seeds are
shuffled into three disjoint arms (base, test, self) of --seeds each, relabelled 0..s-1, optionally on a random subset
of --targets cases. Every arm is upstream, so any FAIL is a false fail. Reports the rate for the Mol-1 rule
(perf/mol1_quality/mol1_stats.verdict, its per-set verdicts included) and the OpenDDE v2 rule (kq_stats.grade).
"""
import argparse, json, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "mol1_quality")]
import kq_stats  # noqa: E402
import mol1_stats  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", type=Path)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--targets", type=int, default=0, help="random subset of this many cases per draw (0 = all)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--no-mol1", action="store_true")
    ap.add_argument("--two-arms", action="store_true", help="base and test only (seeds each up to 5), no self arm: "
                    "the power of the TT-vs-GPU comparison at the real grade's seed count")
    ap.add_argument("--shift", action="append", default=[], help="METRIC=DELTA added to the test arm: a power check, "
                    "the rule must FAIL a shift beyond the metric's margin")
    a = ap.parse_args()
    shift = {k: float(v) for k, v in (x.split("=", 1) for x in a.shift)}
    rows = [r for r in json.loads(a.rows.read_text()) if not r.get("missing") and r["arm"] in ("gpu", "gpu_self")]
    by = defaultdict(lambda: defaultdict(dict))  # case -> seed -> row
    for r in rows:
        by[r["case"]][(r["arm"], r["seed"])] = r
    narm = 2 if a.two_arms else 3
    cases = [c for c, v in by.items() if len(v) >= narm * a.seeds]
    mol1_stats.N_BOOT = a.boot
    g = kq_stats.Grader(n_boot=a.boot)
    rng = np.random.default_rng(1)
    res = {"mol1": Counter(), "opendde-v2": Counter(), "opendde_v2_checks": Counter()}
    for i in range(a.draws):
        cs = list(rng.choice(cases, a.targets, replace=False)) if a.targets else cases
        sim = []
        for c in cs:
            keys = list(by[c]); rng.shuffle(keys)
            for j, arm in enumerate(("gpu", "tt_x", "gpu_self")[:narm]):
                for s, k in enumerate(keys[j * a.seeds:(j + 1) * a.seeds]):
                    r = dict(by[c][k], arm=arm, seed=s)
                    if arm == "tt_x":
                        r.update({m: r[m] + d for m, d in shift.items() if r.get(m) is not None})
                    sim.append(r)
        sd = tuple(range(a.seeds))
        if not a.no_mol1:
            pooled = mol1_stats.verdict(sim, "tt_x", seeds=sd)["verdict"]
            sets = {r["set"] for r in sim}
            per_set = [mol1_stats.verdict(sim, "tt_x", cases={r["case"] for r in sim if r["set"] == s}, seeds=sd)["verdict"]
                       for s in sets]
            res["mol1"]["FAIL" if pooled == "FAIL" or "FAIL" in per_set else pooled] += 1
        k = (kq_stats.grade(sim, "tt_x", grader=g) if not a.two_arms else
             (lambda t: {"verdict": t["verdict"], "status": {m: x["status"] for m, x in t["checks"].items() if x}})(
                 g.compare(sim, "tt_x", "gpu")))
        res["opendde-v2"][k["verdict"]] += 1
        for m, st in k["status"].items():
            res["opendde_v2_checks"][f"{m}:{st}"] += 1
        print(i, dict(res["mol1"]), dict(res["opendde-v2"]), flush=True, file=sys.stderr)
    out = {"draws": a.draws, "seeds_per_arm": a.seeds, "targets": a.targets or len(cases), "boot": a.boot,
           **{k: dict(v) for k, v in res.items()}}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
