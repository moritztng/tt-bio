"""OpenDDE v2 structure-level grade -> QUALITY.json (rule: state/opendde-v2/QUALITY-PLAN.md, frozen before any number).

    <ost env>/bin/python kq_grade.py --inputs INPUTS --cases CASES.json --work WORK --out QUALITY.json \
        --arm gpu=DIR --arm gpu_self=DIR [--arm tt_bh=DIR] [--arm tt_wh=DIR]

Scoring is the fleet's one FoldBench grader (perf/mol1_quality/grade.py: FoldBench postprocess + OpenStructure
compare-structures / compare-ligand-structures + DockQv2), unchanged; only the statistics are OpenDDE v2's
(kq_stats.py). Arms hold upstream's layout <case>/seed_<s>/predictions/ (tt-bio writes it under
<model>_results_<stem>/). gpu runs CASES seeds, gpu_self the self-test seeds, every tt_* arm the CASES seeds.
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "mol1_quality"), str(HERE.parents[1] / "mol1_quality" / "foldbench")]
import kq_stats  # noqa: E402


def summarize(g):
    """Compact per-check view: mean, family CI, TOST CI, status, and the seed floor beside it."""
    out = {}
    for m, x in g["test"]["checks"].items():
        if not x:
            continue
        out[m] = {k: x.get(k) for k in ("mean", "ci", "ci_tost90", "margin", "n", "status", "detectable_shift",
                                         "rho_test", "rho_base", "rate") if x.get(k) is not None}
        if "seed_floor" in x:
            out[m]["seed_floor"] = x["seed_floor"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True, type=Path)
    ap.add_argument("--cases", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--arm", action="append", default=[], help="name=DIR: gpu, gpu_self, tt_bh, tt_wh")
    ap.add_argument("--rows", type=Path, help="reuse scored rows (skips OpenStructure)")
    ap.add_argument("--boot", type=int, default=kq_stats.N_BOOT)
    a = ap.parse_args()
    spec = json.loads(a.cases.read_text())
    arms = dict(x.split("=", 1) for x in a.arm)
    a.work.mkdir(parents=True, exist_ok=True)
    if a.rows:
        rows = json.loads(a.rows.read_text())
    else:
        import grade as fb  # the FoldBench grader; imports OST-env packages
        rows = []
        for arm, d in arms.items():
            rows += fb.evaluate(arm, Path(d), spec["paired"], a.inputs, a.work)
        (a.work / "rows.json").write_text(json.dumps(rows))
    ok = [r for r in rows if not r.get("missing")]
    g = kq_stats.Grader(n_boot=a.boot)
    feats = defaultdict(set)  # FEATURES id -> case ids (rows carry "id|interface")
    sets = defaultdict(set)
    for c in spec["paired"]:
        for f in c.get("features", []):
            feats[f].add(c["id"])
        sets[c["set"]].add(c["id"])
    case_of = lambda r: r["case"].split("|")[0]  # noqa: E731

    def subset(ids):
        return {r["case"] for r in ok if case_of(r) in ids}

    seeds = {"gpu": tuple(spec["seeds"]), "gpu_self": tuple(spec["seeds_self_test"])}
    self_test = g.compare(ok, "gpu_self", "gpu", seeds)
    per_arch, per_feature = {}, {}
    for test in [x for x in arms if x.startswith("tt_")]:
        arch = test[3:]
        sd = dict(seeds, **{test: tuple(spec["seeds"])})
        base_cases = {case_of(r) for r in ok if r["arm"] == "gpu"}
        missing = sorted(base_cases - {case_of(r) for r in ok if r["arm"] == test})
        pooled = kq_stats.grade(ok, test, seeds=sd, grader=g)
        pf = {f: kq_stats.grade(ok, test, seeds=sd, cases=subset(ids), grader=g, family=len(feats))
              for f, ids in sorted(feats.items())}
        ps = {s: kq_stats.grade(ok, test, seeds=sd, cases=subset(ids), grader=g, family=len(sets))
              for s, ids in sorted(sets.items())}
        failed = sorted(k for k, v in {**pf, **{"set:" + s: v for s, v in ps.items()}}.items() if v["verdict"] == "FAIL")
        verdict = ("FAIL" if pooled["verdict"] == "FAIL" or failed else
                   "INCOMPLETE" if missing else pooled["verdict"])
        per_arch[arch] = {"verdict": verdict, "pooled": pooled["verdict"], "self_test": pooled["self_test"],
                          "metrics": summarize(pooled), "failed_subsets": failed, "missing": missing,
                          "n_targets": len({r["case"] for r in ok if r["arm"] == test}), "seeds": list(spec["seeds"])}
        per_feature[arch] = {**{f: {"verdict": v["verdict"], "status": v["status"]} for f, v in pf.items()},
                             **{"set:" + s: {"verdict": v["verdict"], "status": v["status"]} for s, v in ps.items()}}
    arch_v = {k: v["verdict"] for k, v in per_arch.items()}
    want = ("wh", "bh")
    verdict = ("FAIL" if "FAIL" in arch_v.values() else
               "PASS" if all(arch_v.get(k) == "PASS" for k in want) else "INCOMPLETE")
    pose = None
    if "gpu" in arms and not a.rows:
        import grade as fb
        pose = fb.pose(arms, "gpu", spec["paired"], a.work)
    q = {"verdict": verdict, "arch": {k: {"verdict": v} for k, v in arch_v.items()}, "per_arch": per_arch,
         "per_feature": per_feature, "metrics": {k: v["metrics"] for k, v in per_arch.items()},
         "n": {"cases": len(spec["paired"]), "rows": len(ok),
               "per_arm": {arm: len({case_of(r) for r in ok if r["arm"] == arm}) for arm in arms}},
         "seed_floor": {m: {k: x.get(k) for k in ("mean", "ci", "n", "status")} for m, x in self_test["checks"].items() if x},
         "self_test": self_test["verdict"], "headline": spec.get("headline"), "headline_note": spec.get("headline_note"),
         "rule": "state/opendde-v2/QUALITY-PLAN.md", "pose": pose,
         "paths": {"cases": str(a.cases), "inputs": str(a.inputs), "arms": arms, "rows": str(a.work / "rows.json")}}
    a.out.write_text(json.dumps(q, indent=1, default=float))
    print(json.dumps({"verdict": verdict, "arch": arch_v, "self_test": q["self_test"]}))


if __name__ == "__main__":
    main()
