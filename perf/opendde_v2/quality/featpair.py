"""Feature-level grade without a truth: one arm's folds of a job against a reference arm's folds of the same job,
beside the reference against itself on its other seeds (the seed floor).

    <ost env>/bin/python featpair.py --ref DIR --test DIR [--job NAME ...] --out OUT.json

Each DIR has upstream's layout <job>/seed_<s>/predictions/<job>_sample_<k>.cif + _summary_confidence_sample_<k>.json
(upstream's dumper, opendde-v2-ref's CPU goldens, fair-gpu's GPU CIFs, tt-bio's <model>_results_*/ tree).
Per job: matched all-atom RMSD (perf/mol1_quality/grade.matched_rmsd: best sample pairing, Kabsch, shared atoms)
of test vs ref at the same seed, and of ref seed vs ref seed (every pair of its seeds); confidence deltas of
the top-ranked sample and of the sample means, beside the same deltas between ref seeds. The bar is relative: a
test-vs-ref deviation inside the ref's own cross-seed spread is variation upstream already accepts.
"""
import argparse, itertools, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "mol1_quality")]
from grade import atoms, matched_rmsd  # noqa: E402

CONF = ("plddt", "ptm", "iptm", "ranking_score")


def folds(root, job):
    """{seed: [(rank, atoms, summary)]} for one job under an arm dir (searched recursively for <job>/seed_*)."""
    out = {}
    for d in sorted(root.rglob(f"{job}/seed_*/predictions")):
        seed = int(d.parent.name.split("_", 1)[1])
        got = []
        for cif in sorted(d.glob(f"{job}_sample_*.cif")):
            k = int(cif.stem.rsplit("_", 1)[1])
            sj = cif.with_name(f"{job}_summary_confidence_sample_{k}.json")
            got.append((k, atoms(cif), json.loads(sj.read_text()) if sj.exists() else {}))
        if got:
            out[seed] = sorted(got, key=lambda x: x[0])
    return out


def conf(fs):
    """top-ranked sample's confidences and the means over samples (pLDDT on 0..1)."""
    def g(s, k):
        v = s.get(k)
        return None if v is None else float(v) / (100.0 if k == "plddt" and float(v) > 1.5 else 1.0)
    top = {k: g(fs[0][2], k) for k in CONF}
    mean = {k: (float(np.mean(v)) if (v := [g(s, k) for _, _, s in fs if g(s, k) is not None]) else None) for k in CONF}
    return top, mean


def deltas(a, b):
    return {k: (a[k] - b[k]) if a.get(k) is not None and b.get(k) is not None else None for k in CONF}


def job_grade(ref, test):
    r_seeds, t_seeds = sorted(ref), sorted(test)
    same = [s for s in t_seeds if s in ref]
    rm = [m for s in same if (m := matched_rmsd([x[1] for x in ref[s]], [x[1] for x in test[s]])) is not None]
    fl = [m for s, t in itertools.combinations(r_seeds, 2)
          if (m := matched_rmsd([x[1] for x in ref[s]], [x[1] for x in ref[t]])) is not None]
    # Two devices draw different noise from the same seed number, so same-seed pairs may be no closer than any two
    # seeds. The like-for-like bar is every test seed against every OTHER ref seed, beside ref vs ref.
    xs = [m for s in t_seeds for t in r_seeds if t != s
          if (m := matched_rmsd([x[1] for x in ref[t]], [x[1] for x in test[s]])) is not None]
    ts = [m for s, t in itertools.combinations(t_seeds, 2)
          if (m := matched_rmsd([x[1] for x in test[s]], [x[1] for x in test[t]])) is not None]
    cd = [deltas(conf(test[s])[1], conf(ref[s])[1]) for s in same]
    cf = [deltas(conf(ref[t])[1], conf(ref[s])[1]) for s, t in itertools.combinations(r_seeds, 2)]
    agg = lambda ds: {k: (float(np.mean([abs(d[k]) for d in ds if d[k] is not None]))  # noqa: E731
                          if any(d[k] is not None for d in ds) else None) for k in CONF}
    out = {"seeds_ref": r_seeds, "seeds_test": t_seeds, "seeds_paired": same,
           "rmsd_A": {"test_vs_ref_median": float(np.median(rm)) if rm else None, "n": len(rm), "values": rm,
                      "floor_ref_cross_seed_median": float(np.median(fl)) if fl else None, "floor_n": len(fl),
                      "test_vs_ref_cross_seed_median": float(np.median(xs)) if xs else None, "cross_n": len(xs),
                      "test_cross_seed_median": float(np.median(ts)) if ts else None, "test_floor_n": len(ts),
                      "floor_values": fl, "cross_values": xs},
           "conf_abs_delta_sample_mean": {"test_vs_ref": agg(cd), "floor_ref_cross_seed": agg(cf)}}
    r = out["rmsd_A"]
    out["within_floor"] = (None if r["test_vs_ref_median"] is None or r["floor_ref_cross_seed_median"] is None
                           else r["test_vs_ref_median"] <= r["floor_ref_cross_seed_median"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, type=Path)
    ap.add_argument("--test", required=True, type=Path)
    ap.add_argument("--job", action="append", default=[], help="job names (default: every job in --test)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    jobs = a.job or sorted({p.parent.parent.name for p in a.test.rglob("seed_*/predictions")})
    res = {}
    for j in jobs:
        ref, test = folds(a.ref, j), folds(a.test, j)
        res[j] = job_grade(ref, test) if ref and test else {"missing": ("ref " if not ref else "") + ("test" if not test else "")}
    a.out.write_text(json.dumps({"ref": str(a.ref), "test": str(a.test), "jobs": res}, indent=1))
    for j, r in res.items():
        x = r.get("rmsd_A", {})
        print(j, r.get("missing") or f"rmsd {x.get('test_vs_ref_median')} vs floor {x.get('floor_ref_cross_seed_median')}")


if __name__ == "__main__":
    main()
