"""Paired equivalence statistics for the OpenDDE v2 structure-level grade (rule frozen in state/opendde-v2/QUALITY-PLAN.md
before any OpenDDE v2 number existed).

Rows are the Mol-1 grader's rows ({arm, case, set, seed, <metric>}; perf/mol1_quality/grade.py evaluate()). Per
target, mean over its seeds; per metric, the paired difference mean(test - base) over targets with a percentile
bootstrap interval at family level 1 - ALPHA / K (Bonferroni over the K checks graded together).

A check PASSES when that interval lies inside +-MARGIN[metric] (equivalence, not "no detectable difference"). It is
INSUFFICIENT, not FAIL, when the upstream self-test on the same targets (gpu_self - gpu) does not itself pass at the
same level: then the set cannot tell an equivalent arm from a different one and more targets or seeds are owed.

Why not the Mol-1 rule (test interval inside the A/A interval widened by its own half-width, every check at 5 %, plus
per-set verdicts): each check fails an arm identical to upstream about 5 % of the time (calibration ~16 %), and a
dozen of them uncorrected, times eleven sets, fail a perfect port most of the time. sim_null.py measures both rules
on Mol-1's own upstream-vs-upstream seeds.
"""
from collections import defaultdict

import numpy as np

ALPHA = 0.05
N_BOOT = 20000
SEED = 0
# metric -> (equivalence margin, success threshold); absolute units: lDDT/DockQ/confidences on 0..1, LRMSD in A
# lig_ok: fraction of a target's seeds whose top pose has ligand RMSD < 2 A (the mean RMSD is heavy-tailed: 10-20 A
# misdocks make its interval unresolvable at any affordable n, sim_null.py)
METRICS = {"lddt": 0.02, "dockq": 0.05, "lddt_pli": 0.05, "lig_ok": 0.08,
           "plddt": 0.02, "ptm": 0.02, "iptm": 0.03, "ranking_score": 0.03}
SUCCESS_MARGIN = 0.08
CALIBRATION = (("plddt", "lddt"), ("iptm", "dockq"))
CALIBRATION_MARGIN = 0.10
MIN_TARGETS = 10


def per_target(rows, arm, metric, seeds=None):
    """{case: mean over seeds}; with seeds, only those seeds and only cases that have all of them."""
    acc = defaultdict(dict)
    if metric == "lig_ok":
        rows = [dict(r, lig_ok=float(r["lig_rmsd"] < 2.0)) for r in rows if r.get("lig_rmsd") is not None]
    for r in rows:
        if r.get("arm") == arm and r.get(metric) is not None and np.isfinite(r[metric]):
            if seeds is None or r["seed"] in seeds:
                acc[r["case"]][r["seed"]] = r[metric]
    return {c: float(np.mean(list(v.values()))) for c, v in acc.items() if seeds is None or len(v) == len(seeds)}


def top_success(rows, arm, seeds=None):
    """{case: 0/1}: FoldBench success of the top-ranked fold over the arm's seed budget."""
    best = {}
    for r in rows:
        if r.get("arm") != arm or r.get("missing") or (seeds is not None and r["seed"] not in seeds):
            continue
        if r["case"] not in best or (r.get("ranking_score") or -1e9) > (best[r["case"]].get("ranking_score") or -1e9):
            best[r["case"]] = r
    out = {}
    for c, r in best.items():
        if r.get("lig_rmsd") is not None and r.get("lddt_pli") is not None:
            out[c] = float(r["lig_rmsd"] < 2.0 and r["lddt_pli"] > 0.8)
        elif r.get("dockq") is not None:
            out[c] = float(r["dockq"] >= 0.23)
    return out


def _rank(x):
    return np.argsort(np.argsort(x, axis=-1), axis=-1).astype(float)


def _spearman_rows(x, y):
    """Spearman per bootstrap row of x, y (shape B x n)."""
    rx, ry = _rank(x), _rank(y)
    rx -= rx.mean(1, keepdims=True); ry -= ry.mean(1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rx * ry).sum(1) / den


def judge(mean, ci_eq, ci_fail, margin):
    """PASS: the TOST interval (90 %, level ALPHA per side) lies inside +-margin. Every check must pass for the arm to
    pass, an intersection-union test, so its false-PASS rate is ALPHA with no multiplicity correction (Berger 1982).
    FAIL: a resolved shift beyond the margin, i.e. the family interval (1 - ALPHA/K) excludes 0 and |mean| > margin,
    or it lies wholly beyond the margin; this side IS a union over K checks, hence Bonferroni.
    INSUFFICIENT otherwise: the set cannot tell, more targets or seeds are owed."""
    zero = ci_fail[0] <= 0 <= ci_fail[1]
    if -margin <= ci_eq[0] and ci_eq[1] <= margin:
        st = "PASS"
    elif (not zero and abs(mean) > margin) or ci_fail[0] > margin or ci_fail[1] < -margin:
        st = "FAIL"
    else:
        st = "INSUFFICIENT"
    return {"status": st, "ci_tost90": ci_eq, "detectable_shift": not zero}


class Grader:
    def __init__(self, n_boot=N_BOOT, seed=SEED, alpha=ALPHA):
        self.n_boot, self.seed, self.alpha = n_boot, seed, alpha

    def _idx(self, n):
        return np.random.default_rng(self.seed).integers(0, n, size=(self.n_boot, n))

    def _ci(self, samples, k):
        """Two-sided interval at family level ALPHA over k checks."""
        q = 100 * self.alpha / k / 2
        return [float(np.nanpercentile(samples, q)), float(np.nanpercentile(samples, 100 - q))]

    def _tost(self, samples):
        q = 100 * self.alpha
        return [float(np.nanpercentile(samples, q)), float(np.nanpercentile(samples, 100 - q))]

    def diff(self, t, b, k, margin):
        keys = sorted(set(t) & set(b))
        if len(keys) < MIN_TARGETS:
            return None
        d = np.array([t[c] - b[c] for c in keys])
        bs = d[self._idx(len(d))].mean(1)
        ci = self._ci(bs, k)
        return {"mean": float(d.mean()), "ci": ci, "n": len(keys), "margin": margin,
                **judge(float(d.mean()), self._tost(bs), ci, margin)}

    def calib(self, tc, ts, bc, bs, k):
        keys = sorted(set(tc) & set(ts) & set(bc) & set(bs))
        if len(keys) < MIN_TARGETS:
            return None
        arr = lambda m: np.array([m[c] for c in keys])
        i = self._idx(len(keys))
        rt = _spearman_rows(arr(tc)[i], arr(ts)[i]); rb = _spearman_rows(arr(bc)[i], arr(bs)[i])
        pt = float(_spearman_rows(arr(tc)[None], arr(ts)[None])[0]); pb = float(_spearman_rows(arr(bc)[None], arr(bs)[None])[0])
        ci = self._ci(rt - rb, k)
        return {"rho_test": pt, "rho_base": pb, "mean": pt - pb, "ci": ci, "n": len(keys), "margin": CALIBRATION_MARGIN,
                **judge(pt - pb, self._tost(rt - rb), ci, CALIBRATION_MARGIN)}

    def compare(self, rows, test, base, seeds=None, cases=None, family=1):
        """All checks of one arm against another: {"verdict": PASS|FAIL|INSUFFICIENT-free raw, "checks": {...}}."""
        if cases is not None:
            rows = [r for r in rows if r.get("case") in cases]
        sd = seeds or {}
        pt = {m: per_target(rows, test, m, sd.get(test)) for m in METRICS}
        pb = {m: per_target(rows, base, m, sd.get(base)) for m in METRICS}
        names = [m for m in METRICS if len(set(pt[m]) & set(pb[m])) >= MIN_TARGETS]
        cal = [(c, s) for c, s in CALIBRATION if c in names and s in names]
        st, sb = top_success(rows, test, sd.get(test)), top_success(rows, base, sd.get(base))
        has_succ = len(set(st) & set(sb)) >= MIN_TARGETS
        k = (len(names) + len(cal) + int(has_succ)) * family  # family: subsets graded together (per-feature)
        checks = {m: self.diff(pt[m], pb[m], k, METRICS[m]) for m in names}
        if has_succ:
            checks["success_rate"] = self.diff(st, sb, k, SUCCESS_MARGIN)
            checks["success_rate"]["rate"] = {test: float(np.mean(list(st.values()))), base: float(np.mean(list(sb.values())))}
        for c, s in cal:
            checks[f"calibration_{c}_vs_{s}"] = self.calib(pt[c], pt[s], pb[c], pb[s], k)
        st = [x["status"] for x in checks.values() if x]
        v = "FAIL" if "FAIL" in st else "INSUFFICIENT" if "INSUFFICIENT" in st or not st else "PASS"
        return {"verdict": v, "k": k, "checks": checks}


def grade(rows, test, base="gpu", self_arm="gpu_self", seeds=None, cases=None, grader=None, family=1):
    """The arm's comparison with base, beside the upstream self-test (self_arm vs base) under the same rule, which
    must PASS for the grade to mean anything (RFD4's first self-test failed upstream against itself)."""
    g = grader or Grader()
    t = g.compare(rows, test, base, seeds, cases, family)
    s = g.compare(rows, self_arm, base, seeds, cases, family)
    for m, x in t["checks"].items():
        f = s["checks"].get(m)
        if x and f:
            x["seed_floor"] = {k: f[k] for k in ("mean", "ci", "n")}
    status = {m: x["status"] for m, x in t["checks"].items() if x}
    v = t["verdict"] if s["verdict"] == "PASS" or t["verdict"] == "FAIL" else "INSUFFICIENT"
    return {"verdict": v, "self_test": s["verdict"], "status": status, "test": t, "self": s}
