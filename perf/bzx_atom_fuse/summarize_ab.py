"""Grade an xmodel_ab ABBA JSON against an A/A floor measured in the same window.

Why not a loadavg gate. The first version of this file rejected any pair whose 1-min loadavg
was >= 2.0. On qb1 that gate can never pass: SPD is a permanent campaign, so two or three folds
from other rows run on the other cards at all times (270 load samples over 2 h 15 min on
2026-12-19: min 5.33, median 8.73). The runner waited for a quiet box that does not exist and
measured nothing for two hours.

What co-tenancy actually threatens is the DIFFERENCE between the arms, and xmodel_ab already
alternates them adjacently (ABBA), so host noise lands on both arms of a pair. The honest
reference is therefore an A/A leg -- the same alternation with `--ab-lever none`, both arms
identical -- run in the same window on the same box. Its per-pair |delta| IS the floor, measured
rather than assumed. A lever counts only if it clears that floor with a consistent sign.

Hard gate that stays: AICLK >= 1300 MHz sampled DURING both folds of a pair. On Blackhole the
clock sets the fold time, so a pair clocked below that is an artifact, not a measurement.

Why the balanced quad estimator (bzx-trunk-kern, 2026-12-19). Toggling a lever costs the NEXT fold
about +0.069 s of host rebuild, and in an ABBA run the toggled arm alternates, so a plain median of
per-pair deltas carries half that bias. Averaging two ADJACENT pairs, whose toggle order is
opposite, cancels it. The quads are also near-independent, so their mean has an honest standard
error -- which is the number that decides a 0.03 s lever, not the per-pair spread that co-tenant
folds inflate to over a second.
"""
import json
import math
import statistics
import sys
from pathlib import Path

MIN_CLK = 1300
MIN_PAIRS = 6
MIN_QUADS = 4
ABS_BAR_S = 0.03          # campaign bar: under this is closed, not re-run
SE_MULT = 3.0             # |balanced delta| must beat this many standard errors, and the control
                          # leg by this many COMBINED standard errors
SIGN_P = 0.01             # two-sided binomial sign test on the quads. The first rule here ("n-1 of
                          # n quads same sign") is unreachable at this box's noise: with a quad SD
                          # near 0.2 s a real 0.12 s lever lands ~73 % of quads on its side, so it
                          # vetoed every lever under ~0.3 s regardless of n.


def balanced(kept):
    """Mean of adjacent-pair averages: cancels the post-toggle rebuild cost, gives a real SE.

    Pair 0 is already dropped upstream (its `on` arm follows the cold fold). A quad needs BOTH of
    its pairs to have survived the clock gate, otherwise the toggle orders no longer cancel.
    """
    d = {k["pair"]: k["delta"] for k in kept}
    quads = [round((d[i] + d[i + 1]) / 2, 4) for i in range(1, max(d, default=0), 2)
             if i in d and i + 1 in d]
    if len(quads) < 2:
        return {"n_quads": len(quads), "quads_s": quads}
    return {"n_quads": len(quads), "quads_s": quads,
            "balanced_delta_s": round(statistics.fmean(quads), 4),
            "balanced_se_s": round(statistics.stdev(quads) / len(quads) ** 0.5, 4),
            "quads_same_sign": max(sum(1 for q in quads if q < 0),
                                   sum(1 for q in quads if q > 0))}


def grade_file(path: Path):
    d = json.loads(path.read_text())
    by_pair = {}
    for f in d.get("folds", []):
        tag = f["tag"]
        if not tag.startswith("warm"):
            continue
        p_str, arm = tag[4:].split("-", 1)
        by_pair.setdefault(int(p_str), {})[arm] = f

    kept, rejected = [], []
    on_shas, off_shas = set(), set()
    for p in sorted(by_pair):
        pair = by_pair[p]
        if "on" not in pair or "off" not in pair:
            continue
        fon, foff = pair["on"], pair["off"]
        on_shas.update(fon.get("cif_sha256", {}).values())
        off_shas.update(foff.get("cif_sha256", {}).values())
        if p == 0:
            rejected.append((p, "cold_on_pair0"))
            continue
        c_on = (fon.get("aiclk") or {}).get("median")
        c_off = (foff.get("aiclk") or {}).get("median")
        if c_on is None or c_off is None or c_on < MIN_CLK or c_off < MIN_CLK:
            rejected.append((p, "clk(%s,%s)" % (c_on, c_off)))
            continue
        kept.append({"pair": p, "on_s": fon["fold_s"], "off_s": foff["fold_s"],
                     "delta": round(fon["fold_s"] - foff["fold_s"], 4),
                     "load": (float(fon["loadavg"][0]) + float(foff["loadavg"][0])) / 2,
                     "clk": min(c_on, c_off)})

    out = {"file": path.name,
           "lever": (d.get("ab_lever_s") or {}).get("lever") or d.get("ab_lever"),
           "n_pairs": len(by_pair), "n_kept": len(kept), "rejected": rejected,
           "bit_exact": on_shas == off_shas and len(on_shas) == 1,
           "pairs": kept}
    if kept:
        deltas = [k["delta"] for k in kept]
        out.update({
            "median_delta_s": round(statistics.median(deltas), 4),
            "deltas_s": deltas,
            "abs_pair_noise_s": round(statistics.median([abs(x) for x in deltas]), 4),
            "n_neg": sum(1 for x in deltas if x < 0),
            "on_median_s": round(statistics.median([k["on_s"] for k in kept]), 4),
            "off_median_s": round(statistics.median([k["off_s"] for k in kept]), 4),
            "clk_min": min(k["clk"] for k in kept),
            "clk_median": statistics.median([k["clk"] for k in kept]),
            "load_max": round(max(k["load"] for k in kept), 2),
            "load_median": round(statistics.median([k["load"] for k in kept]), 2),
        })
        out.update(balanced(kept))
    return out


def verdict(r, ctrl):
    """WIN / FAIL / NEED_MORE against the A/A control leg.

    The control is a measurement, not a constant: it carries its own balanced delta b0 and SE. A
    lever has to clear the campaign bar, be separated from zero by its own SE, and be separated
    from the control by the COMBINED SE. Grading against |b0| alone (the first version here) let an
    underpowered control -- 4 quads at load 12, b0 = -0.35 +- 0.47 s, which is just noise -- set a
    0.70 s bar that no real lever could ever clear.
    """
    if r["n_kept"] < MIN_PAIRS or r.get("n_quads", 0) < MIN_QUADS:
        return "NEED_MORE(%d pairs/%d quads)" % (r["n_kept"], r.get("n_quads", 0))
    b, se, nq = r["balanced_delta_s"], r["balanced_se_s"], r["n_quads"]
    if abs(b) < ABS_BAR_S:
        return "FAIL(|%s| < campaign bar %s)" % (b, ABS_BAR_S)
    if abs(b) < SE_MULT * se:
        return "FAIL(|%s| < %sx own SE %s)" % (b, SE_MULT, se)
    if ctrl:
        b0, se0, n0 = ctrl["balanced_delta_s"], ctrl["balanced_se_s"], ctrl["n_quads"]
        if n0 < MIN_QUADS:
            return "NEED_MORE(control %d quads)" % n0
        comb = (se ** 2 + se0 ** 2) ** 0.5
        if abs(b - b0) < SE_MULT * comb:
            return "FAIL(|%s - ctrl %s| < %sx combined SE %s)" % (b, b0, SE_MULT, round(comb, 4))
    k = r["quads_same_sign"]
    sign_p = min(1.0, 2 * sum(math.comb(nq, i) for i in range(k, nq + 1)) / 2 ** nq)
    if sign_p >= SIGN_P:
        return "FAIL(sign %d/%d quads, p=%.2g)" % (k, nq, sign_p)
    return "WIN" if b < 0 else "SLOWER"


def main():
    args = list(sys.argv[1:])
    floor_paths = []
    while "--floor" in args:
        i = args.index("--floor")
        floor_paths.append(Path(args[i + 1]))
        del args[i:i + 2]

    # Several control legs pool into one control: same box, same cell, both arms identical, so
    # their quads are draws from the same null. More controls = a tighter null, not a looser one.
    ctrl, ctrl_quads = None, []
    for fp in floor_paths:
        if not fp.exists():
            continue
        fr = grade_file(fp)
        ctrl_quads += fr.get("quads_s", [])
        print("[A/A control %-20s] n=%s/%sq balanced=%ss+-%ss median=%ss pair_noise=%ss "
              "clk=%s..%s load_med=%s"
              % (fp.name, fr["n_kept"], fr.get("n_quads"), fr.get("balanced_delta_s"),
                 fr.get("balanced_se_s"), fr.get("median_delta_s"), fr.get("abs_pair_noise_s"),
                 fr.get("clk_min"), fr.get("clk_median"), fr.get("load_median")))
    if len(ctrl_quads) >= 2:
        ctrl = {"n_quads": len(ctrl_quads),
                "balanced_delta_s": round(statistics.fmean(ctrl_quads), 4),
                "balanced_se_s": round(statistics.stdev(ctrl_quads) / len(ctrl_quads) ** 0.5, 4)}
        print("[A/A control POOLED        ] %s quads, balanced=%ss +-%ss"
              % (ctrl["n_quads"], ctrl["balanced_delta_s"], ctrl["balanced_se_s"]))

    for a in args:
        p = Path(a)
        if not p.exists():
            print("[%-30s] MISSING" % p.name)
            continue
        r = grade_file(p)
        v = verdict(r, ctrl)
        print("[%-26s] %-30s balanced=%ss +-%ss (%s quads, same-sign %s) median=%ss "
              "(off=%s -> on=%s, n=%s pairs, clk=%s..%s, load_med=%s, exact=%s) quads=%s rej=%s"
              % (p.name, v, r.get("balanced_delta_s"), r.get("balanced_se_s"), r.get("n_quads"),
                 r.get("quads_same_sign"), r.get("median_delta_s"), r.get("off_median_s"),
                 r.get("on_median_s"), r["n_kept"], r.get("clk_min"), r.get("clk_median"),
                 r.get("load_median"), r["bit_exact"], r.get("quads_s"), r["rejected"]))


if __name__ == "__main__":
    main()
