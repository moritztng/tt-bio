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
"""
import json
import statistics
import sys
from pathlib import Path

MIN_CLK = 1300
MIN_PAIRS = 6
ABS_BAR_S = 0.03          # campaign bar: under this is closed, not re-run
FLOOR_MULT = 2.0          # |median delta| must beat this many times the A/A pair noise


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

    ab_stats = d.get("ab_attr_s") or d.get("ab_lever_s") or {}
    out = {"file": path.name,
           "lever": ab_stats.get("lever") or d.get("ab_attr") or d.get("ab_lever"),
           "balanced_delta_s": ab_stats.get("balanced_delta_s"),
           "balanced_se_s": ab_stats.get("balanced_se_s"),
           "n_quads": ab_stats.get("n_quads"),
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
    return out


def verdict(r, floor_s):
    """WIN / FAIL (inside the floor or the bar) / NEED_MORE, against a measured A/A floor."""
    if r["n_kept"] < MIN_PAIRS:
        return "NEED_MORE(%d/%d)" % (r["n_kept"], MIN_PAIRS)
    n, md = r["n_kept"], r["median_delta_s"]
    same_sign = max(r["n_neg"], n - r["n_neg"])
    bar = max(ABS_BAR_S, FLOOR_MULT * floor_s)
    if abs(md) < bar:
        return "FAIL(|%s| < bar %s)" % (md, round(bar, 4))
    if same_sign < n - 1:
        return "FAIL(sign %d/%d)" % (same_sign, n)
    return "WIN" if md < 0 else "SLOWER"


def main():
    args = list(sys.argv[1:])
    floor_path = None
    if "--floor" in args:
        i = args.index("--floor")
        floor_path = Path(args[i + 1])
        del args[i:i + 2]

    floor_s = 0.0
    if floor_path and floor_path.exists():
        fr = grade_file(floor_path)
        if fr["n_kept"] >= MIN_PAIRS:
            floor_s = fr["abs_pair_noise_s"]
        print("[A/A floor %-26s] n=%s pair_noise=%ss median_delta=%ss deltas=%s clk=%s..%s load_med=%s"
              % (floor_path.name, fr["n_kept"], fr.get("abs_pair_noise_s"), fr.get("median_delta_s"),
                 fr.get("deltas_s"), fr.get("clk_min"), fr.get("clk_median"), fr.get("load_median")))

    for a in args:
        p = Path(a)
        if not p.exists():
            print("[%-30s] MISSING" % p.name)
            continue
        r = grade_file(p)
        v = verdict(r, floor_s)
        print("[%-30s] %-28s n=%s delta=%ss bal=%s+-%ss (q=%s) (off=%s -> on=%s, neg=%s/%s, noise=%s, clk=%s..%s, "
              "load_med=%s, exact=%s) deltas=%s rej=%s"
              % (p.name, v, r["n_kept"], r.get("median_delta_s"), r.get("balanced_delta_s"), r.get("balanced_se_s"),
                 r.get("n_quads"), r.get("off_median_s"), r.get("on_median_s"), r.get("n_neg"), r["n_kept"],
                 r.get("abs_pair_noise_s"), r.get("clk_min"), r.get("clk_median"), r.get("load_median"),
                 r["bit_exact"], r.get("deltas_s"), r["rejected"]))


if __name__ == "__main__":
    main()
