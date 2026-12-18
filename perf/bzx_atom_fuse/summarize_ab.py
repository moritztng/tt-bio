"""Strict validator/summarizer for xmodel_ab.py JSONs.
Drops pair 0 (cold ON compile) and any pair with load1 >= 2.0 or AICLK median < 1300 MHz."""
import json, statistics, sys
from pathlib import Path

MAX_LOAD = 2.0
MIN_CLK = 1300


def grade_file(path: Path):
    d = json.loads(path.read_text())
    folds = d.get("folds", [])
    by_pair = {}
    for f in folds:
        tag = f["tag"]
        if not tag.startswith("warm"):
            continue
        p_str, arm = tag[4:].split("-", 1)
        by_pair.setdefault(int(p_str), {})[arm] = f

    kept = []
    rejected = []
    all_on_shas, all_off_shas = set(), set()
    for p in sorted(by_pair):
        pair = by_pair[p]
        if "on" not in pair or "off" not in pair:
            continue
        fon, foff = pair["on"], pair["off"]
        all_on_shas.update(fon.get("cif_sha256", {}).values())
        all_off_shas.update(foff.get("cif_sha256", {}).values())
        if p == 0:
            rejected.append((p, "cold_on_pair0"))
            continue
        l_on = float(fon["loadavg"][0])
        l_off = float(foff["loadavg"][0])
        c_on = (fon.get("aiclk") or {}).get("median")
        c_off = (foff.get("aiclk") or {}).get("median")
        reasons = []
        if l_on >= MAX_LOAD or l_off >= MAX_LOAD:
            reasons.append(f"load({l_on:.2f},{l_off:.2f})")
        if c_on is None or c_off is None or c_on < MIN_CLK or c_off < MIN_CLK:
            reasons.append(f"clk({c_on},{c_off})")
        if reasons:
            rejected.append((p, "+".join(reasons)))
        else:
            kept.append((p, fon["fold_s"], foff["fold_s"], round(fon["fold_s"] - foff["fold_s"], 4),
                         l_on, l_off, c_on, c_off))

    out = {
        "file": path.name,
        "lever": d.get("ab_lever_s", {}).get("lever"),
        "n_pairs_total": len(by_pair),
        "n_warm_kept": len(kept),
        "rejected": rejected,
        "on_shas": sorted(all_on_shas),
        "off_shas": sorted(all_off_shas),
        "bit_exact": all_on_shas == all_off_shas and len(all_on_shas) == 1,
    }
    if kept:
        deltas = [k[3] for k in kept]
        ons = [k[1] for k in kept]
        offs = [k[2] for k in kept]
        clks = [k[6] for k in kept] + [k[7] for k in kept]
        loads = [k[4] for k in kept] + [k[5] for k in kept]
        out.update({
            "on_median_s": round(statistics.median(ons), 4),
            "off_median_s": round(statistics.median(offs), 4),
            "delta_median_s": round(statistics.median(deltas), 4),
            "deltas_s": deltas,
            "n_neg": sum(1 for x in deltas if x < 0),
            "off_spread_s": round(max(offs) - min(offs), 4),
            "on_spread_s": round(max(ons) - min(ons), 4),
            "aiclk_min_median": min(clks),
            "aiclk_median": statistics.median(clks),
            "load1_max": max(loads),
        })
    return out


def main():
    paths = [Path(a) for a in sys.argv[1:]]
    for p in paths:
        r = grade_file(p)
        if r["n_warm_kept"] >= 6:
            status = "ADMITTED"
        else:
            status = f"NEED_MORE({r['n_warm_kept']}/6)"
        print(f"[{r['file']:28s}] {status:14s} kept={r['n_warm_kept']} "
              f"delta={r.get('delta_median_s')}s (off={r.get('off_median_s')} -> on={r.get('on_median_s')}, "
              f"neg={r.get('n_neg')}/{r['n_warm_kept']}, clk={r.get('aiclk_min_median')}..{r.get('aiclk_median')}, "
              f"load_max={r.get('load1_max')}, exact={r['bit_exact']}) rej={r['rejected']}")


if __name__ == "__main__":
    main()
