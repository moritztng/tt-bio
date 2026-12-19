"""Grade a chain2 ABBA leg, rejecting pairs that ran hot or slow-clocked.

Fold-level deltas are only reported for pairs where BOTH folds ran at
1-min loadavg < 2.0 and a during-fold AICLK median >= 1300 MHz.
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path("perf/other512").resolve()))
from cif_rmsd import read_atoms, kabsch_rmsd  # noqa: E402

LOAD_BAR = 2.0
CLK_BAR = 1300


def ca_rmsd(on_cif, off_cif):
    k1, a = read_atoms(on_cif)
    k2, b = read_atoms(off_cif)
    if k1 != k2:
        return None
    ca = [i for i, k in enumerate(k1) if "CA" in k]
    if not ca:
        return None
    half = len(ca) // 2
    return {
        "ca_rmsd_all": round(float(kabsch_rmsd(a[ca], b[ca])), 4),
        "ca_rmsd_copy1": round(float(kabsch_rmsd(a[ca[:half]], b[ca[:half]])), 4),
        "ca_rmsd_copy2": round(float(kabsch_rmsd(a[ca[half:]], b[ca[half:]])), 4),
    }


def grade(outd, name, key):
    p = outd / name / "ab.json"
    if not p.exists():
        return {"error": "missing ab.json"}
    d = json.loads(p.read_text())
    ab = d.get(key, {})
    folds = {f["tag"]: f for f in d.get("folds", [])}
    n = len(ab.get("delta", []))

    kept, rejected = [], []
    for i in range(1, n):  # pair 0 is still warming, never counted
        on, off = folds.get("warm%d-on" % i), folds.get("warm%d-off" % i)
        if not on or not off:
            continue
        load = max(float(on["loadavg"][0]), float(off["loadavg"][0]))
        clk = min(on["aiclk"]["median"], off["aiclk"]["median"])
        rec = {"pair": i, "delta": round(on["fold_s"] - off["fold_s"], 4),
               "on_s": on["fold_s"], "off_s": off["fold_s"],
               "load1": load, "aiclk_med": clk}
        (kept if (load < LOAD_BAR and clk >= CLK_BAR) else rejected).append(rec)

    out = {
        "lever": ab.get("lever") or ab.get("attr"),
        "n_pairs_total": max(n - 1, 0),
        "n_pairs_kept": len(kept),
        "kept": kept,
        "rejected": rejected,
        "identical_cifs": ab.get("identical_cifs"),
    }
    if kept:
        ds = [r["delta"] for r in kept]
        out["median_delta_s"] = round(statistics.median(ds), 4)
        out["all_same_sign"] = all(x < 0 for x in ds) or all(x > 0 for x in ds)
        out["on_med_s"] = round(statistics.median([r["on_s"] for r in kept]), 4)
        out["off_med_s"] = round(statistics.median([r["off_s"] for r in kept]), 4)
        out["aiclk_med_kept"] = statistics.median([r["aiclk_med"] for r in kept])
        out["load1_max_kept"] = max(r["load1"] for r in kept)
    if ab.get("identical_cifs") is False:
        c_on = sorted((outd / name).glob("warm*-on_*.cif"))
        c_off = sorted((outd / name).glob("warm*-off_*.cif"))
        if c_on and c_off:
            out["structure"] = ca_rmsd(c_on[-1], c_off[-1])
    return out


def main():
    outd = Path(sys.argv[1])
    summary = {
        "triatt_edge": grade(outd, "triatt_edge", "ab_attr_s"),
        "t1_b8b": grade(outd, "t1_b8b", "ab_lever_s"),
    }
    (outd / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
