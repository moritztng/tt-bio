#!/usr/bin/env python3
"""Read one fold_ab.sh directory: per arm the warm fold walls with the in-fold AICLK, per lever the saving
against the base arms, and the structure deviation of every arm whose coordinates moved.

    <venv with biotite>/python -I fold_read.py FAB_DIR [--scorer DIR_OF_seed_floor.py] [--json OUT]

Timing: a lever's seconds a fold = mean over its arms of the warm per-fold wall, against the same mean over the
base arms. The clocks are printed beside it; an arm whose in-fold median is under 1200 MHz is starred.
Numerics: an arm with the base arm's coords sha256 at every seed is bit-identical. Otherwise every sample of every
seed is compared with the base arm's sample of the same name (CA RMSD, Kabsch, interchangeable chains matched,
perf/opendde_v2/fairgpu/seed_floor.py), next to the base arm's own seed floor (its top file, seed against seed).
BH folds are not always run-to-run deterministic on one chip, tree and seed. When the base arms differ from each
other, their sample-against-sample deviation is printed as the rerun floor: a lever inside it has not moved the fold.
"""
import argparse, itertools, json, re, statistics as st, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("fab")
ap.add_argument("--scorer", default=str(Path(__file__).resolve().parents[1] / "fairgpu"))
ap.add_argument("--json")
A = ap.parse_args()
FAB = Path(A.fab)

switches = {}
for ln in (FAB / "ab.log").read_text().splitlines():
    m = re.match(r"arm (\d+) (\S+) (switches .*?) \d{4}-", ln)
    if m:
        switches[int(m.group(1))] = m.group(3)

arms = []
for d in sorted((p for p in FAB.iterdir() if p.is_dir() and re.match(r"a\d+-", p.name)),
                key=lambda p: int(p.name[1:].split("-")[0])):
    idx, label = int(d.name[1:].split("-")[0]), d.name.split("-", 1)[1]
    recs = [json.loads(l) for l in (d / "runs.jsonl").read_text().splitlines() if l.strip()] \
        if (d / "runs.jsonl").exists() else []
    cold = next((r for r in recs if r["kind"] == "cold" and r.get("phase") == "compile"), None)
    warm = [r for r in recs if r["kind"] == "warm"]
    folds = [p for r in warm for p in r["per_chip"]]
    sha = {p["seed"]: p["coords_sha256"] for r in ([cold] if cold else []) + warm for p in r["per_chip"]}
    conf = {p["seed"]: (p["plddt"], p["ptm"], p["iptm"]) for r in ([cold] if cold else []) + warm for p in r["per_chip"]}
    dirs = {p["seed"]: Path(p["struct_dir"]) for r in ([cold] if cold else []) + warm for p in r["per_chip"]}
    arms.append(dict(idx=idx, label=label, switches=switches.get(idx, ""), cold_s=cold and cold["wall_s"],
                     warm_s=[p["wall_s"] for p in folds], clk=[r["aiclk_mhz"] for r in warm],
                     clk_min=[r["aiclk_min_mhz"] for r in warm], foreign=[r.get("foreign_cores_median") for r in warm],
                     sha=sha, conf=conf, dirs=dirs))

out = {"fab": str(FAB), "arms": [], "levers": {}}
for a in arms:
    star = "*" if a["clk"] and min(a["clk"]) < 1200 else " "
    mean = round(st.mean(a["warm_s"]), 3) if a["warm_s"] else None
    print(f"a{a['idx']} {a['label']:5s} warm {a['warm_s']} mean {mean} s  AICLK med {a['clk']}{star} min {a['clk_min']}"
          f"  foreign cores {a['foreign']}  cold {a['cold_s']}  {a['switches']}")
    out["arms"].append({k: a[k] for k in ("idx", "label", "switches", "cold_s", "warm_s", "clk", "clk_min", "foreign")}
                       | {"warm_mean_s": mean, "sha": {str(s): h[:12] for s, h in a["sha"].items()}})

by = {}
for a in arms:
    by.setdefault(a["label"], []).append(a)
base = by.get("base", [])
if not base or not all(a["warm_s"] for a in base):
    sys.exit("no complete base arm")
base_mean = st.mean(w for a in base for w in a["warm_s"])
base_clk = st.mean(c for a in base for c in a["clk"])
print(f"base: {base_mean:.3f} s a fold over {sum(len(a['warm_s']) for a in base)} warm folds, AICLK {base_clk:.0f}; "
      f"base arms apart by {max(st.mean(a['warm_s']) for a in base) - min(st.mean(a['warm_s']) for a in base):.3f} s; "
      f"arms reproduce: {all(a['sha'] == base[0]['sha'] for a in base)}")

sys.path.insert(0, A.scorer)
from seed_floor import compare, load  # noqa: E402


def top(a, seed):
    return next(p for p in sorted(a["dirs"][seed].glob("*.cif")) if "_model_" not in p.name)


def moved(a, ref):
    """CA RMSD of every sample of arm `a` against arm `ref`'s sample of the same seed and name."""
    return [compare(load(g), load(f))["ca_rmsd_a"] for s in seeds for f in sorted(a["dirs"][s].glob("*.cif"))
            if (g := ref["dirs"][s] / f.name).exists()]


def spread(r):
    return f"median {st.median(r):.3f} max {max(r):.3f} A, {sum(x <= 0.60 for x in r)}/{len(r)} under 0.60"


seeds = sorted(base[0]["sha"])
floor = [compare(load(top(base[0], s)), load(top(base[0], t)))["ca_rmsd_a"] for s, t in itertools.combinations(seeds, 2)]
print(f"base seed floor (top file, seeds {seeds} pairwise): CA RMSD {floor} A, median {st.median(floor):.3f}")
out["base"] = {"warm_mean_s": round(base_mean, 3), "aiclk": round(base_clk), "seed_floor_ca_a": floor}
rerun = [x for b in base[1:] if b["sha"] != base[0]["sha"] for x in moved(b, base[0])]
if rerun:
    print(f"base rerun floor (base arm against base arm, same seeds, {len(rerun)} samples): CA RMSD {spread(rerun)}")
    out["base"] |= {"rerun_ca_a": rerun, "rerun_median_a": round(st.median(rerun), 3), "rerun_max_a": max(rerun)}

for label, group in by.items():
    if label == "base":
        continue
    done = [a for a in group if a["warm_s"]]
    if not done:
        print(f"{label}: no complete arm")
        continue
    mean = st.mean(w for a in done for w in a["warm_s"])
    clk = st.mean(c for a in done for c in a["clk"])
    same = all(a["sha"] == base[0]["sha"] for a in done)
    rec = {"warm_mean_s": round(mean, 3), "delta_s": round(mean - base_mean, 3), "aiclk": round(clk),
           "bit_identical": same, "reproduces": all(a["sha"] == done[0]["sha"] for a in done)}
    line = (f"{label}: {mean:.3f} s a fold, {mean - base_mean:+.3f} s ({mean / base_mean - 1:+.2%}) vs base, "
            f"AICLK {clk:.0f} vs {base_clk:.0f}; bit-identical to base: {same}; arms reproduce: {rec['reproduces']}")
    if not same:
        a = done[0]
        r = moved(a, base[0])
        dconf = max(abs(x - y) for s in seeds for x, y in zip(a["conf"][s], base[0]["conf"][s]))
        rec |= {"ca_rmsd_a": r, "ca_median_a": round(st.median(r), 3), "ca_max_a": max(r),
                "under_0p60": sum(x <= 0.60 for x in r), "conf_max_abs_diff": round(dconf, 4)}
        line += f"\n  CA RMSD vs base, {len(r)} matched samples: {spread(r)}; pLDDT/pTM/ipTM max abs diff {dconf:.4f}"
    print(line)
    out["levers"][label] = rec
if A.json:
    Path(A.json).write_text(json.dumps(out, indent=1) + "\n")
