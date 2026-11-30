"""rfn-grade2: grade flat design dirs (`<id>_d<k>.cif`, perf/rfd4/b128/designs.py) on the CPU (pc).

    python3 perf/rfd4/grade/grade_flat.py --ref r128=spd/rfn-grade2/out/r128@00d10f67a9 \
        --arms w4=spd/rfn-batchserve/out/q128-w4@b80f6d2c64 [--label "128-token PD-L1 binder"]

Same two instruments and the same bar as grade_wh.py, which it imports: design k of an arm pairs
with design k of the reference (designs.py draws per_design noise from one seed at every width),
and the population goes through `quality.py grade --feature binder`. designs.py records no
digests, so "identical" here is the CIF bytes without the `_entry.` header (author, date, time).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics as st
import subprocess

import grade_wh as G


def pull(work: pathlib.Path, name, remote):
    d = work / name
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "--include=*_d*.cif", "--include=designs.json", "--exclude=*",
                    f"{G.BOX}:{remote}/", f"{d}/"], check=True)
    cifs = {int(f.stem.rsplit("_d", 1)[1]): f for f in d.glob("*_d*.cif")}
    rows = json.loads((d / "designs.json").read_text()) if (d / "designs.json").exists() else []
    return cifs, [r for r in rows if r.get("kind") == "timed"]


def body(cif):
    return [l for l in cif.read_text().splitlines()[1:] if not l.startswith("_entry.")]


def spec(s):
    name, rest = s.split("=", 1)
    remote, _, sha = rest.partition("@")
    return name, remote, sha or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="name=<dir on the box>@<tree sha>")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--label", default="128-token PD-L1 binder")
    ap.add_argument("--work", default=os.path.expanduser("~/scratch/rfn-grade2/flat"))
    ap.add_argument("--bar", type=float, default=0.60)
    a = ap.parse_args()
    work = pathlib.Path(a.work)
    base, base_remote, base_sha = spec(a.ref)
    rc, rt = pull(work, base, base_remote)
    report = {"base": base, "base_sha": base_sha, "label": a.label, "base_timed": rt, "arms": {}}
    for arm, remote, sha in map(spec, a.arms):
        G.ARM_SHA[arm] = sha
        ac, at = pull(work, arm, remote)
        ks = sorted(set(rc) & set(ac))
        rows = []
        for k in ks:
            g = G.pair_grade(ac[k], rc[k], rc[(k + 1) % len(rc)], work / f"g-{arm}-vs-{base}-d{k}.json")
            if g:
                rows.append({"k": k, "rmsd_a": g["rmsd_a"], "seed_floor_a": g["seed_floor_a"],
                             "identity": round(g["pair"]["sequence_identity"], 4),
                             "identity_floor": round(g["floor"]["sequence_identity"], 4)})
        r, fl = [x["rmsd_a"] for x in rows], [x["seed_floor_a"] for x in rows]
        same = sum(body(ac[k]) == body(rc[k]) for k in ks)
        entry = {"sha": sha, "n_designs": len(ks), "cif_identical": f"{same}/{len(ks)}",
                 "rmsd_median_a": round(st.median(r), 3), "rmsd_max_a": round(max(r), 3),
                 "seed_floor_median_a": round(st.median(fl), 3),
                 "under_floor": f"{sum(x < y for x, y in zip(r, fl))}/{len(r)}",
                 f"per_design_le_{a.bar}": f"{sum(x <= a.bar for x in r)}/{len(r)}",
                 "identity_median": round(st.median(x["identity"] for x in rows), 4),
                 "identity_floor_median": round(st.median(x["identity_floor"] for x in rows), 4),
                 "timed": at, "rows": rows}
        if same == len(ks):
            entry["verdict"] = f"IDENTICAL to {base}: no grade owed"
        else:
            q, rc_q = G.population(work, arm, [rc[k] for k in ks], [ac[k] for k in ks],
                                   f"rfn-grade2: {arm} vs {base} ({base_sha}), {a.label}", base, base_sha)
            b = q.get("features", {}).get("binder", {})
            entry["binder_grade"] = entry["verdict"] = b.get("verdict", f"quality.py rc={rc_q}")
            entry["binder_metrics"] = {k: v.get("p") for k, v in (b.get("metrics") or {}).items()
                                       if not v.get("missing")}
        report["arms"][arm] = entry
        print(f"{arm} ({sha}) vs {base}: n {len(ks)} | identical {entry['cif_identical']} | RMSD median "
              f"{entry['rmsd_median_a']} A (max {entry['rmsd_max_a']}), floor {entry['seed_floor_median_a']} | "
              f"identity {entry['identity_median']} vs {entry['identity_floor_median']} | {entry['verdict']} | "
              f"{[(t['s_per_design'], t['aiclk_mhz'], t['aiclk_min_mhz'], t['load1']) for t in at]} "
              f"(s a design, AICLK median, min, load1)")
    out = work / f"grade-vs-{base}.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
