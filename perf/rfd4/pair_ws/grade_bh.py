"""Harvest and grade the 2-arm 128 b16 n=64 BH RFD4 binder grade (`lofi_h2` vs `base`).

    python3 perf/rfd4/pair_ws/grade_bh.py --dir /home/ttuser/scratch/rfn-pair-ws/out/grade_bh128 \
        [--host ttuser@qb2] [--work ~/scratch/rfn-pair-ws-grade-bh128] \
        [--out /home/moritz/.coworker/state/rfn/pairws/bh128_grade.json] [--no-pull]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics as st
import subprocess

WT = pathlib.Path(__file__).resolve().parents[3]
PY = os.environ.get("PY", "/home/moritz/rfd4-cpu-venv/bin/python")
CAMPAIGN_QUALITY = pathlib.Path("/home/moritz/.coworker/state/rfd4/QUALITY.json")
SEEDS = (1000, 1010, 1100, 1110)
ARMS = ("base", "lofi_h2")


def pull(host: str, remote_dir: str, work: pathlib.Path) -> list[str]:
    done = []
    for arm in ARMS:
        for s in SEEDS:
            c = f"{arm}-{s}"
            dst = work / c
            dst.mkdir(parents=True, exist_ok=True)
            r = subprocess.run(
                ["rsync", "-a", "--prune-empty-dirs", "--include=*/", "--include=*.cif",
                 "--include=runs.jsonl", "--exclude=*",
                 f"{host}:{remote_dir}/{c}/", f"{dst}/"],
                capture_output=True, text=True,
            )
            if r.returncode == 0 and (dst / "runs.jsonl").exists():
                done.append(c)
    return done


def warm_row(cell: pathlib.Path) -> dict | None:
    p = cell / "runs.jsonl"
    if not p.exists():
        return None
    for ln in p.read_text().splitlines():
        r = json.loads(ln)
        if r.get("kind") == "warm" and r.get("phase") == "measure":
            return r
    return None


def cif_map(cell: pathlib.Path, seed: int | None = None) -> dict[int, pathlib.Path]:
    hits = {}
    pat = f"b16*/measure-s{seed}" if seed is not None else "b16*/measure-s*"
    for d in sorted(cell.glob(pat)):
        for f in sorted(d.glob("*_d*.cif")):
            hits[int(f.stem.rsplit("_d", 1)[1])] = f
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="ttuser@qb2")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--work", default=os.path.expanduser("~/scratch/rfn-pair-ws-grade-bh128"))
    ap.add_argument("--out", default="/home/moritz/.coworker/state/rfn/pairws/bh128_grade.json")
    ap.add_argument("--no-pull", action="store_true")
    a = ap.parse_args()
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    pulled = pull(a.host, a.dir, work) if not a.no_pull else [
        f"{arm}-{s}" for arm in ARMS for s in SEEDS if (work / f"{arm}-{s}/runs.jsonl").exists()
    ]
    print(f"pulled ({len(pulled)}/{len(ARMS) * len(SEEDS)}): {pulled}")

    rows, ref_pool, cand_pool, per_seed = [], [], [], []
    base_ds, cand_ds, base_ws, cand_ws = [], [], [], []
    base_clk, cand_clk = [], []
    same = 0
    for s in SEEDS:
        br = warm_row(work / f"base-{s}")
        cr = warm_row(work / f"lofi_h2-{s}")
        if br is None or cr is None:
            continue
        base_ds.append(br["design_s"])
        cand_ds.append(cr["design_s"])
        base_ws.append(br["wall_s"])
        cand_ws.append(cr["wall_s"])
        if br.get("aiclk_mhz") is not None:
            base_clk.append(br["aiclk_mhz"])
        if cr.get("aiclk_mhz") is not None:
            cand_clk.append(cr["aiclk_mhz"])
        if br.get("design_digests") == cr.get("design_digests"):
            same += 1
        per_seed.append({
            "seed": s,
            "base_design_s": br["design_s"],
            "lofi_h2_design_s": cr["design_s"],
            "delta_s": round(cr["design_s"] - br["design_s"], 3),
            "base_aiclk": br.get("aiclk_mhz"),
            "lofi_h2_aiclk": cr.get("aiclk_mhz"),
        })
        rc = cif_map(work / f"base-{s}", int(br["seed"]))
        ac = cif_map(work / f"lofi_h2-{s}", int(cr["seed"]))
        for k in sorted(set(rc) & set(ac)):
            fl = rc.get((k + 1) % len(rc))
            if fl is None:
                continue
            out = work / f"g-lofi_h2-vs-base-s{s}-d{k}.json"
            r = subprocess.run(
                [PY, str(WT / "perf/rfd4/e2e/grade.py"), "--ours", str(ac[k]),
                 "--upstream", str(rc[k]), "--floor", str(fl), "--out", str(out)],
                capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(WT)},
            )
            if r.returncode == 0:
                g = json.loads(out.read_text())
                rows.append({
                    "seed": s, "k": k,
                    "rmsd_a": g["rmsd_a"], "seed_floor_a": g["seed_floor_a"],
                })
            ref_pool.append(rc[k])
            cand_pool.append(ac[k])

    pool = work / "pool-lofi_h2-vs-base"
    for side, cifs in (("tt", cand_pool), ("ref", ref_pool)):
        d = pool / side
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*"):
            f.unlink()
        for f in cifs:
            (d / f"{f.stem}_generated.cif").symlink_to(f)

    qj = work / "quality-lofi_h2-vs-base.json"
    qj.write_text(json.dumps({"seed_floor": json.loads(CAMPAIGN_QUALITY.read_text())["seed_floor"]}))
    cmd = [
        PY, str(WT / "perf/rfd4/quality.py"), "grade", "--feature", "binder",
        "--tt", str(pool / "tt"), "--ref", str(pool / "ref"),
        "--allow-no-oracle", "--allow-unbound", "--repo", str(WT),
        "--label", "rfn-pair-ws: lofi_h2 vs base BH 128 b16", "--out", str(qj),
    ]
    rq = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(WT)})
    (work / "quality-lofi_h2-vs-base.log").write_text(rq.stdout + rq.stderr)
    q = json.loads(qj.read_text())
    b = q.get("features", {}).get("binder", {})
    bmetrics = {
        k: {kk: v.get(kk) for kk in ("p", "d", "tt", "ref", "delta_median", "pass")}
        for k, v in (b.get("metrics") or {}).items()
        if not v.get("missing")
    }
    rmsd = [x["rmsd_a"] for x in rows]
    flr = [x["seed_floor_a"] for x in rows]
    out = {
        "host": a.host,
        "remote_dir": a.dir,
        "n_designs": len(cand_pool),
        "n_pairs": len(per_seed),
        "digest_identical_seeds": f"{same}/{len(per_seed)}",
        "base_design_s_mean": round(st.mean(base_ds), 3) if base_ds else None,
        "lofi_h2_design_s_mean": round(st.mean(cand_ds), 3) if cand_ds else None,
        "delta_design_s_mean": round(st.mean(cand_ds) - st.mean(base_ds), 3) if base_ds and cand_ds else None,
        "design_speedup": round(st.mean(base_ds) / st.mean(cand_ds), 4) if base_ds and cand_ds else None,
        "base_wall_s_mean": round(st.mean(base_ws), 3) if base_ws else None,
        "lofi_h2_wall_s_mean": round(st.mean(cand_ws), 3) if cand_ws else None,
        "base_aiclk_median": st.median(base_clk) if base_clk else None,
        "lofi_h2_aiclk_median": st.median(cand_clk) if cand_clk else None,
        "per_seed": per_seed,
        "rmsd_median_a": round(st.median(rmsd), 3) if rmsd else None,
        "rmsd_max_a": round(max(rmsd), 3) if rmsd else None,
        "seed_floor_median_a": round(st.median(flr), 3) if flr else None,
        "ratio_to_floor": round(st.median(rmsd) / st.median(flr), 4) if rmsd and st.median(flr) else None,
        "under_floor": f"{sum(x < y for x, y in zip(rmsd, flr))}/{len(rmsd)}",
        "binder_grade": b.get("verdict", f"rc={rq.returncode}"),
        "diversity": b.get("diversity"),
        "binder_metrics": bmetrics,
        "quality_json": str(qj),
    }
    op = pathlib.Path(a.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=1))
    print(f"wrote {op}: n={out['n_designs']} verdict={out['binder_grade']} "
          f"delta={out['delta_design_s_mean']} s/batch ({out['design_speedup']}x) "
          f"RMSD med={out['rmsd_median_a']} / floor {out['seed_floor_median_a']} ({out['under_floor']})")


if __name__ == "__main__":
    main()
