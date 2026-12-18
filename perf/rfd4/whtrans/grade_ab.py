"""Pull and grade the 3-arm counterbalanced 336 b4 whole-design A/B + n=32 RFD4 binder grade.

    python3 perf/rfd4/whtrans/grade_ab.py [--no-pull] [--work ~/scratch/rfn-wh-transition]
                                          [--out /home/moritz/.coworker/state/rfn/whtrans/ab336_grade.json]

Reads `ubuntu@172.16.102.108:spd/rfn-wh-transition/out/{lofi,fast,base}-{a,b}`:
  - part a: seeds 1010-1013 (16 designs/arm), order lofi -> fast -> base
  - part b: seeds 1110-1113 (16 designs/arm), order base -> fast -> lofi
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics as st
import subprocess
import sys

WT = pathlib.Path(__file__).resolve().parents[3]
BOX = os.environ.get("BOX", "ubuntu@172.16.102.108")
REMOTE = "spd/rfn-wh-transition/out"
PY = os.environ.get("PY", "/home/moritz/rfd4-cpu-venv/bin/python")
CAMPAIGN_QUALITY = pathlib.Path("/home/moritz/.coworker/state/rfd4/QUALITY.json")
ARMS = ("base", "fast", "lofi")
PARTS = ("a", "b")


def pull(work: pathlib.Path) -> list[str]:
    done = []
    for arm in ARMS:
        for p in PARTS:
            c = f"{arm}-{p}"
            dst = work / c
            dst.mkdir(parents=True, exist_ok=True)
            r = subprocess.run(
                ["rsync", "-a", "--prune-empty-dirs", "--include=*/", "--include=*.cif",
                 "--include=runs.jsonl", "--include=done", "--include=aiclk.tsv",
                 "--include=nodes.txt", "--include=chip", "--exclude=*",
                 f"{BOX}:{REMOTE}/{c}/", f"{dst}/"],
                capture_output=True, text=True,
            )
            if r.returncode == 0 and (dst / "done").exists():
                done.append(c)
    return done


def warm_lines(cell: pathlib.Path) -> dict[int, dict]:
    out = {}
    p = cell / "runs.jsonl"
    if not p.exists():
        return out
    for ln in p.read_text().splitlines():
        r = json.loads(ln)
        if r.get("kind") == "warm" and r.get("phase") == "measure":
            out[int(r["seed"])] = r
    return out


def cell_clock(cell: pathlib.Path) -> dict:
    tsv, nodes = cell / "cell/aiclk.tsv", cell / "cell/nodes.txt"
    if not tsv.exists() or not nodes.exists():
        return {}
    want = {n.strip().split("/")[-1] for n in nodes.read_text().split() if n.strip()}
    mhz, load = [], []
    for ln in tsv.read_text().splitlines():
        f = ln.split("\t")
        if len(f) == 4 and f[1] in want and f[2].isdigit():
            mhz.append(int(f[2]))
            load.append(float(f[3]))
    if not mhz:
        return {}
    return {
        "node": sorted(want),
        "n_samples": len(mhz),
        "mhz_median": st.median(mhz),
        "mhz_min": min(mhz),
        "mhz_max": max(mhz),
        "host_loadavg_median": round(st.median(load), 2),
    }


def designs_by_seed(work: pathlib.Path, arm: str, seed: int) -> dict[int, pathlib.Path]:
    hits = {}
    for p in PARTS:
        for d in sorted((work / f"{arm}-{p}").glob(f"b4*/measure-s{seed}")):
            for f in sorted(d.glob(f"*_s{seed}_d*.cif")):
                hits[int(f.stem.rsplit("_d", 1)[1])] = f
    return hits


def arm_summary(work: pathlib.Path, arm: str) -> dict:
    by_part = {}
    all_rows = {}
    for p in PARTS:
        c = work / f"{arm}-{p}"
        if not (c / "done").exists():
            continue
        wl = warm_lines(c)
        all_rows.update(wl)
        ws = [r["wall_s"] / r["designs"] for r in wl.values()]
        ds = [r["design_s"] / r["designs"] for r in wl.values()]
        fs = [r["featurize_s"] / r["designs"] for r in wl.values()]
        wrs = [r["write_s"] / r["designs"] for r in wl.values()]
        clks = [r["aiclk_mhz"] for r in wl.values() if r.get("aiclk_mhz") is not None]
        cmins = [r["aiclk_min_mhz"] for r in wl.values() if r.get("aiclk_min_mhz") is not None]
        fc = [r["foreign_cores_median"] for r in wl.values() if r.get("foreign_cores_median") is not None]
        chip = (c / "chip").read_text().strip() if (c / "chip").exists() else ""
        by_part[p] = {
            "chip": chip,
            "n_batches": len(wl),
            "seeds": sorted(wl),
            "wall_s_per_design_mean": round(st.mean(ws), 4) if ws else None,
            "wall_s_per_design_median": round(st.median(ws), 4) if ws else None,
            "design_s_per_design_mean": round(st.mean(ds), 4) if ds else None,
            "design_s_per_design_median": round(st.median(ds), 4) if ds else None,
            "featurize_s_per_design_mean": round(st.mean(fs), 4) if fs else None,
            "write_s_per_design_mean": round(st.mean(wrs), 4) if wrs else None,
            "run_aiclk_mhz_median": st.median(clks) if clks else None,
            "run_aiclk_min_mhz": min(cmins) if cmins else None,
            "foreign_cores_median": round(st.median(fc), 2) if fc else None,
            "cell_aiclk": cell_clock(c),
        }
    ws_all = [r["wall_s"] / r["designs"] for r in all_rows.values()]
    ds_all = [r["design_s"] / r["designs"] for r in all_rows.values()]
    return {
        "parts": by_part,
        "n_batches": len(all_rows),
        "n_designs": sum(r["designs"] for r in all_rows.values()),
        "seeds": sorted(all_rows),
        "wall_s_per_design_mean": round(st.mean(ws_all), 4) if ws_all else None,
        "wall_s_per_design_median": round(st.median(ws_all), 4) if ws_all else None,
        "design_s_per_design_mean": round(st.mean(ds_all), 4) if ds_all else None,
        "design_s_per_design_median": round(st.median(ds_all), 4) if ds_all else None,
        "rows_by_seed": all_rows,
    }


def grade_pair(work: pathlib.Path, arm: str, base: str, arm_info: dict, base_info: dict) -> dict:
    shared = sorted(set(arm_info["seeds"]) & set(base_info["seeds"]))
    same = [s for s in shared
            if arm_info["rows_by_seed"][s]["design_digests"] == base_info["rows_by_seed"][s]["design_digests"]]
    rows, ref_pool, arm_pool = [], [], []
    for s in shared:
        rc = designs_by_seed(work, base, s)
        ac = designs_by_seed(work, arm, s)
        for k in sorted(set(rc) & set(ac)):
            fl = rc.get((k + 1) % len(rc))
            if fl is None:
                continue
            out = work / f"g-{arm}-vs-{base}-s{s}-d{k}.json"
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
                    "identity": round(g["pair"]["sequence_identity"], 4),
                    "identity_floor": round(g["floor"]["sequence_identity"], 4),
                })
            ref_pool.append(rc[k])
            arm_pool.append(ac[k])

    pool = work / f"pool-{arm}-vs-{base}"
    for side, cifs in (("tt", arm_pool), ("ref", ref_pool)):
        d = pool / side
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*"):
            f.unlink()
        for f in cifs:
            (d / f"{f.stem}_generated.cif").symlink_to(f)

    qj = work / f"quality-{arm}-vs-{base}.json"
    qj.write_text(json.dumps({"seed_floor": json.loads(CAMPAIGN_QUALITY.read_text())["seed_floor"]}))
    cmd = [
        PY, str(WT / "perf/rfd4/quality.py"), "grade", "--feature", "binder",
        "--tt", str(pool / "tt"), "--ref", str(pool / "ref"),
        "--allow-no-oracle", "--allow-unbound", "--repo", str(WT),
        "--label", f"rfn-wh-transition: {arm} vs {base} 336 b4", "--out", str(qj),
    ]
    rq = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(WT)})
    (work / f"quality-{arm}-vs-{base}.log").write_text(rq.stdout + rq.stderr)
    q = json.loads(qj.read_text())
    b = q.get("features", {}).get("binder", {})

    rmsd = [x["rmsd_a"] for x in rows]
    flr = [x["seed_floor_a"] for x in rows]
    ident = [x["identity"] for x in rows]
    ifl = [x["identity_floor"] for x in rows]
    im = st.median(ident) if ident else None
    fm = st.median(ifl) if ifl else None
    pairing = None
    if im is not None and fm is not None:
        pairing = "identical" if im > 0.995 else "re-rolled" if im <= 1.5 * fm else "partial"

    bmetrics = {}
    for k, v in (b.get("metrics") or {}).items():
        if not v.get("missing"):
            bmetrics[k] = {
                "p": v.get("p"), "d": v.get("d"),
                "tt": v.get("tt"), "ref": v.get("ref"),
                "delta_median": v.get("delta_median"),
                "pass": v.get("pass"),
            }

    return {
        "n_designs": len(arm_pool),
        "seeds": shared,
        "digest_identical_seeds": f"{len(same)}/{len(shared)}",
        "rmsd_median_a": round(st.median(rmsd), 3) if rmsd else None,
        "rmsd_max_a": round(max(rmsd), 3) if rmsd else None,
        "seed_floor_median_a": round(st.median(flr), 3) if flr else None,
        "ratio_to_floor": round(st.median(rmsd) / st.median(flr), 4) if rmsd and st.median(flr) else None,
        "under_floor": f"{sum(x < y for x, y in zip(rmsd, flr))}/{len(rmsd)}",
        "identity_median": round(im, 4) if im is not None else None,
        "identity_floor_median": round(fm, 4) if fm is not None else None,
        "pairing": pairing,
        "binder_grade": b.get("verdict", f"rc={rq.returncode}"),
        "diversity": b.get("diversity"),
        "binder_metrics": bmetrics,
        "quality_json": str(qj),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.path.expanduser("~/scratch/rfn-wh-transition"))
    ap.add_argument("--out", default="/home/moritz/.coworker/state/rfn/whtrans/ab336_grade.json")
    ap.add_argument("--no-pull", action="store_true")
    a = ap.parse_args()
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    done = pull(work) if not a.no_pull else [
        f"{arm}-{p}" for arm in ARMS for p in PARTS if (work / f"{arm}-{p}/done").exists()
    ]
    print(f"completed legs ({len(done)}/6): {done}")

    summaries = {arm: arm_summary(work, arm) for arm in ARMS}
    out = {
        "completed_legs": done,
        "arms": {k: {kk: vv for kk, vv in v.items() if kk != "rows_by_seed"} for k, v in summaries.items()},
        "deltas_vs_base": {},
        "grades_vs_base": {},
    }
    base = summaries["base"]
    for arm in ("fast", "lofi"):
        s = summaries[arm]
        if base["design_s_per_design_mean"] and s["design_s_per_design_mean"]:
            out["deltas_vs_base"][arm] = {
                "wall_delta_s": round(s["wall_s_per_design_mean"] - base["wall_s_per_design_mean"], 4),
                "wall_speedup": round(base["wall_s_per_design_mean"] / s["wall_s_per_design_mean"], 4),
                "design_delta_s": round(s["design_s_per_design_mean"] - base["design_s_per_design_mean"], 4),
                "design_speedup": round(base["design_s_per_design_mean"] / s["design_s_per_design_mean"], 4),
            }
        if base["seeds"] and s["seeds"]:
            out["grades_vs_base"][arm] = grade_pair(work, arm, "base", s, base)

    out_path = pathlib.Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))
    print(f"wrote {out_path}")
    for arm in ARMS:
        s = out["arms"][arm]
        print(f"  {arm:4s}: n={s['n_designs']:2d} | wall={s['wall_s_per_design_mean']} s/d | design={s['design_s_per_design_mean']} s/d")
    for arm, g in out["grades_vs_base"].items():
        d = out["deltas_vs_base"].get(arm, {})
        print(f"  {arm} vs base: design_delta={d.get('design_delta_s')} s/d ({d.get('design_speedup')}x) | "
              f"wall_delta={d.get('wall_delta_s')} s/d | grade={g['binder_grade']} | "
              f"RMSD med={g['rmsd_median_a']} A / floor {g['seed_floor_median_a']} A ({g['under_floor']})")


if __name__ == "__main__":
    main()
