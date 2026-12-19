"""Summarize and grade rfn-wh-fuse counterbalanced whole-design A/B outputs (`abb4` and `abb1`).

Usage:
    /home/moritz/rfd4-cpu-venv/bin/python perf/rfd4/whfuse/grade_ab.py \
        --dir /home/moritz/.coworker/state/rfn/whfuse/abb4 \
        --out /home/moritz/.coworker/state/rfn/whfuse/abb4_grade.json
"""
import argparse
import ast
import json
import os
import pathlib
import re
import statistics as st
import subprocess
import sys

WT = pathlib.Path(__file__).resolve().parents[3]
CAMPAIGN_QUALITY = pathlib.Path("/home/moritz/.coworker/state/rfd4/QUALITY.json")
sys.path.insert(0, str(WT / "perf/rfd4/e2e"))
import grade as e2e_grade  # noqa: E402


def load_leg(d: pathlib.Path) -> dict | None:
    rf = d / "runs.jsonl"
    if not rf.exists():
        return None
    warm = []
    for line in rf.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("kind") == "warm" and rec.get("phase") == "measure":
            warm.append(rec)
    chip = (d / "chip").read_text().strip() if (d / "chip").exists() else (warm[0].get("card") if warm else None)
    stats = None
    hlog = d / "cell/harness.log"
    if hlog.exists():
        for line in reversed(hlog.read_text(errors="replace").splitlines()):
            if "WHFUSE_STATS:" in line:
                try:
                    stats = ast.literal_eval(line.split("WHFUSE_STATS:", 1)[1].strip())
                except Exception:
                    stats = line.split("WHFUSE_STATS:", 1)[1].strip()
                break
    by_seed = {int(r["seed"]): r for r in warm}
    # One record per seed: a restarted cell can log a seed twice, and the second reading is the one on disk.
    warm = [by_seed[s] for s in sorted(by_seed)]
    # A batch run.py marked `discard` (host contention, chunked DRAM, work mismatch) is a structure but not a
    # timing: it stays in by_seed for the digest and CIF checks and is kept out of every mean below.
    discards = {int(r["seed"]): r["discard"] for r in warm if r.get("discard")}
    timed = [r for r in warm if not r.get("discard")]
    des_pd = [r["design_s"] / r["designs"] for r in timed]
    wall_pd = [r["wall_s"] / r["designs"] for r in timed]
    clks = [r["aiclk_mhz"] for r in timed if r.get("aiclk_mhz") is not None]
    cmins = [r["aiclk_min_mhz"] for r in timed if r.get("aiclk_min_mhz") is not None]
    return {
        "done": (d / "done").exists(),
        "chip": str(chip) if chip is not None else None,
        "n_batches": len(timed),
        "n_discarded": len(discards),
        "discards": discards,
        "n_designs": sum(int(r["designs"]) for r in timed),
        "seeds": sorted(by_seed),
        "design_s_per_design": [round(x, 4) for x in des_pd],
        "wall_s_per_design": [round(x, 4) for x in wall_pd],
        "design_s_mean": round(st.mean(des_pd), 4) if des_pd else None,
        "design_s_median": round(st.median(des_pd), 4) if des_pd else None,
        "wall_s_mean": round(st.mean(wall_pd), 4) if wall_pd else None,
        "wall_s_median": round(st.median(wall_pd), 4) if wall_pd else None,
        "aiclk_median": round(st.median(clks), 1) if clks else None,
        "aiclk_min": min(cmins) if cmins else None,
        "whfuse_stats": stats,
        "by_seed": by_seed,
    }


def cifs_for_seed(leg_dir: pathlib.Path, batch: int, seed: int) -> dict[int, pathlib.Path]:
    sd = leg_dir / f"b{batch}" / f"measure-s{seed}"
    out = {}
    if not sd.exists():
        return out
    for p in sorted(sd.glob("*.cif")):
        m = re.search(r"_d(\d+)\.cif$", p.name)
        if m:
            out[int(m.group(1))] = p
    return out


def run_quality(work: pathlib.Path, tt_cifs: list[pathlib.Path], ref_cifs: list[pathlib.Path], label: str) -> dict:
    pool = work / "grade_pool"
    for side, cifs in (("tt", tt_cifs), ("ref", ref_cifs)):
        d = pool / side
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*"):
            old.unlink()
        for f in cifs:
            (d / f"{f.stem}_generated.cif").symlink_to(f.resolve())
    qj = work / "quality_binder.json"
    qj.write_text(json.dumps({"seed_floor": json.loads(CAMPAIGN_QUALITY.read_text())["seed_floor"]}))
    cmd = [
        sys.executable, str(WT / "perf/rfd4/quality.py"), "grade",
        "--feature", "binder", "--tt", str(pool / "tt"), "--ref", str(pool / "ref"),
        "--allow-no-oracle", "--allow-unbound", "--repo", str(WT),
        "--label", label, "--out", str(qj),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(WT)})
    (work / "quality_binder.log").write_text(r.stdout + r.stderr)
    data = json.loads(qj.read_text())
    return {"rc": r.returncode, "verdict": data.get("verdict"), "binder": data.get("features", {}).get("binder")}


def check_cifs_finite(leg_dir: pathlib.Path) -> dict:
    """Verify every generated CIF in a leg loads cleanly with all finite CA coordinates."""
    import numpy as np
    cifs = sorted(leg_dir.glob("b*/measure-s*/*.cif"))
    n_ok = 0
    nonfinite = []
    for p in cifs:
        try:
            st_obj = e2e_grade.load(str(p))
            coords = np.asarray(st_obj.coord)
            if coords.size == 0 or not np.isfinite(coords).all():
                nonfinite.append(p.name)
            else:
                n_ok += 1
        except Exception as e:
            nonfinite.append(f"{p.name}:{e}")
    return {"n_cifs": len(cifs), "n_finite": n_ok, "bad": nonfinite}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, type=pathlib.Path)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grade", action="store_true", help="run per-design CA RMSD + quality.py binder grade")
    ap.add_argument("--xchip-ref", type=pathlib.Path, help="reference leg dir (e.g. abb4/cand-a) for xchip-b4 digest check")
    ap.add_argument("--label", default="rfn-wh-fuse cand vs base")
    ap.add_argument("--out", type=pathlib.Path)
    a = ap.parse_args()

    # Parts are whatever cand-<part>/base-<part> pairs exist on disk, so a second counterbalanced round
    # (c, d) extends both the ABBA timing and the graded population without renaming anything.
    parts = sorted({d.name.split("-", 1)[1] for d in a.dir.glob("cand-*") if d.is_dir()}
                   & {d.name.split("-", 1)[1] for d in a.dir.glob("base-*") if d.is_dir()})
    legs = {}
    for name in [n for p in parts for n in (f"cand-{p}", f"base-{p}")] + ["bitexact-a"]:
        info = load_leg(a.dir / name)
        if info is not None:
            legs[name] = info

    extra_legs = {}
    for name in ("xchip-b4", "fast-b4", "smoke-128", "smoke-256", "smoke-512"):
        info = load_leg(a.dir / name)
        if info is not None:
            extra_legs[name] = info

    report = {
        "dir": str(a.dir),
        "batch": a.batch,
        "legs": {k: {kk: vv for kk, vv in v.items() if kk != "by_seed"} for k, v in legs.items()},
    }
    if extra_legs:
        report["extra_legs"] = {
            k: {**{kk: vv for kk, vv in v.items() if kk != "by_seed"}, "cif_check": check_cifs_finite(a.dir / k)}
            for k, v in extra_legs.items()
        }
        if "xchip-b4" in extra_legs and a.xchip_ref is not None:
            ref = load_leg(a.xchip_ref)
            if ref is not None:
                xc, rb = extra_legs["xchip-b4"]["by_seed"], ref["by_seed"]
                shared = sorted(set(xc) & set(rb))
                eq = [s for s in shared if xc[s]["design_digests"] == rb[s]["design_digests"]]
                report["xchip_check"] = {
                    "xchip": extra_legs["xchip-b4"]["chip"],
                    "ref_chip": ref["chip"],
                    "distinct_chips": extra_legs["xchip-b4"]["chip"] != ref["chip"],
                    "seeds": shared,
                    "equal_seeds": len(eq),
                    "all_equal": len(eq) == len(shared) and bool(shared),
                }

    # Counterbalanced ABBA timing summary
    pairs = []
    for part in parts:
        c, b = legs.get(f"cand-{part}"), legs.get(f"base-{part}")
        if c and b and c["design_s_mean"] and b["design_s_mean"]:
            pairs.append({
                "part": part,
                "cand_chip": c["chip"], "base_chip": b["chip"],
                "cand_design_s": c["design_s_mean"], "base_design_s": b["design_s_mean"],
                "delta_design_s": round(c["design_s_mean"] - b["design_s_mean"], 4),
                "speedup_design": round(b["design_s_mean"] / c["design_s_mean"], 4),
                "cand_wall_s": c["wall_s_mean"], "base_wall_s": b["wall_s_mean"],
                "delta_wall_s": round(c["wall_s_mean"] - b["wall_s_mean"], 4),
            })
    report["pairs"] = pairs
    if pairs:
        cd = st.mean(p["cand_design_s"] for p in pairs)
        bd = st.mean(p["base_design_s"] for p in pairs)
        cw = st.mean(p["cand_wall_s"] for p in pairs)
        bw = st.mean(p["base_wall_s"] for p in pairs)
        report["abba"] = {
            "n_parts": len(pairs),
            "cand_design_s": round(cd, 4), "base_design_s": round(bd, 4),
            "delta_design_s": round(cd - bd, 4), "speedup_design": round(bd / cd, 4),
            "cand_wall_s": round(cw, 4), "base_wall_s": round(bw, 4),
            "delta_wall_s": round(cw - bw, 4), "speedup_wall": round(bw / cw, 4),
        }

    # Bit-exact digest check (bitexact-a vs base-a)
    if "bitexact-a" in legs and "base-a" in legs:
        bx, ba = legs["bitexact-a"]["by_seed"], legs["base-a"]["by_seed"]
        shared = sorted(set(bx) & set(ba))
        eq = [s for s in shared if bx[s]["design_digests"] == ba[s]["design_digests"]]
        report["bitexact_check"] = {
            "seeds": shared,
            "equal_seeds": len(eq),
            "all_equal": len(eq) == len(shared) and bool(shared),
            "bitexact_design_s": legs["bitexact-a"]["design_s_mean"],
            "base_s0_design_s": round(ba[shared[0]]["design_s"] / ba[shared[0]]["designs"], 4) if shared else None,
        }

    # Per-design CA RMSD + quality.py population grade
    if a.grade and pairs:
        tt_cifs, ref_cifs, rows = [], [], []
        designed = targets = None
        for part in parts:
            c, b = legs.get(f"cand-{part}"), legs.get(f"base-{part}")
            if not (c and b):
                continue
            shared = sorted(set(c["by_seed"]) & set(b["by_seed"]))
            per_seed_ac = {s: cifs_for_seed(a.dir / f"cand-{part}", a.batch, s) for s in shared}
            per_seed_rc = {s: cifs_for_seed(a.dir / f"base-{part}", a.batch, s) for s in shared}
            for idx, s in enumerate(shared):
                ac, rc = per_seed_ac[s], per_seed_rc[s]
                keys = sorted(set(ac) & set(rc))
                for k in keys:
                    tt_cifs.append(ac[k])
                    ref_cifs.append(rc[k])
                for k in keys:
                    if len(rc) > 1:
                        other_p = rc.get((k + 1) % len(rc))
                    elif len(shared) > 1:
                        other_p = per_seed_rc[shared[(idx + 1) % len(shared)]].get(k)
                    else:
                        other_p = None
                    if other_p is None:
                        continue
                    ours = e2e_grade.load(str(ac[k]))
                    up = e2e_grade.load(str(rc[k]))
                    other = e2e_grade.load(str(other_p))
                    if designed is None:
                        designed, targets = e2e_grade.designed_and_target(up)
                    pr = e2e_grade.compare(ours, up, designed, targets)
                    fl = e2e_grade.compare(other, up, designed, targets)
                    rows.append({
                        "part": part, "seed": s, "k": k,
                        "rmsd_a": round(pr["designed_ca_rmsd_a"], 4),
                        "floor_a": round(fl["designed_ca_rmsd_a"], 4),
                        "identity": round(pr["sequence_identity"], 4),
                        "identity_floor": round(fl["sequence_identity"], 4),
                    })
        rmsd = [r["rmsd_a"] for r in rows]
        flr = [r["floor_a"] for r in rows]
        ident = [r["identity"] for r in rows]
        ident_fl = [r["identity_floor"] for r in rows]
        report["per_design"] = {
            "n_designs": len(tt_cifs),
            "rmsd_median_a": round(st.median(rmsd), 3) if rmsd else None,
            "floor_median_a": round(st.median(flr), 3) if flr else None,
            "ratio_to_floor": round(st.median(rmsd) / st.median(flr), 4) if rmsd and st.median(flr) else None,
            "under_floor": f"{sum(x < y for x, y in zip(rmsd, flr))}/{len(rmsd)}",
            "identity_median": round(st.median(ident), 4) if ident else None,
            "identity_floor_median": round(st.median(ident_fl), 4) if ident_fl else None,
        }
        if len(tt_cifs) >= 4:
            report["quality"] = run_quality(a.dir, tt_cifs, ref_cifs, a.label)

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
