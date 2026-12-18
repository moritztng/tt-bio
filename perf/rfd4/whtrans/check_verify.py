"""Pull and check the .108 verification job (`ver/`): 336 b1 A/B, 352 b4 --fast (WS_Z8), shape smokes, cross-chip digests.

    python3 perf/rfd4/whtrans/check_verify.py [--work ~/scratch/rfn-wh-transition]
                                              [--out /home/moritz/.coworker/state/rfn/whtrans/verify.json]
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
sys.path.insert(0, str(WT / "perf/rfd4"))
import geometry  # noqa: E402

BOX = os.environ.get("BOX", "ubuntu@172.16.102.108")
REMOTE = os.environ.get("REMOTE", "spd/rfn-wh-transition/out/ver")
TAGS = (
    "b1-base", "b1-fast", "b1-lofi",
    "xchip-fast", "xchip-lofi",
    "f352-base", "f352-lofi",
    "s128b8-lofi", "s256b4-lofi", "s512b1-lofi",
)


def pull(work: pathlib.Path, force: bool = False) -> list[str]:
    done = []
    for tag in TAGS:
        dst = work / "ver" / tag
        dst.mkdir(parents=True, exist_ok=True)
        if not force and (dst / "done").exists():
            done.append(tag)
            continue
        r = subprocess.run(
            ["rsync", "-a", "--prune-empty-dirs", "--include=*/", "--include=*.cif",
             "--include=runs.jsonl", "--include=done", "--include=chip", "--exclude=*",
             f"{BOX}:{REMOTE}/{tag}/", f"{dst}/"],
            capture_output=True, text=True,
        )
        if r.returncode == 0 and (dst / "done").exists():
            done.append(tag)
    return done


def summarize(cell: pathlib.Path) -> dict:
    p = cell / "runs.jsonl"
    if not p.exists():
        return {}
    warm = [json.loads(ln) for ln in p.read_text().splitlines()
            if json.loads(ln).get("kind") == "warm" and json.loads(ln).get("phase") == "measure"]
    if not warm:
        return {}
    ws = [r["wall_s"] / r["designs"] for r in warm]
    ds = [r["design_s"] / r["designs"] for r in warm]
    clks = [r["aiclk_mhz"] for r in warm if r.get("aiclk_mhz") is not None]
    cmins = [r["aiclk_min_mhz"] for r in warm if r.get("aiclk_min_mhz") is not None]
    cifs = sorted(cell.rglob("*_s*_d*.cif"))
    # Real coordinate finiteness + geometry check via perf/rfd4/geometry.py
    bad_cif = []
    for f in cifs:
        g = geometry.design_geometry(f)
        if not g or g.get("geom.n_nonfinite_coords", 1.0) > 0 or g.get("geom.n_ca", 0.0) < 3:
            bad_cif.append(f.name)
    chip = (cell / "chip").read_text().strip() if (cell / "chip").exists() else ""
    return {
        "chip": chip,
        "n_batches": len(warm),
        "n_designs": sum(r["designs"] for r in warm),
        "wall_s_per_design_mean": round(st.mean(ws), 4),
        "design_s_per_design_mean": round(st.mean(ds), 4),
        "aiclk_mhz_median": st.median(clks) if clks else None,
        "aiclk_min_mhz": min(cmins) if cmins else None,
        "n_cifs": len(cifs),
        "bad_cifs": bad_cif,
        "digests_by_seed": {str(r["seed"]): r.get("design_digests") for r in warm},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.path.expanduser("~/scratch/rfn-wh-transition"))
    ap.add_argument("--out", default="/home/moritz/.coworker/state/rfn/whtrans/verify.json")
    ap.add_argument("--no-pull", action="store_true")
    a = ap.parse_args()
    work = pathlib.Path(a.work)
    done = pull(work) if not a.no_pull else [t for t in TAGS if (work / "ver" / t / "done").exists()]
    print(f"completed verify cells ({len(done)}/{len(TAGS)}): {done}")

    cells = {t: summarize(work / "ver" / t) for t in done}
    deltas = {}
    if "b1-base" in cells:
        b = cells["b1-base"]
        for k in ("b1-fast", "b1-lofi"):
            if k in cells:
                deltas[k] = {
                    "design_delta_s": round(cells[k]["design_s_per_design_mean"] - b["design_s_per_design_mean"], 4),
                    "wall_delta_s": round(cells[k]["wall_s_per_design_mean"] - b["wall_s_per_design_mean"], 4),
                    "design_speedup": round(b["design_s_per_design_mean"] / cells[k]["design_s_per_design_mean"], 4),
                }
    if "f352-base" in cells and "f352-lofi" in cells:
        b, c = cells["f352-base"], cells["f352-lofi"]
        deltas["f352-lofi"] = {
            "design_delta_s": round(c["design_s_per_design_mean"] - b["design_s_per_design_mean"], 4),
            "wall_delta_s": round(c["wall_s_per_design_mean"] - b["wall_s_per_design_mean"], 4),
            "design_speedup": round(b["design_s_per_design_mean"] / c["design_s_per_design_mean"], 4),
        }

    # Cross-chip determinism vs ab336 Part-a (seed 1010)
    xchip = {}
    for arm in ("fast", "lofi"):
        ref_cell = work / f"{arm}-a"
        xc_tag = f"xchip-{arm}"
        if (ref_cell / "runs.jsonl").exists() and xc_tag in cells:
            ref_chip = (ref_cell / "chip").read_text().strip() if (ref_cell / "chip").exists() else "?"
            ref_d = None
            for ln in (ref_cell / "runs.jsonl").read_text().splitlines():
                r = json.loads(ln)
                if r.get("kind") == "warm" and r.get("phase") == "measure" and int(r["seed"]) == 1010:
                    ref_d = r.get("design_digests")
                    break
            got_d = cells[xc_tag]["digests_by_seed"].get("1010")
            xchip[arm] = {
                "ref_chip": ref_chip,
                "test_chip": cells[xc_tag]["chip"],
                "different_chips": ref_chip != cells[xc_tag]["chip"],
                "seed_1010_equal": (ref_d == got_d) and (ref_d is not None),
                "n_equal": sum(x == y for x, y in zip(ref_d or [], got_d or [])),
                "n_total": len(ref_d or []),
            }

    out = {"completed": done, "cells": cells, "deltas": deltas, "xchip": xchip}
    out_path = pathlib.Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))
    print(f"wrote {out_path}")
    for t in done:
        c = cells[t]
        print(f"  {t:12s} chip={c['chip']:2s} design={c['design_s_per_design_mean']:7.4f} s/d "
              f"wall={c['wall_s_per_design_mean']:7.4f} s/d aiclk={c['aiclk_mhz_median']} bad_cifs={len(c['bad_cifs'])}")
    for k, d in deltas.items():
        print(f"  delta {k}: design {d['design_delta_s']:+.4f} s/d ({d['design_speedup']}x), wall {d['wall_delta_s']:+.4f} s/d")
    for arm, x in xchip.items():
        print(f"  xchip {arm}: chip {x['ref_chip']} vs {x['test_chip']} -> equal={x['seed_1010_equal']} ({x['n_equal']}/{x['n_total']})")


if __name__ == "__main__":
    main()
