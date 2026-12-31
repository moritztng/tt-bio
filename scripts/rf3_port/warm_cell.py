#!/usr/bin/env python3
"""RF3 on a WARM serving worker: a mixed-size queue folded in ONE process on ONE chip.

Every other rf3 leg folds one input in a fresh process. Production does not: a worker keeps its
chip open and folds whatever is next, so every shape it has seen leaves its kernel binaries
resident in DRAM. This drives the shipped path (`tt_bio.worker._WorkerState.load_model` then
`predict_one`, the same calls perf_regression.py makes) over the size ladder's own cdk2x2
fixtures in an order that fills the program cache, then folds the FIRST size again. Two things
are reported per fold: whether it completed, and, for the repeat, how far it moved from the
first fold of the same input (a cache that corrupts or starves a later fold shows there).

Usage: warm_cell.py --sizes 640,256,896,512,768,1088 --out report.json
The verdict (`warm_failures`) is a pure function so tests/test_rf3_warm_gate.py runs it card-free.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
FIXTURES = REPO / "perf" / "size512" / "fixtures"


def warm_failures(rows: list, repeat_rmsd, max_repeat_a: float) -> list:
    """Why a warm run fails, empty when it passes. A fold that raised (a DRAM refusal is the
    case this leg exists for), one that wrote no structure, or a repeat that drifted."""
    out = []
    for r in rows:
        if r.get("error"):
            out.append(f"fold {r['size']} aa-rung failed: {r['error']}")
    if not rows:
        out.append("no folds ran")
    if repeat_rmsd is None:
        if not out:
            out.append("repeat fold of the first size was not scored")
    elif repeat_rmsd > max_repeat_a:
        out.append(f"repeat of size {rows[0]['size']} moved {repeat_rmsd:.3f} A from its first "
                   f"fold, bound {max_repeat_a} A")
    return out


def _ca(cif: Path):
    import gemmi
    import numpy as np
    st = gemmi.read_structure(str(cif))
    return np.array([[a.pos.x, a.pos.y, a.pos.z] for ch in st[0] for r in ch
                     for a in r if a.name == "CA"], dtype=np.float64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="640,256,896,512,768,1088,1536,1568")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sizes = [int(s) for s in args.sizes.split(",")]

    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "scripts"))
    import torch
    torch.set_grad_enabled(False)
    from boltz2_affinity_parity import _kabsch_rmsd
    from tt_bio.tenstorrent import get_device
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    from perf_regression import _build_cfg

    get_device(trace="rf3")
    work = Path(tempfile.mkdtemp(prefix="rf3-warm-"))
    out_dir, msa_dir = work / "out", work / "msa"
    out_dir.mkdir(); msa_dir.mkdir()
    cfg = _build_cfg("rf3", {}, out_dir, msa_dir)
    cfg["sampling_steps"] = args.steps
    cfg["diffusion_samples"] = 1
    cfg["seed"] = 0
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("warm", cfg)
    state.pfn = lambda *a, **k: None

    def fold(size: int):
        job = dict(cfg)
        job["struct_dir"] = str(out_dir)
        for p in out_dir.glob("*"):
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        t0 = time.time()
        row = {"size": size, "error": None}
        try:
            state.predict_one(FIXTURES / f"cdk2x2_{size}.yaml", job)
            cifs = sorted(out_dir.rglob("*.cif"))
            row["ca"] = _ca(cifs[0]) if cifs else None
            if row["ca"] is None or not len(row["ca"]):
                row["error"] = "predict wrote no CIF"
        except Exception as e:  # a DRAM refusal surfaces here; that IS the finding
            row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        row["seconds"] = round(time.time() - t0, 1)
        print(f"[rf3-warm] {size}: {'FAIL ' + row['error'] if row['error'] else 'ok'} "
              f"({row['seconds']} s)", flush=True)
        return row

    rows = [fold(s) for s in sizes]
    again = fold(sizes[0])
    repeat = None
    if not again["error"] and rows[0].get("ca") is not None:
        repeat = float(_kabsch_rmsd(again["ca"], rows[0]["ca"]))
    rows.append({**again, "size": f"{sizes[0]} (repeat)"})
    for r in rows:
        r.pop("ca", None)
    Path(args.out).write_text(json.dumps({"rows": rows, "repeat_rmsd_A": repeat,
                                          "sizes": sizes}, indent=2) + "\n")
    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
