#!/usr/bin/env python3
"""Bare (uninstrumented) single ABBA leg for BXF-RAGGED: first-sight + warm + per-target CIF digest + in-fold AICLK.

Runs `inputs` (default: 28VJ,9LV4 — same token bucket 576, novel length/atom count on target 2)
once first-sight and once warm, recording per-fold wall time, per-fold in-fold AICLK, and SHA-256
of the emitted CIF per target.
"""
import argparse
import base64
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]


class _Stop(Exception):
    pass


def _run_cfg(model, first_input, data, fast, samples):
    import tt_bio.main as M
    got = {}

    def grab(*args, **kw):
        got["p"] = args[1] if isinstance(args[0], str) else args[0]
        raise _Stop

    M._dispatch_run = grab
    M._dispatch_to_controller = grab
    argv = [
        "predict", str(first_input), "--model", model,
        "--diffusion_samples", str(samples),
        "--accelerator", "tenstorrent", "--output_format", "cif",
        "--msa_dir", str(data / "msa"), "--msa_cache_only",
        "--out_dir", tempfile.mkdtemp(),
    ]
    if fast:
        argv.append("--fast")
    try:
        M.cli.main(argv, standalone_mode=False)
    except _Stop:
        pass
    return dict(got["p"]["config"])


def _cif_digests(out_dir: Path) -> list[str]:
    cifs = sorted(out_dir.rglob("*.cif"))
    return [hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in cifs]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--inputs", default="28VJ,9LV4")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--label", default="leg")
    ap.add_argument("--tree", type=Path, default=TREE)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    tree = a.tree.resolve()
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "perf"))

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    import clocksample
    import tt_bio.tenstorrent as T
    from tt_bio import esmfold2 as _E
    from tt_bio import worker as W

    assert Path(T.__file__).resolve().is_relative_to(tree), f"tt_bio came from {T.__file__}, expected {tree}"
    git_sha = subprocess.run(["git", "-C", str(tree), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True).stdout.strip()

    names = a.inputs.split(",")
    cfg = _run_cfg(a.model, a.data / "inputs" / f"{names[0]}.yaml", a.data, a.fast, a.samples)
    a.fast = a.fast or bool(cfg.get("fast"))
    noop = lambda *x, **k: None
    _E.set_progress(noop)
    W._ensure_local_artifacts(cfg)
    state = W._WorkerState("tenstorrent")
    state.load_model(dict(cfg, fast=a.fast))
    state.bind_run(f"bxf-ragged-{a.label}", dict(cfg, fast=a.fast))
    state.pfn = noop
    dev = T.get_device()

    work = Path(tempfile.mkdtemp(prefix=f"bxf-abba-{a.label}-"))
    folds = []

    def do_one(pass_tag, target_name):
        job = {
            "id": f"{pass_tag}-{target_name}",
            "name": f"{target_name}.yaml",
            "input_b64": base64.b64encode((a.data / "inputs" / f"{target_name}.yaml").read_bytes()).decode(),
        }
        d = Path(tempfile.mkdtemp(prefix=job["id"], dir=work))
        out_dir = d / "out"
        out_dir.mkdir()
        path = W.stage_input(job, d / job["name"])
        ttnn.synchronize_device(dev)
        with clocksample.during(period=0.25) as clk:
            t0 = time.perf_counter()
            fin = state.fold_one(path, dict(cfg, fast=a.fast, struct_dir=str(out_dir), job_id=job["id"]))
            ttnn.synchronize_device(dev)
            t_dev = time.perf_counter()
            res = fin()
            tf = time.perf_counter()
        met = res[0] if isinstance(res, tuple) else {}
        digests = _cif_digests(out_dir)
        row = {
            "pass": pass_tag,
            "target": target_name,
            "fold_s": round(t_dev - t0, 4),
            "wall_s": round(tf - t0, 4),
            "plddt": met.get("complex_plddt", met.get("plddt")),
            "digests": digests,
            "aiclk": clk.summary(),
            "loadavg": round(os.getloadavg()[0], 2),
        }
        folds.append(row)
        print(f"[{a.label}]", json.dumps(row), flush=True)

    for n in names:
        do_one("first", n)
    for n in names:
        do_one("warm", n)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "label": a.label,
        "model": a.model,
        "fast": a.fast,
        "git": git_sha,
        "tree": str(tree),
        "host": socket.gethostname(),
        "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "omp": os.environ.get("OMP_NUM_THREADS"),
        "inputs": names,
        "folds": folds,
    }
    a.out.write_text(json.dumps(rec, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
