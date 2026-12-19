#!/usr/bin/env python3
"""Law 1219t for Mol-1: does folding a target inside the shipped batch move its structure?

For every target in `--targets` this folds it ALONE and again INSIDE a batch of `--width`
distinct targets, in one process, one device context, one lever set, so the batch width is the
only difference between the two arms. It reports per-target aligned RMSD, worst per-atom
deviation and both coordinate digests against the 0.60 A kill bar.

The batch mates come from `--pool` (the first `width-1` entries that are not the target), so a
panel run compares every target against a batch it actually shares with its neighbours.

Usage:
  TT_VISIBLE_DEVICES=<chip> TT_BIO_LEASE_CARDS=<chip> TT_BIO_LEASE_HOLDER=worker:bxf-mol1 \
  python3 perf/bxf_mol1/batch_solo_panel.py --tree <tree> --data ~/bxf/spd-data \
      --targets 9TH6_512 9W89_512 --pool 9DBP_512 9HL2_512 9LLG_512 9LV4_512 --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def read_cif_atoms(d: Path):
    """[n, 3] coordinates from one structure, in file order. Takes the file or its directory."""
    import torch
    if d.is_dir():
        files = sorted(d.rglob("*.cif"))
        if len(files) != 1:
            raise RuntimeError(f"{len(files)} cif files under {d}, expected 1")
        d = files[0]
    cols, xyz, in_loop = [], [], False
    for ln in d.read_text().splitlines():
        t = ln.strip()
        if t.startswith("_atom_site."):
            cols.append(t.split(".", 1)[1].split()[0])
            in_loop = True
            continue
        if in_loop and (t.startswith("ATOM") or t.startswith("HETATM")):
            f = t.split()
            xyz.append([float(f[cols.index(c)]) for c in ("Cartn_x", "Cartn_y", "Cartn_z")])
        elif in_loop and xyz and not t.startswith(("ATOM", "HETATM")):
            break
    if not xyz:
        raise RuntimeError(f"no atom records in {d}")
    return torch.tensor(xyz, dtype=torch.float64), d.name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("~/bxf/spd-data").expanduser())
    ap.add_argument("--model", default="mol1")
    ap.add_argument("--targets", nargs="+", required=True, help="each is folded alone and in a batch")
    ap.add_argument("--pool", nargs="+", required=True, help="batch mates are drawn from here")
    ap.add_argument("--width", type=int, default=4, help="shipped batch width")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--levers", default=None, help="TT_BIO_LEVERS spec, read at model build")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.levers:
        os.environ["TT_BIO_LEVERS"] = a.levers
    tree = a.tree.resolve()
    sys.path.insert(0, str(tree))
    work = Path(os.environ.get("TMPDIR", "/tmp")) / f"mol1-bsp-{os.getpid()}"

    from tt_bio import main as M
    captured: dict = {}

    class _Stop(Exception):
        pass

    def _grab(*args, **kw):
        captured["payload"] = args[1] if isinstance(args[0], str) else args[0]
        raise _Stop

    # Build the run config exactly as a user's `tt-bio predict` would, then fold it through the
    # serving worker, which is what JapanFold runs.
    M._dispatch_run = _grab
    M._dispatch_to_controller = _grab
    argv = ["predict", str(a.data / "inputs" / f"{a.targets[0]}.yaml"), "--model", a.model,
            "--diffusion_samples", str(a.samples), "--accelerator", "tenstorrent",
            "--output_format", "cif", "--msa_dir", str(a.data / "msa"), "--msa_cache_only",
            "--out_dir", str(work / "cli")]
    if a.fast:
        argv.append("--fast")
    try:
        M.cli.main(argv, standalone_mode=False)
    except _Stop:
        pass
    cfg0 = dict(captured["payload"]["config"])
    cfg0["seed"] = a.seed

    from tt_bio import tenstorrent as T
    from tt_bio.openfold3_fold import kabsch_rmsd
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import hashlib
    import torch

    _ensure_local_artifacts(cfg0)
    T.get_device()
    state = _WorkerState("tenstorrent")
    state.load_model(cfg0)
    state.bind_run("mol1-batch-solo", cfg0)
    state.pfn = lambda *x, **k: None

    def stage(name: str, d: Path) -> Path:
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{name}.yaml"
        p.write_bytes((a.data / "inputs" / f"{name}.yaml").read_bytes())
        return p

    def fold(tag: str, names: list[str], want: str):
        d = work / tag
        (d / "out").mkdir(parents=True, exist_ok=True)
        paths = [stage(n, d / "in") for n in names]
        t0 = time.perf_counter()
        state.predict_many(paths, dict(cfg0, struct_dir=str(d / "out"), job_id=tag))
        wall = round(time.perf_counter() - t0, 3)
        outs = sorted((d / "out").rglob("*.cif"))
        hit = [f for f in outs if want.lower() in f.name.lower()]
        if len(hit) != 1:
            raise RuntimeError(f"cannot tell which of {[f.name for f in outs]} is {want}")
        return read_cif_atoms(hit[0])[0], wall, [f.name for f in outs]

    rec = {"tree": str(tree), "model": a.model, "fast": a.fast, "levers_spec": a.levers,
           "width": a.width, "samples": a.samples, "seed": a.seed, "kill_bar_A": 0.60,
           "host": os.uname().nodename, "card": os.environ.get("TT_VISIBLE_DEVICES"),
           "pool": list(a.pool), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "results": []}
    a.out.parent.mkdir(parents=True, exist_ok=True)

    for name in a.targets:
        mates = [m for m in a.pool if m != name][:a.width - 1]
        r = {"target": name, "mates": mates}
        try:
            xs, r["solo_wall_s"], _ = fold(f"solo_{name}", [name], name)
            xb, r["batch_wall_s"], r["batch_files"] = fold(f"batch_{name}", [name] + mates, name)
            r["n_atom"] = [int(xs.shape[0]), int(xb.shape[0])]
            r["digest"] = [hashlib.sha256(xs.numpy().tobytes()).hexdigest()[:16],
                           hashlib.sha256(xb.numpy().tobytes()).hexdigest()[:16]]
            if xs.shape != xb.shape:
                r["verdict"], r["why"] = "FAIL", "atom counts differ between the two arms"
            else:
                d = (xs - xb).norm(dim=-1)
                r["max_dev_A"] = float(d.max())
                r["mean_dev_A"] = float(d.mean())
                r["aligned_rmsd_A"] = float(kabsch_rmsd(xs.float(), xb.float()))
                r["bit_exact"] = r["digest"][0] == r["digest"][1]
                r["verdict"] = "PASS" if r["aligned_rmsd_A"] <= 0.60 else "OVER-BAR"
                r["finite"] = bool(torch.isfinite(xs).all() and torch.isfinite(xb).all())
        except Exception as e:  # a target that crashes is a result, not the end of the run
            import traceback
            r["verdict"] = "ERROR"
            r["err"] = "".join(traceback.format_tb(e.__traceback__)[-6:]) + f"{type(e).__name__}: {str(e)[:400]}"
        rec["results"].append(r)
        rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        a.out.write_text(json.dumps(rec, indent=1) + "\n")  # readable while it runs
        print(json.dumps(r), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
