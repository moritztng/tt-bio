#!/usr/bin/env python3
"""One lever spec, two folds: X alone and X in a batch of two. (bxf-of3)

The cheap leg of the fast-batch bisect. `batch_indep.py` runs four arms and gates the
contract; this runs the two arms the bisect actually reads, because the B ladder showed
the batched digest is identical at B=2, 3 and 6, so B=2 reproduces the whole deviation.

The lever spec goes in whole, as TT_BIO_LEVERS, and it must OPEN WITH A SIGN to mean
"the model's own served set, edited": `-dit_b8`. A spec that opens with `fast` expands
the GLOBAL fast set (tenstorrent.FAST_LEVERS, 64 names), not OpenFold3's 41, and silently
drops a removal whose name the global set never held.

Usage: TT_VISIBLE_DEVICES=<chip> TT_BIO_LEVERS=<spec> python3 batch_probe.py \
         --tree <wt> --data ~/spd-data --x 28VJ_512 --mate 9DBP_512 --fast --out leg.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--x", required=True)
    ap.add_argument("--mate", required=True)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    tree = a.tree.resolve()
    # `--tree` must be the ONLY tt_bio on the path. This script's own directory is already
    # sys.path[0], and the worktree root it sits under is a full tt-bio checkout: putting that
    # root on the path ahead of the tree silently folds with the wrong branch (12-19, this lane
    # read a fast batch deviation of 0.26 A against the ladder's 5.44 A for exactly that reason).
    sys.path.insert(0, str(tree))
    from batch_indep import digest, read_cif_atoms  # the reader, by file, from this directory
    import tt_bio
    if not Path(tt_bio.__file__).resolve().is_relative_to(tree):
        raise SystemExit(f"tt_bio came from {tt_bio.__file__}, not from --tree {tree}")
    from tt_bio import esmfold2 as _E
    from tt_bio import tenstorrent as T
    from tt_bio.main import _resolve_sampling_steps
    from tt_bio.openfold3_fold import kabsch_rmsd
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts

    # "allowed is not fired": capture the set the model actually resolves, not the one we asked for.
    resolved = []
    _orig = T.model_levers
    def _spy(*args, **kw):
        r = _orig(*args, **kw)
        resolved.append(sorted(r))
        return r
    T.model_levers = _spy

    noop = lambda *x, **k: None
    _E.set_progress(noop)
    T.get_device()
    work = Path(tempfile.mkdtemp(prefix="of3-fb-"))
    steps = a.steps or _resolve_sampling_steps(None, "openfold3")
    cfg = dict(model="openfold3", fast=a.fast, output_format="cif", recycling_steps=None,
               sampling_steps=steps, diffusion_samples=1, seed=101, trace=False,
               msa_dir=str(a.data / "msa"), msa_cache_only=True, struct_dir=str(work / "out"),
               use_msa_server=True, msa_db_path=None, use_envdb=False, msa_endpoint=None,
               single_sequence=False, msa_server_url="https://api.colabfold.com",
               msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("of3-fast-bisect", cfg)
    state.pfn = noop

    rec = {"tree": str(tree), "fast": a.fast, "steps": steps, "x": a.x, "mate": a.mate,
           "levers_env": os.environ.get("TT_BIO_LEVERS"),
           "levers_resolved": resolved,
           "host": os.uname().nodename, "card": os.environ.get("TT_VISIBLE_DEVICES"),
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "arms": {}}

    def arm(tag, names):
        d = work / tag
        (d / "out").mkdir(parents=True)
        paths = []
        for n in names:
            (d / "in").mkdir(parents=True, exist_ok=True)
            p = d / "in" / f"{n}.yaml"
            p.write_bytes((a.data / "inputs" / f"{n}.yaml").read_bytes())
            paths.append(p)
        t0 = time.perf_counter()
        state.predict_many(paths, dict(cfg, struct_dir=str(d / "out"), job_id=tag))
        wall = round(time.perf_counter() - t0, 3)
        hit = [f for f in sorted((d / "out").rglob("*.cif")) if a.x.lower() in f.name.lower()]
        if len(hit) != 1:
            raise RuntimeError(f"{len(hit)} files match {a.x}")
        xyz, fname = read_cif_atoms(hit[0])
        rec["arms"][tag] = {"members": names, "wall_s_indicative": wall, "file": fname,
                            "n_atom": int(xyz.shape[0]), "digest": digest(xyz)}
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rec, indent=1) + "\n")
        return xyz

    x_alone = arm("alone", [a.x])
    x_batch = arm("batch", [a.x, a.mate])
    e = rec["arms"]["batch"]
    if x_batch.shape != x_alone.shape:
        e["verdict"], e["why"] = "FAIL", "atom counts differ from the width-1 arm"
    elif e["digest"] == rec["arms"]["alone"]["digest"]:
        e["verdict"], e["max_dev_A"], e["aligned_rmsd_A"] = "BIT-EXACT", 0.0, 0.0
    else:
        d = (x_alone - x_batch).norm(dim=-1)
        e["max_dev_A"] = float(d.max())
        e["mean_dev_A"] = float(d.mean())
        e["aligned_rmsd_A"] = float(kabsch_rmsd(x_alone.float(), x_batch.float()))
        e["verdict"] = "PASS" if e["aligned_rmsd_A"] <= 0.60 else "OVER-BAR"
    rec["kill_bar_A"], rec["seed_floor_A"] = 0.60, 1.84
    rec["verdict"] = e["verdict"]
    rec["aligned_rmsd_A"] = e.get("aligned_rmsd_A")
    rec["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    a.out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("levers_env", "verdict", "aligned_rmsd_A")}))


if __name__ == "__main__":
    main()
