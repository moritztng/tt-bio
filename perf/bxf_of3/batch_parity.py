#!/usr/bin/env python3
"""Does a target fold the same inside a batch as it does alone? (bxf-of3)

The real question the batched path has to answer, on REAL targets through the SERVING entry
point. Target A is folded alone, then A and B (a different target, a different atom count) are
folded together through `predict_many`, and A's two structures are compared: max per-atom
deviation and Kabsch-aligned RMSD, in Angstrom, against the 0.60 A kill bar, with the seed
floor (re-running A alone under a different seed moves it 1.84 A at 512 aa) quoted beside it.

This is the check the fixture smoke could not make: the fixtures are one target at several
token counts, and a batch needs two DIFFERENT targets at one token count, which only real
inputs bring. It is also the case the code refused outright until the atom-block bucket, since
no two real 512-token targets share an atom count.

Usage: TT_VISIBLE_DEVICES=<chip> ... python3 perf/bxf_of3/batch_parity.py \
         --tree <wt> --data ~/spd-data --a 9HL2_512 --b 28VJ_512 --out x.json [--fast]
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import tempfile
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--a", required=True, help="the target compared alone vs in a batch")
    ap.add_argument("--b", required=True, help="the other member, a different target")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    tree = a.tree.resolve()
    sys.path.insert(0, str(tree))
    import torch
    from tt_bio import esmfold2 as _E
    from tt_bio import tenstorrent as T
    from tt_bio.main import _resolve_sampling_steps
    from tt_bio.openfold3_fold import kabsch_rmsd
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts

    noop = lambda *x, **k: None
    _E.set_progress(noop)
    T.get_device()
    work = Path(tempfile.mkdtemp(prefix="of3-bp-"))
    steps = a.steps or _resolve_sampling_steps(None, "openfold3")
    cfg = dict(model="openfold3", fast=a.fast, output_format="cif", recycling_steps=None,
               sampling_steps=steps, diffusion_samples=1, seed=101, trace=False,
               msa_dir=str(a.data / "msa"), msa_cache_only=True, struct_dir=str(work / "out"),
               use_msa_server=True, msa_db_path=None, use_envdb=False, msa_endpoint=None,
               single_sequence=False, msa_server_url="https://api.colabfold.com",
               msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)          # fills the checkpoint paths the worker reads
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("of3-batch-parity", cfg)
    state.pfn = noop

    def stage(name, d):
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{name}.yaml"
        p.write_bytes((a.data / "inputs" / f"{name}.yaml").read_bytes())
        return p

    rec = {"tree": str(tree), "fast": a.fast, "steps": steps, "a": a.a, "b": a.b,
           "host": os.uname().nodename, "card": os.environ.get("TT_VISIBLE_DEVICES"),
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    d1 = work / "alone"
    (d1 / "out").mkdir(parents=True)
    t0 = time.perf_counter()
    state.predict_many([stage(a.a, d1 / "in")], dict(cfg, struct_dir=str(d1 / "out"),
                                                     job_id="alone"))
    rec["alone_wall_s_indicative"] = round(time.perf_counter() - t0, 3)
    xa, fa = read_cif_atoms(d1 / "out")

    d2 = work / "batch"
    (d2 / "out").mkdir(parents=True)
    paths = [stage(a.a, d2 / "in"), stage(a.b, d2 / "in")]
    t0 = time.perf_counter()
    state.predict_many(paths, dict(cfg, struct_dir=str(d2 / "out"), job_id="batch"))
    rec["batch_wall_s_indicative"] = round(time.perf_counter() - t0, 3)
    outs = sorted((d2 / "out").rglob("*.cif"))
    rec["batch_files"] = [f.name for f in outs]
    hit = [f for f in outs if a.a.lower() in f.name.lower()]
    if len(hit) != 1:
        raise RuntimeError(f"cannot tell which of {rec['batch_files']} is {a.a}")
    xb, fb = read_cif_atoms(hit[0])

    rec["alone_file"], rec["batch_file"] = fa, fb
    rec["n_atom_alone"], rec["n_atom_batch"] = int(xa.shape[0]), int(xb.shape[0])
    if xa.shape != xb.shape:
        rec["verdict"] = "FAIL"
        rec["why"] = "atom counts differ between the two arms"
    else:
        d = (xa - xb).norm(dim=-1)
        rec["max_dev_A"] = float(d.max())
        rec["mean_dev_A"] = float(d.mean())
        rec["aligned_rmsd_A"] = float(kabsch_rmsd(xa.float(), xb.float()))
        rec["kill_bar_A"] = 0.60
        rec["seed_floor_A"] = 1.84
        rec["verdict"] = "PASS" if rec["aligned_rmsd_A"] <= 0.60 else "OVER-BAR"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
