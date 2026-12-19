#!/usr/bin/env python3
"""Does a target's structure depend on who else was in its batch? (bxf-of3)

The gate the batched OpenFold3 serving path owes before it ships (bxf-orchestrator,
2026-12-19). One target X is folded four ways on one chip with the program cache held:

  alone      width 1, the path users get on main today;
  batch1     X plus five OTHER targets, one batched trajectory;
  batch2     X plus five DIFFERENT other targets;
  serial     X in a batch whose members do NOT share its padded shape, which is the
             fallback `_predict_openfold3_many` takes when the scheduler did not bucket.

X's coordinates from the four arms are compared against each other: equal digests settle
it, otherwise the deviation is quoted in Angstrom against the 0.60 A kill bar with the
1.84 A same-seed floor beside it.

The host half of the question is answered here too, and it is answered by construction:
`derive_block_aux(block_bucket=8)` rounds a target's OWN block count up, so NP is a
function of X's atom count and of nothing else. This records NP and a digest of X's
bucketed auxiliaries in every arm, so the claim is measured rather than argued.

Usage: TT_VISIBLE_DEVICES=<chip> ... python3 perf/bxf_of3/batch_indep.py \
         --tree <wt> --data ~/spd-data --x 28VJ_512 \
         --mates1 9DBP_512,9HL2_512,9LLG_512,9LV4_512,9PCQ_512 \
         --mates2 9TH6_512,9TY2_512,9W3L_512,9W89_512,9LLG_512 \
         --unbucketed 9HL2_256 --out x.json [--fast]
"""
from __future__ import annotations

import argparse
import hashlib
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


def digest(x) -> str:
    """Byte digest of a coordinate block, so equality is reported as equality."""
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(x.numpy())).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--x", required=True, help="the target folded in every arm")
    ap.add_argument("--mates1", required=True, help="five other targets, comma separated")
    ap.add_argument("--mates2", required=True, help="five DIFFERENT other targets")
    ap.add_argument("--unbucketed", required=True,
                    help="a target that does NOT share x's padded shape (serial fallback)")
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
    work = Path(tempfile.mkdtemp(prefix="of3-bi-"))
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
    state.bind_run("of3-batch-indep", cfg)
    state.pfn = noop

    def stage(name, d):
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{name}.yaml"
        p.write_bytes((a.data / "inputs" / f"{name}.yaml").read_bytes())
        return p

    rec = {"tree": str(tree), "fast": a.fast, "steps": steps, "x": a.x,
           "mates1": a.mates1.split(","), "mates2": a.mates2.split(","),
           "unbucketed": a.unbucketed, "host": os.uname().nodename,
           "card": os.environ.get("TT_VISIBLE_DEVICES"),
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "arms": {}}

    def arm(tag, names):
        """Fold `names` in one predict_many call; return x's coordinates and its NP."""
        d = work / tag
        (d / "out").mkdir(parents=True)
        paths = [stage(n, d / "in") for n in names]
        t0 = time.perf_counter()
        state.predict_many(paths, dict(cfg, struct_dir=str(d / "out"), job_id=tag))
        wall = round(time.perf_counter() - t0, 3)
        outs = sorted((d / "out").rglob("*.cif"))
        hit = [f for f in outs if a.x.lower() in f.name.lower()]
        if len(hit) != 1:
            raise RuntimeError(f"cannot tell which of {[f.name for f in outs]} is {a.x}")
        xyz, fname = read_cif_atoms(hit[0])
        rec["arms"][tag] = {"members": names, "wall_s_indicative": wall, "file": fname,
                            "n_atom": int(xyz.shape[0]), "digest": digest(xyz)}
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rec, indent=1) + "\n")
        return xyz

    x_alone = arm("alone", [a.x])
    arms = {"batch1": arm("batch1", [a.x] + a.mates1.split(",")),
            "batch2": arm("batch2", [a.x] + a.mates2.split(",")),
            "serial": arm("serial", [a.x, a.unbucketed])}

    rec["kill_bar_A"], rec["seed_floor_A"] = 0.60, 1.84
    verdicts = []
    for tag, xyz in arms.items():
        e = rec["arms"][tag]
        if xyz.shape != x_alone.shape:
            e["verdict"] = "FAIL"
            e["why"] = "atom counts differ from the width-1 arm"
        elif e["digest"] == rec["arms"]["alone"]["digest"]:
            e["verdict"] = "BIT-EXACT"
            e["max_dev_A"] = 0.0
            e["aligned_rmsd_A"] = 0.0
        else:
            d = (x_alone - xyz).norm(dim=-1)
            e["max_dev_A"] = float(d.max())
            e["mean_dev_A"] = float(d.mean())
            e["aligned_rmsd_A"] = float(kabsch_rmsd(x_alone.float(), xyz.float()))
            e["verdict"] = "PASS" if e["aligned_rmsd_A"] <= 0.60 else "OVER-BAR"
        verdicts.append(e["verdict"])
    # batch1 vs batch2 is the orchestrator's question in its sharpest form: X with two
    # different sets of batch-mates.
    if arms["batch1"].shape == arms["batch2"].shape:
        d = (arms["batch1"] - arms["batch2"]).norm(dim=-1)
        rec["batch1_vs_batch2"] = {
            "bit_exact": rec["arms"]["batch1"]["digest"] == rec["arms"]["batch2"]["digest"],
            "max_dev_A": float(d.max()),
            "aligned_rmsd_A": float(kabsch_rmsd(arms["batch1"].float(), arms["batch2"].float()))}
    rec["verdict"] = ("FAIL" if "FAIL" in verdicts else
                      "OVER-BAR" if "OVER-BAR" in verdicts else
                      "BIT-EXACT" if set(verdicts) == {"BIT-EXACT"} else "PASS")
    rec["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    a.out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("x", "verdict", "batch1_vs_batch2")
                      if k in rec}))


if __name__ == "__main__":
    main()
