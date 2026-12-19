#!/usr/bin/env python3
"""Aligned-RMSD between two already-written structures, with no device and no fold.

bxf-of3, 2026-12-19. The batch-vs-solo probe (`of3_batch6_lever.py`) answers "does the batch move
this target", and every leg leaves its two structures in a tempdir. This answers the other half:
do two legs that should agree actually agree? It is the only way to price the ttnn BUILD axis,
because that axis needs two folds from two processes rather than two arms of one.

Same reader and the same `kabsch_rmsd` as the probe, so a number from here is comparable to a
number from there.

Usage: python3 of3_cifcmp.py --tree <land tree> --a <cif|dir> --b <cif|dir> [--label x] [--out j]
"""
from __future__ import annotations

import argparse
import json
import sys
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
    return torch.tensor(xyz, dtype=torch.float64), str(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", type=Path, default=None)
    o = ap.parse_args()

    tree = o.tree.resolve()
    sys.path.insert(0, str(tree))
    from tt_bio.openfold3_fold import kabsch_rmsd

    xa, fa = read_cif_atoms(o.a)
    xb, fb = read_cif_atoms(o.b)
    rec = {"label": o.label, "tree": str(tree), "a": fa, "b": fb,
           "n_atom_a": int(xa.shape[0]), "n_atom_b": int(xb.shape[0])}
    if xa.shape != xb.shape:
        rec["verdict"] = "FAIL"
        rec["why"] = "atom counts differ"
    else:
        d = (xa - xb).norm(dim=-1)
        rec["identical"] = bool((d == 0).all())
        rec["max_dev_A"] = float(d.max())
        rec["mean_dev_A"] = float(d.mean())
        rec["aligned_rmsd_A"] = float(kabsch_rmsd(xa.float(), xb.float()))
        rec["kill_bar_A"] = 0.60
        rec["seed_floor_A"] = 1.84
        rec["verdict"] = "PASS" if rec["aligned_rmsd_A"] <= 0.60 else "OVER-BAR"
    print(json.dumps(rec))
    if o.out:
        o.out.parent.mkdir(parents=True, exist_ok=True)
        o.out.write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
