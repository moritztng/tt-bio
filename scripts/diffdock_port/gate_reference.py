"""Build the committed upstream reference the `diffdock-` release-gate leg is graded against.

Run ONCE, on a host with the upstream DiffDock-L checkout and its CPU venv (pc:
`~/scratch/dfd/upstream`, `~/scratch/dfd/venv-ref`). It docks each gate complex with upstream's
unmodified `inference.py` at the default recipe, at two seeds, and writes

    tests/data/diffdock_gate/<id>/upstream_seed42_rank1.sdf   the reference pose
    tests/data/diffdock_gate/reference.json                   crystal RMSDs + the seed floor

The gate leg never runs upstream: a CPU dock is ~20 minutes a complex. It docks on the card and
compares its rank-1 pose with the committed pose, against the floor in the same file — how far
upstream's own rank-1 moves when only its seed changes (seed 42 vs 43, same recipe, same box).
That floor is the bar QUALITY.md states for a pose-level reading, measured on these complexes
rather than borrowed from another three.

    dock:  python3 gate_reference.py dock --id 7BJJ_TVW --seed 42 --out <dir>
    build: python3 gate_reference.py build --runs <dir> --data tests/data/diffdock_gate
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import runpy
import shutil
import sys
from pathlib import Path

PB = Path(os.environ.get("DFD_PB", str(Path.home() / "scratch/dfd/pb/posebusters_benchmark_set")))
UPSTREAM = Path(os.environ.get("DFD_UPSTREAM", str(Path.home() / "scratch/dfd/upstream")))

#: The gate's complexes. Chosen off the 85 `dfd-eval-ship` graded, spanning ligand size with one
#: past 6 rotatable bonds, and none of the four complexes whose score head overflows (7AVI_S2Q,
#: 7TBU_S3P, 7X5N_5M5, 7ZCC_OGA) or of the two the neighbour cap splits (7F8T_FAD, 8AEU_M0L).
COMPLEXES = ("7BJJ_TVW", "7NUT_GLP", "8G0V_YHT")   # 10, 16, 26 heavy atoms; 0, 3, 6 rot. bonds
SEEDS = (42, 43)


def smiles(cid: str) -> str:
    from rdkit import Chem
    m = next(Chem.SDMolSupplier(str(PB / cid / f"{cid}_ligand.sdf"), sanitize=True, removeHs=True))
    return Chem.MolToSmiles(Chem.RemoveHs(m))


def dock(cid: str, seed: int, out: Path) -> int:
    """Upstream `inference.py`, default config, seeded the way PROTOCOL.md section 'Seeds' says:
    PYTHONHASHSEED=0 in the environment and the three global streams seeded in a wrapper that
    changes nothing else. inference.py takes no --seed, so this runs it as __main__ in-process."""
    import numpy as np
    import torch

    out.mkdir(parents=True, exist_ok=True)
    csv = out / "input.csv"
    csv.write_text("complex_name,protein_path,ligand_description,protein_sequence\n"
                   f"{cid},{PB / cid / f'{cid}_protein.pdb'},{smiles(cid)},\n")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.chdir(UPSTREAM)              # torus/so3 cache their .npy tables in the CWD
    sys.path.insert(0, str(UPSTREAM))   # inference.py imports utils/ and models/ as top level
    sys.argv = ["inference.py", "--config", "default_inference_args.yaml",
                "--protein_ligand_csv", str(csv), "--out_dir", str(out)]
    runpy.run_path(str(UPSTREAM / "inference.py"), run_name="__main__")
    return 0


def rank1(run: Path, cid: str) -> Path:
    """Upstream writes <out>/<cid>/rank1.sdf (and rank1_confidence*.sdf next to it)."""
    d = run / cid
    for name in ["rank1.sdf", *sorted(p.name for p in d.glob("rank1_confidence*.sdf"))]:
        if (d / name).exists():
            return d / name
    raise SystemExit(f"{cid}: no rank-1 pose under {d}")


def symm_rmsd(a: Path, b: Path) -> float:
    """Symmetry-corrected heavy-atom RMSD, the grader `pose_eval.py` uses, no minimisation."""
    from rdkit import Chem
    from spyrmsd import rmsd as sprmsd
    from spyrmsd.molecule import Molecule

    def mol(p: Path):
        m = Chem.RemoveHs(next(Chem.SDMolSupplier(str(p), sanitize=True, removeHs=True)))
        mm = Molecule.from_rdkit(m)
        mm.strip()
        return mm

    x, y = mol(a), mol(b)
    return float(sprmsd.symmrmsd(x.coordinates, y.coordinates, x.atomicnums, y.atomicnums,
                                 x.adjacency_matrix, y.adjacency_matrix, minimize=False))


def crystal_rmsd(pose: Path, cid: str) -> float:
    """Against EVERY conformer in <id>_ligands.sdf, minimum, which is what upstream's own
    evaluator does for the PoseBusters set (datasets/pdbbind.py:392-402)."""
    from rdkit import Chem
    from spyrmsd import rmsd as sprmsd
    from spyrmsd.molecule import Molecule

    refs = [m for m in Chem.SDMolSupplier(str(PB / cid / f"{cid}_ligands.sdf"), sanitize=True,
                                          removeHs=True) if m is not None]
    if not refs:
        refs = [next(Chem.SDMolSupplier(str(PB / cid / f"{cid}_ligand.sdf"), sanitize=True,
                                        removeHs=True))]
    m = Chem.RemoveHs(next(Chem.SDMolSupplier(str(pose), sanitize=True, removeHs=True)))
    mm = Molecule.from_rdkit(m)
    mm.strip()
    best = math.inf
    for r in refs:
        mr = Molecule.from_rdkit(Chem.RemoveHs(r))
        mr.strip()
        best = min(best, float(sprmsd.symmrmsd(mm.coordinates, mr.coordinates, mm.atomicnums,
                                               mr.atomicnums, mm.adjacency_matrix,
                                               mr.adjacency_matrix, minimize=False)))
    return best


def build(runs: Path, data: Path) -> int:
    from rdkit import Chem
    rec = {"source": "upstream DiffDock-L, unmodified inference.py, default_inference_args.yaml",
           "host": "pc CPU, venv-ref (fp32 torch, no TF32 path on CPU)",
           "recipe": {"inference_steps": 20, "actual_steps": 19, "samples_per_complex": 10,
                      "confidence": True},
           "seeds": list(SEEDS), "metric": "spyrmsd symmetry-corrected heavy-atom RMSD, "
           "no minimisation; crystal RMSD is the minimum over every conformer in <id>_ligands.sdf",
           "complexes": {}}
    for cid in COMPLEXES:
        a, b = (rank1(runs / f"{cid}_s{s}", cid) for s in SEEDS)
        d = data / cid
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a, d / f"upstream_seed{SEEDS[0]}_rank1.sdf")
        lig = next(Chem.SDMolSupplier(str(PB / cid / f"{cid}_ligand.sdf"), sanitize=True,
                                      removeHs=True))
        rec["complexes"][cid] = {
            "heavy_atoms": Chem.RemoveHs(lig).GetNumHeavyAtoms(),
            "upstream_rank1_crystal_A": round(crystal_rmsd(a, cid), 4),
            "upstream_seed_floor_A": round(symm_rmsd(a, b), 4),
            "pose": f"{cid}/upstream_seed{SEEDS[0]}_rank1.sdf",
        }
    (data / "reference.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec["complexes"], indent=2))
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dock")
    d.add_argument("--id", required=True)
    d.add_argument("--seed", type=int, required=True)
    d.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("--runs", required=True)
    b.add_argument("--data", required=True)
    a = p.parse_args()
    if a.cmd == "dock":
        return dock(a.id, a.seed, Path(a.out))
    return build(Path(a.runs), Path(a.data))


if __name__ == "__main__":
    sys.exit(main())
