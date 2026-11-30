"""Build the committed upstream reference the `diffdock-` release-gate leg is graded against.

Run ONCE, on a host with the upstream DiffDock-L checkout and its CPU venv (pc:
`~/scratch/dfd/upstream`, `~/scratch/dfd/venv-ref`). It docks each gate complex with upstream's
unmodified `inference.py` at the default recipe, at two seeds, and writes

    tests/data/diffdock_gate/<id>/upstream_seed<NN>/rank*.sdf  the reference pose ensembles
    tests/data/diffdock_gate/reference.json                    crystal RMSDs + the ensemble floor

The gate leg never runs upstream: a CPU dock is ~20 minutes a complex. It docks on the card and
compares its 10-pose ensemble with the committed ensembles, against the floor in the same file:
how far one upstream seed's ensemble sits from the other seeds'. The two sides share no RNG, so
poses do not pair at a seed and a rank-1-vs-rank-1 reading grades the sampler's own spread -
measured, 2.69 and 5.55 A on the card against a 0.13-0.18 A paired reading. The ensemble covers
that spread and the floor is calibrated on four upstream seeds.

    dock:  python3 gate_reference.py dock --id 7BJJ_TVW --seed 42 --out <dir>
    build: python3 gate_reference.py build --runs <dir> --data tests/data/diffdock_gate
"""

from __future__ import annotations

import argparse
import json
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
COMPLEXES = ("7BJJ_TVW", "7NB4_U6Q")   # 10 and 31 heavy atoms; 0 and 7 rotatable bonds
SEEDS = (42, 43, 44, 45)

#: A complex is only usable in the gate if upstream's seeds land in the same pocket. When they do,
#: the ensembles sit a few Angstrom apart; when they do not, the floor is tens of Angstrom and
#: `vs_upstream_A <= ensemble_floor_A` passes whatever the device does, so that complex detects
#: nothing. `build` refuses such a complex rather than committing a vacuous bar.
MAX_FLOOR_A = 5.0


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


def rmsd(pose: Path, refs: Path) -> float:
    """The leg's own grader (`tt_bio.diffdock.evaluate`), so the floor and the reading it is
    compared with come from one function: symmetry-corrected heavy-atom RMSD, no minimisation,
    minimum over every molecule in `refs` (upstream's evaluator does that for the crystal
    copies in <id>_ligands.sdf, datasets/pdbbind.py:392-402)."""
    from rdkit import Chem
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tt_bio.diffdock.evaluate import best_symmetry_rmsd

    def mols(p: Path):
        return [m for m in Chem.SDMolSupplier(str(p), sanitize=True, removeHs=True) if m is not None]

    value, naive = best_symmetry_rmsd(mols(refs), mols(pose)[0])
    if naive:
        raise SystemExit(f"spyrmsd fell back to the naive RMSD on {pose} vs {refs}")
    return value


def ensemble(run: Path, cid: str) -> list[Path]:
    """The 10 ranked poses one upstream run wrote, in rank order."""
    poses = sorted((run / cid).glob("rank*_confidence*.sdf"),
                   key=lambda p: int(p.name.split("_")[0][4:]))
    if not poses:
        raise SystemExit(f"{cid}: no poses under {run / cid}")
    return poses


def set_distance(a: list[Path], b: list[Path]) -> float:
    """`release_gate.py::_diffdock_gate_set_distance` on two directories of poses: the larger of
    the two one-way mean nearest-neighbour distances. One function would be better than two, but
    this script runs in the upstream venv, which does not import tt_bio's gate module."""
    import numpy as np
    m = np.asarray([[rmsd(x, y) for y in b] for x in a])
    return float(max(m.min(axis=1).mean(), m.min(axis=0).mean()))


def build(runs: Path, data: Path) -> int:
    import numpy as np
    from rdkit import Chem
    rec = {"source": "upstream DiffDock-L, unmodified inference.py, default_inference_args.yaml",
           "host": "pc CPU, venv-ref (fp32 torch, no TF32 path on CPU)",
           "recipe": {"inference_steps": 20, "actual_steps": 19, "samples_per_complex": 10,
                      "confidence": True},
           "seeds": list(SEEDS), "metric": "spyrmsd symmetry-corrected heavy-atom RMSD, "
           "no minimisation; the ensemble statistic is the larger of the two one-way mean "
           "nearest-neighbour distances between two 10-pose sets; crystal RMSD is the minimum "
           "over every conformer in <id>_ligands.sdf",
           "complexes": {}}
    for cid in COMPLEXES:
        ens = {s: ensemble(runs / f"{cid}_s{s}", cid) for s in SEEDS}
        # Read each seed the way the device is read: its distance to the other seeds, taking the
        # median. The floor is the worst seed, so a device ensemble passes exactly when it is no
        # stranger to upstream than upstream's own worst seed is.
        per_seed = {s: float(np.median([set_distance(ens[s], ens[o]) for o in SEEDS if o != s]))
                    for s in SEEDS}
        floor = round(max(per_seed.values()), 4)
        if floor > MAX_FLOOR_A:
            raise SystemExit(f"{cid}: upstream ensemble floor {floor} A > {MAX_FLOOR_A} A, the "
                             "seeds found different pockets. Its bar would pass anything; pick "
                             "another complex instead of committing it.")
        d = data / cid
        d.mkdir(parents=True, exist_ok=True)
        for s in SEEDS:
            sd = d / f"upstream_seed{s}"
            shutil.rmtree(sd, ignore_errors=True)
            sd.mkdir()
            for pose in ens[s]:
                shutil.copyfile(pose, sd / pose.name)
        lig = next(Chem.SDMolSupplier(str(PB / cid / f"{cid}_ligand.sdf"), sanitize=True,
                                      removeHs=True))
        rec["complexes"][cid] = {
            "heavy_atoms": Chem.RemoveHs(lig).GetNumHeavyAtoms(),
            "n_poses": len(ens[SEEDS[0]]),
            "upstream_rank1_crystal_A": round(rmsd(rank1(runs / f"{cid}_s{SEEDS[0]}", cid),
                                                   PB / cid / f"{cid}_ligands.sdf"), 4),
            "ensemble_floor_A": floor,
            "per_seed_A": {str(s): round(v, 4) for s, v in per_seed.items()},
            "poses": {str(s): f"{cid}/upstream_seed{s}" for s in SEEDS},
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
