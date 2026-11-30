"""Compute Kabsch CA RMSD (Angstrom) between base and lever stream-fold ABBA outputs, plus seed floor."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np


def ca_coords(cif: Path) -> np.ndarray:
    pts = []
    cols: list[str] = []
    in_atom = False
    for raw in cif.read_text().splitlines():
        s = raw.strip()
        if s.startswith("_atom_site."):
            in_atom = True
            cols.append(s.split(".", 1)[1])
            continue
        if in_atom and (s.startswith("ATOM ") or s.startswith("HETATM ")):
            toks = s.split()
            if len(toks) < len(cols):
                continue
            atom_idx = cols.index("label_atom_id") if "label_atom_id" in cols else cols.index("auth_atom_id")
            if toks[atom_idx].strip('"') != "CA":
                continue
            x = float(toks[cols.index("Cartn_x")])
            y = float(toks[cols.index("Cartn_y")])
            z = float(toks[cols.index("Cartn_z")])
            pts.append((x, y, z))
        elif in_atom and s.startswith("#"):
            in_atom = False
    return np.asarray(pts, dtype=np.float64)


def kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean(0)
    b = b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    u[:, -1] *= d
    r = u @ vt
    return float(np.sqrt(((a @ r - b) ** 2).sum(-1).mean()))


def cifs_by_seed(arm_dir: Path) -> dict[int, list[Path]]:
    out: dict[int, list[Path]] = {}
    for d in sorted(arm_dir.glob("chip*/r*-s*")):
        seed = int(d.name.split("-s", 1)[1])
        cifs = sorted(d.glob("*.cif"))
        if cifs:
            out[seed] = cifs
    return out


def main() -> None:
    fab = Path(sys.argv[1])
    a1 = cifs_by_seed(fab / "a1-base")
    a2 = cifs_by_seed(fab / "a2-on")
    a3 = cifs_by_seed(fab / "a3-on")
    a4 = cifs_by_seed(fab / "a4-base")
    diffs = []
    for seed in sorted(set(a1) & set(a2)):
        for p1, p2 in zip(a1[seed], a2[seed]):
            diffs.append(kabsch_rmsd(ca_coords(p1), ca_coords(p2)))
    base_aa = []
    for seed in sorted(set(a1) & set(a4)):
        for p1, p4 in zip(a1[seed], a4[seed]):
            base_aa.append(kabsch_rmsd(ca_coords(p1), ca_coords(p4)))
    on_aa = []
    for seed in sorted(set(a2) & set(a3)):
        for p2, p3 in zip(a2[seed], a3[seed]):
            on_aa.append(kabsch_rmsd(ca_coords(p2), ca_coords(p3)))
    seeds = sorted(a1)
    seed_floor = []
    if len(seeds) >= 2:
        for p1, p2 in zip(a1[seeds[0]], a1[seeds[1]]):
            seed_floor.append(kabsch_rmsd(ca_coords(p1), ca_coords(p2)))
    res = {
        "n_pairs": len(diffs),
        "ca_rmsd_median_A": round(float(np.median(diffs)), 4) if diffs else None,
        "ca_rmsd_max_A": round(float(np.max(diffs)), 4) if diffs else None,
        "base_aa_max_A": round(float(np.max(base_aa)), 6) if base_aa else None,
        "on_aa_max_A": round(float(np.max(on_aa)), 6) if on_aa else None,
        "seed_floor_median_A": round(float(np.median(seed_floor)), 4) if seed_floor else None,
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
