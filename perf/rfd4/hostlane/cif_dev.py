"""How far two runs of the same seeds land apart: per design, the CA RMSD (Kabsch, float64) and the sequence
identity of every chain the two CIFs share, matched by file name under each run's measure-s* directories.

    python cif_dev.py RUN_A RUN_B      # e.g. heads2/H0-128-1 heads2/H1-128-1

Prints one line a seed (median / max RMSD in A, mean identity) and a JSON summary last. Grade against the
0.60 A bar at 512 aa and the 1.84 A seed floor (state/rfd4/CHARTER.md).
"""
import json
import statistics
import sys
from pathlib import Path

import numpy as np
from biotite.structure.io import pdbx


def ca(path: Path):
    st = pdbx.get_structure(pdbx.CIFFile.read(str(path)), model=1)
    st = st[st.atom_name == "CA"]
    return st.coord.astype(np.float64), np.asarray(st.res_name)


def kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    p = p - p.mean(0)
    q = q - q.mean(0)
    u, _s, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    return float(np.sqrt(((p @ r - q) ** 2).sum(1).mean()))


def main(a: str, b: str) -> None:
    rows = {}
    for fa in sorted(Path(a).glob("*/measure-s*/*.cif")):
        fb = Path(b) / fa.relative_to(a)
        if not fb.exists():
            continue
        (pa, sa), (pb, sb) = ca(fa), ca(fb)
        if len(pa) != len(pb):
            rows.setdefault(fa.parent.name, []).append((float("nan"), 0.0))
            continue
        rows.setdefault(fa.parent.name, []).append((kabsch_rmsd(pa, pb), float((sa == sb).mean())))
    allr = []
    for seed, v in rows.items():
        r = [x for x, _ in v]
        allr += r
        print(f"{seed}: {len(v)} designs, CA RMSD median {statistics.median(r):.3f} max {max(r):.3f} A, "
              f"identity {statistics.mean(i for _, i in v):.3f}")
    if not allr:
        sys.exit("no paired CIFs")
    print(json.dumps({"designs": len(allr), "rmsd_median_a": round(statistics.median(allr), 3),
                      "rmsd_max_a": round(max(allr), 3), "bar_a": 0.60, "seed_floor_a": 1.84}))


if __name__ == "__main__":
    main(*sys.argv[1:3])
