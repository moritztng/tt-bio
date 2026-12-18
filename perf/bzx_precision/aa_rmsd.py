"""Same-seed top-pose deviation, test arm vs base arm: CA RMSD and all-heavy-atom RMSD after a whole-complex Kabsch
fit on that atom set, over the reference-resolved residues of both chains (grade.py's convention; all residues for
inputs without truth). Merges all chip subdirs (c0, c2, c2_rest, ...) under each arm.
Usage: aa_rmsd.py RUN BASE TEST[,TEST...] [--data ~/spd-data]"""
import sys, statistics as st
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "spd"))
from grade import SET, chains, ref_keys, rmsd  # noqa: E402
import numpy as np

data = Path("~/spd-data").expanduser()

def coords(cif, keys):
    p = chains(cif); ca, aa = [], []
    for i in range(2):
        for k in sorted(keys[i] if keys else p[i]):
            r = p[i][k]; ca.append(r["CA"][0].pos.tolist())
            aa += [((i, k, a.name), a.pos.tolist()) for a in r]
    return np.array(ca), dict(aa)

def index_arm(arm_dir):
    out = {}
    for cdir in sorted([*arm_dir.glob("c*"), *arm_dir.glob("k*")]):
        if not cdir.is_dir(): continue
        for sd in sorted(cdir.glob("struct_*")):
            inp, seed = sd.name[len("struct_"):].rsplit("_s", 1)
            cif = next(sd.rglob(f"{inp}.cif"), None)
            if cif is not None:
                out[(inp, seed)] = cif
    return out

run, base, tests = Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(",")
bmap = index_arm(run / base)
for t in tests:
    tmap = index_arm(run / t)
    rows = []
    for (inp, seed), bt in sorted(bmap.items()):
        tt = tmap.get((inp, seed))
        if not tt: continue
        keys = ref_keys(data / "ref" / f"{inp}.cif", inp) if inp in SET else None
        (ca1, a1), (ca2, a2) = coords(tt, keys), coords(bt, keys)
        ks = sorted(set(a1) & set(a2))
        rows.append((inp, rmsd(ca1, ca2), rmsd(np.array([a1[k] for k in ks]), np.array([a2[k] for k in ks]))))
    for grp, sel in (("truth set", lambda i: i in SET), ("no-truth control", lambda i: i not in SET)):
        r = [x for x in rows if sel(x[0])]
        if r:
            print(f"{t} vs {base} [{grp}] n={len(r)}: CA RMSD median {st.median(x[1] for x in r):.3f} A, "
                  f"all-atom median {st.median(x[2] for x in r):.3f} A (max {max(x[2] for x in r):.2f} A)")
