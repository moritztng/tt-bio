"""How much bond-length error a k-bit significand on the scaled coordinates r = x / sigma puts into a structure.

The diffusion denoiser reads absolute positions. If any op on the way stores r with a k-bit significand, two bonded
atoms at distance R from the centroid are each moved by up to sigma * R/sigma * 2^-k, so the error the network sees
grows linearly with R. This is the float64 reference for that mechanism: round r, measure the bond lengths, bin by
radius. Nothing else is modelled.

    python -I quant_model.py MODEL.cif [MODEL.cif ...]   # O3'-P / C-N rms per radius bin, per significand width
    python -I quant_model.py --measured MODEL.cif [...]   # the models' own error against 1.607 / 1.329 A
"""
import sys

import numpy as np

SIGMA = 16.0          # sqrt(sigma_data^2 + t^2) at the last steps, sigma_data = 16
EDGES = (0, 10, 20, 30, 40, 60, 80, 120)
WIDTHS = (("bf16", 8), ("tf32", 11), ("fp32", 24))


def round_sig(v, bits):
    """`v` (float64) rounded to nearest with a `bits`-wide significand (implicit bit included)."""
    m, e = np.frexp(v)                      # v = m * 2^e, |m| in [0.5, 1)
    return np.ldexp(np.round(m * 2.0 ** bits) / 2.0 ** bits, e)


def bond_error(a, b, bits, centre, sigma=SIGMA):
    """(midpoint radius, length error in A) of bonds a[i]-b[i] when positions go through a `bits` significand."""
    q = lambda x: round_sig((x - centre) / sigma, bits) * sigma + centre  # noqa: E731
    d0 = np.linalg.norm(a - b, axis=1)
    d1 = np.linalg.norm(q(a) - q(b), axis=1)
    return np.linalg.norm((a + b) / 2 - centre, axis=1), d1 - d0


def binned_rms(radius, err, edges=EDGES, min_n=20):
    out = {}
    for lo, hi in zip(edges, edges[1:]):
        m = (radius >= lo) & (radius < hi)
        if m.sum() >= min_n:
            out[f"{lo}-{hi}"] = float(np.sqrt((err[m] ** 2).mean()))
    return out


def cif_bonds(path):
    """Inter-residue O3'-P and C-N atom pairs of a model, their ideal lengths and the model centroid (bond_radial.py's
    selection)."""
    import gemmi
    st = gemmi.read_structure(path)
    xyz = np.array([a.pos.tolist() for ch in st[0] for r in ch for a in r])
    A, B, L = [], [], []
    for ch in st[0]:
        res = list(ch)
        for r, nxt in zip(res, res[1:]):
            for k, k2, ideal in (("O3'", "P", 1.607), ("C", "N", 1.329)):
                if r.find_atom(k, "*") and nxt.find_atom(k2, "*"):
                    A.append(r.find_atom(k, "*").pos.tolist()); B.append(nxt.find_atom(k2, "*").pos.tolist())
                    L.append(ideal)
    return np.array(A), np.array(B), np.array(L), xyz.mean(0)


if __name__ == "__main__":
    measured = sys.argv[1] == "--measured"
    paths = sys.argv[1 + measured:]
    A, B, L, C = map(np.concatenate, zip(*[(a, b, l, np.repeat(c[None], len(a), 0))
                                            for a, b, l, c in map(cif_bonds, paths)]))
    if measured:
        d = np.linalg.norm(A - B, axis=1)
        rms = binned_rms(np.linalg.norm((A + B) / 2 - C, axis=1), d - L)
        print(f"measured {len(paths)} files", " | ".join(f"{k} A rms {v:.4f}" for k, v in rms.items()))
        sys.exit(0)
    for name, bits in WIDTHS:
        r, e = bond_error(A, B, bits, C)
        print(name, " | ".join(f"{k} A rms {v:.4f}" for k, v in binned_rms(r, e).items()))
