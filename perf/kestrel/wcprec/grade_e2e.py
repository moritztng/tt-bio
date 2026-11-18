"""Grade e2e_emu.py outputs: per-sample Kabsch RMSD (all atoms) of each arm vs the fp32 fold of the same seed, beside
the fp32 seed-to-seed floor (fp32 s0 vs fp32 s1, sample i vs sample i). CONFIDENTIAL.

    venv/bin/python -I grade_e2e.py out/e2e [--json out/e2e/grade.json]
"""
import json
import sys
from pathlib import Path

import torch


def kabsch_rmsd(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    u, s, vt = torch.linalg.svd(a.T @ b)
    d = torch.sign(torch.linalg.det(u @ vt))
    u[:, -1] *= d
    r = u @ vt
    return float(((a @ r - b) ** 2).sum(-1).mean().sqrt())


def coords(p):
    x = torch.load(p, weights_only=False)["pred"]["coordinate"].double()
    return x.reshape(-1, x.shape[-2], 3)


def main():
    d = Path(sys.argv[1])
    ref = {int(p.stem.rsplit("_s", 1)[1]): coords(p) for p in d.glob("fp32_s*.pt")}
    out = {}
    if 0 in ref and 1 in ref:
        out["seed_floor"] = [kabsch_rmsd(a, b) for a, b in zip(ref[0], ref[1])]
    for p in sorted(d.glob("*_s*.pt")):
        name, seed = p.stem.rsplit("_s", 1)
        if name == "fp32" or int(seed) not in ref:
            continue
        out[p.stem] = [kabsch_rmsd(a, b) for a, b in zip(coords(p), ref[int(seed)])]
    for k, v in out.items():
        print(f"{k:12s} median {sorted(v)[len(v) // 2]:.3f} A  max {max(v):.3f}  " + " ".join(f"{x:.3f}" for x in v))
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
