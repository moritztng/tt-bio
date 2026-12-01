"""Grade step_probe.py output: device-DiT minus float64-DiT denoised coordinates, split into the rigid per-token
mean and the intra-token rest, rms in A by token radius.

    python -I step_grade.py PROBE_OUT
"""
import glob
import os
import sys

import numpy as np

EDGES = (0, 10, 20, 30, 40, 60, 80, 120)


def split(diff, a2t, keep):
    a2t, diff = a2t[keep], diff[keep]
    nt = a2t.max() + 1
    cnt = np.bincount(a2t, minlength=nt)
    mean = np.stack([np.bincount(a2t, diff[:, i], nt) for i in range(3)], 1) / np.maximum(cnt, 1)[:, None]
    return mean, diff - mean[a2t], cnt


def binned(radius, v):
    out = []
    for lo, hi in zip(EDGES, EDGES[1:]):
        m = (radius >= lo) & (radius < hi)
        out.append(f"{lo}-{hi} {np.sqrt((v[m] ** 2).sum(1).mean()):.4f}" if m.sum() >= 5 else f"{lo}-{hi} -")
    return " | ".join(out)


def main(d):
    for p in sorted(glob.glob(os.path.join(d, "step*.npz")), key=lambda p: int(p.split("step")[-1][:-4])):
        z = np.load(p)
        keep, a2t = z["has_tok"].astype(bool), z["a2t"]
        x = z["x_noisy"][keep]
        rigid, rest, cnt = split(z["dev"] - z["ref"], a2t, keep)
        cen = np.stack([np.bincount(a2t[keep], x[:, i], len(cnt)) for i in range(3)], 1) / np.maximum(cnt, 1)[:, None]
        rad_tok = np.linalg.norm(cen - x.mean(0), axis=1)
        live = cnt > 0
        print(f"{os.path.basename(p)} t_hat {float(z['t_hat']):.4f}")
        print("  rigid (per token)", binned(rad_tok[live], rigid[live]))
        print("  rest  (per atom) ", binned(rad_tok[a2t[keep]], rest))


if __name__ == "__main__":
    main(sys.argv[1])
