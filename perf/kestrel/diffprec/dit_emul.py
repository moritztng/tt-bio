"""Card-free replay of the token DiT on inputs step_probe.py captured, in float64 with each stored tensor rounded to a
device format. Shows whether that format alone moves the DiT output by token radius, and that fp32 does not.

    python -I dit_emul.py PROBE_OUT [STEP ...]        (on the host holding PROBE_OUT; reads dit_fixed.npz + step<k>.npz)
"""
import os
import sys
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dit_ref import dit  # noqa: E402
from step_grade import EDGES  # noqa: E402

FORMATS = {"fp32": torch.float32, "bf16": torch.bfloat16}


def token_radius(z):
    keep, a2t = z["has_tok"].astype(bool), z["a2t"][z["has_tok"].astype(bool)]
    x = z["x_noisy"][keep]
    nt = int(a2t.max()) + 1
    cnt = np.maximum(np.bincount(a2t, minlength=nt), 1)
    cen = np.stack([np.bincount(a2t, x[:, i], nt) for i in range(3)], 1) / cnt[:, None]
    return np.linalg.norm(cen - x.mean(0), axis=1)


def main(d, steps):
    f = np.load(os.path.join(d, "dit_fixed.npz"))
    w = {k: torch.from_numpy(f[k]) for k in f.files if k.startswith("diffusion_transformer.")}
    nb = 1 + max(int(k.split(".")[2]) for k in w if ".blocks." in k)
    nh = w["diffusion_transformer.blocks.0.attention_pair_bias.linear_nobias_z.weight"].shape[0]
    D = types.SimpleNamespace(_w=w, DIT_BLOCKS=nb, DIT_N_HEADS=nh,
                              DIT_HEAD_DIM=w["diffusion_transformer.blocks.0.attention_pair_bias.attention.linear_q.weight"].shape[0] // nh)
    pz = torch.from_numpy(f["pair_z"]); ex = torch.from_numpy(f["extra"]) if f["extra"].size else None
    for k in steps:
        z = np.load(os.path.join(d, f"step{k}.npz"))
        a, s = torch.from_numpy(z["a_in"]), torch.from_numpy(z["s_in"])
        ref = dit(D, a, s, pz, ex)
        print(f"step{k} t_hat {float(z['t_hat']):.4f}  |a_out - captured f64| {float((ref - torch.from_numpy(z['a_out'])).abs().max()):.2e}")
        rad = token_radius(z)[: ref.shape[0]]
        for name, fmt in FORMATS.items():
            out = dit(D, a, s, pz, ex, rnd=lambda t: t.to(fmt).double())
            e = ((out - ref).norm(dim=1) / ref.norm(dim=1)).numpy()
            cells = [f"{lo}-{hi} {e[(rad >= lo) & (rad < hi)].mean():.2e}" if ((rad >= lo) & (rad < hi)).sum() >= 3
                     else f"{lo}-{hi} -" for lo, hi in zip(EDGES, EDGES[1:])]
            print(f"  {name} rel |da| by token radius: " + " | ".join(cells))


if __name__ == "__main__":
    d = sys.argv[1]
    steps = [int(x) for x in sys.argv[2:]] or sorted(int(p[4:-4]) for p in os.listdir(d) if p.startswith("step") and p.endswith(".npz"))
    main(d, steps)
