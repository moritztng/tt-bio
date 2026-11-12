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

ONLY = [x for x in os.environ.get("EMUL_ARMS", "").split(",") if x]
FORMATS = {"fp32": torch.float32, "bf16": torch.bfloat16}


def _to(t, fmt):
    """t rounded to fmt: a torch dtype, or "tf32" (an 11-bit significand, the TT fp32 matmul operand width)."""
    if fmt == "tf32":
        m, e = torch.frexp(t)
        return torch.ldexp(torch.round(m * 2.0 ** 11) / 2.0 ** 11, e)
    return t.to(fmt).double()


def _rowscale(fmt):
    """Exact exp and sum, the reciprocal of the row sum stored at fmt: every row of probabilities is off by one
    common factor (1 + eps), which a value carrying absolute position turns into a shift proportional to it."""
    def f(x):
        e = torch.exp(x - x.amax(-1, keepdim=True))
        return e * _to(1.0 / e.sum(-1, keepdim=True), fmt)
    return f


def _probs(fmt):
    """Exact softmax, each probability stored at fmt (independent rounding, row sum ~1)."""
    return lambda x: _to(torch.softmax(x, -1), fmt)


# Everything float64 except the named softmax site, to say which part of the attention is radial.
SOFTMAX = {"rowscale_bf16": _rowscale(torch.bfloat16), "probs_bf16": _probs(torch.bfloat16),
           "rowscale_tf32": _rowscale("tf32"), "probs_tf32": _probs("tf32")}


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
        arms = [(n, dict(rnd=lambda t, fmt=fmt: t.to(fmt).double())) for n, fmt in FORMATS.items()]
        arms += [(n, dict(softmax=sm)) for n, sm in SOFTMAX.items()]
        arms += [(n + "+recentre", dict(softmax=sm, recentre=True)) for n, sm in SOFTMAX.items()]
        arms += [("bf16+recentre", dict(rnd=lambda t: t.to(torch.bfloat16).double(), recentre=True))]
        arms = [(n, kw) for n, kw in arms if not ONLY or n in ONLY]
        for name, kw in arms:
            out = dit(D, a, s, pz, ex, **kw)
            e = ((out - ref).norm(dim=1) / ref.norm(dim=1)).numpy()
            cells = [f"{lo}-{hi} {e[(rad >= lo) & (rad < hi)].mean():.2e}" if ((rad >= lo) & (rad < hi)).sum() >= 3
                     else f"{lo}-{hi} -" for lo, hi in zip(EDGES, EDGES[1:])]
            print(f"  {name} rel |da| by token radius: " + " | ".join(cells))


if __name__ == "__main__":
    d = sys.argv[1]
    steps = [int(x) for x in sys.argv[2:]] or sorted(int(p[4:-4]) for p in os.listdir(d) if p.startswith("step") and p.endswith(".npz"))
    main(d, steps)
