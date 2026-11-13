"""Card-free check of the narrowed token DiT on the 7zj4 inputs diffprec's step_probe.py captured: float64 with the
branch compute rounded to bf16 and the residual stream kept at fp32, against exact float64, by token radius.

    python -I dit_narrow.py PROBE_OUT [STEP ...]        (reads dit_fixed.npz + step<k>.npz, as dit_emul.py)
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "diffprec"))
import dit_emul as E  # noqa: E402
from dit_ref import dit  # noqa: E402

bf = lambda t: t.to(torch.bfloat16).double()  # noqa: E731
f32 = lambda t: t.to(torch.float32).double()  # noqa: E731


def trunc7(t):
    """Keep 7 significant bits (hidden + 6), truncated: what a HiFi2 matmul reads of its in0 operand (srcB)."""
    i = t.to(torch.float32).view(torch.int32)
    return (i & ~((1 << 17) - 1)).view(torch.float32).double()


# The shipping BH normal DiT (fp32, dit_mm16 + dit_qkv16 + dit_sdpa32, recentred): linear weights, adaLN outputs,
# q/k/v and the gated products bf16; the `_sdpa32` probabilities bf16 (its exps CB); its output, the projections,
# the s path and the residual stream fp32. Each candidate narrows one more site of it.
SHIP = dict(rnd=f32, softmax=E.SOFTMAX["probs_bf16"], recentre=True,
            sites=dict(w=bf, act=bf, qkv=bf, mid=bf))
ARMS = {
    "ship": SHIP,
    "ship-recentre": {**SHIP, "recentre": False},
    "ship+o16": {**SHIP, "sites": {**SHIP["sites"], "o": bf}},
    "ship+out16": {**SHIP, "sites": {**SHIP["sites"], "out": bf}},
    "ship+s16": {**SHIP, "sites": {**SHIP["sites"], "s": bf}},
    "ship+res16": {**SHIP, "sites": {**SHIP["sites"], "res": bf}},
    # 7f3d1884a: the recentred `_sdpa32_fused` at HiFi2, Q and P read at 7 bits by the score and PV matmuls.
    "ship+hifi2": {**SHIP, "sites": {**SHIP["sites"], "q": trunc7, "p": trunc7}},
    "ship+hifi2-recentre": {**SHIP, "recentre": False, "sites": {**SHIP["sites"], "q": trunc7, "p": trunc7}},
    # The recentre as a rescale, o (2 - P1): no V read. Alone (float64 but the probabilities) and in the shipping DiT.
    "probs_bf16+recentre": dict(softmax=E.SOFTMAX["probs_bf16"], recentre=True),
    "probs_bf16+scale": dict(softmax=E.SOFTMAX["probs_bf16"], recentre="scale"),
    "ship~scale": {**SHIP, "recentre": "scale"},
    "ship+hifi2~scale": {**SHIP, "recentre": "scale", "sites": {**SHIP["sites"], "q": trunc7, "p": trunc7}},
    # The fp32 diffusion conditioning written bf16 (opendde-v2-wh1024pc): the stored pair (pair_z, the DiT's LN(pair_z),
    # each block's LN of it), the per-block pair bias (dit_mask16's format), or both.
    "ship+z16": {**SHIP, "sites": {**SHIP["sites"], "z": bf}},
    "ship+bias16": {**SHIP, "sites": {**SHIP["sites"], "bias": bf}},
    "ship+zb16": {**SHIP, "sites": {**SHIP["sites"], "z": bf, "bias": bf}},
    # The probe holds the conditioning's fp32 output, not its input, so bf16 storage inside the chain (LN, projection,
    # two transitions) is stood in for by relative noise at 4x bf16's unit roundoff on pair_z (`pz`), then zb16.
    "ship+zb16x4": {**SHIP, "sites": {**SHIP["sites"], "z": bf, "bias": bf},
                    "pz": lambda t: t * (1 + 2.0 ** -7 * torch.randn(t.shape, generator=torch.Generator().manual_seed(0),
                                                                    dtype=t.dtype))},
}


def main(d, steps):
    import types
    f = np.load(os.path.join(d, "dit_fixed.npz"))
    w = {k: torch.from_numpy(f[k]) for k in f.files if k.startswith("diffusion_transformer.")}
    nb = 1 + max(int(k.split(".")[2]) for k in w if ".blocks." in k)
    nh = w["diffusion_transformer.blocks.0.attention_pair_bias.linear_nobias_z.weight"].shape[0]
    D = types.SimpleNamespace(_w=w, DIT_BLOCKS=nb, DIT_N_HEADS=nh,
                              DIT_HEAD_DIM=w["diffusion_transformer.blocks.0.attention_pair_bias.attention.linear_q.weight"].shape[0] // nh)
    pz = torch.from_numpy(f["pair_z"]); ex = torch.from_numpy(f["extra"]) if f["extra"].size else None
    only = [x for x in os.environ.get("EMUL_ARMS", "").split(",") if x]
    for k in steps:
        z = np.load(os.path.join(d, f"step{k}.npz"))
        a, s = torch.from_numpy(z["a_in"]), torch.from_numpy(z["s_in"])
        ref = dit(D, a, s, pz, ex)
        rad = E.token_radius(z)[: ref.shape[0]]
        print(f"step{k} t_hat {float(z['t_hat']):.4f}", flush=True)
        for name, kw in ARMS.items():
            if only and name not in only:
                continue
            kw = dict(kw)
            p = kw.pop("pz", lambda t: t)(pz.double())
            e = ((dit(D, a, s, p, ex, **kw) - ref).norm(dim=1) / ref.norm(dim=1)).numpy()
            cells = [f"{lo}-{hi} {e[(rad >= lo) & (rad < hi)].mean():.2e}" if ((rad >= lo) & (rad < hi)).sum() >= 3
                     else f"{lo}-{hi} -" for lo, hi in zip(E.EDGES, E.EDGES[1:])]
            print(f"  {name} rel |da| by token radius: " + " | ".join(cells), flush=True)


if __name__ == "__main__":
    d = sys.argv[1]
    main(d, [int(x) for x in sys.argv[2:]] or [150, 180])
