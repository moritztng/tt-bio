"""Which projection path is CORRECT: the pair tensor's 4D form or its flattened form?

`bench_shape.py` found the flat form 2.4-3.8x faster, and also found the two results differ by far more
than bf16 rounding (max|d| 7.6 where the output's own scale is ~0.9). Two approximations disagreeing says
nothing about which is right, so this scores both against a float64 reference computed on the host.

If the flat path is the accurate one the 4D path is a live accuracy bug in the model; if the flat path is
the wrong one the speed finding is void. Either way nothing is claimed until this runs.

Run pinned on one Blackhole chip (TT_VISIBLE_DEVICES / TT_BIO_LEASE_CARDS).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch

import tt_bio.tenstorrent as T  # noqa: E402
import ttnn  # noqa: E402


def err(got: torch.Tensor, ref: torch.Tensor) -> dict:
    g, r = got.to(torch.float64), ref.to(torch.float64)
    d = (g - r).abs()
    return {"rel_rms": float((g - r).pow(2).mean().sqrt() / (r.pow(2).mean().sqrt() + 1e-12)),
            "max_abs": float(d.max()), "mean_abs": float(d.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--s", type=int, default=512)
    a = ap.parse_args()

    dev = T.get_device()
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
        fp32_dest_acc_en=False, packer_l1_acc=True)
    S = a.s
    rows = []
    torch.manual_seed(0)

    # A small size first, where a float64 reference is cheap and a layout error is unmissable.
    for s, c_z, N in ((64, 320, 256), (S, 320, 256), (S, 448, 256)):
        z_h = torch.randn(1, s, s, c_z, dtype=torch.bfloat16)
        w_h = torch.randn(c_z, N, dtype=torch.bfloat16) * 0.05
        ref = (z_h.to(torch.float64).reshape(-1, c_z) @ w_h.to(torch.float64))

        z = ttnn.from_torch(z_h, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        w = ttnn.from_torch(w_h, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        o4 = ttnn.linear(z, w, compute_kernel_config=ckc)
        zf = ttnn.reshape(z, (1, s * s, c_z))
        of = ttnn.linear(zf, w, compute_kernel_config=ckc)

        t4 = ttnn.to_torch(o4).reshape(-1, N)
        tf = ttnn.to_torch(of).reshape(-1, N)
        r = {"s": s, "c_z": c_z, "N": N, "fourd_vs_f64": err(t4, ref), "flat_vs_f64": err(tf, ref),
             "flat_vs_fourd": err(tf, t4)}
        rows.append(r)
        print(f"  s={s:4d} c_z={c_z} N={N}: 4D rel_rms={r['fourd_vs_f64']['rel_rms']:.3e} "
              f"max={r['fourd_vs_f64']['max_abs']:.4g} | flat rel_rms={r['flat_vs_f64']['rel_rms']:.3e} "
              f"max={r['flat_vs_f64']['max_abs']:.4g}", flush=True)
        for t in (o4, of, z, w):
            ttnn.deallocate(t)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"rows": rows}, indent=1))
    print(f"WROTE {a.out}", flush=True)


if __name__ == "__main__":
    main()
