#!/usr/bin/env python3
"""Replay a REAL empty-MSA `z` through pair_trans_pb at every LN1P mode and score it against float64.

The fold-level arms cost 9 minutes and answer one bit each. This captures the actual tensor a
PairformerLayer hands the kernel on the no-MSA cfcb_512 fixture, reports its |mu|/std (the statistic
whose real-MSA maximum, 0.594, is the regime the kernel's parity was measured in), and then runs the
same tensor through LN1P 0/1/2/3 with fp32 and bf16 intermediates, each against a float64 reference.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--call", type=int, default=8, help="which pair_trans_pb call to capture")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo / "perf" / "bzg_census_main64"))
    import diag_nomsa

    run = diag_nomsa._setup(repo, 1, "ztap")
    import torch
    import ttnn
    import tt_bio.tenstorrent as T
    from tt_bio import pair_trans_pb as PTPB

    grab: dict = {}
    orig = T.Transition.pair_trans_pb

    def tap(self, x, pb=None, add_to_input=True, pb_l1=True):
        if pb is not None and "x" not in grab and tap.n >= args.call:
            grab["x"] = ttnn.to_torch(x).clone()
            grab["w1"] = self.weights["fc1.weight"].t().clone()
            grab["w2"] = self.weights["fc2.weight"].t().clone()
            grab["w3"] = self.weights["fc3.weight"].t().clone()
            grab["gz"] = ttnn.to_torch(self.norm_weight).clone()
            grab["bz"] = ttnn.to_torch(self.norm_bias).clone()
            grab["resid"] = bool(add_to_input)
        tap.n += 1
        return orig(self, x, pb=pb, add_to_input=add_to_input, pb_l1=pb_l1)

    tap.n = 0
    T.Transition.pair_trans_pb = tap
    run([0])
    T.Transition.pair_trans_pb = orig
    if "x" not in grab:
        raise SystemExit("no pair_trans_pb call captured")

    z = grab["x"].float()
    z64 = z.double()
    mu = z64.mean(dim=-1)
    sd = z64.std(dim=-1, unbiased=False)
    ratio = (mu.abs() / sd.clamp_min(1e-30)).flatten()
    q = torch.tensor([0.5, 0.9, 0.99, 1.0], dtype=torch.float64)
    stats = dict(
        shape=list(z.shape),
        mu_over_std_median=float(ratio.median()),
        mu_over_std_quantiles={f"q{float(p):.2f}": float(ratio.double().quantile(p)) for p in q},
        mu_over_std_max=float(ratio.max()),
        std_min=float(sd.min()), std_median=float(sd.median()), std_max=float(sd.max()),
        z_absmax=float(z64.abs().max()),
    )

    # float64 reference for LN + SwiGLU + residual (same expression as smoke_ptpb_hw.ref_fp64)
    w1, w2, w3 = grab["w1"].double(), grab["w2"].double(), grab["w3"].double()
    gz, bz = grab["gz"].double().flatten(), grab["bz"].double().flatten()
    m = z64.mean(dim=-1, keepdim=True)
    v = ((z64 - m) ** 2).mean(dim=-1, keepdim=True)
    zn = (z64 - m) * torch.rsqrt(v + 1e-5) * gz + bz
    h1, h2 = zn @ w1, zn @ w2
    ref = ((h1 * torch.sigmoid(h1)) * h2) @ w3
    if grab["resid"]:
        ref = ref + z64

    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    w12_d, w3_d = PTPB.weights(grab["w1"], grab["w2"], grab["w3"], dev,
                               dtype=ttnn.bfloat16, half_w1=bool(PTPB.W1_HALF))
    C = int(z.shape[-1])
    up = lambda t: ttnn.from_torch(t.contiguous().to(torch.bfloat16), dtype=ttnn.bfloat16,
                                   layout=ttnn.TILE_LAYOUT, device=dev,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)
    gz_d, bz_d = up(grab["gz"].reshape(1, 1, 1, C)), up(grab["bz"].reshape(1, 1, 1, C))

    def rel_rms(got):
        d = got.double() - ref
        return float(d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt().clamp_min(1e-12))

    keep = (PTPB.LN1P, PTPB.SQ_BF16, PTPB.ALL_BF16)
    rows = []
    for ln1p in (0, 1, 2, 3):
        for sq, allb in ((1, 1), (0, 0)):
            PTPB.LN1P, PTPB.SQ_BF16, PTPB.ALL_BF16 = ln1p, sq, allb
            z_d = up(z)
            try:
                out = PTPB.pair_trans_pb(z_d, w12_d, w3_d, gz_d, bz_d, grid,
                                         fidelity=ttnn.MathFidelity.HiFi2,
                                         resid=grab["resid"], pb=None)
                got = ttnn.to_torch(out if not isinstance(out, tuple) else out[0])
                rows.append(dict(ln1p=ln1p, sq_bf16=sq, all_bf16=allb, rel64=rel_rms(got)))
            except Exception as exc:                       # a mode the shape declines
                rows.append(dict(ln1p=ln1p, sq_bf16=sq, all_bf16=allb, error=str(exc)[:200]))
            print(json.dumps(rows[-1]), flush=True)
    PTPB.LN1P, PTPB.SQ_BF16, PTPB.ALL_BF16 = keep

    res = dict(stats=stats, rows=rows, call=args.call, resid=grab["resid"])
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
