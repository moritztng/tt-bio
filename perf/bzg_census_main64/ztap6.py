#!/usr/bin/env python3
"""Does the one-pass path need a prior `LN1P=0` launch to be correct?

`ztap5` ran seven post-unwind arms and all seven were right - but its FIRST launch was `LN1P=0`.
`ztap4`'s first post-unwind launch was `LN1P=2` and it was wrong, as is the fold's own first call
(`LN1P=2`, the shipped default). This tests that order directly, with no model and no fold: a random
`z` of the production shape, one float64 reference, and a launch sequence that puts `LN1P=2` first.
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
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--chan", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=512)
    args = ap.parse_args()

    rows_path = Path(args.out).with_suffix(".rows.jsonl")
    rows_path.write_text("")

    def emit(d):
        with open(rows_path, "a") as fh:
            fh.write(json.dumps(d) + "\n")
        print(json.dumps(d), flush=True)

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo))
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    import tt_bio.tenstorrent as T
    from tt_bio import pair_trans_pb as PTPB

    PTPB.TRACE_CFG = 1
    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    S, C, H = args.seq, args.chan, args.hidden

    torch.manual_seed(0)
    z = (torch.randn(1, S, S, C) * 7.0).to(torch.bfloat16).float()   # std ~7, like the real z
    w1 = (torch.randn(C, H) / C ** 0.5).to(torch.bfloat16).float()
    w2 = (torch.randn(C, H) / C ** 0.5).to(torch.bfloat16).float()
    w3 = (torch.randn(H, C) / H ** 0.5).to(torch.bfloat16).float()
    gz = torch.randn(C).to(torch.bfloat16).float()
    bz = (torch.randn(C) * 0.1).to(torch.bfloat16).float()

    z64 = z.double()
    ref = torch.empty_like(z64)
    for i in range(0, S, 64):
        zc = z64[:, i:i + 64]
        mu = zc.mean(-1, keepdim=True)
        var = ((zc - mu) ** 2).mean(-1, keepdim=True)
        zn = (zc - mu) * torch.rsqrt(var + 1e-5) * gz.double() + bz.double()
        h1, h2 = zn @ w1.double(), zn @ w2.double()
        ref[:, i:i + 64] = ((h1 * torch.sigmoid(h1)) * h2) @ w3.double() + zc

    up = lambda t: ttnn.from_torch(t.contiguous().to(torch.bfloat16), dtype=ttnn.bfloat16,
                                   layout=ttnn.TILE_LAYOUT, device=dev,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w12_d, w3_d = PTPB.weights(w1, w2, w3, dev, dtype=ttnn.bfloat16, half_w1=bool(PTPB.W1_HALF))
    gz_d, bz_d = up(gz.reshape(1, 1, 1, C)), up(bz.reshape(1, 1, 1, C))

    def arm(label, ln1p):
        keep = PTPB.LN1P
        PTPB.LN1P = ln1p
        z_d = up(z)
        o = PTPB.pair_trans_pb(z_d, w12_d, w3_d, gz_d, bz_d, grid,
                               fidelity=ttnn.MathFidelity.HiFi2, resid=True, pb=None)
        cfg = dict(PTPB.LAST)
        PTPB.LN1P = keep
        if o is None:
            emit(dict(arm=label, ln1p=ln1p, declined=True))
            return
        got = ttnn.to_torch(o[0] if isinstance(o, tuple) else o).double()
        d = got - ref
        emit(dict(arm=label, ln1p=ln1p, absmax=float(got.abs().max()),
                  rel64=float(d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt().clamp_min(1e-12)),
                  built=cfg.get("built"), serial=cfg.get("serial"), lcf=cfg.get("lcf")))
        ttnn.deallocate(z_d)

    emit(dict(ref_absmax=float(ref.abs().max()), shape=[1, S, S, C], hidden=H))
    arm("1 LN1P=2 FIRST launch in the process", 2)
    arm("2 LN1P=2 again", 2)
    arm("3 LN1P=0", 0)
    arm("4 LN1P=2 after an LN1P=0 launch", 2)
    arm("5 LN1P=3", 3)
    arm("6 LN1P=2 again", 2)
    Path(args.out).write_text(json.dumps({"done": True}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
