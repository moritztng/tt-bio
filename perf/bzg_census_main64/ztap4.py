#!/usr/bin/env python3
"""Same call, same arguments, opposite answers: inside the fold `pair_trans_pb` turns |z| 74 into
7.6e6, and after the fold unwinds the identical call is accurate. This dumps the kernel's own derived
configuration (`pair_trans_pb.LAST`, behind `TRACE_CFG`) at four points in ONE process:

  F1  in the tap, resid=True  (in place: z_out is z)   F2  in the tap, resid=False (out of place)
  P1  after the unwind, resid=True                     P2  after the unwind, resid=False

F2 right with F1 wrong means the in-place write races its own read. F1/P1 differing with an identical
key means the configuration is not what differs and the addresses are.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


class _Stop(Exception):
    pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows_path = Path(args.out).with_suffix(".rows.jsonl")
    rows_path.write_text("")

    def emit(d):
        with open(rows_path, "a") as fh:
            fh.write(json.dumps(d) + "\n")
        print(json.dumps(d), flush=True)

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo / "perf" / "bzg_census_main64"))
    import diag_nomsa

    run = diag_nomsa._setup(repo, 1, "ztap4")
    import torch
    import ttnn
    import tt_bio.tenstorrent as T
    from tt_bio import pair_trans_pb as PTPB

    PTPB.TRACE_CFG = 1
    held: dict = {}
    res: dict = {"arms": []}

    def stats(t):
        f = torch.isfinite(t)
        v = t[f].abs()
        return dict(nonfinite=int((~f).sum()),
                    absmax=float(v.max()) if v.numel() else float("nan"))

    orig = T.Transition.pair_trans_pb

    def tap(self, x, pb=None, add_to_input=True, pb_l1=True):
        x_t = ttnn.to_torch(x).float()
        out = orig(self, x, pb=pb, add_to_input=add_to_input, pb_l1=pb_l1)
        if out is None:
            return out
        cfg = dict(PTPB.LAST)
        o = out[0] if isinstance(out, tuple) else out
        emit(dict(arm="in-fold call 0", resid=bool(add_to_input), pb=pb is not None,
                  out=stats(ttnn.to_torch(o).float()), cfg=cfg))
        held.update(x=x_t, mod=self, resid=bool(add_to_input))

        # The same two arms, run INSIDE the fold, before anything unwinds. |out| alone separates
        # the blow-up (7.6e6) from the right answer (~135), so these skip the float64 reference.
        dev = T.get_device()
        grid = tuple(T.COMPUTE_GRID_MAIN)
        w12_d, w3_d = PTPB.weights(self.weights["fc1.weight"].t(), self.weights["fc2.weight"].t(),
                                   self.weights["fc3.weight"].t(), dev,
                                   dtype=ttnn.bfloat16, half_w1=bool(PTPB.W1_HALF))
        for label, resid in (("F1 in the tap, resid=True", True),
                             ("F2 in the tap, resid=False", False)):
            z2 = ttnn.from_torch(x_t.contiguous().to(torch.bfloat16), dtype=ttnn.bfloat16,
                                 layout=ttnn.TILE_LAYOUT, device=dev,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG)
            o2 = PTPB.pair_trans_pb(z2, w12_d, w3_d, self.norm_weight, self.norm_bias, grid,
                                    fidelity=ttnn.MathFidelity.HiFi2, resid=resid, pb=None)
            cfg2 = dict(PTPB.LAST)
            t2 = o2[0] if isinstance(o2, tuple) else o2
            emit(dict(arm=label, resid=resid, out=stats(ttnn.to_torch(t2).float()), cfg=cfg2))
            if not resid:
                ttnn.deallocate(t2)
            ttnn.deallocate(z2)
        raise _Stop

    T.Transition.pair_trans_pb = tap
    try:
        run([0])
    except _Stop:
        pass
    finally:
        T.Transition.pair_trans_pb = orig

    mod, x_t = held["mod"], held["x"]
    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    up = lambda t: ttnn.from_torch(t.contiguous().to(torch.bfloat16), dtype=ttnn.bfloat16,
                                   layout=ttnn.TILE_LAYOUT, device=dev,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)

    z64 = x_t.double()
    w1 = mod.weights["fc1.weight"].t().double()
    w2 = mod.weights["fc2.weight"].t().double()
    w3 = mod.weights["fc3.weight"].t().double()
    gz = ttnn.to_torch(mod.norm_weight).double().flatten()
    bz = ttnn.to_torch(mod.norm_bias).double().flatten()
    ref = torch.empty_like(z64)
    for i in range(0, z64.shape[1], 64):
        zc = z64[:, i:i + 64]
        mu = zc.mean(-1, keepdim=True)
        var = ((zc - mu) ** 2).mean(-1, keepdim=True)
        zn = (zc - mu) * torch.rsqrt(var + 1e-5) * gz + bz
        h1, h2 = zn @ w1, zn @ w2
        ref[:, i:i + 64] = ((h1 * torch.sigmoid(h1)) * h2) @ w3

    w12_d, w3_d = PTPB.weights(mod.weights["fc1.weight"].t(), mod.weights["fc2.weight"].t(),
                               mod.weights["fc3.weight"].t(), dev,
                               dtype=ttnn.bfloat16, half_w1=bool(PTPB.W1_HALF))

    def attempt(label, resid):
        z2 = up(x_t)
        o2 = PTPB.pair_trans_pb(z2, w12_d, w3_d, mod.norm_weight, mod.norm_bias, grid,
                                fidelity=ttnn.MathFidelity.HiFi2, resid=resid, pb=None)
        cfg = dict(PTPB.LAST)
        got = ttnn.to_torch(o2[0] if isinstance(o2, tuple) else o2).double()
        tgt = (ref + z64) if resid else ref
        d = got - tgt
        row = dict(arm=label, resid=resid, **stats(got),
                   rel64=float(d.pow(2).mean().sqrt() / tgt.pow(2).mean().sqrt().clamp_min(1e-12)),
                   cfg=cfg)
        emit(row)
        res["arms"].append(row)
        if not resid:
            ttnn.deallocate(o2[0] if isinstance(o2, tuple) else o2)
        ttnn.deallocate(z2)
        return row

    attempt("P1 after unwind, resid=True", True)
    attempt("P2 after unwind, resid=False", False)
    res["ref_absmax"] = float(ref.abs().max())
    emit(dict(ref_absmax=res["ref_absmax"], ref_plus_z_absmax=float((ref + z64).abs().max())))
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
