#!/usr/bin/env python3
"""Morph the one known-correct replay into the known-wrong one, in a single process.

`ztap2`'s post-unwind replay of call 0 is accurate (|out| 135, rel64 0.0032 at every LN1P mode).
`ztap4`'s post-unwind P1 of the same call is wrong (|out| 7,634,944) and reuses the SAME program-cache
entry, so the cache key is not what differs. The two differ in exactly one visible thing: `ztap2`
re-uploaded `norm_weight`/`norm_bias` from host as `(1,1,1,C)`, `ztap4` passed the module's own `[128]`
tensors. These arms change one thing at a time, all after the fold unwinds, against one float64 reference.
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

    run = diag_nomsa._setup(repo, 1, "ztap5")
    import torch
    import ttnn
    import tt_bio.tenstorrent as T
    from tt_bio import pair_trans_pb as PTPB

    PTPB.TRACE_CFG = 1
    held: dict = {}
    orig = T.Transition.pair_trans_pb

    def tap(self, x, pb=None, add_to_input=True, pb_l1=True):
        x_t = ttnn.to_torch(x).float()
        out = orig(self, x, pb=pb, add_to_input=add_to_input, pb_l1=pb_l1)
        if out is None:
            return out
        o = out[0] if isinstance(out, tuple) else out
        held.update(x=x_t, mod=self, resid=bool(add_to_input),
                    w1=self.weights["fc1.weight"].t().clone(),
                    w2=self.weights["fc2.weight"].t().clone(),
                    w3=self.weights["fc3.weight"].t().clone(),
                    gz=ttnn.to_torch(self.norm_weight).clone(),
                    bz=ttnn.to_torch(self.norm_bias).clone())
        emit(dict(arm="in-fold call 0", absmax=float(ttnn.to_torch(o).float().abs().max()),
                  cfg=dict(PTPB.LAST)))
        raise _Stop

    T.Transition.pair_trans_pb = tap
    try:
        run([0])
    except _Stop:
        pass
    finally:
        T.Transition.pair_trans_pb = orig

    mod, x_t = held["mod"], held["x"]
    resid = held["resid"]
    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    C = int(x_t.shape[-1])
    up = lambda t: ttnn.from_torch(t.contiguous().to(torch.bfloat16), dtype=ttnn.bfloat16,
                                   layout=ttnn.TILE_LAYOUT, device=dev,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)

    z64 = x_t.double()
    gz64 = held["gz"].double().flatten()
    bz64 = held["bz"].double().flatten()
    w1, w2, w3 = held["w1"].double(), held["w2"].double(), held["w3"].double()
    ref = torch.empty_like(z64)
    for i in range(0, z64.shape[1], 64):
        zc = z64[:, i:i + 64]
        mu = zc.mean(-1, keepdim=True)
        var = ((zc - mu) ** 2).mean(-1, keepdim=True)
        zn = (zc - mu) * torch.rsqrt(var + 1e-5) * gz64 + bz64
        h1, h2 = zn @ w1, zn @ w2
        r = ((h1 * torch.sigmoid(h1)) * h2) @ w3
        ref[:, i:i + 64] = (r + zc) if resid else r

    # exactly what ztap2's correct replay built
    w12_clone, w3_clone = PTPB.weights(held["w1"], held["w2"], held["w3"], dev,
                                       dtype=ttnn.bfloat16, half_w1=bool(PTPB.W1_HALF))
    gz_4d, bz_4d = up(held["gz"].reshape(1, 1, 1, C)), up(held["bz"].reshape(1, 1, 1, C))
    gz_1d, bz_1d = up(held["gz"].reshape(C)), up(held["bz"].reshape(C))
    w12_live, w3_live = PTPB.weights(mod.weights["fc1.weight"].t(), mod.weights["fc2.weight"].t(),
                                     mod.weights["fc3.weight"].t(), dev,
                                     dtype=ttnn.bfloat16, half_w1=bool(PTPB.W1_HALF))
    cached = mod._ws_cache.get("ptpb")

    def arm(label, w12, w3d, gzd, bzd, ln1p=None):
        keep = PTPB.LN1P
        if ln1p is not None:
            PTPB.LN1P = ln1p
        z_d = up(x_t)
        o = PTPB.pair_trans_pb(z_d, w12, w3d, gzd, bzd, grid,
                               fidelity=ttnn.MathFidelity.HiFi2, resid=resid, pb=None)
        cfg = dict(PTPB.LAST)
        PTPB.LN1P = keep
        got = ttnn.to_torch(o[0] if isinstance(o, tuple) else o).double()
        d = got - ref
        emit(dict(arm=label, absmax=float(got.abs().max()),
                  rel64=float(d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt().clamp_min(1e-12)),
                  ln1p=PTPB.LN1P if ln1p is None else ln1p, cfg=cfg))

    arm("1 ztap2 exact: cloned-weight pack, gz/bz (1,1,1,C), LN1P=0 first", w12_clone, w3_clone, gz_4d, bz_4d, 0)
    arm("2 ztap2 exact, LN1P=2 (shipped)", w12_clone, w3_clone, gz_4d, bz_4d, 2)
    arm("3 module's own gz/bz [128]", w12_clone, w3_clone, mod.norm_weight, mod.norm_bias, 2)
    arm("4 fresh gz/bz uploaded as [C], not (1,1,1,C)", w12_clone, w3_clone, gz_1d, bz_1d, 2)
    arm("5 live (uncloned) weight pack, fresh gz/bz", w12_live, w3_live, gz_4d, bz_4d, 2)
    if cached is not None:
        arm("6 module's cached pack, fresh gz/bz", cached[0], cached[1], gz_4d, bz_4d, 2)
    arm("7 repeat of arm 2", w12_clone, w3_clone, gz_4d, bz_4d, 2)
    emit(dict(ref_absmax=float(ref.abs().max())))
    Path(args.out).write_text(json.dumps({"done": True}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
