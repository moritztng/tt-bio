#!/usr/bin/env python3
"""Save the real call-0 arguments to disk, then replay them in a CLEAN process.

`ztap6` cleared the kernel on random data of the production shape, so the next question is whether the
blow-up follows the DATA or the fold. `--mode save` taps call 0 of the empty-MSA fold and writes the
tensor, the three weights and `gz`/`bz` to a `.pt`. `--mode replay` loads that file in a process that
never opens the model and runs the kernel on it, first launch, at every `LN1P`. Data -> it reproduces;
fold state -> it is accurate and every further experiment can skip the five-minute model load.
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
    ap.add_argument("--pt", required=True)
    ap.add_argument("--mode", choices=("save", "replay"), required=True)
    args = ap.parse_args()

    rows = Path(args.out).with_suffix(".rows.jsonl")
    if not rows.exists():
        rows.write_text("")

    def emit(d):
        with open(rows, "a") as fh:
            fh.write(json.dumps(d) + "\n")
        print(json.dumps(d), flush=True)

    repo = Path(args.repo).resolve()

    if args.mode == "save":
        sys.path.insert(0, str(repo / "perf" / "bzg_census_main64"))
        import diag_nomsa
        run = diag_nomsa._setup(repo, 1, "ztap8")
        import torch
        import ttnn
        import tt_bio.tenstorrent as T

        orig = T.Transition.pair_trans_pb
        grab = {}

        def tap(self, x, pb=None, add_to_input=True, pb_l1=True):
            x_t = ttnn.to_torch(x).float().clone()
            grab.update(x=x_t, resid=bool(add_to_input),
                        w1=self.weights["fc1.weight"].t().float().clone(),
                        w2=self.weights["fc2.weight"].t().float().clone(),
                        w3=self.weights["fc3.weight"].t().float().clone(),
                        gz=ttnn.to_torch(self.norm_weight).float().clone(),
                        bz=ttnn.to_torch(self.norm_bias).float().clone())
            out = orig(self, x, pb=pb, add_to_input=add_to_input, pb_l1=pb_l1)
            if out is None:
                return out
            o = out[0] if isinstance(out, tuple) else out
            emit(dict(arm="in-fold call 0", in_absmax=float(x_t.abs().max()),
                      out_absmax=float(ttnn.to_torch(o).float().abs().max())))
            raise _Stop

        T.Transition.pair_trans_pb = tap
        try:
            run([0])
        except _Stop:
            pass
        finally:
            T.Transition.pair_trans_pb = orig
        torch.save(grab, args.pt)
        emit(dict(saved=args.pt, keys=sorted(grab)))
        return 0

    sys.path.insert(0, str(repo))
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    import tt_bio.tenstorrent as T
    from tt_bio import pair_trans_pb as PTPB

    PTPB.TRACE_CFG = 1
    g = torch.load(args.pt)
    z, resid = g["x"], bool(g["resid"])
    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    C = int(z.shape[-1])

    z64 = z.double()
    ref = torch.empty_like(z64)
    for i in range(0, z64.shape[1], 64):
        zc = z64[:, i:i + 64]
        mu = zc.mean(-1, keepdim=True)
        var = ((zc - mu) ** 2).mean(-1, keepdim=True)
        zn = (zc - mu) * torch.rsqrt(var + 1e-5) * g["gz"].double().flatten() + g["bz"].double().flatten()
        h1, h2 = zn @ g["w1"].double(), zn @ g["w2"].double()
        r = ((h1 * torch.sigmoid(h1)) * h2) @ g["w3"].double()
        ref[:, i:i + 64] = (r + zc) if resid else r

    up = lambda t: ttnn.from_torch(t.contiguous().to(torch.bfloat16), dtype=ttnn.bfloat16,
                                   layout=ttnn.TILE_LAYOUT, device=dev,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w12_d, w3_d = PTPB.weights(g["w1"], g["w2"], g["w3"], dev,
                               dtype=ttnn.bfloat16, half_w1=bool(PTPB.W1_HALF))
    gz_d, bz_d = up(g["gz"].reshape(1, 1, 1, C)), up(g["bz"].reshape(1, 1, 1, C))
    emit(dict(replay_of=args.pt, in_absmax=float(z.abs().max()), ref_absmax=float(ref.abs().max()),
              resid=resid, shape=list(z.shape)))

    for label, ln1p in (("R1 LN1P=2 FIRST launch, clean process, REAL tensor", 2),
                        ("R2 LN1P=2 again", 2), ("R3 LN1P=0", 0), ("R4 LN1P=2 after LN1P=0", 2)):
        keep = PTPB.LN1P
        PTPB.LN1P = ln1p
        z_d = up(z)
        o = PTPB.pair_trans_pb(z_d, w12_d, w3_d, gz_d, bz_d, grid,
                               fidelity=ttnn.MathFidelity.HiFi2, resid=resid, pb=None)
        cfg = dict(PTPB.LAST)
        PTPB.LN1P = keep
        got = ttnn.to_torch(o[0] if isinstance(o, tuple) else o).double()
        d = got - ref
        emit(dict(arm=label, ln1p=ln1p, absmax=float(got.abs().max()),
                  rel64=float(d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt().clamp_min(1e-12)),
                  built=cfg.get("built"), serial=cfg.get("serial")))
        ttnn.deallocate(z_d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
