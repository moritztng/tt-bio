#!/usr/bin/env python3
"""trimul_bres_hifi2 at S = 256..1024 (cfcb_512 sequence cropped / tiled), B=1, 3 recycles, 200 steps:
  1. smoke: lever off and on fold every size, finite, no OOM, digests (run on two chips for card independence);
  2. op error: on a third (probe) fold the first --capture bmm_res calls are re-run on their live inputs at HiFi3
     (main) and HiFi2 (lever) and compared with a float64 product of the same bf16/bfp8 inputs."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from common import LEVER, digest, fidelity_counter, load, sequence, set_arm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="256,384,512,768,1024")
    ap.add_argument("--capture", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sizes = [int(s) for s in a.sizes.split(",")]
    state, model, batches = load("sizes", [sequence(n) for n in sizes])
    import torch
    import ttnn
    import tt_bio.tenstorrent as T
    from tt_bio import bmm_res
    base = frozenset(model._levers)
    fid = fidelity_counter()
    orig = bmm_res.matmul
    cap = dict(left=0, rows=[], cfg=None)

    def with_fid(cfg, name):
        c = type(cfg)(math_fidelity=getattr(ttnn.MathFidelity, name), math_approx_mode=cfg.math_approx_mode,
                      fp32_dest_acc_en=True, packer_l1_acc=cfg.packer_l1_acc)
        c.dst_full_sync_en = cfg.dst_full_sync_en
        c.throttle_level = cfg.throttle_level
        return c

    def probing(a_, b_, compute_kernel_config=None, transpose_a=False, transpose_b=False, **kw):
        out = orig(a_, b_, compute_kernel_config=compute_kernel_config, transpose_a=transpose_a,
                   transpose_b=transpose_b, **kw)
        if cap["left"] > 0 and out is not None and compute_kernel_config is not None:
            cap["left"] -= 1  # inputs to host now; the re-runs wait until the fold has freed L1
            cap["cfg"] = compute_kernel_config
            cap["rows"].append(dict(a=ttnn.to_torch(a_), b=ttnn.to_torch(b_), da=a_.dtype, db=b_.dtype,
                                    ta=bool(transpose_a), tb=bool(transpose_b), b8=kw.get("b8"),
                                    cfg=compute_kernel_config))
        return out

    def op_error(c):
        dev = T.get_device()
        put = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev,  # noqa: E731
                                            memory_config=ttnn.DRAM_MEMORY_CONFIG)
        a_, b_ = put(c["a"], c["da"]), put(c["b"], c["db"])
        A = ttnn.to_torch(a_).double()  # what the kernel reads (bfp8 re-rounds exactly to itself)
        B = ttnn.to_torch(b_).double()
        ref = (A.transpose(-1, -2) if c["ta"] else A) @ (B.transpose(-1, -2) if c["tb"] else B)
        row = dict(shape_a=list(c["a"].shape), dtype_a=str(c["da"]).split(".")[-1],
                   dtype_b=str(c["db"]).split(".")[-1], ta=c["ta"], tb=c["tb"],
                   served=str(c["cfg"].math_fidelity).split(".")[-1])
        for name in ("HiFi4", "HiFi3", "HiFi2"):
            y = orig(a_, b_, compute_kernel_config=with_fid(c["cfg"], name), transpose_a=c["ta"],
                     transpose_b=c["tb"], b8=c["b8"])
            if y is None:
                row[name] = None
                continue
            yt = ttnn.to_torch(y).double().reshape(ref.shape)
            ttnn.deallocate(y)
            row[name] = round(float((yt - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()), 6)
        ttnn.deallocate(a_)
        ttnn.deallocate(b_)
        return row

    def fold(i):
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            p = model.predict_many([batches[i]])[0]
        return p

    res = dict(chip=os.environ.get("TT_VISIBLE_DEVICES"), lever=LEVER, sizes={})
    for i, S in enumerate(sizes):
        row = dict(S=S)
        try:
            outs = {}
            for on in (False, True):
                set_arm(model, on, base)
                f0 = dict(fid)
                t0 = time.perf_counter()
                p = fold(i)
                outs[on] = p
                k = "on" if on else "off"
                row[f"{k}_s"] = round(time.perf_counter() - t0, 2)
                row[f"{k}_digest"] = digest([p["coords"], p["plddt"]])
                row[f"{k}_finite"] = bool(torch.isfinite(p["coords"]).all() and torch.isfinite(p["plddt"]).all())
                row[f"{k}_fidelity"] = {kk: fid.get(kk, 0) - f0.get(kk, 0) for kk in fid}
            row["coords_maxdiff_A"] = round(float((outs[True]["coords"] - outs[False]["coords"]).abs().max()), 4)
            row["plddt_mean_delta"] = round(float(outs[True]["plddt"].float().mean() - outs[False]["plddt"].float().mean()), 5)
            set_arm(model, True, base)
            cap["left"], cap["rows"] = a.capture, []
            bmm_res.matmul = probing
            try:
                fold(i)
            finally:
                bmm_res.matmul = orig
                cap["left"] = 0
            row["op_error"] = [op_error(c) for c in cap["rows"]]
            cap["rows"] = []
            # bmm_res serves Boltz-2 normal only on the auto_l1 T1 path (a [1, 128, 512, 512] L1 operand), so the
            # lever is inert at other sizes: there the two arms must agree bit for bit
            row["lever_served"] = row["on_fidelity"].get("HiFi2", 0)
            row["ok"] = (row["off_finite"] and row["on_finite"]
                         and (row["lever_served"] > 0 or row["off_digest"] == row["on_digest"]))
        except Exception as e:  # noqa: BLE001 - a size that throws is a recorded FAIL, not a crashed probe
            row["ok"], row["error"] = False, f"{type(e).__name__}: {e}"[:400]
        res["sizes"][S] = row
        print(json.dumps(row), flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    # The same fp64 comparison on synthetic N(0,1) bf16 operands at the Boltz-2 einsum shape [1, 128, S, S], for the
    # sizes where the fold never reaches bmm_res (the lever is inert there; this is what it would cost if it were not)
    res["synthetic"] = {}
    gen = torch.Generator().manual_seed(7)
    for S in (512, 768, 1024) if cap["cfg"] is not None else ():
        try:
            c = dict(a=torch.randn(1, 128, S, S, generator=gen).bfloat16(), b=torch.randn(1, 128, S, S, generator=gen).bfloat16(),
                     da=ttnn.bfloat16, db=ttnn.bfloat16, ta=False, tb=False, b8=False, cfg=cap["cfg"])
            res["synthetic"][S] = op_error(c)
        except Exception as e:  # noqa: BLE001
            res["synthetic"][S] = dict(error=f"{type(e).__name__}: {e}"[:300])
        print(json.dumps(dict(synthetic=S, **res["synthetic"][S])), flush=True)
    res["ALL_PASS"] = all(r["ok"] for r in res["sizes"].values())
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(ALL_PASS=res["ALL_PASS"])), flush=True)
    return 0 if res["ALL_PASS"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
