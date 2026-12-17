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
    cap = dict(left=0, rows=[])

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
            cap["left"] -= 1
            A = ttnn.to_torch(a_).double()
            B = ttnn.to_torch(b_).double()
            A = A.transpose(-1, -2) if transpose_a else A
            B = B.transpose(-1, -2) if transpose_b else B
            ref = A @ B
            row = dict(shape_a=list(a_.shape), dtype_a=str(a_.dtype).split(".")[-1],
                       dtype_b=str(b_.dtype).split(".")[-1], ta=bool(transpose_a), tb=bool(transpose_b),
                       served=str(compute_kernel_config.math_fidelity).split(".")[-1])
            for name in ("HiFi3", "HiFi2"):
                y = orig(a_, b_, compute_kernel_config=with_fid(compute_kernel_config, name),
                         transpose_a=transpose_a, transpose_b=transpose_b, b8=kw.get("b8"))
                if y is None:
                    row[name] = None
                    continue
                yt = ttnn.to_torch(y).double().reshape(ref.shape)
                ttnn.deallocate(y)
                row[name] = round(float((yt - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()), 6)
            cap["rows"].append(row)
        return out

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
            row["op_error"] = list(cap["rows"])
            row["ok"] = row["off_finite"] and row["on_finite"] and row["on_fidelity"].get("HiFi2", 0) > 0
        except Exception as e:  # noqa: BLE001 - a size that throws is a recorded FAIL, not a crashed probe
            row["ok"], row["error"] = False, f"{type(e).__name__}: {e}"[:400]
        res["sizes"][S] = row
        print(json.dumps(row), flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    res["ALL_PASS"] = all(r["ok"] for r in res["sizes"].values())
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(ALL_PASS=res["ALL_PASS"])), flush=True)
    return 0 if res["ALL_PASS"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
