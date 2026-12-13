"""Wrong-pixel rate of a batched matmul [B, M, K] x [B, K, N] on the device under several K blockings, vs float64.

    TT_VISIBLE_DEVICES=<chip> python perf/spd_wherr/batched_probe.py --shape 8,10240,512,512 \
        --variants auto,r1,r2,r4,rfull --fid HiFi4,HiFi3 --draws 4 --out probe.json

The shape is PairWeightedAveraging's head contraction (`_head_contract`): a is N(0, 1.2) values, b a softmax over K per
output column (token weights), both rounded to bf16. `auto` is how tt-bio calls it (ttnn.matmul, core_grid = the
main grid, ttnn picks the program); `autobf` the same with a bf16 dest; `rN` a MatmulMultiCoreReuse program with
in0_block_w = N (`rfull` all of K), fp32 dest and packer L1 accumulation (NOT a remedy: r1 read rms 0.056 on .110 chip 20
against 4.6e-4 on chip 10); `guard` the call as PairWeightedAveraging
makes it (transpose_b, core_grid; `rNt` is rN with ttnn's own transpose_b) through `dest_guard`'s wrapper, with the guard's rewrite count in the cell. Wrong-pixel rule and timing as in site_probe.py.
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from site_probe import wrong  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402
import tt_bio.tenstorrent as T  # noqa: E402
from tt_bio import dest_guard  # noqa: E402


def reuse(variant, mt, kt, nt, grid):
    """Every core owns a [per_core_M, N] block of every batch; in0_block_w K tiles are summed in dest per pack."""
    w = kt if variant == "rfull" else int(variant[1:])
    if kt % w:
        return None
    pm = -(-mt // (grid[0] * grid[1]))
    sw = max(s for s in range(1, min(4, nt) + 1) if nt % s == 0)
    sh = max(h for h in range(1, min(4 // sw, pm) + 1) if pm % h == 0)
    return ttnn.MatmulMultiCoreReuseProgramConfig(compute_with_storage_grid_size=grid, in0_block_w=w,
                                                  out_subblock_h=sh, out_subblock_w=sw, per_core_M=pm, per_core_N=nt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", required=True, help="B,M,K,N")
    ap.add_argument("--variants", default="auto,autobf,r1,r2,r4,rfull")
    ap.add_argument("--fid", default="HiFi4,HiFi3")
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    B, M, K, N = (int(v) for v in a.shape.split(","))
    torch.set_num_threads(8)
    dev = T.get_device()
    g = T.CORE_GRID_MAIN; grid = (g.x, g.y)
    res = {"shape": [B, M, K, N], "grid": grid, "arch": str(dev.arch()), "cells": []}
    guarded = dest_guard._wrap("matmul", ttnn.matmul, lambda args, kw: (args[0], args[1]))
    up = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)
    for d in range(a.draws):
        gen = torch.Generator().manual_seed(a.seed0 + d)
        A = (torch.randn(B, M, K, generator=gen) * 1.2).bfloat16()
        W = torch.softmax(torch.randn(B, N, K, generator=gen), -1).bfloat16().transpose(-1, -2).contiguous()
        R = A.double() @ W.double()
        ta, tw = up(A), up(W)
        twt = up(W.transpose(-1, -2).contiguous()) if any(v == "guard" or v.endswith("t") for v in a.variants.split(",")) else None
        for fid in a.fid.split(","):
            for v in a.variants.split(","):
                ck = ttnn.init_device_compute_kernel_config(
                    dev.arch(), math_fidelity=getattr(ttnn.MathFidelity, fid), math_approx_mode=False,
                    fp32_dest_acc_en=v != "autobf", packer_l1_acc=True)
                kw = dict(compute_kernel_config=ck, dtype=ttnn.bfloat16)
                if v.startswith("auto") or v == "guard":
                    kw["core_grid"] = g
                else:
                    kw["program_config"] = reuse(v.rstrip("t"), M // 32, K // 32, N // 32, grid)
                    if kw["program_config"] is None:
                        continue
                run = lambda: ttnn.matmul(ta, tw, **kw)
                if v.endswith("t"):      # rNt: the same program reading b through its own transpose_b
                    run = lambda: ttnn.matmul(ta, twt, transpose_b=True, **kw)
                if v == "guard":
                    dest_guard._ON[0] = True
                    run = lambda: guarded(ta, twt, transpose_b=True, **kw)
                try:
                    y = run()
                except Exception as e:
                    cell = dict(draw=d, fid=fid, v=v, error=str(e)[-300:])
                    res["cells"].append(cell); print(json.dumps(cell), flush=True); continue
                Y = ttnn.to_torch(y).double(); ttnn.deallocate(y)
                nb, nbig, mx, rms, worst = wrong(R, Y)
                us = None
                if d == 0:
                    ts = []
                    for _ in range(5):
                        ttnn.synchronize_device(dev); t0 = time.perf_counter(); y = run(); ttnn.synchronize_device(dev)
                        ts.append(time.perf_counter() - t0); ttnn.deallocate(y)
                    us = round(statistics.median(ts) * 1e6, 1)
                dest_guard._ON[0] = False
                cell = dict(draw=d, fid=fid, v=v, guard=dict(dest_guard.STATS) if v == "guard" else None, n=R.numel(), wrong=nb, big=nbig, max_err=round(mx, 4),
                            rms_err=round(rms, 6), worst=worst, us=us)
                res["cells"].append(cell); print(json.dumps(cell), flush=True)
        ttnn.deallocate(ta); ttnn.deallocate(tw)
        if twt is not None:
            ttnn.deallocate(twt)
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
