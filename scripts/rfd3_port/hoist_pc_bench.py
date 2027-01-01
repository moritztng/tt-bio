"""Microbench of RFD3's DiT `_hoist` matmul, [1, 704, 384] @ [384, 27648], over program configs on an 8x8 grid.

Prices a config in minutes instead of a one-hour end-to-end cell. Each config runs under the same compute config,
dtypes and DRAM placement `_hoist` uses with bfp8 weights, and is compared with the generic config's output.

  python scripts/rfd3_port/hoist_pc_bench.py OUT.json [reps]
"""
import json
import sys
import time

import torch
import ttnn

from tt_bio.tenstorrent import cleanup, get_device

M, K, N = 704, 384, 27648
# name: (cores_x, cores_y, in0_block_w, subblock_h, subblock_w, out_block_h, out_block_w, per_core_N)
# fp32 DEST with half sync holds 4 tiles, so subblock_h * subblock_w <= 4.
CONFIGS = {
    "n16_w6_o8": (8, 7, 6, 1, 4, 11, 8, 16),
    "n16_w12_o8": (8, 7, 12, 1, 4, 11, 8, 16),
    "n16_w4_o8": (8, 7, 4, 1, 4, 11, 8, 16),
    "n16_w6_h22_o4": (8, 7, 6, 2, 2, 22, 4, 16),
    "n14_w6_o14": (8, 8, 6, 1, 2, 11, 14, 14),
    "n14_w6_o7": (8, 8, 6, 1, 1, 11, 7, 14),
    "n14_w4_h22_o2": (8, 8, 4, 2, 2, 22, 2, 14),
    "n15_w6_o15": (8, 8, 6, 1, 3, 11, 15, 15),
    "n18_w6_o9": (8, 6, 6, 1, 3, 11, 9, 18),
}


def l1_bytes(c):
    """Static circular buffer bytes per core: bf16 in0, bfp8 in1 and output, float32 spill, bf16 bias."""
    _, _, w, _, _, oh, ow, _ = c
    depth = 2 if K // 32 // w > 1 else 1
    return oh * w * depth * 2048 + ow * w * depth * 1088 + oh * ow * (4096 + 1088) + ow * 2048


def pc(c):
    cx, cy, w, sh, sw, oh, ow, pn = c
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(cx, cy), in0_block_w=w, out_subblock_h=sh, out_subblock_w=sw,
        out_block_h=oh, out_block_w=ow, per_core_M=M // 32, per_core_N=pn, fuse_batch=True,
        fused_activation=None, mcast_in0=True)


def main():
    out, reps = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200
    dev = get_device()      # sets the mesh descriptor a pinned chip needs
    res = {}
    try:
        torch.manual_seed(0)
        put = lambda t, d: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=d)  # noqa: E731
        s = put(torch.randn(1, M, K), ttnn.bfloat16)
        w = put(torch.randn(K, N) / K ** 0.5, ttnn.bfloat8_b)
        b = put(torch.randn(1, N), ttnn.bfloat16)
        ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                                               fp32_dest_acc_en=True, packer_l1_acc=True)
        gs = dev.compute_with_storage_grid_size()
        res["grid"] = [int(gs.x), int(gs.y)]
        generic = {"core_grid": ttnn.CoreGrid(y=8, x=8)}
        ref = None
        # The generic config runs first and last, so drift across the run is visible.
        arms = [("generic", generic)] + [(n, {"program_config": pc(c)}) for n, c in CONFIGS.items()]
        for name, kw in arms + [("generic_again", generic)]:
            run = lambda: ttnn.linear(s, w, bias=b, compute_kernel_config=ckc, dtype=ttnn.bfloat8_b, **kw)  # noqa
            row = {"l1": l1_bytes(CONFIGS[name])} if name in CONFIGS else {}
            try:
                o = run()
                host = ttnn.to_torch(o).float()
                ttnn.deallocate(o)
                ref = host if ref is None else ref
                row["max_abs_diff"] = float((host - ref).abs().max())
                row["pcc"] = float(torch.corrcoef(torch.stack([host.flatten(), ref.flatten()]))[0, 1])
                us = []
                for _ in range(5):
                    ttnn.synchronize_device(dev)
                    t = time.perf_counter()
                    for _ in range(reps):
                        ttnn.deallocate(run())
                    ttnn.synchronize_device(dev)
                    us.append((time.perf_counter() - t) / reps * 1e6)
                row["us"] = [round(u, 1) for u in us]
                row["med_us"] = sorted(us)[2]
            except RuntimeError as e:
                row["error"] = next((x for x in str(e).splitlines() if x.strip()), "")[:200] + " | " + str(e)[:600]
            res[name] = row
            print(name, json.dumps(row), flush=True)
    finally:
        cleanup()
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
