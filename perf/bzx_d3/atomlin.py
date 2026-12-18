#!/usr/bin/env python3
"""L3 probe: the atom DiT's [1, 140, 32, 128] linears (30 a step at ~10 us device, c=70 in the profile) as shipped
(4D input, core_grid=CORE_GRID_MAIN, ttnn's own program) against the same rows viewed as [1, 1, 4480, 128] with
ttnn's auto pick and with 2D multicast configs. Device time from a captured trace replayed back to back (dev_time);
AICLK read during. Every arm compared bit for bit with the shipped one."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402
ensure_p300_mesh_descriptor()
import torch  # noqa: E402
import ttnn  # noqa: E402
import tt_bio.tenstorrent as T  # noqa: E402
from perf.spd_difflin.op_probe import dev_time  # noqa: E402

K_WIN, W = 140, 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--node", type=int, default=1)
    a = ap.parse_args()
    dev = ttnn.open_device(device_id=0)
    res = {"cells": []}
    try:
        torch.manual_seed(0)
        ckc = ttnn.types.BlackholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                      fp32_dest_acc_en=True, packer_l1_acc=True)
        up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        for din, dout in ((128, 128), (128, 256), (256, 128)):
            x4 = up(torch.randn(1, K_WIN, W, din).bfloat16())
            x2 = ttnn.reshape(x4, (1, 1, K_WIN * W, din))
            w = up((torch.randn(din, dout) * 0.08).bfloat16())
            b = up((torch.randn(1, dout) * 0.1).bfloat16())
            for omc_name, omc in (("dram", ttnn.DRAM_MEMORY_CONFIG), ("l1", ttnn.L1_MEMORY_CONFIG)):
                ship = lambda: ttnn.linear(x4, w, bias=b, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN,
                                           dtype=ttnn.bfloat16, memory_config=omc)
                ref = ttnn.to_torch(ship()).reshape(-1, dout)
                arms = [("ship_4d", ship),
                        ("2d_auto", lambda: ttnn.linear(x2, w, bias=b, compute_kernel_config=ckc,
                                                        dtype=ttnn.bfloat16, memory_config=omc)),
                        ("2d_grid", lambda: ttnn.linear(x2, w, bias=b, compute_kernel_config=ckc,
                                                        core_grid=T.CORE_GRID_MAIN, dtype=ttnn.bfloat16,
                                                        memory_config=omc))]
                mt, kt, nt = K_WIN * W // 32, din // 32, dout // 32
                # 2D multicast: N over x, M over y; whole K in one block (kt <= 8)
                for gx, gy in ((nt, 10), (min(11, nt * 2) if nt * 2 <= 11 else nt, 10)):
                    pm, pn = -(-mt // gy), -(-nt // gx)
                    if pn < 1:
                        continue
                    sbw = min(pn, 4)
                    while pn % sbw:
                        sbw -= 1
                    sbh = 1
                    while sbh * 2 * sbw <= 4 and pm % (sbh * 2) == 0:
                        sbh *= 2
                    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                        compute_with_storage_grid_size=(gx, gy), in0_block_w=kt, out_subblock_h=sbh,
                        out_subblock_w=sbw, per_core_M=pm, per_core_N=pn, transpose_mcast=False,
                        fused_activation=None)
                    arms.append((f"2d_mc_{gx}x{gy}_pm{pm}_pn{pn}", lambda pc=pc: ttnn.linear(
                        x2, w, bias=b, compute_kernel_config=ckc, program_config=pc, dtype=ttnn.bfloat16,
                        memory_config=omc)))
                for name, fn in arms:
                    try:
                        o = ttnn.to_torch(fn()).reshape(-1, dout)
                        us, spread, clk = dev_time(dev, fn, nodes=(a.node,))
                        cell = {"shape": f"{din}x{dout}", "out": omc_name, "arm": name, "us": round(us, 2),
                                "spread": round(spread, 4), "aiclk_min": clk,
                                "bit_exact": bool(torch.equal(o, ref)),
                                "max_abs": float((o.float() - ref.float()).abs().max())}
                    except Exception as e:  # an illegal config is a result, not a crash
                        cell = {"shape": f"{din}x{dout}", "out": omc_name, "arm": name, "error": str(e)[:160]}
                    print(cell, flush=True)
                    res["cells"].append(cell)
    finally:
        Path(a.out).write_text(json.dumps(res, indent=1))
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
