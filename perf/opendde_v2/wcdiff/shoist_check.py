"""dit_shoist_mm (minimal_matmul, 2 x 16 tile blocks, K block 1) against the shipped ttnn.linear for the hoisted DiT
conditioning linears, on one device at the OpenDDE v2 DiT's shape: s fp32 [N, 384] x W fp32 [384, 36864] (+ bias, sigmoid
on the scale and gate linears), the three calls `_dit_shoist` makes a step.

Reports bit equality against the shipped output, max and RMS error of each against a float64 linear of the same device
inputs (after the sigmoid where there is one), and ms per call (50 calls, one sync) with AICLK sampled during.
Usage (p300: TT_VISIBLE_DEVICES=<card>): python shoist_check.py OUT.jsonl
"""
import json
import os
import sys
import time

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch  # noqa: E402
import ttnn  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import clocksample  # noqa: E402
import tt_bio.tenstorrent as T  # noqa: E402

C, WIDE = 384, 36864
dev = T.get_device()
ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                             packer_l1_acc=False)
sig = T.mm_sigmoid(ckc)
assert sig == "sigmoid", f"dit_shoist_mm only applies under the plain sigmoid, got {sig!r}"
gx, gy = T.COMPUTE_GRID_MAIN
cfg = ttnn.MinimalMatmulConfig(M_block_size=2, K_block_size=1, N_block_size=16, subblock_h=1, subblock_w=4,
                               compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy))
out_f = open(sys.argv[1], "a")


def shipped(x, w, b, act):
    return ttnn.linear(x, w, bias=b, activation=sig if act else None, compute_kernel_config=ckc,
                       core_grid=T.CORE_GRID_MAIN)


def kernel(x, w, b, act):
    return ttnn.experimental.minimal_matmul(
        x, w, bias_tensor=b, compute_kernel_config=ckc, dtype=ttnn.float32, config=cfg,
        fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID) if act else None)


def timed(fn, n=50):
    for _ in range(3):
        ttnn.deallocate(fn())
    ttnn.synchronize_device(dev)
    with clocksample.during(period=0.5) as clk:
        t = time.perf_counter()
        for _ in range(n):
            ttnn.deallocate(fn())
        ttnn.synchronize_device(dev)
        ms = (time.perf_counter() - t) / n * 1e3
    return ms, clk.summary()


torch.manual_seed(0)
up = lambda m: ttnn.from_torch(m.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
w_t = torch.randn(C, WIDE) * C ** -0.5
b_t = torch.randn(1, WIDE) * 0.5
w, b = up(w_t), up(b_t)
wd, bd = ttnn.to_torch(w).double(), ttnn.to_torch(b).double()
for N in (1024, 256):
    # layer-normed rows (the scale / shift calls) and raw s rows with a per-token offset (the gate call)
    x_t = torch.randn(N, C) * 0.8 + torch.randn(N, 1) * 2.0
    x = up(x_t)
    xd = ttnn.to_torch(x).double()
    for name_c, bias, act in (("scale", True, True), ("shift", False, False), ("gate", True, True)):
        bb = b if bias else None
        ref = xd @ wd + (bd if bias else 0)
        ref = torch.sigmoid(ref) if act else ref
        res = {"N": N, "call": name_c, "arch": T.arch_name(), "grid": [gx, gy]}
        y0 = ttnn.to_torch(shipped(x, w, bb, act)).double()
        for name, fn in (("shipped", lambda: shipped(x, w, bb, act)), ("shoist_mm", lambda: kernel(x, w, bb, act))):
            try:
                y = ttnn.to_torch(fn()).double().reshape(ref.shape)
                ms, clk = timed(fn)
                e = y - ref
                res[name] = {"equal_shipped": bool((y == y0.reshape(ref.shape)).all()),
                             "max_vs_shipped": float((y - y0.reshape(ref.shape)).abs().max()),
                             "max_vs_f64": float(e.abs().max()), "rms_vs_f64": float(e.pow(2).mean().sqrt()),
                             "rel_rms_vs_f64": float(e.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()),
                             "ms": round(ms, 4), "aiclk": clk}
            except Exception as ex:  # noqa: BLE001
                res[name] = {"error": repr(ex)}
        print(json.dumps(res), flush=True)
        out_f.write(json.dumps(res) + "\n")
        out_f.flush()
    ttnn.deallocate(x)
