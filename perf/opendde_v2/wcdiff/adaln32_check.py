"""adaln32 (`fp32_ln.adaln`) against the shipped fp32 token DiT AdaLN (ttnn.layer_norm, then addcmul_at reading the
dit_shoist windows), on one device at the OpenDDE v2 DiT's shapes.

x fp32 [5, N, 768] shaped like the DiT residual (a per-token offset several times the per-channel spread, which is
what an fp32 statistic must resolve), scale / shift windows of fp32 [1, N, 36864] tensors at block 7's columns.
Reports bit equality against the shipped output, max and RMS error of each against a float64 AdaLN of the same
device inputs, and ms per call (50 calls, one sync) with AICLK sampled during.
Usage (p300: TT_VISIBLE_DEVICES=<card>): python adaln32_check.py OUT.jsonl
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
from tt_bio import fp32_ln  # noqa: E402
from tt_bio.addcmul_at import addcmul_at  # noqa: E402

C, WIDE, OFF, EPS = 768, 36864, 14 * 768, 1e-5
dev = T.get_device()
ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                             packer_l1_acc=False)
out_f = open(sys.argv[1], "a")


def shipped(x, sc, sh):
    a = ttnn.layer_norm(x, epsilon=EPS, compute_kernel_config=ckc)
    out = addcmul_at(sh, a, sc, C, x_off=OFF, z_off=OFF)
    assert out is not None, "addcmul_at declined"
    ttnn.deallocate(a)
    return out


def kernel(x, sc, sh):
    out = fp32_ln.adaln(x, T._ColWin(sc, OFF, C), T._ColWin(sh, OFF, C), EPS, ttnn.float32)
    assert out is not None, "fp32_ln.adaln declined"
    return out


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
for N in (1024, 512):
    x_t = torch.randn(5, N, C) * 0.7 + torch.randn(5, N, 1) * 6.0
    sc_t = 1.0 + torch.randn(1, N, WIDE) * 0.2
    sh_t = torch.randn(1, N, WIDE) * 0.3
    up = lambda m: ttnn.from_torch(m, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
    x, sc, sh = up(x_t), up(sc_t), up(sh_t)
    xd = ttnn.to_torch(x).double()
    scd = ttnn.to_torch(sc).double()[..., OFF:OFF + C]
    shd = ttnn.to_torch(sh).double()[..., OFF:OFF + C]
    ref = shd + torch.nn.functional.layer_norm(xd, (C,), eps=EPS) * scd
    res = {"N": N, "arch": T.arch_name()}
    y0 = ttnn.to_torch(shipped(x, sc, sh)).double()
    for name, fn in (("shipped", lambda: shipped(x, sc, sh)), ("adaln32", lambda: kernel(x, sc, sh))):
        try:
            y = ttnn.to_torch(fn()).double()
            ms, clk = timed(fn)
            e = y - ref
            res[name] = {"equal_shipped": bool((y == y0).all()), "max_vs_shipped": float((y - y0).abs().max()),
                         "max_vs_f64": float(e.abs().max()), "rms_vs_f64": float(e.pow(2).mean().sqrt()),
                         "ms": round(ms, 4), "aiclk": clk}
        except Exception as ex:  # noqa: BLE001
            res[name] = {"error": repr(ex)}
    print(json.dumps(res), flush=True)
    out_f.write(json.dumps(res) + "\n")
    out_f.flush()
    for t in (x, sc, sh):
        ttnn.deallocate(t)
