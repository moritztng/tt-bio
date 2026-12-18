#!/usr/bin/env python3
"""bxf-esmf: why Finding 12 does not pay on ESMFold2's confidence head.

Times, at the head's own shapes, (a) ttnn.linear on the 4D [1,L,L,c] pair view, (b) the same linear on the
flattened [1,1,L*L,c] view with the pair ALREADY flat, and (c) the two ttnn.reshape calls the lever has to
pay to get there and back. Median of N warm synced calls, AICLK sampled during the loop.
"""
import argparse, json, statistics, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt")); sys.path.insert(0, str(REPO / "perf"))
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--L", type=int, default=512)
ap.add_argument("--c", type=int, default=256)
ap.add_argument("--reps", type=int, default=10)
a = ap.parse_args()

import torch, ttnn
torch.set_grad_enabled(False)
from tt_bio.main import ensure_p300_mesh_descriptor
try:
    ensure_p300_mesh_descriptor()
except Exception:
    pass
import clocksample
dev = ttnn.open_device(device_id=0)
ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                                      fp32_dest_acc_en=False, packer_l1_acc=True)
L, c = a.L, a.c
to = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)

def med(fn):
    fn(); ttnn.synchronize_device(dev)
    ts = []
    for _ in range(a.reps):
        t0 = time.perf_counter(); r = fn(); ttnn.synchronize_device(dev); ts.append(time.perf_counter() - t0)
        if isinstance(r, ttnn.Tensor) and r.is_allocated():
            ttnn.deallocate(r)
    return round(statistics.median(ts) * 1e3, 4)

res = {"L": L, "c": c, "reps": a.reps}
for cout, tag in ((1, "ap"), (64, "pae")):
    x4 = to(torch.randn(1, L, L, c))
    xf = to(torch.randn(1, 1, L * L, c))
    w = to(torch.randn(c, cout))
    res[f"lin4d_{tag}_ms"] = med(lambda: ttnn.linear(x4, w, compute_kernel_config=ck))
    res[f"linflat_{tag}_ms"] = med(lambda: ttnn.linear(xf, w, compute_kernel_config=ck))
    for t in (x4, xf, w):
        ttnn.deallocate(t)
x4 = to(torch.randn(1, L, L, c))
res["reshape_4d_to_flat_ms"] = med(lambda: ttnn.reshape(x4, (1, 1, L * L, c)))
xf = to(torch.randn(1, 1, L * L, 64))
res["reshape_flat_to_4d_ms"] = med(lambda: ttnn.reshape(xf, (1, L, L, 64)))
with clocksample.during(period=0.2) as clk:
    med(lambda: ttnn.linear(x4, to(torch.randn(c, 64)), compute_kernel_config=ck))
s = clk.summary() if hasattr(clk, "summary") else {}
res["aiclk"] = next(iter(s.values())) if s else {}
Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps(res))
ttnn.close_device(dev)
