"""What T1's own shape can reach when the matmul is configured properly, fused or not.

`mm_peak.py` showed a default-config `ttnn.matmul` leaves ~2x on the table on this part (4096^3 bf16 x bfp8:
115 TFLOP/s default, 216 with an explicit core grid), so T1's 70.4 TFLOP/s must NOT be priced against the
default number. The fair reference for a fused kernel is the best-configured UNFUSED sequence it replaces:
T1's three projections (`wp` c_z->2c_z, `wg` c_z->2c_z, `wgo` c_z->c_z) over M = 512*512 rows, each as a
stock `ttnn.linear`, with and without an explicit core grid. Same FLOP model as `t1_roofline.py`
(5 x c_z^2 MAC per row), so the two numbers are directly comparable.
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import torch

tree = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(tree))
sys.path.insert(0, str(tree / "perf"))

from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor
if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
    mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
    if mgd:
        os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

import ttnn
from tt_bio import tenstorrent as TT

dev = TT.get_device()
g = dev.compute_with_storage_grid_size()
print(f"Device grid=({g.x}, {g.y})  ({g.x*g.y} cores)", flush=True)
torch.manual_seed(0)
S = 512
M = S * S

def timed(fn, reps=6):
    fn(); ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    ttnn.synchronize_device(dev)
    return 1000.0 * (time.perf_counter() - t0) / reps

for C in (320, 448):
    print(f"\n=== c_z={C}: T1's three projections over M={M} rows, as stock linears ===", flush=True)
    x = ttnn.from_torch(torch.randn(1, 1, M, C, dtype=torch.bfloat16) * 0.5,
                        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    ws = [ttnn.from_torch(torch.randn(C, n, dtype=torch.bfloat16) * (C ** -0.5),
                          dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
          for n in (2 * C, 2 * C, C)]
    flop = 2.0 * M * 5 * C * C
    for fname, fid in (("HiFi3", ttnn.MathFidelity.HiFi3), ("HiFi2", ttnn.MathFidelity.HiFi2),
                       ("LoFi", ttnn.MathFidelity.LoFi)):
        ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=fid, math_approx_mode=True,
                                                     fp32_dest_acc_en=False, packer_l1_acc=True)
        for gname, kw in (("default", {}), ("core_grid", {"core_grid": ttnn.CoreGrid(y=g.y, x=g.x)})):
            try:
                def run():
                    for w in ws:
                        o = ttnn.linear(x, w, compute_kernel_config=ckc, dtype=ttnn.bfloat16, **kw)
                        ttnn.deallocate(o)
                ms = timed(run)
                print(f"  {fname:5s} {gname:9s}: {ms:7.3f} ms for all three  "
                      f"{flop/(ms/1000.0)/1e12:6.1f} TFLOP/s", flush=True)
            except Exception as e:
                print(f"  {fname:5s} {gname:9s}: FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
    # one projection alone, best config, for the per-call picture
    for gname, kw in (("default", {}), ("core_grid", {"core_grid": ttnn.CoreGrid(y=g.y, x=g.x)})):
        try:
            ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi,
                                                         math_approx_mode=True, fp32_dest_acc_en=False,
                                                         packer_l1_acc=True)
            def run1():
                o = ttnn.linear(x, ws[0], compute_kernel_config=ckc, dtype=ttnn.bfloat16, **kw)
                ttnn.deallocate(o)
            ms = timed(run1)
            print(f"  single c_z->2c_z LoFi {gname:9s}: {ms:7.3f} ms  "
                  f"{2.0*M*C*2*C/(ms/1000.0)/1e12:6.1f} TFLOP/s", flush=True)
        except Exception as e:
            print(f"  single LoFi {gname}: FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
    ttnn.deallocate(x)
    for w in ws:
        ttnn.deallocate(w)

print("\n=== PROJ_PEAK DONE ===", flush=True)
