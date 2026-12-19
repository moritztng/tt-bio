"""What matmul rate can this Blackhole part actually reach, so T1 can be priced against it honestly.

`t1_roofline.py` compared T1 (70.4 TFLOP/s at c_z=320) against a STOCK, unconfigured `ttnn.matmul` on
4096^3, which reached 115.3 TFLOP/s. That is a default-config number, not the part's practical peak, and a
ceiling claim for the row must not rest on it. This sweeps square matmuls over size, operand dtype and
core-grid selection and reports the best rate the part gives, which is the number T1's 70.4 belongs beside.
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

def timed(fn, reps):
    fn(); ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    ttnn.synchronize_device(dev)
    return 1000.0 * (time.perf_counter() - t0) / reps

best = 0.0
for N in (2048, 4096, 8192):
    for adt, wdt, tag in ((ttnn.bfloat16, ttnn.bfloat8_b, "bf16 x bfp8"),
                          (ttnn.bfloat8_b, ttnn.bfloat8_b, "bfp8 x bfp8"),
                          (ttnn.bfloat16, ttnn.bfloat16, "bf16 x bf16")):
        try:
            a = ttnn.from_torch(torch.randn(1, 1, N, N, dtype=torch.bfloat16) * 0.1,
                                dtype=adt, layout=ttnn.TILE_LAYOUT, device=dev)
            w = ttnn.from_torch(torch.randn(N, N, dtype=torch.bfloat16) * 0.05,
                                dtype=wdt, layout=ttnn.TILE_LAYOUT, device=dev)
            for fname, fid in (("HiFi2", ttnn.MathFidelity.HiFi2), ("LoFi", ttnn.MathFidelity.LoFi)):
                ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=fid,
                                                             math_approx_mode=True, fp32_dest_acc_en=False,
                                                             packer_l1_acc=True)
                for gname, kw in (("default", {}),
                                  ("core_grid", {"core_grid": ttnn.CoreGrid(y=g.y, x=g.x)})):
                    try:
                        def run():
                            o = ttnn.matmul(a, w, compute_kernel_config=ckc, dtype=adt, **kw)
                            ttnn.deallocate(o)
                        ms = timed(run, 4 if N >= 8192 else 6)
                        tf = 2.0 * N * N * N / (ms / 1000.0) / 1e12
                        best = max(best, tf)
                        print(f"  N={N:5d} {tag:12s} {fname:5s} {gname:9s}: {ms:8.3f} ms  {tf:6.1f} TFLOP/s",
                              flush=True)
                    except Exception as e:
                        print(f"  N={N:5d} {tag:12s} {fname:5s} {gname:9s}: FAILED "
                              f"{type(e).__name__}: {str(e)[:110]}", flush=True)
            ttnn.deallocate(a); ttnn.deallocate(w)
        except Exception as e:
            print(f"  N={N} {tag}: SETUP FAILED {type(e).__name__}: {str(e)[:110]}", flush=True)

print(f"\nBEST square-matmul rate on this part: {best:.1f} TFLOP/s", flush=True)
print("=== MM_PEAK DONE ===", flush=True)
