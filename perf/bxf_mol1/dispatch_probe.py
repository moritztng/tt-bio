"""Is Mol-1's small-op time compute or dispatch?

`msa.opm` charges 216 `ttnn.linear` calls at 1.169 ms each and 1.0 GB/s. At 1 GB/s a
1.17 ms call moves ~1 KB: that is not bandwidth and it is not arithmetic, so the
hypothesis is a fixed per-call cost. This separates the two by timing the SAME op two
ways on one chip in one session:

  serial:    enqueue, synchronize_device, next   -> wall per call = launch + device
  pipelined: enqueue N, synchronize_device once  -> wall per call = device (amortised)

The gap is the per-call cost the fold pays when nothing overlaps it. If it is large,
every small op in the fold -- opm's projections, apb, trans_s -- is paying it, and the
lever is batching/overlap, not a faster kernel.
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import torch

tree = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(tree))

from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor
if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
    mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
    if mgd:
        os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

import ttnn
from tt_bio import tenstorrent as TT

dev = TT.get_device()
g = dev.compute_with_storage_grid_size()
print(f"grid={g.x}x{g.y}", flush=True)
torch.manual_seed(0)

CKC = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
    fp32_dest_acc_en=False, packer_l1_acc=True)

def to_tt(t, dt=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)

def bench(name, make, reps=40):
    f = make()
    f(); ttnn.synchronize_device(dev)            # warm / compile
    t0 = time.perf_counter()
    for _ in range(reps):
        r = f(); ttnn.synchronize_device(dev)
        ttnn.deallocate(r)
    ser = (time.perf_counter() - t0) / reps
    outs = []
    t0 = time.perf_counter()
    for _ in range(reps):
        outs.append(f())
    ttnn.synchronize_device(dev)
    pipe = (time.perf_counter() - t0) / reps
    for o in outs:
        ttnn.deallocate(o)
    print(f"{name:34s} serial {ser*1e3:7.3f} ms   pipelined {pipe*1e3:7.3f} ms   "
          f"per-call cost {max(ser-pipe,0)*1e3:7.3f} ms   ratio {ser/max(pipe,1e-9):5.2f}x",
          flush=True)
    return ser, pipe

print("# opm-shaped projections: [M, K] x [K, 32], the proj_a / proj_b shape", flush=True)
for M in (512, 4096, 32768, 262144):
    for K in (64, 256):
        x = to_tt(torch.randn(M, K))
        w = to_tt(torch.randn(K, 32))
        bench(f"linear M={M:7d} K={K:3d} N=32",
              lambda x=x, w=w: (lambda: ttnn.linear(x, w, compute_kernel_config=CKC)))

print("# the same work as ONE linear with N=64 (proj_a and proj_b fused)", flush=True)
for M in (4096, 32768, 262144):
    x = to_tt(torch.randn(M, 64))
    w2 = to_tt(torch.randn(64, 64))
    bench(f"fused  M={M:7d} K= 64 N=64",
          lambda x=x, w=w2: (lambda: ttnn.linear(x, w, compute_kernel_config=CKC)))

print("# floor: the smallest op there is", flush=True)
a = to_tt(torch.randn(32, 32))
bench("add [32,32]", lambda a=a: (lambda: ttnn.add(a, a)))
b1 = to_tt(torch.randn(512, 512))
bench("add [512,512]", lambda b=b1: (lambda: ttnn.add(b, b)))
print("done", flush=True)
