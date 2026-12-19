"""Why does Mol-1's OPM expansion run at 63.7 GB/s when the part copies at 421?

`msa.opm` spends 0.253 s a fold in one shape: `[2560, 32] x [32, 14336] -> [2560, 14336]`
(S=5 MSA rows, I=512 tokens, C=D=32, c_z=448 -- `OuterProductMean._proj_o_folded`
folding proj_o into the a-projection). 73.4 MB written per call in 1.169 ms.

K is ONE tile. The output is 70x the size of both inputs together, so this is a write,
not a contraction, and the only question is why the write runs at 16 % of the measured
DRAM ceiling. The control at the bottom answers the part that is not negotiable: what
does it cost to merely produce 73.4 MB?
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
FULL = ttnn.CoreGrid(y=g.y, x=g.x)
print(f"grid={g.x}x{g.y}", flush=True)
torch.manual_seed(0)

M, K, N = 2560, 32, 14336
OUT_B = M * N * 2          # bf16 bytes written
print(f"M={M} K={K} N={N}   output {OUT_B/1e6:.1f} MB", flush=True)

def ckc(fid, fp32=False):
    return ttnn.WormholeComputeKernelConfig(math_fidelity=fid, math_approx_mode=False,
                                            fp32_dest_acc_en=fp32, packer_l1_acc=True)

def to_tt(t, dt=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)

at = torch.randn(M, K)
wt = torch.randn(K, N)
a = to_tt(at)
w = to_tt(wt)
w8 = to_tt(wt, ttnn.bfloat8_b)
a8 = to_tt(at, ttnn.bfloat8_b)

def bench(name, f, reps=20, bytes_out=OUT_B):
    try:
        r = f(); ttnn.synchronize_device(dev); ttnn.deallocate(r)
    except Exception as e:
        print(f"{name:46s} FAILED {type(e).__name__}: {str(e)[:90]}", flush=True)
        return None
    t0 = time.perf_counter()
    for _ in range(reps):
        r = f(); ttnn.synchronize_device(dev); ttnn.deallocate(r)
    ms = (time.perf_counter() - t0) / reps * 1e3
    print(f"{name:46s} {ms:7.3f} ms   {bytes_out/1e6/ms:7.1f} GB/s", flush=True)
    return ms

base = bench("matmul bf16xbf16 HiFi2 core_grid=FULL",
             lambda: ttnn.matmul(a, w, compute_kernel_config=ckc(ttnn.MathFidelity.HiFi2), core_grid=FULL))
bench("matmul bf16xbf16 LoFi  core_grid=FULL",
      lambda: ttnn.matmul(a, w, compute_kernel_config=ckc(ttnn.MathFidelity.LoFi), core_grid=FULL))
bench("matmul bf16xbf16 HiFi2 core_grid=auto",
      lambda: ttnn.matmul(a, w, compute_kernel_config=ckc(ttnn.MathFidelity.HiFi2)))
bench("matmul bf16xbfp8 HiFi2 core_grid=FULL",
      lambda: ttnn.matmul(a, w8, compute_kernel_config=ckc(ttnn.MathFidelity.HiFi2), core_grid=FULL))
bench("matmul bfp8xbfp8 LoFi  core_grid=FULL",
      lambda: ttnn.matmul(a8, w8, compute_kernel_config=ckc(ttnn.MathFidelity.LoFi), core_grid=FULL))
bench("matmul -> bfp8 out    HiFi2 FULL",
      lambda: ttnn.matmul(a, w, compute_kernel_config=ckc(ttnn.MathFidelity.HiFi2),
                          core_grid=FULL, dtype=ttnn.bfloat8_b),
      bytes_out=int(M * N * 1088 / 1024))
for gy, gx in ((g.y, g.x), (8, 8), (10, 8), (g.y, 6)):
    if gy > g.y or gx > g.x:
        continue
    bench(f"matmul HiFi2 grid {gx}x{gy}",
          lambda gy=gy, gx=gx: ttnn.matmul(a, w, compute_kernel_config=ckc(ttnn.MathFidelity.HiFi2),
                                           core_grid=ttnn.CoreGrid(y=gy, x=gx)))
# N split: four [32, 3584] matmuls instead of one [32, 14336]
ws = [to_tt(wt[:, i * (N // 4):(i + 1) * (N // 4)]) for i in range(4)]
def split4():
    outs = [ttnn.matmul(a, wi, compute_kernel_config=ckc(ttnn.MathFidelity.HiFi2), core_grid=FULL) for wi in ws]
    o = ttnn.concat(outs, dim=-1)
    for x in outs:
        ttnn.deallocate(x)
    return o
bench("4x N-split matmul + concat", split4)

print("# controls: what does merely producing 73.4 MB cost?", flush=True)
big = to_tt(torch.randn(M, N))
bench("clone [2560,14336]", lambda: ttnn.clone(big))
bench("add  [2560,14336] (reads 2x, writes 1x)", lambda: ttnn.add(big, big))
k256 = to_tt(torch.randn(M, 256))
w256 = to_tt(torch.randn(256, N))
bench("matmul K=256 same output HiFi2 FULL",
      lambda: ttnn.matmul(k256, w256, compute_kernel_config=ckc(ttnn.MathFidelity.HiFi2), core_grid=FULL))
print("done", flush=True)
