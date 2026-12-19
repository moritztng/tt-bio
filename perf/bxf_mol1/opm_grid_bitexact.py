"""Is the OPM expansion bit-exact with and without an explicit core_grid?

K is one tile, so no core grid can split the contraction and every output element is the
same 32-term dot product in the same order. If that reasoning is right the two results
are bit-identical and dropping `core_grid` is free. If it is wrong, this prints the
difference and the 1.49x is not free.
"""
from __future__ import annotations
import os, sys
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
CKC = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2,
                                       math_approx_mode=False, fp32_dest_acc_en=False,
                                       packer_l1_acc=True)
torch.manual_seed(0)
bad = 0
for (M, K, N) in ((2560, 32, 14336), (2560, 32, 10240), (512, 32, 14336), (5120, 32, 14336)):
    a = ttnn.from_torch(torch.randn(M, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    w = ttnn.from_torch(torch.randn(K, N), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    r1 = ttnn.to_torch(ttnn.matmul(a, w, compute_kernel_config=CKC, core_grid=FULL))
    r2 = ttnn.to_torch(ttnn.matmul(a, w, compute_kernel_config=CKC))
    same = torch.equal(r1, r2)
    d = (r1.float() - r2.float()).abs().max().item()
    print(f"M={M:5d} K={K} N={N:6d}  bit_equal={same}  max_abs_diff={d:.6g}", flush=True)
    bad += 0 if same else 1
print("VERDICT:", "BIT-EXACT" if bad == 0 else f"NOT BIT-EXACT ({bad} shapes differ)", flush=True)
