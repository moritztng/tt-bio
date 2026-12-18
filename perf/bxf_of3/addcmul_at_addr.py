#!/usr/bin/env python3
"""Does addcmul_at return a FRESH buffer, or one of its operands?

dit_shoist dies on OpenFold3 with a freed buffer inside the DiT block loop, and the shoist probe's
id match is not trustworthy (CPython reuses the id of a collected tensor object). This asks the
kernel directly: build x, y, z, call addcmul_at, and compare the result's buffer address with the
three operands'. An aliased return would mean `ttnn.deallocate(a_ln)` in _call_fused frees a wide
hoist tensor every block, which is exactly the "Tensor is not allocated" flood in the probe log.
"""
import sys
from pathlib import Path
TREE = Path("/home/ttuser/.coworker/wt/bxf-of3")
sys.path.insert(0, str(TREE))
import os
import ttnn, torch
from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor
if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
    mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
    if mgd:
        os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
from tt_bio.addcmul_at import addcmul_at, STATS

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
C, N, W = 768, 512, 768 * 4
mk = lambda *s: ttnn.from_torch(torch.randn(*s), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
x, y, z = mk(1, N, W), mk(1, N, C), mk(1, N, W)
out = addcmul_at(x, y, z, C, x_off=C, z_off=C)
if out is None:
    print("DECLINED", STATS)
else:
    a = {"x": x.buffer_address(), "y": y.buffer_address(), "z": z.buffer_address(), "out": out.buffer_address()}
    print("addrs", a, "aliases:", [k for k in ("x", "y", "z") if a[k] == a["out"]] or "none (fresh)")
    print("shape", out.shape, "stats served/declined", STATS)
    # and the real question: is the result correct, i.e. x[:, off:off+C] + y*z[:, off:off+C]?
    ref = ttnn.to_torch(x).float()[..., C:2*C] + ttnn.to_torch(y).float() * ttnn.to_torch(z).float()[..., C:2*C]
    got = ttnn.to_torch(out).float()
    print("max abs err vs host ref:", (ref - got).abs().max().item())
ttnn.close_mesh_device(dev)
