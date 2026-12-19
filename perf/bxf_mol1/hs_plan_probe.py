"""What ring depths does `pair_swiglu_hsplit` actually get at Mol-1's widths?

4q measured the kernel at 40.7 % of its matmul roof with its data pass (`skel`, 1.812 ms), its
matmuls (1.455 ms) and its silu (0.651 ms) ADDING instead of overlapping. `_hs_plan` returns
(dx, dp, dr), the c_0 ring, fp32 partial ring and raw-x depths in rows: 2 is double-buffered, 1 is
not. If a width falls back to 1, that is the non-overlap, and freeing L1 is the fix rather than a
kernel rewrite. This prints the chunking and the plan for each width, for both weight dtypes.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
tree = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(tree))
from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor
if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
    mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
    if mgd:
        os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
import ttnn
from tt_bio import pair_swiglu_ws as W, tenstorrent as TT

dev = TT.get_device()
print("arch", dev.arch(), "l1_bank", TT._l1_bank_bytes(), "ln_budget(t1)", W._ln_budget(t1=True),
      "L1_BUDGET", W._L1_BUDGET, flush=True)
for c_z in (320, 448):
    kt = ct = c_z // 32
    nh = 4 * c_z // 32
    for dt, name in ((ttnn.bfloat16, "bf16"), (ttnn.bfloat8_b, "bfp8")):
        sizes = W.hidden_chunks(kt, nh, ct, dt)
        print(f"\nc_z={c_z} kt={kt} hidden_tiles={nh} weights={name}")
        if sizes:
            print("  chunk sizes:", sizes)
        cands = sorted({nh, nh // 2, nh // 4, nh // 8, *sizes})
        for h in cands:
            if h <= 0:
                continue
            plan = W._hs_plan(kt, h, ct, dt)
            roles = {r: W._hs_role_bytes(r, kt, h, ct, dt, *(plan[:2] if plan else (1, 1)),
                                         plan[2] if plan else 1)
                     for r in ("first", "mid", "last")}
            print(f"  h={h:3d} tiles ({h*32:4d} wide)  plan(dx,dp,dr)={plan}  bytes={roles}")
