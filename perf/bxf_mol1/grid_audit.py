"""Does a hand-set `core_grid=CORE_GRID_MAIN` cost time on the shapes this fold actually runs?

`opm_grid_bitexact.py` found one site where passing the full grid to a single-tile-K matmul
costs 1.49x and changes no bits. That is a property of the shape, not of the OPM, so this
walks every hot `ttnn.linear` / `ttnn.matmul` shape the sub-op censuses recorded and times
both program configs side by side, checking bit-equality on each.

Each shape is timed as the fold runs it: R enqueues, then one synchronize, so the figure is
throughput with dispatch overlapped, not a per-call latency. `calls` is the per-fold count
from the census, so `save` is what the fold would win if the grid were dropped at that site.

Run on one chip: TT_VISIBLE_DEVICES=<chip> python3 perf/bxf_mol1/grid_audit.py
"""
from __future__ import annotations
import os, sys, time, statistics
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

DT = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "fp32": ttnn.float32}

# (label, kind, a_shape, a_dt, b_shape, b_dt, out_dt, bias_shape, calls_per_fold)
# Shapes and call counts from artifacts/bxf-mol1/{subprof_nnear_c7,msasub_c7,apbsub2_c5}/res.json.
SHAPES = [
    ("apb.sc_qk",    "matmul", (1, 16, 512, 32), "bf16", (1, 16, 32, 512), "bf16", None,   None,        1920),
    ("opm.expand",   "matmul", (2560, 32),       "bf16", (32, 14336),      "bf16", None,   None,         140),
    ("opm.proj",     "linear", (5, 512, 192),    "bf16", (192, 32),        "bf16", None,   None,         216),
    ("apb.qkvg",     "linear", (1, 512, 384),    "bf16", (384, 1536),      "bf16", None,   (32, 1536),  2880),
    ("trans_s.in",   "linear", (1, 512, 384),    "bf16", (384, 1536),      "bf8",  "fp32", None,        5760),
    ("tpl.trimul",   "linear", (1, 512, 512, 64),"bf16", (64, 64),         "bf16", None,   None,         160),
    ("trimul.bmm",   "matmul", (1, 320, 512, 512), "bf8", (1, 320, 512, 512), "bf8", None, None,         1600),
]
REPS = 20


def build(shape, dt, dev):
    return ttnn.from_torch(torch.randn(*shape), dtype=DT[dt], layout=ttnn.TILE_LAYOUT, device=dev)


def run(kind, a, b, bias, ckc, out_dt, grid):
    kw = dict(compute_kernel_config=ckc)
    if grid is not None:
        kw["core_grid"] = grid
    if out_dt is not None:
        kw["dtype"] = DT[out_dt]
    if kind == "linear":
        return ttnn.linear(a, b, bias=bias, **kw)
    return ttnn.matmul(a, b, **kw)


def timed(kind, a, b, bias, ckc, out_dt, grid, dev):
    for _ in range(3):                       # warm the program cache
        r = run(kind, a, b, bias, ckc, out_dt, grid)
    ttnn.synchronize_device(dev)
    best = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(REPS):
            r = run(kind, a, b, bias, ckc, out_dt, grid)
        ttnn.synchronize_device(dev)
        best.append((time.perf_counter() - t0) / REPS)
    return min(best), r


def main():
    dev = TT.get_device()
    g = dev.compute_with_storage_grid_size()
    FULL = ttnn.CoreGrid(y=g.y, x=g.x)
    ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2,
                                           math_approx_mode=False, fp32_dest_acc_en=False,
                                           packer_l1_acc=True)
    torch.manual_seed(0)
    print(f"grid {g.x}x{g.y}  reps={REPS}  fidelity=HiFi2", flush=True)
    print(f"{'site':<13}{'calls':>6}{'main ms':>10}{'auto ms':>10}{'ratio':>8}{'bits':>7}{'save s':>9}", flush=True)
    total = 0.0
    for label, kind, ash, adt, bsh, bdt, odt, bsh2, calls in SHAPES:
        try:
            a = build(ash, adt, dev)
            b = build(bsh, bdt, dev)
            bias = build(bsh2, "bf16", dev) if bsh2 else None
            t_main, r_main = timed(kind, a, b, bias, ckc, odt, FULL, dev)
            t_auto, r_auto = timed(kind, a, b, bias, ckc, odt, None, dev)
            same = torch.equal(ttnn.to_torch(r_main), ttnn.to_torch(r_auto))
            save = (t_main - t_auto) * calls
            if same and save > 0:
                total += save
            print(f"{label:<13}{calls:>6}{t_main*1e3:>10.3f}{t_auto*1e3:>10.3f}"
                  f"{t_main/t_auto:>8.3f}{('EQ' if same else 'DIFF'):>7}{save:>9.3f}", flush=True)
        except Exception as e:                      # a shape ttnn refuses is a result, not a crash
            print(f"{label:<13}{calls:>6}  ERROR {type(e).__name__}: {str(e)[:90]}", flush=True)
    print(f"\nbit-exact savings available per fold: {total:.3f} s", flush=True)


if __name__ == "__main__":
    main()
