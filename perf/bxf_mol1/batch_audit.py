"""What would the fold win if its many small linears were issued as one batched call?

The sub-op censuses charge `pairformer_320.trans_s` 5760 `ttnn.linear` calls per fold at
0.057 ms and `apb.qkvg` 2880 at 0.076 ms: 0.55 s spent on shapes small enough that the
0.02-0.05 ms per-call dispatch floor (section 6b) is a large share of each call. If the same
arithmetic issued as one call over a leading batch axis costs less per unit, the gap is
dispatch and the fix is batching, not a kernel.

Per site: time B separate calls on [1, S, K] against one call on [B, S, K], same weights,
report per-unit ms and what the per-fold call count would save. Bit-equality is checked
between the stacked result and the separate ones, because batching must not move the math.

Run on one chip: TT_VISIBLE_DEVICES=<chip> python3 perf/bxf_mol1/batch_audit.py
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

DT = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "fp32": ttnn.float32}
REPS = 10

# (label, S, K, N, weight dtype, out dtype, calls per fold)
SITES = [
    ("trans_s.in", 512, 384, 1536, "bf8",  "fp32", 5760),
    ("apb.qkvg",   512, 384, 1536, "bf16", None,   2880),
    ("opm.proj",   512, 192, 32,   "bf16", None,    216),
]
BATCHES = (1, 4, 16)


def timed(fn, dev):
    for _ in range(3):
        r = fn()
    ttnn.synchronize_device(dev)
    best = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(REPS):
            r = fn()
        ttnn.synchronize_device(dev)
        best.append((time.perf_counter() - t0) / REPS)
    return min(best), r


def main():
    dev = TT.get_device()
    ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2,
                                           math_approx_mode=False, fp32_dest_acc_en=False,
                                           packer_l1_acc=True)
    torch.manual_seed(0)
    print(f"reps={REPS} fidelity=HiFi2", flush=True)
    for label, S, K, N, wdt, odt, calls in SITES:
        w = ttnn.from_torch(torch.randn(K, N), dtype=DT[wdt], layout=ttnn.TILE_LAYOUT, device=dev)
        kw = dict(compute_kernel_config=ckc)
        if odt:
            kw["dtype"] = DT[odt]
        base = None
        for B in BATCHES:
            try:
                xt = torch.randn(B, S, K)
                x = ttnn.from_torch(xt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                t, r = timed(lambda: ttnn.linear(x, w, **kw), dev)
                per = t / B
                if B == 1:
                    base = per
                    bits = "-"
                else:                               # same math as B separate calls?
                    x1 = ttnn.from_torch(xt[:1], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                    r1 = ttnn.to_torch(ttnn.linear(x1, w, **kw))
                    bits = "EQ" if torch.equal(ttnn.to_torch(r)[:1], r1[0] if r1.dim() == 2 else r1[:1]) else "DIFF"
                save = (base - per) * calls
                print(f"{label:<12} B={B:<3} call={t*1e3:7.3f} ms  per-unit={per*1e3:7.3f} ms"
                      f"  speedup={base/per:5.2f}x  bits={bits:<4} fold-save={save:6.3f} s", flush=True)
            except Exception as e:
                print(f"{label:<12} B={B:<3} ERROR {type(e).__name__}: {str(e)[:90]}", flush=True)
        print("", flush=True)


if __name__ == "__main__":
    main()
