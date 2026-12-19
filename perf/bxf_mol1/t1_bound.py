"""Is Mol-1's T1 (`fused_in_ln`) held by math fidelity or by dataflow on Blackhole?

T1 is 8.31 s of a 36.6 s B=1 fold and the census puts it at 108.5 GB/s against the 227.8 GB/s
measured projection ceiling, so it has ~2x headroom - but only a dataflow change can take it if the
kernel is bandwidth-held, and only a fidelity/precision lever can take it if it is math-held.
This times the same call at HiFi3 / HiFi2 / LoFi and with bf16 vs bfp8 weights, and reports the
implied GB/s and the deviation each variant costs against the HiFi3 result (rel_rms on `a`).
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
import clocksample
from tt_bio import tenstorrent as TT, trimul_tail as T

dev = TT.get_device()
g = dev.compute_with_storage_grid_size()
GRID = (g.x, g.y)
print(f"Device grid={GRID}", flush=True)
torch.manual_seed(0)
S = 512
LEVS = {"trimul_t1", "trimul_t1_c320", "trimul_t1_c448", "trimul_t1_lnpass", "trimul_t1_hrr",
        "trimul_t1_il4", "trimul_t1_il4g", "trimul_t1_fgate", "trimul_t1b8", "trimul_t1b8_near",
        "trimul_t1w8", "trimul_t1g8", "trimul_t1split"}

def to_tt(t, dt=ttnn.bfloat16):
    return ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)

for C, ncalls, use_ws in [(320, 1600, True), (448, 320, True)]:
    print(f"\n=== T1 C={C} (S=512, {ncalls} calls/fold) ===", flush=True)
    ln_w = to_tt(torch.ones(1, C, dtype=torch.bfloat16))
    ln_b = to_tt(torch.zeros(1, C, dtype=torch.bfloat16))
    wp_h = torch.randn(C, 2 * C, dtype=torch.bfloat16) * (C ** -0.5)
    wg_h = torch.randn(C, 2 * C, dtype=torch.bfloat16) * (C ** -0.5)
    wgo_h = torch.randn(C, C, dtype=torch.bfloat16) * (C ** -0.5)
    wpT, wgT, wgo = T.t1_host_weights(wg_h, wp_h, wgo_h)
    x = to_tt(torch.randn(1, S, S, C, dtype=torch.bfloat16) * 0.5)
    ref = None
    saved_ws = T.T1_WSTREAM
    T.T1_WSTREAM = 1 if use_ws else 0
    for fid_name, fid in (("HiFi3", ttnn.MathFidelity.HiFi3), ("HiFi2", ttnn.MathFidelity.HiFi2),
                          ("LoFi", ttnn.MathFidelity.LoFi)):
        for w8 in (True, False):
            try:
                wp_t = to_tt(wpT, ttnn.bfloat8_b if w8 else ttnn.bfloat16)
                wg_t = to_tt(wgT, ttnn.bfloat8_b if w8 else ttnn.bfloat16)
                wgo_t = to_tt(wgo, ttnn.bfloat8_b if w8 else ttnn.bfloat16)
                ckc = (fid, True, False, False)

                def call():
                    with TT.levers(frozenset(LEVS)):
                        return T.fused_in_ln(x, ln_w, ln_b, wp_t, wg_t, wgo_t, ckc, GRID,
                                             mask=None, b8=w8, g8=True, fg=True, sp=True, b8_near=True)

                outs = call()
                if outs is None:
                    with TT.levers(frozenset(LEVS)):
                        why = T.t1_eligible(x, ln_w, ln_b, wp_t, wg_t, wgo_t, None)
                    print(f"  {fid_name:5s} w8={int(w8)}: DECLINED why={why}", flush=True)
                else:
                    a = ttnn.to_torch(outs[0]).double()
                    nbytes = sum(int(t.volume()) * (1 if t.dtype == ttnn.bfloat8_b else 2)
                                 for t in (x,) + tuple(outs))
                    for t in outs:
                        ttnn.deallocate(t)
                    if ref is None:
                        ref, rel = a, 0.0
                    else:
                        rel = float((a - ref).pow(2).mean().sqrt() / (ref.pow(2).mean().sqrt() + 1e-12))
                    def run():
                        o = call()
                        if o is not None:
                            for t in o:
                                ttnn.deallocate(t)
                    run(); ttnn.synchronize_device(dev)
                    with clocksample.during(period=0.05) as clk:
                        t0 = time.perf_counter()
                        for _ in range(10):
                            run()
                        ttnn.synchronize_device(dev)
                        ms = 1000.0 * (time.perf_counter() - t0) / 10
                    sm = clk.summary()
                    aiclk = next(iter(sm.values())).get("median", 0) if sm else 0
                    gbs = nbytes / (ms / 1000.0) / 1e9
                    print(f"  {fid_name:5s} w8={int(w8)}: {ms:6.3f} ms/call  fold={ms*ncalls/1000:5.2f} s  "
                          f"{gbs:6.1f} GB/s  aiclk={aiclk:.0f}  rel_rms_vs_HiFi3w8={rel:.5f}", flush=True)
                for t in (wp_t, wg_t, wgo_t):
                    ttnn.deallocate(t)
            except Exception as e:
                print(f"  {fid_name:5s} w8={int(w8)}: FAILED {type(e).__name__}: {str(e)[:160]}", flush=True)
    T.T1_WSTREAM = saved_ws
    ttnn.deallocate(x)

print("\n=== T1_BOUND DONE ===", flush=True)
