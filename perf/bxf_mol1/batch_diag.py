"""Does batching the Mol-1 trunk over B folds buy anything on Blackhole?

`Protenix.fold_many` runs the trunk once per target (B=1) and batches only the diffusion
sampler; its docstring says a batch axis buys nothing in the trunk. That claim was measured
on the pair transition and tri-attention, never on T1 (`fused_in_ln`), which is the single
biggest item in the Mol-1 BH fold (8.31 s of a 36.6 s B=1 fold, running at 108.5 GB/s against
a 227.8 GB/s measured projection ceiling).

Per shape this prints ms/call, ms/fold (= ms/call / B) and the projected s/fold, plus whether
the B>1 result is bit-identical to the B=1 one on member 0 (it must be, for batching to be a
free lever rather than a graded change).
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
from tt_bio import tenstorrent as TT, trimul_tail as T, pair_swiglu_ws as WS

dev = TT.get_device()
g = dev.compute_with_storage_grid_size()
GRID = (g.x, g.y)
print(f"Device grid={GRID}", flush=True)
torch.manual_seed(0)
S = 512

def to_tt(t, dt=ttnn.bfloat16):
    return ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)

def timed(fn, reps):
    fn()
    ttnn.synchronize_device(dev)
    with clocksample.during(period=0.05) as clk:
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        ttnn.synchronize_device(dev)
        ms = 1000.0 * (time.perf_counter() - t0) / reps
    sm = next(iter(clk.summary().values())) if clk.summary() else {}
    return ms, sm.get("median", 0)

CAND_T1 = {"trimul_t1", "trimul_t1_c320", "trimul_t1_c448", "trimul_t1_lnpass", "trimul_t1_hrr",
           "trimul_t1_il4", "trimul_t1_il4g", "trimul_t1_fgate", "trimul_t1b8", "trimul_t1b8_near",
           "trimul_t1w8", "trimul_t1g8", "trimul_t1split"}

print("\n=== PART A: T1 fused_in_ln, B = 1 / 2 / 4 ===", flush=True)
for C, ncalls, use_ws in [(320, 1600, True), (448, 320, True)]:
    ln_w = to_tt(torch.ones(1, C, dtype=torch.bfloat16))
    ln_b = to_tt(torch.zeros(1, C, dtype=torch.bfloat16))
    wp_h = torch.randn(C, 2 * C, dtype=torch.bfloat16) * (C ** -0.5)
    wg_h = torch.randn(C, 2 * C, dtype=torch.bfloat16) * (C ** -0.5)
    wgo_h = torch.randn(C, C, dtype=torch.bfloat16) * (C ** -0.5)
    wpT, wgT, wgo = T.t1_host_weights(wg_h, wp_h, wgo_h)
    wp_t, wg_t, wgo_t = to_tt(wpT, ttnn.bfloat8_b), to_tt(wgT, ttnn.bfloat8_b), to_tt(wgo, ttnn.bfloat8_b)
    ckc = (ttnn.MathFidelity.HiFi3, True, False, False)
    x1_h = torch.randn(1, S, S, C, dtype=torch.bfloat16) * 0.5
    ref0 = None
    for B in (1, 2, 4):
        try:
            x_h = x1_h.repeat(B, 1, 1, 1) if B > 1 else x1_h
            x = to_tt(x_h)
            m = to_tt(torch.ones(B, S, S, 1, dtype=torch.bfloat16))
            levs = set(CAND_T1)
            if use_ws:
                levs.add("trimul_t1_wstream")
            saved_ws = T.T1_WSTREAM
            T.T1_WSTREAM = 1 if use_ws else 0

            def call():
                with TT.levers(frozenset(levs)):
                    outs = T.fused_in_ln(x, ln_w, ln_b, wp_t, wg_t, wgo_t, ckc, GRID,
                                         mask=None, b8=True, g8=True, fg=True,
                                         sp=True, b8_near=True)
                if outs is None:
                    return None
                return outs

            outs = call()
            if outs is None:
                with TT.levers(frozenset(levs)):
                    why = T.t1_eligible(x, ln_w, ln_b, wp_t, wg_t, wgo_t, None)
                print(f"  C={C} B={B}: DECLINED why={why}", flush=True)
                T.T1_WSTREAM = saved_ws
                ttnn.deallocate(x); ttnn.deallocate(m)
                continue
            got = ttnn.to_torch(outs[0])[0:1].clone()
            for t in outs:
                ttnn.deallocate(t)
            if B == 1:
                ref0 = got
                eq = True
            else:
                eq = bool(torch.equal(ref0, got))
            reps = 10 if B == 1 else (8 if B == 2 else 6)

            def run():
                o = call()
                if o is not None:
                    for t in o:
                        ttnn.deallocate(t)

            ms, clk = timed(run, reps)
            T.T1_WSTREAM = saved_ws
            ttnn.deallocate(x); ttnn.deallocate(m)
            print(f"  C={C} B={B}: {ms:7.3f} ms/call  {ms/B:6.3f} ms/fold  "
                  f"fold={ms/B*ncalls/1000:5.2f} s  aiclk={clk:.0f}  bitexact_vs_B1={eq}", flush=True)
        except Exception as e:
            print(f"  C={C} B={B}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)

print("\n=== PART B: pair_swiglu_ws (trans_z), B = 1 / 2 / 4 ===", flush=True)
WS_LEV = "+ws_psilu+ws_lut2-ws_hsplit+ws_ln+ws_ln_resid+pair_ln+pair_ln_hm+ws_chain+ws_resid2"
for C, H, ncalls in [(320, 1280, 800), (448, 1792, 244)]:
    nw = to_tt((torch.randn(C, dtype=torch.bfloat16) * 0.5 + 1.0).view(1, C))
    nb = to_tt((torch.randn(C, dtype=torch.bfloat16) * 0.2).view(1, C))
    w1 = torch.randn(C, H, dtype=torch.bfloat16) * (C ** -0.5)
    w2 = torch.randn(C, H, dtype=torch.bfloat16) * (C ** -0.5)
    w3 = torch.randn(H, C, dtype=torch.bfloat16) * (H ** -0.5)
    ckc2 = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                  math_approx_mode=False, fp32_dest_acc_en=True,
                                                  packer_l1_acc=True)
    x1_h = torch.randn(1, S, S, C, dtype=torch.bfloat16) * 1.5
    ref0 = None
    for B in (1, 2, 4):
        try:
            with TT.levers(TT.parse_levers(WS_LEV)):
                parts = WS.weights(w1, w2, w3, dev, dtype=ttnn.bfloat8_b)
                x_h = x1_h.repeat(B, 1, 1, 1) if B > 1 else x1_h
                x = to_tt(x_h)

                def run():
                    o = TT.ws_swiglu(x, nw, nb, ckc2, parts, resid=None)
                    if o is not None and o is not x:
                        ttnn.deallocate(o)
                    return o

                o = TT.ws_swiglu(x, nw, nb, ckc2, parts, resid=None)
                if o is None:
                    print(f"  C={C} B={B}: DECLINED", flush=True)
                    ttnn.deallocate(x)
                    continue
                try:
                    got = ttnn.to_torch(o)[0:1].clone()
                    ttnn.deallocate(o)
                except Exception as e:
                    got, ref0 = None, None
                    print(f"  C={C} B={B}: read-back skipped ({type(e).__name__})", flush=True)
                eq = "?" if (got is None or ref0 is None) else (True if B == 1 else bool(torch.equal(ref0, got)))
                if B == 1 and got is not None:
                    ref0 = got
                reps = 10 if B == 1 else (8 if B == 2 else 6)
                ms, clk = timed(run, reps)
                ttnn.deallocate(x)
                for w12, w3t in parts:
                    ttnn.deallocate(w12); ttnn.deallocate(w3t)
            print(f"  C={C} B={B}: {ms:7.3f} ms/call  {ms/B:6.3f} ms/fold  "
                  f"fold={ms/B*ncalls/1000:5.2f} s  aiclk={clk:.0f}  bitexact_vs_B1={eq}", flush=True)
        except Exception as e:
            print(f"  C={C} B={B}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)

print("\n=== BATCH_DIAG DONE ===", flush=True)
