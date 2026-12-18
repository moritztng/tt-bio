"""How much headroom does Mol-1's T1 actually have on Blackhole, priced in ARITHMETIC?

The row has been reading T1 as "108.5 GB/s against a 227.8 GB/s projection ceiling", i.e. 2x of headroom.
That comparison prices T1's DRAM bytes against a projection's DRAM bytes, but T1 is FUSED: one pass over
the pair tensor carries five c_z x c_z projections (p_a, g_a, p_b, g_b, g_out) and the 2*c_z intermediates
never reach DRAM, so its byte count is small BY DESIGN and its GB/s understates it.

This prices the same call in FLOP and compares it, in one session on one chip, against:
  1. a stock `ttnn.linear` of the same projection shape (what an unfused pass costs),
  2. a large square matmul (the part's practical matmul peak at each fidelity),
  3. a straight copy of the pair tensor (the practical DRAM ceiling).

Then "T1 has 2x of headroom" is either confirmed or retired with a measured number behind it.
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
from tt_bio import tenstorrent as TT, trimul_tail as T

dev = TT.get_device()
g = dev.compute_with_storage_grid_size()
GRID = (g.x, g.y)
print(f"Device grid={GRID}  ({GRID[0]*GRID[1]} cores)", flush=True)
torch.manual_seed(0)
S = 512
M = S * S
LEVS = {"trimul_t1", "trimul_t1_c320", "trimul_t1_c448", "trimul_t1_lnpass", "trimul_t1_hrr",
        "trimul_t1_il4", "trimul_t1_il4g", "trimul_t1_fgate", "trimul_t1b8", "trimul_t1b8_near",
        "trimul_t1w8", "trimul_t1g8", "trimul_t1split"}
FIDS = (("HiFi3", ttnn.MathFidelity.HiFi3), ("HiFi2", ttnn.MathFidelity.HiFi2), ("LoFi", ttnn.MathFidelity.LoFi))

def to_tt(t, dt=ttnn.bfloat16):
    return ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)

def timed(fn, reps=10):
    fn(); ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    ttnn.synchronize_device(dev)
    return 1000.0 * (time.perf_counter() - t0) / reps

print("\n=== 1. T1 fused_in_ln, priced in FLOP (5 x c_z^2 MAC per row: p_a, g_a, p_b, g_b, g_out) ===", flush=True)
t1_tflops = {}
for C in (320, 448):
    ln_w, ln_b = to_tt(torch.ones(1, C, dtype=torch.bfloat16)), to_tt(torch.zeros(1, C, dtype=torch.bfloat16))
    wpT, wgT, wgo = T.t1_host_weights(torch.randn(C, 2*C, dtype=torch.bfloat16) * (C ** -0.5),
                                      torch.randn(C, 2*C, dtype=torch.bfloat16) * (C ** -0.5),
                                      torch.randn(C, C, dtype=torch.bfloat16) * (C ** -0.5))
    wp_t, wg_t, wgo_t = to_tt(wpT, ttnn.bfloat8_b), to_tt(wgT, ttnn.bfloat8_b), to_tt(wgo, ttnn.bfloat8_b)
    x = to_tt(torch.randn(1, S, S, C, dtype=torch.bfloat16) * 0.5)
    saved = T.T1_WSTREAM
    T.T1_WSTREAM = 1
    flop = 2.0 * M * 5 * C * C
    for fname, fid in FIDS:
        ckc = (fid, True, False, False)
        def call():
            with TT.levers(frozenset(LEVS)):
                return T.fused_in_ln(x, ln_w, ln_b, wp_t, wg_t, wgo_t, ckc, GRID,
                                     mask=None, b8=True, g8=True, fg=True, sp=True, b8_near=True)
        o = call()
        if o is None:
            print(f"  C={C} {fname}: DECLINED", flush=True)
            continue
        nbytes = sum(int(t.volume()) * (1 if t.dtype == ttnn.bfloat8_b else 2) for t in (x,) + tuple(o))
        for t in o: ttnn.deallocate(t)
        def run():
            r = call()
            if r is not None:
                for t in r: ttnn.deallocate(t)
        ms = timed(run)
        tf = flop / (ms / 1000.0) / 1e12
        t1_tflops[(C, fname)] = tf
        print(f"  C={C} {fname}: {ms:6.3f} ms/call  {tf:6.1f} TFLOP/s  {nbytes/(ms/1000.0)/1e9:6.1f} GB/s", flush=True)
    T.T1_WSTREAM = saved
    ttnn.deallocate(x)
    for t in (wp_t, wg_t, wgo_t, ln_w, ln_b): ttnn.deallocate(t)

print("\n=== 2. stock ttnn.linear, same M and K, N = 2*c_z (one unfused projection pass) ===", flush=True)
for C in (320, 448):
    x2 = to_tt(torch.randn(1, 1, M, C, dtype=torch.bfloat16) * 0.5)
    w2 = to_tt(torch.randn(C, 2 * C, dtype=torch.bfloat16) * (C ** -0.5), ttnn.bfloat8_b)
    flop = 2.0 * M * C * 2 * C
    for fname, fid in FIDS:
        try:
            ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=fid,
                                                         math_approx_mode=True, fp32_dest_acc_en=False,
                                                         packer_l1_acc=True)
            def run():
                o = ttnn.linear(x2, w2, compute_kernel_config=ckc, dtype=ttnn.bfloat16)
                ttnn.deallocate(o)
            ms = timed(run, 6)
            byt = M * C * 2 + M * 2 * C * 2
            print(f"  C={C} {fname}: {ms:6.3f} ms/call  {flop/(ms/1000.0)/1e12:6.1f} TFLOP/s  "
                  f"{byt/(ms/1000.0)/1e9:6.1f} GB/s", flush=True)
        except Exception as e:
            print(f"  C={C} {fname}: FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
    ttnn.deallocate(x2); ttnn.deallocate(w2)

print("\n=== 3. practical matmul peak: square 4096x4096x4096, bf16 x bfp8 ===", flush=True)
N = 4096
xa = to_tt(torch.randn(1, 1, N, N, dtype=torch.bfloat16) * 0.1)
wa = to_tt(torch.randn(N, N, dtype=torch.bfloat16) * 0.05, ttnn.bfloat8_b)
for fname, fid in FIDS:
    try:
        ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=fid, math_approx_mode=True,
                                                     fp32_dest_acc_en=False, packer_l1_acc=True)
        def run():
            o = ttnn.matmul(xa, wa, compute_kernel_config=ckc, dtype=ttnn.bfloat16)
            ttnn.deallocate(o)
        ms = timed(run, 6)
        print(f"  {fname}: {ms:7.3f} ms  {2.0*N*N*N/(ms/1000.0)/1e12:6.1f} TFLOP/s", flush=True)
    except Exception as e:
        print(f"  {fname}: FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
ttnn.deallocate(xa); ttnn.deallocate(wa)

print("\n=== 4. practical DRAM ceiling: straight copy of the pair tensor ===", flush=True)
for C in (320, 448):
    xc = to_tt(torch.randn(1, S, S, C, dtype=torch.bfloat16) * 0.5)
    def run():
        o = ttnn.clone(xc)
        ttnn.deallocate(o)
    try:
        ms = timed(run, 8)
        print(f"  C={C} copy: {ms:6.3f} ms  {2*M*C*2/(ms/1000.0)/1e9:6.1f} GB/s", flush=True)
    except Exception as e:
        print(f"  C={C} copy: FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
    ttnn.deallocate(xc)

print("\n=== T1_ROOFLINE DONE ===", flush=True)
