#!/usr/bin/env python3
"""Test parity (bit-exact & f64_rms) and clocked traced speed of 96-core dit_mcast_gres vs mm_gres."""
from __future__ import annotations
import statistics as st, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import torch, ttnn, clocksample
from tt_bio import dit_mcast, mm_gres, tenstorrent as T

torch.manual_seed(42)

def to_tt(t, dev, mc=ttnn.DRAM_MEMORY_CONFIG, dt=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)

def rel_rms(got, ref):
    g = got.float(); r = ref.float()
    return float((g - r).pow(2).mean().sqrt() / (r.pow(2).mean().sqrt() + 1e-12))

def bench_trace(dev, fn, n_ops=128):
    out = fn()
    ttnn.synchronize_device(dev)
    ttnn.deallocate(out)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(n_ops):
        o = fn()
        ttnn.deallocate(o)
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)
    for _ in range(4):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    times = []
    with clocksample.during(period=0.2) as clk:
        t0_all = time.perf_counter()
        while len(times) < 20 or (time.perf_counter() - t0_all) < 1.0:
            t0 = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            times.append((time.perf_counter() - t0) * 1e6 / n_ops)
    s = clk.summary().get(0, {})
    ttnn.release_trace(dev, tid)
    return round(st.median(times), 3), round(min(times), 3), s

def main():
    dev = T.get_device()
    ckc_h2 = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
    ckc_lo = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)

    res_t = torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.5
    gate_t = torch.sigmoid(torch.randn(1, 512, 12288, dtype=torch.bfloat16) * 0.5)
    resid_l1 = to_tt(res_t, dev, ttnn.L1_MEMORY_CONFIG)
    gate_l1 = to_tt(gate_t, dev, ttnn.L1_MEMORY_CONFIG)
    gwin = (gate_l1, 768, 768, None)

    for name, K in [("o_proj", 1024), ("b_to_a", 1536)]:
        x_t = torch.randn(1, 512, K, dtype=torch.bfloat16) * 0.25
        w_t = torch.randn(K, 768, dtype=torch.bfloat16) * 0.05
        ref_f64 = (res_t.double() + gate_t[:, :, 768:1536].double() * (x_t.double() @ w_t.double()))

        x_l1 = to_tt(x_t, dev, ttnn.L1_MEMORY_CONFIG)
        w_b8 = to_tt(w_t, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)
        w_b4 = to_tt(w_t, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat4_b)

        base_o = mm_gres.matmul_gate_add(x_l1, w_b8, None, gwin, resid_l1, (2,4,3,1,3), (8,8), ckc_h2,
                                         memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True)
        base_t = ttnn.to_torch(base_o)
        ttnn.deallocate(base_o)
        med, mn, clk = bench_trace(dev, lambda: mm_gres.matmul_gate_add(
            x_l1, w_b8, None, gwin, resid_l1, (2,4,3,1,3), (8,8), ckc_h2,
            memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True))
        print(f"{name} BASE mm_gres 8x8 h2_b8: med={med} us min={mn} us f64_rms={rel_rms(base_t, ref_f64):.6f} clk={clk}", flush=True)

        for tag, wv, ckc, kb in [
            ("96c_h2_b8_kb4", w_b8, ckc_h2, 4),
            ("96c_h2_b8_kb8", w_b8, ckc_h2, 8),
            ("96c_h2_b8_kb16", w_b8, ckc_h2, 16),
            ("96c_lo_b8_kb8", w_b8, ckc_lo, 8),
            ("96c_lo_b4_kb8", w_b4, ckc_lo, 8),
        ]:
            o = dit_mcast.matmul_gate_add_96(x_l1, wv, gwin, resid_l1, ckc,
                                             memory_config=ttnn.L1_MEMORY_CONFIG, kb=kb)
            gt = ttnn.to_torch(o)
            ttnn.deallocate(o)
            eq = bool(torch.equal(gt, base_t))
            md = float((gt.float() - base_t.float()).abs().max())
            med, mn, clk = bench_trace(dev, lambda wv=wv, ckc=ckc, kb=kb: dit_mcast.matmul_gate_add_96(
                x_l1, wv, gwin, resid_l1, ckc, memory_config=ttnn.L1_MEMORY_CONFIG, kb=kb))
            print(f"{name} {tag}: med={med} us min={mn} us eq={eq} max_diff={md:.6g} f64_rms={rel_rms(gt, ref_f64):.6f} clk={clk}", flush=True)

        ttnn.deallocate(x_l1); ttnn.deallocate(w_b8); ttnn.deallocate(w_b4)

if __name__ == "__main__":
    main()
