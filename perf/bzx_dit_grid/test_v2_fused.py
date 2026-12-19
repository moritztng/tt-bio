#!/usr/bin/env python3
"""Verify bit-exactness (sig_gate=False and True) and measure v2 fc12g_b2a_8x12 + 8x12v3 o_proj."""
import sys, time, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "perf"))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn, clocksample
from tt_bio import dit_mcast, mm_gres, tenstorrent as T

torch.manual_seed(42)

def to_tt(t, dev, mc=ttnn.DRAM_MEMORY_CONFIG, dt=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)

def bench(dev, fn, n_ops=64):
    o = fn(); ttnn.synchronize_device(dev); ttnn.deallocate(o)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(n_ops):
        o = fn(); ttnn.deallocate(o)
    ttnn.end_trace_capture(dev, tid, cq_id=0); ttnn.synchronize_device(dev)
    for _ in range(4): ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    ts = []
    with clocksample.during(period=0.15) as clk:
        t0a = time.perf_counter()
        while len(ts) < 20 or (time.perf_counter() - t0a) < 0.4:
            t0 = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            ts.append((time.perf_counter() - t0) * 1e6 / n_ops)
    s = clk.summary()
    aiclk = next(iter(s.values())).get("med", 0) if s else 0
    ttnn.release_trace(dev, tid)
    return round(st.median(ts), 3), round(min(ts), 3), aiclk

def cmp(tag, out_t, ref_t, f64_ref):
    o = ttnn.to_torch(out_t).float()
    r = ttnn.to_torch(ref_t).float()
    eq = torch.equal(ttnn.to_torch(out_t), ttnn.to_torch(ref_t))
    md = (o - r).abs().max().item()
    f64_rms = ((o.double() - f64_ref).pow(2).mean().sqrt() / f64_ref.pow(2).mean().sqrt()).item()
    print(f"  [PARITY] {tag:28s}: eq={str(eq):5s} md={md:.6g} f64_rel_rms={f64_rms:.6f}", flush=True)

def main():
    dev = T.get_device()
    T._ACTIVE_LEVERS = frozenset({"silu_f32", "dit_ew_f32", "dit_gres", "dit_gres_n3", "dit_gres_m2", "dit_shard", "dit_fc123g"})
    ckc_h2 = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
    ckc_lo = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)

    # ---- 1. o_proj parity + timing (sig_gate=False and sig_gate=True) ----
    xo_t = torch.randn(1, 512, 1024, dtype=torch.bfloat16) * 0.25
    wo_t = torch.randn(1024, 768, dtype=torch.bfloat16) * 0.05
    res_t = torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.5
    graw_t = torch.randn(1, 512, 12288, dtype=torch.bfloat16) * 0.7
    gsig_t = torch.sigmoid(graw_t)

    xo_l1 = to_tt(xo_t, dev, ttnn.L1_MEMORY_CONFIG)
    wo_b8 = to_tt(wo_t, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)
    res_l1 = to_tt(res_t, dev, ttnn.L1_MEMORY_CONFIG)
    graw_l1 = to_tt(graw_t, dev, ttnn.L1_MEMORY_CONFIG)
    gsig_l1 = to_tt(gsig_t, dev, ttnn.L1_MEMORY_CONFIG)
    gwin_raw = (graw_l1, 768, 768, None)
    gwin_sig = (gsig_l1, 768, 768, None)

    f64_o_sig = res_t.double() + torch.sigmoid(graw_t[:, :, 768:1536].double()) * (xo_t.double() @ wo_t.double())
    f64_o_nosig = res_t.double() + gsig_t[:, :, 768:1536].double() * (xo_t.double() @ wo_t.double())

    blk8 = (2, 4, 3, 1, 3)
    ref_o_nosig = mm_gres.matmul_gate_add(xo_l1, wo_b8, None, gwin_sig, res_l1, blk8, (8, 8), ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True, sig_gate=False)
    out_o_nosig = dit_mcast.matmul_gate_add_8x12v3(xo_l1, wo_b8, gwin_sig, res_l1, ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, kb=4, sig_gate=False)
    cmp("o_proj 8x12v3 sig=False", out_o_nosig, ref_o_nosig, f64_o_nosig)

    ref_o_sig = mm_gres.matmul_gate_add(xo_l1, wo_b8, None, gwin_raw, res_l1, blk8, (8, 8), ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True, sig_gate=True)
    out_o_sig = dit_mcast.matmul_gate_add_8x12v3(xo_l1, wo_b8, gwin_raw, res_l1, ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, kb=4, sig_gate=True)
    cmp("o_proj 8x12v3 sig=True", out_o_sig, ref_o_sig, f64_o_sig)

    print("=== o_proj timing (med, min, aiclk) ===", flush=True)
    print("  base mm_gres 8x8 sig=True :", bench(dev, lambda: mm_gres.matmul_gate_add(xo_l1, wo_b8, None, gwin_raw, res_l1, blk8, (8, 8), ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True, sig_gate=True)), flush=True)
    print("  8x12v3 kb=4      sig=True :", bench(dev, lambda: dit_mcast.matmul_gate_add_8x12v3(xo_l1, wo_b8, gwin_raw, res_l1, ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, kb=4, sig_gate=True)), flush=True)
    print("  8x12v3 kb=4      sig=False:", bench(dev, lambda: dit_mcast.matmul_gate_add_8x12v3(xo_l1, wo_b8, gwin_sig, res_l1, ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, kb=4, sig_gate=False)), flush=True)
    ttnn.deallocate(xo_l1); ttnn.deallocate(wo_b8); ttnn.deallocate(ref_o_nosig); ttnn.deallocate(out_o_nosig); ttnn.deallocate(ref_o_sig); ttnn.deallocate(out_o_sig)

    # ---- 2. fc12g -> b_to_a v2 parity + timing ----
    a_t = torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.25
    w_gt = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.05
    w_sw = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.05
    w_ab = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.05
    w_ba = torch.randn(1536, 768, dtype=torch.bfloat16) * 0.05

    a_l1 = to_tt(a_t, dev, ttnn.L1_MEMORY_CONFIG)
    w3_8 = to_tt(T._fc12_interleave(w_gt, w_sw, w_ab, gx=8), dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)
    w3_12 = to_tt(dit_mcast.interleave_w3_8x12(w_gt, w_sw, w_ab), dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)
    w_ba_b8 = to_tt(w_ba, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)

    h_f64 = (torch.nn.functional.silu(a_t.double() @ w_gt.double()) * (a_t.double() @ w_sw.double())) * (a_t.double() @ w_ab.double())
    f64_fb_sig = res_t.double() + torch.sigmoid(graw_t[:, :, 768:1536].double()) * (h_f64 @ w_ba.double())

    cores8 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))})
    mc_sh = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1,
                              ttnn.ShardSpec(cores8, [64, 192], ttnn.ShardOrientation.ROW_MAJOR))
    def run_base_fb(sig_gate=True):
        b = T._fc12g(a_l1, w3_8, mc_sh, 2, 6, 8, 8, 8, ckc_h2, a_l1.dtype, products=3, defines={"FC12G_MUL_SFPU": "1"})
        o = mm_gres.matmul_gate_add(b, w_ba_b8, None, gwin_raw if sig_gate else gwin_sig, res_l1, blk8, (8, 8), ckc_h2,
                                    memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True, sig_gate=sig_gate)
        ttnn.deallocate(b)
        return o

    ref_fb_nosig = run_base_fb(False)
    out_fb_nosig = dit_mcast.fc12g_b2a_8x12(a_l1, w3_12, w_ba_b8, gwin_sig, res_l1, ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, exact_partials=True, sig_gate=False)
    cmp("fc12g_b2a v2 exact sig=False", out_fb_nosig, ref_fb_nosig,
        res_t.double() + gsig_t[:, :, 768:1536].double() * (h_f64 @ w_ba.double()))

    ref_fb_sig = run_base_fb(True)
    out_fb_sig = dit_mcast.fc12g_b2a_8x12(a_l1, w3_12, w_ba_b8, gwin_raw, res_l1, ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, exact_partials=True, sig_gate=True)
    out_fb_f32 = dit_mcast.fc12g_b2a_8x12(a_l1, w3_12, w_ba_b8, gwin_raw, res_l1, ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, exact_partials=False, sig_gate=True)
    out_fb_fpu = dit_mcast.fc12g_b2a_8x12(a_l1, w3_12, w_ba_b8, gwin_raw, res_l1, ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, exact_partials=False, sig_gate=True, mul_fpu=True)
    out_fb_lo  = dit_mcast.fc12g_b2a_8x12(a_l1, w3_12, w_ba_b8, gwin_raw, res_l1, ckc_lo, memory_config=ttnn.L1_MEMORY_CONFIG, exact_partials=False, sig_gate=True, mul_fpu=True)
    cmp("base fc12g+b2a sig=True", ref_fb_sig, ref_fb_sig, f64_fb_sig)
    cmp("v2 exact       sig=True", out_fb_sig, ref_fb_sig, f64_fb_sig)
    cmp("v2 fullf32     sig=True", out_fb_f32, ref_fb_sig, f64_fb_sig)
    cmp("v2 mul_fpu h2  sig=True", out_fb_fpu, ref_fb_sig, f64_fb_sig)
    cmp("v2 mul_fpu lo  sig=True", out_fb_lo,  ref_fb_sig, f64_fb_sig)

    print("=== fc12g + b_to_a timing (med, min, aiclk) ===", flush=True)
    print("  base fc12g+b2a sig=True :", bench(dev, lambda: run_base_fb(True)), flush=True)
    print("  v2 exact       sig=True :", bench(dev, lambda: dit_mcast.fc12g_b2a_8x12(a_l1, w3_12, w_ba_b8, gwin_raw, res_l1, ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, exact_partials=True, sig_gate=True)), flush=True)
    print("  v2 fullf32     sig=True :", bench(dev, lambda: dit_mcast.fc12g_b2a_8x12(a_l1, w3_12, w_ba_b8, gwin_raw, res_l1, ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, exact_partials=False, sig_gate=True)), flush=True)
    print("  v2 mul_fpu h2  sig=True :", bench(dev, lambda: dit_mcast.fc12g_b2a_8x12(a_l1, w3_12, w_ba_b8, gwin_raw, res_l1, ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, exact_partials=False, sig_gate=True, mul_fpu=True)), flush=True)
    print("  v2 mul_fpu lo  sig=True :", bench(dev, lambda: dit_mcast.fc12g_b2a_8x12(a_l1, w3_12, w_ba_b8, gwin_raw, res_l1, ckc_lo, memory_config=ttnn.L1_MEMORY_CONFIG, exact_partials=False, sig_gate=True, mul_fpu=True)), flush=True)

if __name__ == "__main__":
    main()
