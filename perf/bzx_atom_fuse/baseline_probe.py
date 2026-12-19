#!/usr/bin/env python3
"""Baseline traced device timing & decomposition for bzx-atom-fuse (L4 + L6) on p150a."""
from __future__ import annotations

import json, math, os, statistics as st, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TT_BIO_LEASE_HOLDER", "worker:bzx-atom-fuse")

import ttnn
import tt_bio.tenstorrent as T
from tt_bio import boltz2 as B2
from tt_bio import pair_trans_pb as PTPB
from tt_bio import dit_ew_f32 as DEW
from tt_bio import sdpa_generic as SG


def opened_nodes():
    out = set()
    for fd in os.listdir("/proc/self/fd"):
        try:
            t = os.readlink(f"/proc/self/fd/{fd}")
            if t.startswith("/dev/tenstorrent/"):
                out.add(int(t.rsplit("/", 1)[1]))
        except OSError:
            pass
    return sorted(out)


def aiclk(nodes):
    vals = []
    for n in nodes:
        try:
            v = int(Path(f"/sys/class/tenstorrent/tenstorrent!{n}/tt_aiclk").read_text().split()[0])
            if 100 <= v <= 3000:
                vals.append(v)
        except Exception:
            pass
    return min(vals) if vals else None


def trace_us(dev, fn, nodes, reps=7, target_s=0.015, free_out=True):
    """Exact traced device duration in microseconds (median over `reps` bursts)."""
    o0 = fn()
    ttnn.synchronize_device(dev)
    if free_out and isinstance(o0, ttnn.Tensor):
        ttnn.deallocate(o0)
    elif free_out and isinstance(o0, (tuple, list)):
        for x in o0:
            if isinstance(x, ttnn.Tensor):
                ttnn.deallocate(x)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    o = fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    dt1 = max(time.perf_counter() - t0, 1e-6)
    k = max(2, min(80, math.ceil(target_s / dt1)))
    per, clks = [], []
    for _ in range(reps):
        ttnn.synchronize_device(dev)
        ts = time.perf_counter()
        for _ in range(k):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        per.append((time.perf_counter() - ts) * 1e6 / k)
        c = aiclk(nodes)
        if c:
            clks.append(c)
    ttnn.release_trace(dev, tid)
    if free_out and isinstance(o, ttnn.Tensor):
        ttnn.deallocate(o)
    elif free_out and isinstance(o, (tuple, list)):
        for x in o:
            if isinstance(x, ttnn.Tensor):
                ttnn.deallocate(x)
    return round(st.median(per), 2), round(max(per) - min(per), 2), (min(clks) if clks else None)


def synced_ms(dev, fn, nodes, reps=7, k=3):
    o0 = fn()
    ttnn.synchronize_device(dev)
    if isinstance(o0, ttnn.Tensor):
        ttnn.deallocate(o0)
    elif isinstance(o0, (tuple, list)):
        for x in o0:
            if isinstance(x, ttnn.Tensor):
                ttnn.deallocate(x)
    per, clks = [], []
    for _ in range(reps):
        ttnn.synchronize_device(dev)
        ts = time.perf_counter()
        outs = [fn() for _ in range(k)]
        ttnn.synchronize_device(dev)
        per.append((time.perf_counter() - ts) * 1e3 / k)
        c = aiclk(nodes)
        if c:
            clks.append(c)
        for o in outs:
            if isinstance(o, ttnn.Tensor):
                ttnn.deallocate(o)
            elif isinstance(o, (tuple, list)):
                for x in o:
                    if isinstance(x, ttnn.Tensor):
                        ttnn.deallocate(x)
    return round(st.median(per), 3), round(max(per) - min(per), 3), (min(clks) if clks else None)


def main():
    torch.manual_seed(0)
    dev = T.get_device(trace="diffusion")
    nodes = opened_nodes()
    g = dev.compute_with_storage_grid_size()
    print(f"Device grid: {g.x}x{g.y} ({g.x*g.y} cores), nodes={nodes}, load={open('/proc/loadavg').read().split()[:3]}", flush=True)
    ckc_h4 = ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True)
    ckc_h2 = ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True)
    up = lambda t, dt=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(
        t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
    res = {"grid": [g.x, g.y], "nodes": nodes}

    # --- 1. L4a: 4480x768 glue matmul ---
    print("\n=== L4a: Glue matmul [1, 4480, 128] @ [128, 768] + ReLU ===", flush=True)
    q_pt = torch.randn(1, 4480, 128) * 0.5
    w_pt = torch.randn(128, 768) * 0.1
    q = up(q_pt)
    w_bf16 = up(w_pt)
    w_bfp8 = up(w_pt, dt=ttnn.bfloat8_b)
    ref_a2t = ttnn.to_torch(ttnn.linear(q, w_bf16, compute_kernel_config=ckc_h4, activation="relu", core_grid=T.CORE_GRID_MAIN))
    ref_f64 = torch.relu(q_pt.bfloat16().double() @ w_pt.bfloat16().double())

    pc_8x10 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(8, 10),
        in0_block_w=4, out_subblock_h=1, out_subblock_w=3,
        out_block_h=14, out_block_w=3, per_core_M=14, per_core_N=3,
        transpose_mcast=False, fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU))
    pc_11x10_t = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
        in0_block_w=4, out_subblock_h=1, out_subblock_w=3,
        out_block_h=14, out_block_w=3, per_core_M=14, per_core_N=3,
        transpose_mcast=False, fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU))
    # Also test dense a2t matmul [1, 768, 4480] @ [1, 4480, 512]
    a4480 = up(torch.randn(1, 4480, 768) * 0.1)
    a2t_m = up(torch.randn(1, 4480, 512) * 0.01)
    l4a = {}
    for name, fn in [
        ("ship_h4_auto", lambda: ttnn.linear(q, w_bf16, compute_kernel_config=ckc_h4, activation="relu", core_grid=T.CORE_GRID_MAIN)),
        ("8x10_kb4_h4", lambda: ttnn.linear(q, w_bf16, compute_kernel_config=ckc_h4, program_config=pc_8x10)),
        ("8x10_kb4_h2", lambda: ttnn.linear(q, w_bf16, compute_kernel_config=ckc_h2, program_config=pc_8x10)),
        ("8x10_kb4_h2_b8", lambda: ttnn.linear(q, w_bfp8, compute_kernel_config=ckc_h2, program_config=pc_8x10)),
        ("dense_a2t_mm", lambda: ttnn.matmul(a4480, a2t_m, transpose_a=True, compute_kernel_config=ckc_h4)),
    ]:
        o = ttnn.to_torch(fn())
        us, sp, clk = trace_us(dev, fn, nodes)
        rel = float((o.double() - ref_f64).norm() / ref_f64.norm()) if o.shape == ref_f64.shape else -1.0
        l4a[name] = {"us": us, "spread": sp, "aiclk": clk, "exact": (bool(torch.equal(o, ref_a2t)) if o.shape == ref_a2t.shape else False), "rel_f64": round(rel, 6)}
        print(f"  {name:18s}: {us:7.2f} us (sp {sp:5.2f}, clk {clk}), exact={l4a[name]['exact']}, rel_f64={rel:.6f}", flush=True)
    res["l4a_a2t"] = l4a
    for t in (q, w_bf16, w_bfp8, a4480, a2t_m):
        ttnn.deallocate(t)

    # --- 2. L4c: Atom DiT 1 layer op breakdown (B=1, K=140, W=32, D=128) ---
    print("\n=== L4c: Atom DiT 1 layer ([1, 140, 32, 128]) op breakdown ===", flush=True)
    K, W, D, H, dh, L, Wk = 140, 32, 128, 4, 32, 64, 160
    F_rows = 2 * L + K * W
    a4 = up(torch.randn(1, K, W, D) * 0.5)
    sh4 = up(torch.randn(1, K, W, D) * 0.1)
    sc4 = up(torch.sigmoid(torch.randn(1, K, W, D)))
    so4 = up(torch.sigmoid(torch.randn(1, K, W, D)))
    zeros_f = ttnn.zeros((1, L, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    w_qkv = up(torch.randn(D, 3 * D) * 0.1)
    b_qkv = up(torch.randn(1, 3 * D) * 0.1)
    w_g = up(torch.randn(D, D) * 0.1)
    w_o = up(torch.randn(D, D) * 0.1)
    w_sw = up(torch.randn(D, 2 * D) * 0.1)
    w_gt = up(torch.randn(D, 2 * D) * 0.1)
    w_ab = up(torch.randn(D, 2 * D) * 0.1)
    w_ba = up(torch.randn(2 * D, D) * 0.1)
    bias_kvw = up(torch.randn(1, H * K, W, Wk) * 0.1)
    l1 = ttnn.L1_MEMORY_CONFIG

    def run_atom_layer():
        # Attn AdaLN
        an = ttnn.layer_norm(a4, epsilon=1e-5, compute_kernel_config=ckc_h4, memory_config=l1)
        b_in = ttnn.addcmul(sh4, an, sc4, value=1.0, memory_config=l1)
        ttnn.deallocate(an)
        # _atom_kvw
        xs = ttnn.concat([zeros_f, ttnn.reshape(b_in, (1, K * W, D)), zeros_f], dim=1, memory_config=l1)
        qkv = ttnn.linear(xs, w_qkv, bias=b_qkv, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, dtype=ttnn.bfloat16, memory_config=l1)
        ttnn.deallocate(xs)
        q_, k_, v_ = ttnn.experimental.nlp_create_qkv_heads(ttnn.reshape(qkv, (1, 1, F_rows, 3 * D)), num_heads=H, num_kv_heads=H, transpose_k_heads=False, memory_config=l1)
        ttnn.deallocate(qkv)
        q_, k_, v_ = (ttnn.reshape(t, (1, H, F_rows, dh)) for t in (q_, k_, v_))
        o = ttnn.allocate_tensor_on_device(ttnn.Shape([1, H * K, W, dh]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, l1)
        SG.sdpa(dev, q_, k_, v_, bias_kvw, o, W, Wk, (g.x, g.y), T._ATOM_KVW_CKC, dh ** -0.5, kv_window=(K, Wk, L, W))
        for t in (q_, k_, v_):
            ttnn.deallocate(t)
        o = ttnn.experimental.nlp_concat_heads(ttnn.reshape(o, (1, H, K * W, dh)), memory_config=l1)
        o = ttnn.reshape(o, (1, K, W, D))
        # _gate_out
        gt = ttnn.linear(b_in, w_g, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=l1)
        ttnn.deallocate(b_in)
        o = DEW.mul_sigmoid_inplace(o, gt)
        ttnn.deallocate(gt)
        b_out = ttnn.linear(o, w_o, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=l1)
        ttnn.deallocate(o)
        a1 = ttnn.addcmul(a4, so4, b_out, value=1.0)
        ttnn.deallocate(b_out)
        # Trans AdaLN
        an2 = ttnn.layer_norm(a1, epsilon=1e-5, compute_kernel_config=ckc_h4, memory_config=l1)
        h = ttnn.addcmul(sh4, an2, sc4, value=1.0, memory_config=l1)
        ttnn.deallocate(an2)
        # Transition
        a_sw = ttnn.linear(h, w_sw, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=l1)
        a_gt = ttnn.linear(h, w_gt, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=l1)
        a_ab = ttnn.linear(h, w_ab, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=l1)
        ttnn.deallocate(h)
        bh = DEW.swiglu3_inplace(a_sw, a_ab, a_gt)
        ttnn.deallocate(a_gt)
        ttnn.deallocate(a_ab)
        ba = ttnn.linear(bh, w_ba, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=l1)
        ttnn.deallocate(bh)
        a2 = ttnn.addcmul(a1, so4, ba, value=1.0)
        ttnn.deallocate(ba)
        ttnn.deallocate(a1)
        return a2

    full_us, full_sp, full_clk = trace_us(dev, run_atom_layer, nodes)
    print(f"  FULL 1 atom layer (19 progs): {full_us:7.2f} us (sp {full_sp}, clk {full_clk}) -> x6x200 = {full_us*6*200/1e6:.3f} s/fold", flush=True)

    # Individual op times
    an_l1 = ttnn.layer_norm(a4, epsilon=1e-5, compute_kernel_config=ckc_h4, memory_config=l1)
    xs_l1 = ttnn.concat([zeros_f, ttnn.reshape(an_l1, (1, K * W, D)), zeros_f], dim=1, memory_config=l1)
    qkv_l1 = ttnn.linear(xs_l1, w_qkv, bias=b_qkv, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, dtype=ttnn.bfloat16, memory_config=l1)
    q_, k_, v_ = ttnn.experimental.nlp_create_qkv_heads(ttnn.reshape(qkv_l1, (1, 1, F_rows, 3 * D)), num_heads=H, num_kv_heads=H, transpose_k_heads=False, memory_config=l1)
    q_, k_, v_ = (ttnn.reshape(t, (1, H, F_rows, dh)) for t in (q_, k_, v_))
    o_sdpa = ttnn.allocate_tensor_on_device(ttnn.Shape([1, H * K, W, dh]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, l1)
    SG.sdpa(dev, q_, k_, v_, bias_kvw, o_sdpa, W, Wk, (g.x, g.y), T._ATOM_KVW_CKC, dh ** -0.5, kv_window=(K, Wk, L, W))
    h256 = ttnn.linear(an_l1, w_sw, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=l1)
    h256_b = ttnn.linear(an_l1, w_gt, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=l1)
    h256_c = ttnn.linear(an_l1, w_ab, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=l1)

    ops_tbl = [
        ("layer_norm_dram2l1", lambda: ttnn.layer_norm(a4, epsilon=1e-5, compute_kernel_config=ckc_h4, memory_config=l1), 2),
        ("addcmul_l1", lambda: ttnn.addcmul(sh4, an_l1, sc4, value=1.0, memory_config=l1), 2),
        ("concat_frame", lambda: ttnn.concat([zeros_f, ttnn.reshape(an_l1, (1, K * W, D)), zeros_f], dim=1, memory_config=l1), 1),
        ("qkv_lin_4608x384", lambda: ttnn.linear(xs_l1, w_qkv, bias=b_qkv, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, dtype=ttnn.bfloat16, memory_config=l1), 1),
        ("create_qkv_heads", lambda: ttnn.experimental.nlp_create_qkv_heads(ttnn.reshape(qkv_l1, (1, 1, F_rows, 3 * D)), num_heads=H, num_kv_heads=H, transpose_k_heads=False, memory_config=l1), 1),
        ("sdpa_kv_window", lambda: (SG.sdpa(dev, q_, k_, v_, bias_kvw, o_sdpa, W, Wk, (g.x, g.y), T._ATOM_KVW_CKC, dh ** -0.5, kv_window=(K, Wk, L, W)), None)[1], 1),
        ("concat_heads", lambda: ttnn.experimental.nlp_concat_heads(ttnn.reshape(o_sdpa, (1, H, K * W, dh)), memory_config=l1), 1),
        ("gate_proj_128x128", lambda: ttnn.linear(an_l1, w_g, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=l1), 1),
        ("mul_sigmoid_ew", lambda: DEW.mul_sigmoid_inplace(an_l1, an_l1), 1),
        ("o_proj_128x128", lambda: ttnn.linear(an_l1, w_o, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=l1), 1),
        ("addcmul_dram", lambda: ttnn.addcmul(a4, so4, an_l1, value=1.0), 2),
        ("trans_128x256", lambda: ttnn.linear(an_l1, w_sw, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=l1), 3),
        ("swiglu3_ew", lambda: DEW.swiglu3_inplace(h256, h256_b, h256_c), 1),
        ("trans_256x128", lambda: ttnn.linear(h256, w_ba, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=l1), 1),
    ]
    l4c_ops = {}
    sum_us = 0.0
    for nm, fn, mult in ops_tbl:
        free_o = nm not in ("sdpa_kv_window", "mul_sigmoid_ew", "swiglu3_ew")
        us, sp, clk = trace_us(dev, fn, nodes, free_out=free_o)
        l4c_ops[nm] = {"us": us, "mult": mult, "total_us": round(us * mult, 2), "clk": clk}
        sum_us += us * mult
        print(f"  {nm:20s}: {us:6.2f} us x{mult} = {us*mult:6.2f} us (clk {clk})", flush=True)
    print(f"  SUM of isolated ops = {sum_us:.2f} us vs FULL layer = {full_us:.2f} us (x6x200 = {full_us*1.2/1e3:.3f} s/fold)", flush=True)
    res["l4c_atom"] = {"full_layer_us": full_us, "full_layer_clk": full_clk, "sum_isolated_us": round(sum_us, 2), "ops": l4c_ops}
    for t in (an_l1, xs_l1, qkv_l1, q_, k_, v_, o_sdpa, h256, h256_b, h256_c, a4, sh4, sc4, so4, zeros_f, w_qkv, b_qkv, w_g, w_o, w_sw, w_gt, w_ab, w_ba, bias_kvw):
        ttnn.deallocate(t)

    # --- 3. L4b: cond (18 ops) + s_to_a ---
    print("\n=== L4b: cond (fourier + 2x Transition[1,512,384]) + s_to_a ===", flush=True)
    t_in = up(torch.randn(1, 1))
    s_cond = up(torch.randn(1, 512, 384) * 0.5)
    f_w1 = up(torch.randn(1, 256) * 0.1)  # padded 32x256
    f_b1 = up(torch.randn(1, 256) * 0.1)
    f_nw = up(torch.ones(1, 256))
    f_nb = up(torch.zeros(1, 256))
    f_w2 = up(torch.randn(256, 384) * 0.1)
    tr_nw = up(torch.ones(1, 384))
    tr_nb = up(torch.zeros(1, 384))
    tr_w1 = up(torch.randn(384, 768) * 0.1)
    tr_w2 = up(torch.randn(384, 768) * 0.1)
    tr_w3 = up(torch.randn(768, 384) * 0.1)
    s2a_w = up(torch.randn(384, 768) * 0.1)

    def run_cond_s2a():
        f = ttnn.linear(t_in, f_w1, bias=f_b1, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN)
        f = ttnn.multiply(f, 2 * math.pi)
        f = ttnn.cos(f)
        f = ttnn.layer_norm(f, weight=f_nw, bias=f_nb, epsilon=1e-5, compute_kernel_config=ckc_h4)
        f = ttnn.linear(f, f_w2, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN)
        s = ttnn.add(s_cond, ttnn.unsqueeze(f, 1))
        ttnn.deallocate(f)
        for _ in range(2):
            xn = ttnn.layer_norm(s, weight=tr_nw, bias=tr_nb, epsilon=1e-5, compute_kernel_config=ckc_h4)
            u1 = ttnn.linear(xn, tr_w1, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, activation="silu")
            u2 = ttnn.linear(xn, tr_w2, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN)
            ttnn.deallocate(xn)
            u = ttnn.multiply_(u1, u2)
            ttnn.deallocate(u2)
            u3 = ttnn.linear(u, tr_w3, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN)
            ttnn.deallocate(u)
            sn = ttnn.add(s, u3)
            ttnn.deallocate(u3)
            ttnn.deallocate(s)
            s = sn
        sn2 = ttnn.layer_norm(s, weight=tr_nw, bias=tr_nb, epsilon=1e-5, compute_kernel_config=ckc_h4)
        s2a = ttnn.linear(sn2, s2a_w, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN)
        ttnn.deallocate(sn2)
        ttnn.deallocate(s)
        return s2a

    c_us, c_sp, c_clk = trace_us(dev, run_cond_s2a, nodes)
    print(f"  FULL cond + s_to_a (20 progs): {c_us:7.2f} us (sp {c_sp}, clk {c_clk}) -> x200 = {c_us*200/1e6:.3f} s/fold", flush=True)
    res["l4b_cond_s2a"] = {"us": c_us, "spread": c_sp, "clk": c_clk, "s_per_fold": round(c_us * 200 / 1e6, 4)}
    for t in (t_in, s_cond, f_w1, f_b1, f_nw, f_nb, f_w2, tr_nw, tr_nb, tr_w1, tr_w2, tr_w3, s2a_w):
        ttnn.deallocate(t)

    # --- 4. L6a: OuterProductMean S=35, I=J=512, C=D=32, c_z=128 ---
    print("\n=== L6a: OuterProductMean S=35, I=J=512, c_z=128 (16 calls/fold) ===", flush=True)
    with T.levers(B2.BH_LEVERS_NORMAL):
        sd_opm = {
            "norm.weight": torch.ones(64), "norm.bias": torch.zeros(64),
            "proj_a.weight": torch.randn(32, 64) * 0.1,
            "proj_b.weight": torch.randn(32, 64) * 0.1,
            "proj_o.weight": torch.randn(128, 1024) * 0.05,
            "proj_o.bias": torch.randn(128) * 0.1,
        }
        opm = T.OuterProductMean(sd_opm, ckc_h4)
        x_msa = up(torch.randn(1, 35, 512, 64) * 0.5)
        z_res = up(torch.randn(1, 512, 512, 128) * 0.5)
        ms, sp, clk = synced_ms(dev, lambda: opm(x_msa, n_msa=35, residual=z_res, residual_inplace=False), nodes, reps=7, k=2)
        print(f"  OPM S=35 current: {ms:.3f} ms/call (sp {sp}, clk {clk}) -> x16 = {ms*16/1e3:.4f} s/fold", flush=True)
        res["l6a_opm_s35"] = {"ms": ms, "spread": sp, "clk": clk, "s_per_fold_x16": round(ms * 16 / 1e3, 4)}
        ttnn.deallocate(x_msa)
        ttnn.deallocate(z_res)

    # --- 5. L6b: pair_trans_pb S=512, C=128, H=512 (288 calls/fold) ---
    print("\n=== L6b: pair_trans_pb S=512, C=128, H=512 (stage ablation) ===", flush=True)
    z_p = up(torch.randn(1, 512, 512, 128) * 0.5)
    w12, w3 = PTPB.weights(torch.randn(128, 512) * 0.05, torch.randn(128, 512) * 0.05, torch.randn(512, 128) * 0.05, dev)
    nw = up(torch.ones(1, 1, 1, 128))
    nb = up(torch.zeros(1, 1, 1, 128))
    pb_w = PTPB.fold_pb_weights(torch.ones(128), torch.zeros(128), torch.randn(128, 16) * 0.1, dev)
    grid_t = (g.x, g.y)
    l6b = {}
    for label, pb_arg, sm in [
        ("full_with_pb", pb_w, 63),
        ("full_no_pb", None, 63),
        ("no_silu_fc1(sm=61)", pb_w, 63 & ~2),
        ("no_fc2(sm=59)", pb_w, 63 & ~4),
        ("no_gate(sm=55)", pb_w, 63 & ~8),
        ("no_fc3(sm=47)", pb_w, 63 & ~16),
        ("no_ln(sm=62)", pb_w, 63 & ~1),
        ("io_only(sm=0)", pb_w, 0),
    ]:
        PTPB.STAGE_MASK = sm
        us, sp, clk = trace_us(dev, lambda pb_arg=pb_arg: PTPB.pair_trans_pb(
            z_p, w12, w3, nw, nb, grid_t, fidelity=ttnn.MathFidelity.HiFi2, resid=True, pb=pb_arg, pb_l1=True),
            nodes, reps=7, target_s=0.02)
        l6b[label] = {"us": us, "spread": sp, "clk": clk, "s_x288": round(us * 288 / 1e6, 4)}
        print(f"  {label:20s}: {us:7.2f} us/call (sp {sp:5.2f}, clk {clk}) -> x288 = {us*288/1e6:.4f} s/fold", flush=True)
    PTPB.STAGE_MASK = 63
    res["l6b_ptpb"] = l6b
    for t in (z_p, w12, w3, nw, nb, pb_w[0], pb_w[1]):
        ttnn.deallocate(t)

    out_p = ROOT / "perf/bzx_atom_fuse/out/baseline_probe.json"
    out_p.write_text(json.dumps(res, indent=1) + "\n")
    print(f"\nWrote {out_p}", flush=True)


if __name__ == "__main__":
    main()
