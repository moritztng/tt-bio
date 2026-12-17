"""Prototype correctness + roofline + ablation benchmark for trimul_t2_zgate on Blackhole."""
import os
import struct
import time
from pathlib import Path
import torch
import ttnn
from tt_bio import tenstorrent as TT, trimul_tail as T

TILE = 32
KDIR = Path(T.__file__).resolve().parent / "kernels" / "trimul_t2_zgate"


def _aiclk():
    try:
        from perf.bzg_kl_trimul.roofline_probe import clk
        return clk()
    except Exception:
        return None


def _rel64(got, ref):
    d = got.double() - ref
    return float(d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()), float(d.abs().max())


def _fold_w(w_t, g_t, b_t, center: bool):
    w = w_t.double()
    g = g_t.double()
    b = b_t.double()
    wg = w * g[:, None]
    if center:
        wg = wg - wg.sum(0, keepdim=True) / w.shape[0]
    bias = (b @ w).to(torch.bfloat16).reshape(1, 1, 1, -1).expand(1, 1, TILE, -1).contiguous()
    return wg.to(torch.bfloat16).contiguous(), bias


def _build_zgate(x, z, wp, wg, bp, bg, grid, eps, mb, sigpoly, fold, abl, defines):
    kt, nt = int(wp.shape[-2]) // TILE, int(wp.shape[-1]) // TILE
    rows = 1
    for d in x.padded_shape[:-1]:
        rows *= int(d)
    rows //= TILE
    nblocks = rows // mb
    gx, gy = grid
    ncores = gx * gy
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    rd_rt, wr_rt, cp_rt = [], [], []
    base = 0
    for idx in range(ncores):
        c = ttnn.CoreCoord(idx % gx, idx // gx)
        nb = nblocks // ncores + (1 if idx < nblocks % ncores else 0)
        m0 = base * mb
        base += nb
        rd_rt.append((c, [m0, nb]))
        wr_rt.append((c, [m0, nb]))
        cp_rt.append((c, [nb]))

    scaler = struct.unpack("<I", struct.pack("<f", 1.0 / (kt * TILE)))[0] >> 16
    scaler = (scaler << 16) | scaler
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]

    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    rd_cta = ([kt, nt, mb, scaler, eps_bits, abl]
              + list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
              + list(ttnn.TensorAccessorArgs(z).get_compile_time_args())
              + list(ttnn.TensorAccessorArgs(wp).get_compile_time_args())
              + list(ttnn.TensorAccessorArgs(wg).get_compile_time_args())
              + list(ttnn.TensorAccessorArgs(bp).get_compile_time_args())
              + list(ttnn.TensorAccessorArgs(bg).get_compile_time_args()))
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "reader.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=rd_cta,
        common_runtime_args=[x.buffer_address(), z.buffer_address(), wp.buffer_address(),
                             wg.buffer_address(), bp.buffer_address(), bg.buffer_address()],
        runtime_args=rd_rt, defines=defines, config=ttnn.ReaderConfigDescriptor())
    wr_cta = [nt, mb, abl] + list(ttnn.TensorAccessorArgs(z).get_compile_time_args())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "writer.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=wr_cta, common_runtime_args=[z.buffer_address()],
        runtime_args=wr_rt, defines=defines, config=ttnn.WriterConfigDescriptor())
    ccfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
        math_approx_mode=False, dst_full_sync_en=False)
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "compute.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[kt, nt, mb, sigpoly, int(fold), abl],
        runtime_args=cp_rt, defines=defines, config=ccfg)

    f32 = ttnn.float32
    bf16 = ttnn.bfloat16
    blk = mb * nt
    mk = mb * kt
    def cb(i, n, dt=bf16):
        return T._cb_fmt(i, core_grid, n, dt)

    xc_bf16 = any(k == "T2Z_XC_BF16" and v == "1" for k, v in defines)
    cbs = [
        cb(0, 2 * mk, x.dtype),
        cb(1, 2 * kt * nt, bf16),
        cb(2, 2 * blk, bf16),
        cb(4, 2 * nt, bf16),
        cb(5, blk, bf16),
        cb(7, 2 * blk, bf16),
        cb(10, 1, bf16),
        cb(11, 1, f32),
        cb(12, mb, f32),
        cb(13, mb, f32),
        cb(14, mb, f32),
        cb(17, mk, f32),
    ]
    if not fold:
        cbs.append(cb(3, mk, bf16))
        if not xc_bf16:
            cbs.append(cb(16, mk, f32))
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], cbs=cbs)


def _time_fn(dev, fn, warm=15, reps=150):
    for _ in range(warm):
        fn()
    ttnn.synchronize_device(dev)
    c0 = _aiclk()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    ttnn.synchronize_device(dev)
    dt = (time.perf_counter() - t0) * 1000.0 / reps
    c1 = _aiclk()
    return dt, c0, c1


def main():
    os.environ["TT_BIO_FAST"] = "0"
    from tt_bio import boltz2
    dev = TT.get_device()
    grid = tuple(TT.COMPUTE_GRID_MAIN)
    S, C = 512, 128
    eps = 1e-5
    torch.manual_seed(42)

    with TT.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        _run(dev, grid, S, C, eps)


def _run(dev, grid, S, C, eps):

    # Test with realistic non-zero mean + variance (Boltz-2 pair rep has mean ~0.3-1.5, std ~1-3)
    x_t = (torch.randn(1, S, S, C) * 1.4 + 0.5).to(torch.bfloat16)
    z_t = (torch.randn(1, S, S, C) * 1.8 - 0.7).to(torch.bfloat16)
    wp_t = (torch.randn(C, C) * 0.08).to(torch.bfloat16)
    wg_t = (torch.randn(C, C) * 0.08).to(torch.bfloat16)
    og_t = (torch.ones(C) + 0.2 * torch.randn(C)).to(torch.bfloat16)
    ob_t = (0.15 * torch.randn(C)).to(torch.bfloat16)
    ig_t = (torch.ones(C) + 0.2 * torch.randn(C)).to(torch.bfloat16)
    ib_t = (0.15 * torch.randn(C)).to(torch.bfloat16)

    def ln64(u, g, b):
        u64 = u.double()
        m = u64.mean(-1, keepdim=True)
        v = (u64 - m).pow(2).mean(-1, keepdim=True)
        return (u64 - m) * torch.rsqrt(v + eps) * g.double() + b.double()

    ref_g = ln64(z_t, ig_t, ib_t) @ wg_t.double()
    ref_p = ln64(x_t, og_t, ob_t) @ wp_t.double()
    ref_out = z_t.double() + ref_p * torch.sigmoid(ref_g)

    # Put x in L1 bfp8 (exact Boltz-2 y_l1 layout)
    x_dev = ttnn.from_torch(x_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev,
                            memory_config=ttnn.L1_MEMORY_CONFIG)
    x_q = ttnn.to_torch(x_dev)
    ref_p_q = ln64(x_q, og_t, ob_t) @ wp_t.double()
    ref_out_q = z_t.double() + ref_p_q * torch.sigmoid(ref_g)

    g_dev = ttnn.from_torch(ref_g.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    wp_dev = ttnn.from_torch(wp_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    og_dev = ttnn.from_torch(og_t.reshape(1, 1, 1, C).expand(1, 1, TILE, C).contiguous(),
                             dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    ob_dev = ttnn.from_torch(ob_t.reshape(1, 1, 1, C).expand(1, 1, TILE, C).contiguous(),
                             dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

    # Folded weights: center=False (FOLD=0) and center=True (FOLD=1)
    w_f0 = []
    w_f1 = []
    for center, dst in ((False, w_f0), (True, w_f1)):
        wp_f, bp_f = _fold_w(wp_t, og_t, ob_t, center)
        wg_f, bg_f = _fold_w(wg_t, ig_t, ib_t, center)
        for ten in (wp_f, wg_f, bp_f, bg_f):
            dst.append(ttnn.from_torch(ten, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev))

    ckc = (ttnn.MathFidelity.HiFi4, True, False, True, False)

    # 1. Baseline shipping T2
    z_ship = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    T.fused_tail_ln(x_dev, og_dev, ob_dev, wp_dev, g_dev, z_ship, ckc, grid, eps=eps)
    r64, m64 = _rel64(ttnn.to_torch(z_ship), ref_out_q)
    dt_ship, c0, c1 = _time_fn(dev, lambda: T.fused_tail_ln(x_dev, og_dev, ob_dev, wp_dev, g_dev, z_ship, ckc, grid, eps=eps))
    print(f"t2_ship             dt={dt_ship:.4f} ms  rel64={r64:.6f}  max={m64:.5f}  clk={c0}->{c1}", flush=True)
    ttnn.deallocate(z_ship)

    configs = [
        ("zgate_dram_only",    4, 2, True,  31, [("T2Z_ZPACE", "2"), ("T2Z_XPACE", "4")]),
        ("zgate_f0_h4_mb4",    4, 2, False,  0, [("T2Z_ZPACE", "2"), ("T2Z_XPACE", "4")]),
        ("zgate_f0_xc16_h4",   4, 2, False,  0, [("T2Z_ZPACE", "2"), ("T2Z_XPACE", "4"), ("T2Z_XC_BF16", "1")]),
        ("zgate_f0_xc16_h2",   4, 2, False,  0, [("T2Z_ZPACE", "2"), ("T2Z_XPACE", "4"), ("T2Z_XC_BF16", "1"),
                                                 ("T2Z_G_MM_FID", "2"), ("T2Z_P_MM_FID", "2"), ("T2Z_LN_QFID", "2"), ("T2Z_LN_CFID", "2")]),
        ("zgate_f0_xc16_mb2",  2, 2, False,  0, [("T2Z_ZPACE", "2"), ("T2Z_XPACE", "4"), ("T2Z_XC_BF16", "1")]),
        ("zgate_f1_h4_mb4",    4, 2, True,   0, [("T2Z_ZPACE", "2"), ("T2Z_XPACE", "4")]),
        ("zgate_f1_h2_mb4",    4, 2, True,   0, [("T2Z_ZPACE", "2"), ("T2Z_XPACE", "4"),
                                                 ("T2Z_G_MM_FID", "2"), ("T2Z_P_MM_FID", "2"), ("T2Z_LN_QFID", "2"), ("T2Z_LN_CFID", "2")]),
        ("zgate_f1_mb2_h4",    2, 2, True,   0, [("T2Z_ZPACE", "2"), ("T2Z_XPACE", "4")]),
        ("zgate_f1_mb2_h2",    2, 2, True,   0, [("T2Z_ZPACE", "2"), ("T2Z_XPACE", "4"),
                                                 ("T2Z_G_MM_FID", "2"), ("T2Z_P_MM_FID", "2"), ("T2Z_LN_QFID", "2"), ("T2Z_LN_CFID", "2")]),
        ("zgate_f0_xc16_comp", 4, 2, False, 96, [("T2Z_XC_BF16", "1")]),
        ("zgate_f1_h4_comp",   4, 2, True,  96, []),
        ("zgate_f1_h2_comp",   4, 2, True,  96, [("T2Z_G_MM_FID", "2"), ("T2Z_P_MM_FID", "2"), ("T2Z_LN_QFID", "2"), ("T2Z_LN_CFID", "2")]),
    ]

    for name, mb, sig, fold, abl, defs in configs:
        wp_f, wg_f, bp_f, bg_f = w_f1 if fold else w_f0
        z_dev = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        pd = _build_zgate(x_dev, z_dev, wp_f, wg_f, bp_f, bg_f, grid, eps, mb, sig, fold, abl, defs)
        ttnn.generic_op([x_dev, z_dev, wp_f, wg_f, bp_f, bg_f], pd)
        if abl == 0:
            got = ttnn.to_torch(z_dev)
            r64, m64 = _rel64(got, ref_out_q)
            r_str = f"rel64={r64:.6f}  max={m64:.5f}"
        else:
            r_str = "rel64=---       max=---    "
        dt, c0, c1 = _time_fn(dev, lambda: ttnn.generic_op([x_dev, z_dev, wp_f, wg_f, bp_f, bg_f], pd))
        print(f"{name:19s} dt={dt:.4f} ms  d={dt - dt_ship:+.4f} ms  {r_str}  clk={c0}->{c1}", flush=True)
        ttnn.deallocate(z_dev)


if __name__ == "__main__":
    main()
