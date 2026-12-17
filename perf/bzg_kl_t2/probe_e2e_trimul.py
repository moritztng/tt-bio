"""End-to-end verification + roofline benchmark for T1_RSTD_OUT + trimul_t2_zgate on Blackhole."""
import os
import time
import torch
import ttnn
from tt_bio import boltz2, tenstorrent as TT, trimul_tail as T

TILE = 32


def _aiclk():
    try:
        from perf.bzg_kl_trimul.roofline_probe import clk
        return clk()
    except Exception:
        return None


def _rel64(got, ref):
    d = got.double() - ref
    return float(d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()), float(d.abs().max())


def _time_fn(dev, fn, warm=10, reps=100):
    for _ in range(warm):
        out = fn()
        if isinstance(out, (list, tuple)):
            for t in out:
                if t is not None and t.is_allocated():
                    ttnn.deallocate(t)
    ttnn.synchronize_device(dev)
    c0 = _aiclk()
    t0 = time.perf_counter()
    for _ in range(reps):
        out = fn()
        if isinstance(out, (list, tuple)):
            for t in out:
                if t is not None and t.is_allocated():
                    ttnn.deallocate(t)
    ttnn.synchronize_device(dev)
    dt = (time.perf_counter() - t0) * 1000.0 / reps
    c1 = _aiclk()
    return dt, c0, c1


def _ln64(u, g, b, eps=1e-5):
    u64 = u.double()
    m = u64.mean(-1, keepdim=True)
    v = (u64 - m).pow(2).mean(-1, keepdim=True)
    return (u64 - m) * torch.rsqrt(v + eps) * g.double() + b.double()


def main():
    os.environ["TT_BIO_FAST"] = "0"
    dev = TT.get_device()
    grid = tuple(TT.COMPUTE_GRID_MAIN)
    eps = 1e-5
    C = 128
    ckc = (ttnn.MathFidelity.HiFi3, False, True, False)

    with TT.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | {"trimul_t2_zgate"}):
        if "--only-mod" in os.sys.argv:
            _run_mod(dev, C)
            return
        # 1. Verify T1(rstd_out=1/2) bit-exactness on a,b and stats accuracy across S=256..1024
        print("=== 1. T1 rstd_out verification across S=256..1024 ===", flush=True)
        torch.manual_seed(17)
        in_g = (torch.ones(C) + 0.2 * torch.randn(C)).to(torch.bfloat16)
        in_b = (0.15 * torch.randn(C)).to(torch.bfloat16)
        p_in = (torch.randn(C, 2 * C) * 0.08).to(torch.bfloat16)
        g_in = (torch.randn(C, 2 * C) * 0.08).to(torch.bfloat16)
        g_out_w = (torch.randn(C, C) * 0.08).to(torch.bfloat16)
        wpT, wgT, wgo = T.t1_host_weights(g_in, p_in, g_out_w)
        wpT_d = ttnn.from_torch(wpT, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        wgT_d = ttnn.from_torch(wgT, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        wgo_d = ttnn.from_torch(wgo, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        ig_d = ttnn.from_torch(in_g.reshape(1, C).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        ib_d = ttnn.from_torch(in_b.reshape(1, C).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

        for S in (256, 384, 512, 768, 1024):
            z_t = (torch.randn(1, S, S, C) * 1.8 + 4.5).to(torch.bfloat16)
            m_t = torch.ones(1, S, S, dtype=torch.bfloat16)
            z_d = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            m_d = ttnn.from_torch(m_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            z64 = z_t.double()
            mz_ref = z64.mean(-1).reshape(1, S, S // TILE, TILE)
            rz_ref = torch.rsqrt((z64 - z64.mean(-1, keepdim=True)).pow(2).mean(-1) + eps).reshape(1, S, S // TILE, TILE)

            a0, b0, g0 = T.fused_in_ln(z_d, ig_d, ib_d, wpT_d, wgT_d, wgo_d, ckc, grid, mask=m_d, eps=eps)
            a0_h, b0_h = ttnn.to_torch(a0), ttnn.to_torch(b0)
            for t in (a0, b0, g0):
                ttnn.deallocate(t)

            for ro in (1, 2):
                a1, b1, st = T.fused_in_ln(z_d, ig_d, ib_d, wpT_d, wgT_d, wgo_d, ckc, grid, mask=m_d, eps=eps, rstd_out=ro)
                a_eq = bool(torch.equal(ttnn.to_torch(a1), a0_h))
                b_eq = bool(torch.equal(ttnn.to_torch(b1), b0_h))
                st_h = ttnn.to_torch(st)
                if ro == 1:
                    r_err = float((st_h.double() - rz_ref).abs().max())
                    m_err = 0.0
                else:
                    m_err = float((st_h[..., :32].double() - mz_ref).abs().max())
                    r_err = float((st_h[..., 32:].double() - rz_ref).abs().max())
                print(f"  S={S:4d} ro={ro}: a_eq={a_eq} b_eq={b_eq} mean_maxerr={m_err:.2e} rstd_maxerr={r_err:.2e}", flush=True)
                assert a_eq and b_eq and m_err < 1e-2 and r_err < 5e-3
                for t in (a1, b1, st):
                    ttnn.deallocate(t)

            if S == 512:
                for ro in (0, 1, 2):
                    dt, c0, c1 = _time_fn(
                        dev, lambda r=ro: T.fused_in_ln(z_d, ig_d, ib_d, wpT_d, wgT_d, wgo_d, ckc, grid, mask=m_d, eps=eps, rstd_out=r),
                        warm=10, reps=80)
                    print(f"  T1 S=512 ro={ro}: dt={dt:.4f} ms  clk={c0}->{c1}", flush=True)

            ttnn.deallocate(z_d)
            ttnn.deallocate(m_d)

        # 2. Verify fused_tail_zgate configs (including high-mean stress test!) at S=512
        print("\n=== 2. fused_tail_zgate configs (S=512, normal & high-mean z) ===", flush=True)
        S = 512
        out_g = (torch.ones(C) + 0.2 * torch.randn(C)).to(torch.bfloat16)
        out_b = (0.15 * torch.randn(C)).to(torch.bfloat16)
        wp_t = (torch.randn(C, C) * 0.08).to(torch.bfloat16)
        wp_d = ttnn.from_torch(wp_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        og_d = ttnn.from_torch(out_g.reshape(1, C).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        ob_d = ttnn.from_torch(out_b.reshape(1, C).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

        for label, z_mean, x_mean in (("typical", -0.7, 0.5), ("high_mean_z10_x5", 10.0, 5.0)):
            x_t = (torch.randn(1, S, S, C) * 1.4 + x_mean).to(torch.bfloat16)
            z_t = (torch.randn(1, S, S, C) * 1.8 + z_mean).to(torch.bfloat16)
            x_d = ttnn.from_torch(x_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev,
                                  memory_config=ttnn.L1_MEMORY_CONFIG)
            x_q = ttnn.to_torch(x_d)
            ref_g = _ln64(z_t, in_g, in_b, eps) @ g_out_w.double()
            ref_p = _ln64(x_q, out_g, out_b, eps) @ wp_t.double()
            ref_out = z_t.double() + ref_p * torch.sigmoid(ref_g)

            z_d0 = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            g_d0 = ttnn.from_torch(ref_g.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            T.fused_tail_ln(x_d, og_d, ob_d, wp_d, g_d0, z_d0, ckc, grid, eps=eps)
            r_ship, m_ship = _rel64(ttnn.to_torch(z_d0), ref_out)
            dt_ship, c0, c1 = _time_fn(dev, lambda: T.fused_tail_ln(x_d, og_d, ob_d, wp_d, g_d0, z_d0, ckc, grid, eps=eps), warm=10, reps=100)
            print(f"  [{label}] t2_ship       dt={dt_ship:.4f} ms  rel64={r_ship:.6f}  max={m_ship:.5f}  clk={c0}->{c1}", flush=True)
            ttnn.deallocate(z_d0)
            ttnn.deallocate(g_d0)

            z_src = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            a1, b1, st1 = T.fused_in_ln(z_src, ig_d, ib_d, wpT_d, wgT_d, wgo_d, ckc, grid, eps=eps, rstd_out=1)
            ttnn.deallocate(a1); ttnn.deallocate(b1)
            a2, b2, st2 = T.fused_in_ln(z_src, ig_d, ib_d, wpT_d, wgT_d, wgo_d, ckc, grid, eps=eps, rstd_out=2)
            ttnn.deallocate(a2); ttnn.deallocate(b2)
            ttnn.deallocate(z_src)

            for name, ext, fold_x, fid, rw in (
                ("ext1_f1_h3",    1, 1, 3, 0),
                ("ext1_f1_h2",    1, 1, 2, 0),
                ("ext2_f1_h3",    2, 1, 3, 0),
                ("ext2_f1_h3_rw", 2, 1, 3, 1),
                ("ext2_f1_h2",    2, 1, 2, 0),
                ("ext2_f0_h3",    2, 0, 3, 0),
                ("ext2_f0_h3_rw", 2, 0, 3, 1),
                ("ext2_f0_h2",    2, 0, 2, 0),
            ):
                T.T2_ZGATE_EXT = ext
                T.T2_ZGATE_FOLD = fold_x
                T.T2_ZGATE_FID = fid
                T.T2_ZGATE_ROW_WRITE = rw
                st = st2 if ext == 2 else st1
                z_d = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                out = T.fused_tail_zgate(x_d, og_d, ob_d, wp_d, ig_d, ib_d, wgo_d, z_d, ckc, grid, stats=st, ext_rstd=ext, eps=eps)
                assert out is not None
                r64, m64 = _rel64(ttnn.to_torch(z_d), ref_out)
                if label == "typical":
                    dt, c0, c1 = _time_fn(
                        dev, lambda s=st, e=ext: T.fused_tail_zgate(x_d, og_d, ob_d, wp_d, ig_d, ib_d, wgo_d, z_d, ckc, grid, stats=s, ext_rstd=e, eps=eps),
                        warm=10, reps=100)
                    print(f"  [{label}] {name:13s} dt={dt:.4f} ms  d={dt-dt_ship:+.4f}  rel64={r64:.6f}  max={m64:.5f}  clk={c0}->{c1}", flush=True)
                else:
                    print(f"  [{label}] {name:13s} rel64={r64:.6f}  max={m64:.5f}", flush=True)
                ttnn.deallocate(z_d)

            ttnn.deallocate(st1)
            ttnn.deallocate(st2)
            ttnn.deallocate(x_d)

        _run_mod(dev, C)


def _run_mod(dev, C):
    # 3. Full TriangleMultiplication module A/B across S=256..1024
    print("\n=== 3. Full TriangleMultiplication module A/B ===", flush=True)
    torch.manual_seed(17)
    in_g = (torch.ones(C) + 0.2 * torch.randn(C)).to(torch.bfloat16)
    in_b = (0.15 * torch.randn(C)).to(torch.bfloat16)
    p_in = (torch.randn(C, 2 * C) * 0.08).to(torch.bfloat16)
    g_in = (torch.randn(C, 2 * C) * 0.08).to(torch.bfloat16)
    g_out_w = (torch.randn(C, C) * 0.08).to(torch.bfloat16)
    out_g = (torch.ones(C) + 0.2 * torch.randn(C)).to(torch.bfloat16)
    out_b = (0.15 * torch.randn(C)).to(torch.bfloat16)
    wp_t = (torch.randn(C, C) * 0.08).to(torch.bfloat16)
    weights = {
        "norm_in.weight": in_g, "norm_in.bias": in_b,
        "p_in.weight": p_in.t().contiguous(), "g_in.weight": g_in.t().contiguous(),
        "norm_out.weight": out_g, "norm_out.bias": out_b,
        "p_out.weight": wp_t.t().contiguous(), "g_out.weight": g_out_w.t().contiguous(),
    }
    ckc_dev = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=False)
    mod = TT.TriangleMultiplication(False, weights, ckc_dev, gated_move=True)
    T.T2_ZGATE_EXT = 2
    T.T2_ZGATE_FOLD = 1
    T.T2_ZGATE_FID = 3
    T.T2_ZGATE_ROW_WRITE = 0
    for S in (256, 384, 512, 768, 1024):
        z_t = (torch.randn(1, S, S, C) * 1.5 - 0.3).to(torch.bfloat16)
        m_t = torch.ones(1, S, S, dtype=torch.bfloat16)
        m_d = ttnn.from_torch(m_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        with TT.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
            z0 = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            out0 = mod(z0, m_d, add_to_input=True)
            h0 = ttnn.to_torch(out0)
            ttnn.deallocate(out0)
        with TT.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | {"trimul_t2_zgate"}):
            s0 = T.T2_ZGATE_STATS[0]
            z1 = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            out1 = mod(z1, m_d, add_to_input=True)
            h1 = ttnn.to_torch(out1)
            served = T.T2_ZGATE_STATS[0] - s0
            ttnn.deallocate(out1)
        r_vs_ship, m_vs_ship = _rel64(h1, h0.double())
        finite = bool(torch.isfinite(h1).all())
        print(f"  TriMul S={S:4d}: served={served} finite={finite} rel_vs_ship={r_vs_ship:.6f} max_vs_ship={m_vs_ship:.5f}", flush=True)
        assert finite and (served == 1 if S >= 384 else r_vs_ship == 0.0)
        if S == 512:
            z_b = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            def _run_ship():
                with TT.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
                    return _time_fn(dev, lambda: (mod(z_b, m_d, add_to_input=True), None)[1], warm=5, reps=50)
            dt0, c0, c1 = _run_ship()
            print(f"  TriMul S=512 ship0     : dt={dt0:.4f} ms  clk={c0}->{c1}", flush=True)
            for name, ext, fold_x, fid in (
                ("ext1_f1_h3", 1, 1, 3),
                ("ext1_f1_h2", 1, 1, 2),
                ("ext2_f1_h3", 2, 1, 3),
                ("ext2_f0_h3", 2, 0, 3),
                ("ext2_f0_h2", 2, 0, 2),
            ):
                T.T2_ZGATE_EXT, T.T2_ZGATE_FOLD, T.T2_ZGATE_FID = ext, fold_x, fid
                with TT.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | {"trimul_t2_zgate"}):
                    dt1, d0, d1 = _time_fn(dev, lambda: (mod(z_b, m_d, add_to_input=True), None)[1], warm=5, reps=50)
                print(f"  TriMul S=512 {name:10s}: dt={dt1:.4f} ms  d={dt1-dt0:+.4f} ms  clk={d0}->{d1}", flush=True)
            dt0b, c0b, c1b = _run_ship()
            print(f"  TriMul S=512 ship1     : dt={dt0b:.4f} ms  clk={c0b}->{c1b}", flush=True)
            ttnn.deallocate(z_b)
        ttnn.deallocate(m_d)


if __name__ == "__main__":
    main()
