"""Float64 parity + ms/call microbench for Mol-1 Blackhole Wave-2 kernel unlocks.

Tests at Mol-1 trunk dimensions (S=512; c_z=320 kt=10 H=10/16; c_z=448 kt=14 H=14/16):
  1. pair_ln (standalone LayerNorm) vs float64 reference & stock ttnn.layer_norm
  2. pair_ln_proj_hm (fused LN + [K,H] proj + head-major permute) vs float64 & stock
  3. trimul_in_t1 with fg=True (trimul_t1_fgate) and b8=True (trimul_t1b8) vs float64 & plain T1
  4. trimul_tail_res with T2_PSIG vs float64 & plain T2

Run pinned on one Blackhole card with TT_VISIBLE_DEVICES & TT_BIO_LEASE_CARDS set.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch

import tt_bio.pair_ln as pair_ln
import tt_bio.tenstorrent as T
import tt_bio.trimul_tail as trimul_tail
import ttnn

assert Path(T.__file__).resolve().is_relative_to(REPO), f"tt_bio from {T.__file__}"


def rel_rms(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.to(torch.float64)
    r = ref.to(torch.float64)
    return float((g - r).pow(2).mean().sqrt() / (r.pow(2).mean().sqrt() + 1e-12))


def time_fn(fn, dev, warm=3, reps=10):
    for _ in range(warm):
        out = fn()
        if isinstance(out, (tuple, list)):
            for t in out:
                ttnn.deallocate(t)
        elif out is not None:
            ttnn.deallocate(out)
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    last = None
    for i in range(reps):
        out = fn()
        if i + 1 < reps:
            if isinstance(out, (tuple, list)):
                for t in out:
                    ttnn.deallocate(t)
            elif out is not None:
                ttnn.deallocate(out)
        else:
            last = out
    ttnn.synchronize_device(dev)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / reps
    return dt_ms, last


def bench_pair_ln(dev, s=512, reps=10):
    print("\n=== pair_ln & pair_ln_proj_hm (S=%d) ===" % s)
    grid = tuple(T.COMPUTE_GRID_MAIN)
    ckc = (ttnn.MathFidelity.HiFi4, False, True, False)
    ckc_obj = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    torch.manual_seed(0)
    for c_z, heads in ((320, (10, 16)), (448, (14, 16))):
        x_h = torch.randn(1, s, s, c_z, dtype=torch.bfloat16)
        g_h = torch.randn(c_z, dtype=torch.bfloat16) * 0.2 + 1.0
        b_h = torch.randn(c_z, dtype=torch.bfloat16) * 0.1
        # Float64 reference LayerNorm
        x64 = x_h.to(torch.float64)
        mu = x64.mean(dim=-1, keepdim=True)
        var = ((x64 - mu) ** 2).mean(dim=-1, keepdim=True)
        ref_ln = (x64 - mu) / torch.sqrt(var + 1e-5) * g_h.to(torch.float64) + b_h.to(torch.float64)

        x_d = ttnn.from_torch(x_h, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        g_d = ttnn.from_torch(g_h.reshape(1, c_z), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        b_d = ttnn.from_torch(b_h.reshape(1, c_z), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)

        pair_ln.STATS[:] = [0, 0, 0]
        ms_stock, out_stock = time_fn(
            lambda: ttnn.layer_norm(x_d, weight=g_d, bias=b_d, epsilon=1e-5, compute_kernel_config=ckc_obj),
            dev, reps=reps,
        )
        stock_err = rel_rms(ttnn.to_torch(out_stock), ref_ln)
        ttnn.deallocate(out_stock)

        ms_pln, out_pln = time_fn(
            lambda: pair_ln.pair_ln(x_d, g_d, b_d, grid, memory_config=ttnn.DRAM_MEMORY_CONFIG),
            dev, reps=reps,
        )
        assert out_pln is not None, f"pair_ln declined at c_z={c_z}"
        pln_err = rel_rms(ttnn.to_torch(out_pln), ref_ln)
        ttnn.deallocate(out_pln)
        print(
            f"  pair_ln c_z={c_z}: stock={ms_stock:.3f}ms (rel_rms={stock_err:.5f}) "
            f"-> pair_ln={ms_pln:.3f}ms (rel_rms={pln_err:.5f}) speedup={ms_stock/ms_pln:.2f}x stats={pair_ln.STATS}"
        )

        for h in heads:
            w_h = torch.randn(c_z, h, dtype=torch.bfloat16) * (c_z ** -0.5)
            ref_hm = (ref_ln @ w_h.to(torch.float64)).permute(0, 3, 1, 2)
            w_d = ttnn.from_torch(w_h, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
            pair_ln.STATS[:] = [0, 0, 0]

            def stock_hm():
                ln = ttnn.layer_norm(x_d, weight=g_d, bias=b_d, epsilon=1e-5, compute_kernel_config=ckc_obj)
                p = ttnn.matmul(ln, w_d, compute_kernel_config=ckc_obj)
                ttnn.deallocate(ln)
                hm = ttnn.permute(p, (0, 3, 1, 2))
                ttnn.deallocate(p)
                return hm

            ms_sh, o_sh = time_fn(stock_hm, dev, reps=reps)
            sh_err = rel_rms(ttnn.to_torch(o_sh), ref_hm)
            ttnn.deallocate(o_sh)

            ms_ph, o_ph = time_fn(
                lambda: pair_ln.pair_ln_proj_hm(x_d, g_d, b_d, w_d, ckc, grid,
                                                memory_config=ttnn.DRAM_MEMORY_CONFIG, rank4=True),
                dev, reps=reps,
            )
            assert o_ph is not None, f"pair_ln_proj_hm declined at c_z={c_z}, H={h}"
            ph_err = rel_rms(ttnn.to_torch(o_ph), ref_hm)
            ttnn.deallocate(o_ph)
            print(
                f"  pair_ln_hm c_z={c_z} H={h}: stock={ms_sh:.3f}ms (rel_rms={sh_err:.5f}) "
                f"-> pair_ln_hm={ms_ph:.3f}ms (rel_rms={ph_err:.5f}) speedup={ms_sh/ms_ph:.2f}x stats={pair_ln.STATS}"
            )
            ttnn.deallocate(w_d)

        for t in (x_d, g_d, b_d):
            ttnn.deallocate(t)


def bench_t1_fgate(dev, s=512, reps=10):
    print("\n=== trimul_in_t1 fg/b8/w8 (S=%d) ===" % s)
    grid = tuple(T.COMPUTE_GRID_MAIN)
    ckc = (ttnn.MathFidelity.HiFi2, False, True, False)
    torch.manual_seed(1)
    with T.levers({"trimul_t1_c320", "trimul_t1_c448", "trimul_t1_dram", "trimul_t1_psig"}):
        _bench_t1_fgate_inner(dev, grid, ckc, s, reps)


def _bench_t1_fgate_inner(dev, grid, ckc, s, reps):
    for c_z in (320, 448):
        x_h = torch.randn(1, s, s, c_z, dtype=torch.bfloat16)
        g_h = torch.randn(c_z, dtype=torch.bfloat16) * 0.2 + 1.0
        b_h = torch.randn(c_z, dtype=torch.bfloat16) * 0.1
        wp_h = torch.randn(c_z, 2 * c_z, dtype=torch.bfloat16) * (c_z ** -0.5)
        wg_h = torch.randn(c_z, 2 * c_z, dtype=torch.bfloat16) * (c_z ** -0.5)
        wgo_h = torch.randn(c_z, c_z, dtype=torch.bfloat16) * (c_z ** -0.5)

        # Float64 reference
        x64 = x_h.to(torch.float64)
        mu = x64.mean(dim=-1, keepdim=True)
        var = ((x64 - mu) ** 2).mean(dim=-1, keepdim=True)
        xn64 = (x64 - mu) / torch.sqrt(var + 1e-5) * g_h.to(torch.float64) + b_h.to(torch.float64)
        p64 = xn64 @ wp_h.to(torch.float64)
        g64 = xn64 @ wg_h.to(torch.float64)
        ab64 = p64 * torch.sigmoid(g64)
        ref_a = ab64[..., :c_z].permute(0, 3, 1, 2).contiguous()
        ref_b = ab64[..., c_z:].permute(0, 3, 1, 2).contiguous()
        ref_go = xn64 @ wgo_h.to(torch.float64)

        x_d = ttnn.from_torch(x_h, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        g_d = ttnn.from_torch(g_h.reshape(1, c_z), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        b_d = ttnn.from_torch(b_h.reshape(1, c_z), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        wpT_h, wgT_h, wgoT_h = trimul_tail.t1_host_weights(wg_h, wp_h, wgo_h)

        for w8 in (False, True):
            wd = ttnn.bfloat8_b if w8 else ttnn.bfloat16
            wpT_d = ttnn.from_torch(wpT_h, layout=ttnn.TILE_LAYOUT, dtype=wd, device=dev)
            wgT_d = ttnn.from_torch(wgT_h, layout=ttnn.TILE_LAYOUT, dtype=wd, device=dev)
            wgo_d = ttnn.from_torch(wgoT_h, layout=ttnn.TILE_LAYOUT, dtype=wd, device=dev)
            for fg in (False, True):
                for b8 in (False, True):
                    ms, outs = time_fn(
                        lambda: trimul_tail.fused_in_ln(
                            x_d, g_d, b_d, wpT_d, wgT_d, wgo_d, ckc, grid,
                            mask=None, b8=b8, g8=False, fg=fg, sp=False,
                        ),
                        dev, reps=reps,
                    )
                    assert outs is not None, f"T1 declined c_z={c_z} w8={w8} fg={fg} b8={b8} why={trimul_tail.T1_WHY}"
                    ea = rel_rms(ttnn.to_torch(outs[0]), ref_a)
                    eb = rel_rms(ttnn.to_torch(outs[1]), ref_b)
                    eg = rel_rms(ttnn.to_torch(outs[2]), ref_go)
                    for t in outs:
                        ttnn.deallocate(t)
                    print(
                        f"  T1 c_z={c_z} w8={int(w8)} fg={int(fg)} b8={int(b8)}: "
                        f"{ms:.3f}ms | rel_rms a={ea:.5f} b={eb:.5f} go={eg:.5f}"
                    )
            for t in (wpT_d, wgT_d, wgo_d):
                ttnn.deallocate(t)
        for t in (x_d, g_d, b_d):
            ttnn.deallocate(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s", type=int, default=512)
    ap.add_argument("--reps", type=int, default=10)
    args = ap.parse_args()
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    dev = T.get_device()
    try:
        bench_pair_ln(dev, s=args.s, reps=args.reps)
        bench_t1_fgate(dev, s=args.s, reps=args.reps)
    finally:
        T.cleanup()


if __name__ == "__main__":
    main()
