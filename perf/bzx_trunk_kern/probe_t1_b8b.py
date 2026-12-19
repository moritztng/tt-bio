"""Parity + ABBA speed probe for trimul_t1_b8b (a in L1 bf16, b in DRAM bfp8_b)."""
import json, os, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "perf")]

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import torch, ttnn
from tt_bio import tenstorrent as T
from tt_bio import boltz2, trimul_tail

N, C = 512, 128

def clk_path():
    from tt_bio.runtime import umd_index_to_dev_node, visible_device_indices
    nodes = umd_index_to_dev_node()
    idx = visible_device_indices(os.environ.get("TT_VISIBLE_DEVICES", "0"))[0]
    return f"/sys/class/tenstorrent/tenstorrent!{nodes[idx]}/tt_aiclk"

CLK_P = clk_path()
def clk():
    with open(CLK_P) as f:
        return int(f.read())

def abba(dev, fn_a, fn_b, pairs=8, inner=4):
    for _ in range(2):
        fn_a(); fn_b()
    ttnn.synchronize_device(dev)
    da, db, deltas, ca, cb = [], [], [], [], []
    for p in range(pairs):
        order = [("a", fn_a), ("b", fn_b)] if p % 2 == 0 else [("b", fn_b), ("a", fn_a)]
        res = {}
        for k, fn in order:
            t0 = time.perf_counter()
            for _ in range(inner):
                fn()
            ttnn.synchronize_device(dev)
            t1 = time.perf_counter()
            res[k] = ((t1 - t0) * 1e6 / inner, clk())
        da.append(res["a"][0]); ca.append(res["a"][1])
        db.append(res["b"][0]); cb.append(res["b"][1])
        deltas.append(res["b"][0] - res["a"][0])
    return dict(
        a_med=round(statistics.median(da), 1), b_med=round(statistics.median(db), 1),
        delta_med=round(statistics.median(deltas), 1),
        a_clk=int(statistics.median(ca)), b_clk=int(statistics.median(cb)),
        clk_min=min(ca + cb),
    )

def tm_ref64(z_t, mask_t, w, incoming):
    z = z_t.double()
    m = mask_t.double().unsqueeze(-1)
    # LN
    mu = z.mean(-1, keepdim=True)
    var = ((z - mu) ** 2).mean(-1, keepdim=True)
    xn = (z - mu) / (var + 1e-5).sqrt() * w["norm_in.weight"].double() + w["norm_in.bias"].double()
    p = xn @ w["p_in.weight"].double().t()
    g = torch.sigmoid(xn @ w["g_in.weight"].double().t())
    ab = p * g
    a, b = ab.chunk(2, dim=-1)
    a = a * m
    if not incoming:
        x = torch.einsum("bikc,bjkc->bijc", a, b)
    else:
        x = torch.einsum("bkic,bkjc->bijc", a, b)
    mu2 = x.mean(-1, keepdim=True)
    var2 = ((x - mu2) ** 2).mean(-1, keepdim=True)
    x2 = (x - mu2) / (var2 + 1e-5).sqrt() * w["norm_out.weight"].double() + w["norm_out.bias"].double()
    po = x2 @ w["p_out.weight"].double().t()
    go = torch.sigmoid(xn @ w["g_out.weight"].double().t())
    return z + po * go

def main():
    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    gen = torch.Generator().manual_seed(1234)
    rand = lambda *s: torch.randn(*s, generator=gen)
    z_t = rand(1, N, N, C).bfloat16().float()
    mask_t = torch.ones(1, N, N, dtype=torch.float32)
    mask_t[:, 480:, :] = 0.0
    mask_t[:, :, 480:] = 0.0
    base = ttnn.from_torch(z_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    mask = ttnn.from_torch(mask_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def mk_tm_w():
        return {
            "norm_in.weight": (1 + rand(C) / 10).bfloat16().float(),
            "norm_in.bias": (rand(C) / 10).bfloat16().float(),
            "p_in.weight": (rand(2 * C, C) / C**0.5).bfloat16().float(),
            "g_in.weight": (rand(2 * C, C) / C**0.5).bfloat16().float(),
            "norm_out.weight": (1 + rand(C) / 10).bfloat16().float(),
            "norm_out.bias": (rand(C) / 10).bfloat16().float(),
            "p_out.weight": (rand(C, C) / C**0.5).bfloat16().float(),
            "g_out.weight": (rand(C, C) / C**0.5).bfloat16().float(),
        }

    w_out, w_in = mk_tm_w(), mk_tm_w()
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        tm_out = T.TriangleMultiplication(False, w_out, cfg)
        tm_in  = T.TriangleMultiplication(True,  w_in,  cfg)
        tm_out.mask01 = True; tm_in.mask01 = True

        # Warm to populate _t1_w
        z0 = ttnn.clone(base)
        tm_out(z0, mask, add_to_input=True); tm_in(z0, mask, add_to_input=True)
        ttnn.synchronize_device(dev); ttnn.deallocate(z0)

        # 1. T1 standalone parity + ABBA
        wts = tm_out._t1_w[(False, 0)]
        ckc_t = T._mm_generic.ckc_args(tm_out.compute_kernel_config)
        trimul_tail.T1_B8_B = 0
        a0, b0, g0 = trimul_tail.fused_in_ln(base, tm_out.in_norm_weight, tm_out.in_norm_bias,
                                             *wts[:2], wts[2] or tm_out.g_out_weight, ckc_t, grid, mask=mask)
        a0_t, b0_t, g0_t = ttnn.to_torch(a0), ttnn.to_torch(b0), ttnn.to_torch(g0)
        b0_q = ttnn.to_torch(ttnn.typecast(b0, ttnn.bfloat8_b, memory_config=ttnn.DRAM_MEMORY_CONFIG))
        ttnn.deallocate(a0); ttnn.deallocate(b0); ttnn.deallocate(g0)

        for il_try in (8, 16):
            trimul_tail.T1_B8_B = il_try
            a1, b1, g1 = trimul_tail.fused_in_ln(base, tm_out.in_norm_weight, tm_out.in_norm_bias,
                                                 *wts[:2], wts[2] or tm_out.g_out_weight, ckc_t, grid, mask=mask)
            a1_t, b1_t, g1_t = ttnn.to_torch(a1), ttnn.to_torch(b1), ttnn.to_torch(g1)
            assert b1.dtype == ttnn.bfloat8_b and a1.dtype == ttnn.bfloat16
            ttnn.deallocate(a1); ttnn.deallocate(b1); ttnn.deallocate(g1)
            rel_b = float((b1_t.double() - b0_t.double()).pow(2).mean().sqrt() / b0_t.double().pow(2).mean().sqrt())
            rel_bq = float((b1_t.double() - b0_q.double()).pow(2).mean().sqrt() / b0_t.double().pow(2).mean().sqrt())
            print(json.dumps(dict(
                op=f"t1_parity_il{il_try}",
                a_max_diff=float((a1_t - a0_t).abs().max()),
                g_max_diff=float((g1_t - g0_t).abs().max()),
                b_rel_vs_bf16=round(rel_b, 6),
                b_rel_vs_cast=round(rel_bq, 6),
            )), flush=True)

            def run_t1(val):
                trimul_tail.T1_B8_B = val
                aa, bb, gg = trimul_tail.fused_in_ln(base, tm_out.in_norm_weight, tm_out.in_norm_bias,
                                                     *wts[:2], wts[2] or tm_out.g_out_weight, ckc_t, grid, mask=mask)
                ttnn.deallocate(aa); ttnn.deallocate(bb); ttnn.deallocate(gg)
            r = abba(dev, lambda: run_t1(0), lambda v=il_try: run_t1(v), pairs=8, inner=2)
            print(json.dumps(dict(op=f"t1_abba_il{il_try}", **r)), flush=True)
        trimul_tail.T1_B8_B = 0

        # 2. Full TriangleMultiplication module parity + ABBA
        for tag, m, w, inc in [("out", tm_out, w_out, False), ("in", tm_in, w_in, True)]:
            ref = tm_ref64(z_t, mask_t, w, inc)
            z_a = ttnn.clone(base); trimul_tail.T1_B8_B = 0
            m(z_a, mask, add_to_input=True); ttnn.synchronize_device(dev)
            y_a = ttnn.to_torch(z_a).double(); ttnn.deallocate(z_a)
            err_a = float((y_a - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())

            for il_try in (8, 16):
                z_b = ttnn.clone(base); trimul_tail.T1_B8_B = il_try
                m(z_b, mask, add_to_input=True); ttnn.synchronize_device(dev)
                y_b = ttnn.to_torch(z_b).double(); ttnn.deallocate(z_b)
                err_b = float((y_b - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
                z_run = ttnn.clone(base)
                def run_m(val):
                    trimul_tail.T1_B8_B = val
                    m(z_run, mask, add_to_input=True)
                r = abba(dev, lambda: run_m(0), lambda v=il_try: run_m(v), pairs=8, inner=4)
                ttnn.deallocate(z_run)
                print(json.dumps(dict(op=f"tm_{tag}_il{il_try}", err_base=round(err_a, 6), err_b8b=round(err_b, 6), **r)), flush=True)
        trimul_tail.T1_B8_B = 0

if __name__ == "__main__":
    main()
