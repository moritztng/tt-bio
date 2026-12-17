"""Pipe ablation + per-stage fidelity sweep + multi-size parity for tt_bio.pair_ln."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "perf"):
    sys.path.insert(0, str(p))
from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402
ensure_p300_mesh_descriptor()
from clocksample import during  # noqa: E402
from tt_bio import boltz2  # noqa: E402
from tt_bio import mm_generic as MG  # noqa: E402
from tt_bio import pair_ln as PL  # noqa: E402
from tt_bio import tenstorrent as T  # noqa: E402


def rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    d = a.double() - b.double()
    return float(d.pow(2).mean().sqrt() / b.double().pow(2).mean().sqrt().clamp_min(1e-12))


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).abs().max())


def ln_ref64(x, g, b, eps=1e-5):
    xd = x.double()
    m = xd.mean(dim=-1, keepdim=True)
    v = (xd - m).pow(2).mean(dim=-1, keepdim=True)
    return (xd - m) * torch.rsqrt(v + eps) * g.double() + b.double()


def time_modes(dev, modes: dict, reps: int = 6, inner: int = 20):
    names = list(modes.keys())
    for k in names:
        modes[k]()
    ttnn.synchronize_device(dev)
    res = {k: [] for k in names}
    with during(period=0.25) as clk:
        for r in range(reps):
            order = names if r % 2 == 0 else names[::-1]
            for k in order:
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                for _ in range(inner):
                    modes[k]()
                ttnn.synchronize_device(dev)
                res[k].append((time.perf_counter() - t0) * 1000.0 / inner)
    med = {k: round(sorted(v)[len(v) // 2], 4) for k, v in res.items()}
    return med, clk.summary()


def set_pl(qf="HiFi4", cf="HiFi4", gf="HiFi4", rf="HiFi2", abl=0, rp=1, rb=4, wb=4, hms=4, us=17):
    PL.LN_FIDELITY = qf
    PL.LN_QFID = qf
    PL.LN_CFID = cf
    PL.LN_GFID = gf
    PL.LN_RFID = rf
    PL.ABL = abl
    PL.R_PACE = rp
    PL.RB = rb
    PL.W_BATCH = wb
    PL.HM_SPLIT = hms
    PL.HM_U_STRIDE = us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--inner", type=int, default=20)
    args = ap.parse_args()

    out_data = {}
    dev = T.get_device()
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        grid = tuple(T.COMPUTE_GRID_MAIN)
        cfg_h3 = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi3,
            fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        ckc_h3 = MG.ckc_args(cfg_h3)
        ckc_h2 = (ttnn.MathFidelity.HiFi2, False, True, False)

        # 1. Fidelity parity at S=512 (unit + pair_large, L1 + DRAM)
        K, H = 128, 16
        S = 512
        g = torch.Generator().manual_seed(512 + 17)
        x_h = (torch.randn(1, S, S, K, generator=g) * 5.0 + 2.0).bfloat16().float()
        gm_h = (1.0 + 0.1 * torch.randn(K, generator=g)).bfloat16().float()
        bt_h = (0.1 * torch.randn(K, generator=g)).bfloat16().float()
        w_h = (torch.randn(K, H, generator=g) / (K ** 0.5)).bfloat16().float()
        y_ln_ref = ln_ref64(x_h, gm_h, bt_h)
        y_hm_ref = (y_ln_ref @ w_h.double()).permute(0, 3, 1, 2)

        x_t = ttnn.from_torch(x_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        gm_t = ttnn.from_torch(gm_h.reshape(1, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        bt_t = ttnn.from_torch(bt_h.reshape(1, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        w_t = ttnn.from_torch(w_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

        y_st = ttnn.layer_norm(x_t, weight=gm_t, bias=bt_t, epsilon=1e-5, compute_kernel_config=cfg_h3)
        h_st = ttnn.to_torch(y_st).reshape(1, S, S, K)
        ttnn.deallocate(y_st)

        fids = {
            "f4442": ("HiFi4", "HiFi4", "HiFi4", "HiFi2"),
            "f4422": ("HiFi4", "HiFi4", "HiFi2", "HiFi2"),
            "f3322": ("HiFi3", "HiFi3", "HiFi2", "HiFi2"),
            "f3222": ("HiFi3", "HiFi2", "HiFi2", "HiFi2"),
            "f2222": ("HiFi2", "HiFi2", "HiFi2", "HiFi2"),
        }
        fid_acc = {"stock_ln_rel64": round(rel_rms(h_st, y_ln_ref), 6)}
        for name, (qf, cf, gf, rf) in fids.items():
            set_pl(qf, cf, gf, rf)
            o_ln = PL.pair_ln(x_t, gm_t, bt_t, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
            h_ln = ttnn.to_torch(o_ln).reshape(1, S, S, K)
            ttnn.deallocate(o_ln)
            o_hm = PL.pair_ln_proj_hm(x_t, gm_t, bt_t, w_t, ckc_h3, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
            h_hm = ttnn.to_torch(o_hm).reshape(1, H, S, S)
            ttnn.deallocate(o_hm)
            o_hmd = PL.pair_ln_proj_hm(x_t, gm_t, bt_t, w_t, ckc_h3, grid, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            h_hmd = ttnn.to_torch(o_hmd).reshape(1, H, S, S)
            ttnn.deallocate(o_hmd)
            o_hm2 = PL.pair_ln_proj_hm(x_t, gm_t, bt_t, w_t, ckc_h2, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
            h_hm2 = ttnn.to_torch(o_hm2).reshape(1, H, S, S)
            ttnn.deallocate(o_hm2)
            fid_acc[name] = {
                "ln_rel64": round(rel_rms(h_ln, y_ln_ref), 6),
                "ln_max64": round(max_abs(h_ln, y_ln_ref), 6),
                "hm_h3_rel64": round(rel_rms(h_hm, y_hm_ref), 6),
                "hm_dram_eq_l1": bool(torch.equal(h_hm, h_hmd)),
                "hm_h2_rel64": round(rel_rms(h_hm2, y_hm_ref), 6),
            }
        print("FID_ACC:", json.dumps(fid_acc, indent=2), flush=True)
        out_data["fid_acc"] = fid_acc

        # 2. S=512 pipe ablation + fidelity timing for pair_ln
        def mk_ln(**kw):
            def fn():
                set_pl(**kw)
                o = PL.pair_ln(x_t, gm_t, bt_t, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
                ttnn.deallocate(o)
            return fn

        def t_stock():
            o = ttnn.layer_norm(x_t, weight=gm_t, bias=bt_t, epsilon=1e-5, compute_kernel_config=cfg_h3,
                                memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(o)

        ln_modes = {
            "stock_ln_l1": t_stock,
            "f4442": mk_ln(qf="HiFi4", cf="HiFi4", gf="HiFi4", rf="HiFi2"),
            "f4422": mk_ln(qf="HiFi4", cf="HiFi4", gf="HiFi2", rf="HiFi2"),
            "f3322": mk_ln(qf="HiFi3", cf="HiFi3", gf="HiFi2", rf="HiFi2"),
            "f3222": mk_ln(qf="HiFi3", cf="HiFi2", gf="HiFi2", rf="HiFi2"),
            "f2222": mk_ln(qf="HiFi2", cf="HiFi2", gf="HiFi2", rf="HiFi2"),
            "f3322_rb8_wb8": mk_ln(qf="HiFi3", cf="HiFi3", gf="HiFi2", rf="HiFi2", rb=8, wb=8),
            "abl1_df_only": mk_ln(qf="HiFi4", cf="HiFi4", gf="HiFi4", rf="HiFi2", abl=1),
            "abl2_cmp_f4442": mk_ln(qf="HiFi4", cf="HiFi4", gf="HiFi4", rf="HiFi2", abl=2),
            "abl2_cmp_f3322": mk_ln(qf="HiFi3", cf="HiFi3", gf="HiFi2", rf="HiFi2", abl=2),
            "abl2_cmp_f2222": mk_ln(qf="HiFi2", cf="HiFi2", gf="HiFi2", rf="HiFi2", abl=2),
        }
        med_ln, clk_ln = time_modes(dev, ln_modes, reps=args.reps, inner=args.inner)
        print("LN_SWEEP_512:", json.dumps(med_ln, indent=2), "CLK:", clk_ln, flush=True)
        out_data["ln_sweep_512"] = med_ln
        out_data["ln_clk_512"] = clk_ln

        # 3. S=512 pipe ablation + fidelity + HM_SPLIT timing for pair_ln_proj_hm
        def mk_hm(ckc, **kw):
            def fn():
                set_pl(**kw)
                o = PL.pair_ln_proj_hm(x_t, gm_t, bt_t, w_t, ckc, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
                ttnn.deallocate(o)
            return fn

        hm_modes = {
            "hm_f4442_h3": mk_hm(ckc_h3, qf="HiFi4", cf="HiFi4", gf="HiFi4", rf="HiFi2"),
            "hm_f4422_h3": mk_hm(ckc_h3, qf="HiFi4", cf="HiFi4", gf="HiFi2", rf="HiFi2"),
            "hm_f3322_h3": mk_hm(ckc_h3, qf="HiFi3", cf="HiFi3", gf="HiFi2", rf="HiFi2"),
            "hm_f3322_h2": mk_hm(ckc_h2, qf="HiFi3", cf="HiFi3", gf="HiFi2", rf="HiFi2"),
            "hm_f2222_h3": mk_hm(ckc_h3, qf="HiFi2", cf="HiFi2", gf="HiFi2", rf="HiFi2"),
            "hm_f3322_h3_s2": mk_hm(ckc_h3, qf="HiFi3", cf="HiFi3", gf="HiFi2", rf="HiFi2", hms=2),
            "hm_abl1_df": mk_hm(ckc_h3, qf="HiFi4", cf="HiFi4", gf="HiFi4", rf="HiFi2", abl=1),
            "hm_abl2_cmp_f4442": mk_hm(ckc_h3, qf="HiFi4", cf="HiFi4", gf="HiFi4", rf="HiFi2", abl=2),
            "hm_abl2_cmp_f3322": mk_hm(ckc_h3, qf="HiFi3", cf="HiFi3", gf="HiFi2", rf="HiFi2", abl=2),
        }
        med_hm, clk_hm = time_modes(dev, hm_modes, reps=args.reps, inner=args.inner)
        print("HM_SWEEP_512:", json.dumps(med_hm, indent=2), "CLK:", clk_hm, flush=True)
        out_data["hm_sweep_512"] = med_hm
        out_data["hm_clk_512"] = clk_hm

        for t in (x_t, gm_t, bt_t, w_t):
            ttnn.deallocate(t)

        # 4. Multi-size timing check (S=256 and S=768) for f4442 vs f3322 vs stock
        ms_sizes = {}
        for sz in (256, 768):
            g2 = torch.Generator().manual_seed(sz + 9)
            xs = ttnn.from_torch(torch.randn(1, sz, sz, K, generator=g2).bfloat16().float(),
                                 dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            gms = ttnn.from_torch((1.0 + 0.1 * torch.randn(1, K, generator=g2)).bfloat16().float(),
                                  dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            bts = ttnn.from_torch((0.1 * torch.randn(1, K, generator=g2)).bfloat16().float(),
                                  dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            ws = ttnn.from_torch((torch.randn(K, H, generator=g2) / (K ** 0.5)).bfloat16().float(),
                                 dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            mc = ttnn.L1_MEMORY_CONFIG if sz <= 512 else ttnn.DRAM_MEMORY_CONFIG
            modes_sz = {
                "stock_ln": lambda: ttnn.deallocate(ttnn.layer_norm(xs, weight=gms, bias=bts, epsilon=1e-5, compute_kernel_config=cfg_h3, memory_config=mc)),
                "ln_f4442": lambda: (set_pl("HiFi4", "HiFi4", "HiFi4", "HiFi2"), ttnn.deallocate(PL.pair_ln(xs, gms, bts, grid, memory_config=mc))),
                "ln_f3322": lambda: (set_pl("HiFi3", "HiFi3", "HiFi2", "HiFi2"), ttnn.deallocate(PL.pair_ln(xs, gms, bts, grid, memory_config=mc))),
                "hm_f4442": lambda: (set_pl("HiFi4", "HiFi4", "HiFi4", "HiFi2"), ttnn.deallocate(PL.pair_ln_proj_hm(xs, gms, bts, ws, ckc_h3, grid, memory_config=ttnn.L1_MEMORY_CONFIG))),
                "hm_f3322": lambda: (set_pl("HiFi3", "HiFi3", "HiFi2", "HiFi2"), ttnn.deallocate(PL.pair_ln_proj_hm(xs, gms, bts, ws, ckc_h3, grid, memory_config=ttnn.L1_MEMORY_CONFIG))),
            }
            m_sz, c_sz = time_modes(dev, modes_sz, reps=4, inner=12)
            ms_sizes[str(sz)] = {"ms": m_sz, "clk": c_sz}
            for t in (xs, gms, bts, ws):
                ttnn.deallocate(t)
        print("MULTI_SIZE:", json.dumps(ms_sizes, indent=2), flush=True)
        out_data["multi_size"] = ms_sizes

        set_pl()
        if args.out:
            Path(args.out).write_text(json.dumps(out_data, indent=2) + "\n")
    print("DONE_SWEEP_PAIR_LN", flush=True)


if __name__ == "__main__":
    main()
