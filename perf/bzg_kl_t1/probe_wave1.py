#!/usr/bin/env python3
"""Wave 1 probe: dissect IL=16 DM stages + test T1_H_OUTER, T1_G_READER, T1_GATH_WR, T1FGATE+nostall+T1GMASK, T1_LN_FAST."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "perf")]
from perf.bzg_kl_trimul.roofline_probe import clk, run_interleaved

N, C, N_REAL = 512, 128, 491


def fp64_ref(z_t, lw_t, lb_t, wpT_t, wgT_t, wgo_t, mask_t):
    import torch
    z = z_t.double()
    mean = z.mean(dim=-1, keepdim=True)
    var = ((z - mean) ** 2).mean(dim=-1, keepdim=True)
    xn = (z - mean) * torch.rsqrt(var + 1e-5) * lw_t.double() + lb_t.double()
    g_out = xn @ wgo_t.double()
    p = xn @ wpT_t.double().t()
    g = torch.sigmoid(xn @ wgT_t.double().t())
    ab = p * g
    a = ab[..., :C] * mask_t.double().unsqueeze(-1)
    b = ab[..., C:]
    # [1, N, N, C] -> [1, C, N, N]
    return a.permute(0, 3, 1, 2).contiguous(), b.permute(0, 3, 1, 2).contiguous(), g_out


def rel_rms(x, ref):
    import torch
    d = x.double() - ref
    return float(torch.sqrt((d * d).mean()) / torch.sqrt((ref * ref).mean()))


def main():
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from tt_bio import boltz2, tenstorrent as T, trimul_tail as TT

    dev = T.get_device()
    rng = torch.Generator().manual_seed(42)
    z_t = (torch.randn((1, N, N, C), generator=rng) * 0.2).bfloat16()
    lw_t = (torch.ones((1, C)) + 0.1 * torch.randn((1, C), generator=rng)).bfloat16()
    lb_t = (torch.randn((1, C), generator=rng) * 0.1).bfloat16()
    wpT_t = (torch.randn((2 * C, C), generator=rng) * 0.1).bfloat16()
    wgT_t = (torch.randn((2 * C, C), generator=rng) * 0.1).bfloat16()
    wgo_t = (torch.randn((C, C), generator=rng) * 0.1).bfloat16()
    # Partial-padded 0/1 mask: row 491 splits tile 15 mid-tile (rows 0..10 active, 11..31 zero) AND cols 491..511 zero!
    mask_t = torch.zeros((1, N, N), dtype=torch.bfloat16)
    mask_t[:, :N_REAL, :N_REAL] = 1.0

    ref_a, ref_b, ref_g = fp64_ref(z_t, lw_t, lb_t, wpT_t, wgT_t, wgo_t, mask_t)

    put = lambda t: ttnn.from_torch(
        t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    z, lw, lb = put(z_t), put(lw_t), put(lb_t)
    wpT, wgT, wgo, mask = put(wpT_t), put(wgT_t), put(wgo_t), put(mask_t)

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        ckc = T._mm_generic.ckc_args(cfg)
        grid = tuple(T.COMPUTE_GRID_MAIN)

        def call_t1(cfg_d):
            il = cfg_d.get("il", 4)
            nb = cfg_d.get("nb", 8)
            rr = cfg_d.get("rr", False)
            dl1a = cfg_d.get("dl1a", True)
            qord = cfg_d.get("qord", 1)
            dbl = cfg_d.get("dbl", True)
            wfl = cfg_d.get("wfl", 1)
            zil = cfg_d.get("zil", 1)
            abl = cfg_d.get("abl", 0)
            fg = cfg_d.get("fg", False)
            gm = cfg_d.get("gm", False)
            ho = cfg_d.get("ho", False)
            gr = cfg_d.get("gr", False)
            gwr = cfg_d.get("gwr", False)
            lnf = cfg_d.get("lnf", False)
            fgd = cfg_d.get("fgd", 2)
            ng = cfg_d.get("ng", 4)
            g = tuple(cfg_d.get("grid", grid))

            TT.SIGPOLY_OV = 2
            TT.T1_ABL = abl
            TT.T1_L1_OUTPUT = "auto"
            TT.T1_H_OUTER = ho
            TT.T1_G_READER = gr
            TT.T1_GATH_WR = gwr
            TT.T1_LN_FAST = lnf
            TT.T1_FGD = fgd
            opts = (True, rr, dl1a, qord, dbl, wfl, True, zil)

            oa = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                                ttnn.L1_MEMORY_CONFIG)
            ob = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                                ttnn.DRAM_MEMORY_CONFIG)
            og = ttnn.allocate_tensor_on_device(ttnn.Shape([1, N, N, C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                                ttnn.DRAM_MEMORY_CONFIG)
            outs = [oa, ob, og]
            key = ("probe_w1", tuple(sorted(cfg_d.items())))
            entry = TT._CACHE.get(key)
            if entry is None:
                entry = TT._CACHE[key] = TT._build_t1(
                    z, lw, lb, wpT, wgT, wgo, outs, g, ckc, mask, 1e-5,
                    il, nb, False, 0, 0, None, True, True, fg, False, (0, 8, 0, ng), None, gm, opts=opts)
            reader, writer, _ = entry["kernels"]
            reader.common_runtime_args = [
                z.buffer_address(), wpT.buffer_address(), wgT.buffer_address(), wgo.buffer_address(),
                lw.buffer_address(), lb.buffer_address(), mask.buffer_address(),
                oa.buffer_address(), ob.buffer_address(),
            ] + ([og.buffer_address()] if gr else []) + entry["mc"]
            writer.common_runtime_args = [o.buffer_address() for o in outs] + ([mask.buffer_address()] if gm else [])
            pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
            ttnn.generic_op([z, wpT, wgT, wgo, lw, lb, mask] + outs, pd)
            return oa, ob, og

        arms = [
            # Reference
            ("ship_il4_q1",                 dict(il=4,  nb=8, qord=1, dl1a=True)),
            # --- 1. Exact DM sub-stage dissection at IL=16 (ABL=15 + 2048/4096/8192/32/16) ---
            ("dm_il16_all",                 dict(abl=15, il=16, nb=8, qord=1, rr=True, dl1a=True)),
            ("dm_il16_no_a",                dict(abl=15 | 2048, il=16, nb=8, qord=1, rr=True, dl1a=True)),
            ("dm_il16_no_b",                dict(abl=15 | 4096, il=16, nb=8, qord=1, rr=True, dl1a=True)),
            ("dm_il16_no_g",                dict(abl=15 | 8192, il=16, nb=8, qord=1, rr=True, dl1a=True)),
            ("dm_il16_no_gath",             dict(abl=15 | 32,   il=16, nb=8, qord=1, rr=True, dl1a=True)),
            ("dm_il16_no_zrd",              dict(abl=15 | 16,   il=16, nb=8, qord=1, rr=True, dl1a=True)),
            ("dm_il16_bwr_only",            dict(abl=15 | 16 | 32 | 2048 | 8192, il=16, nb=8, qord=1, rr=True, dl1a=True)),
            ("dm_il16_awr_only",            dict(abl=15 | 16 | 32 | 4096 | 8192, il=16, nb=8, qord=1, rr=True, dl1a=True)),
            ("dm_il16_gwr_only",            dict(abl=15 | 16 | 32 | 2048 | 4096, il=16, nb=8, qord=1, rr=True, dl1a=True)),
            # --- 2. DM optimizations: H_OUTER, G_READER, GATH_WR, NB, IL=8/16/32 ---
            ("dm_il8_ho",                   dict(abl=15, il=8,  nb=8, qord=1, rr=False, ho=True)),
            ("dm_il8_ho_gr",                dict(abl=15, il=8,  nb=8, qord=1, rr=False, ho=True, gr=True)),
            ("dm_il16_ho",                  dict(abl=15, il=16, nb=8, qord=1, rr=False, ho=True)),
            ("dm_il16_ho_rr",               dict(abl=15, il=16, nb=8, qord=1, rr=True,  ho=True)),
            ("dm_il16_ho_gr",               dict(abl=15, il=16, nb=8, qord=1, rr=False, ho=True, gr=True)),
            ("dm_il16_ho_rr_gr",            dict(abl=15, il=16, nb=8, qord=1, rr=True,  ho=True, gr=True)),
            ("dm_il16_ho_gwr",              dict(abl=15, il=16, nb=8, qord=1, rr=False, ho=True, gwr=True)),
            ("dm_il16_ho_gr_gwr",           dict(abl=15, il=16, nb=8, qord=1, rr=False, ho=True, gr=True, gwr=True)),
            ("dm_il16_ho_gr_nb16",          dict(abl=15, il=16, nb=16, qord=1, rr=False, ho=True, gr=True)),
            ("dm_il16_ho_gr_q0_nb4",        dict(abl=15, il=16, nb=4,  qord=0, rr=False, ho=True, gr=True)),
            ("dm_il16_ho_q0_nb4",           dict(abl=15, il=16, nb=4,  qord=0, rr=False, ho=True, gr=False)),
            ("dm_il16_ho_q2_nb4",           dict(abl=15, il=16, nb=4,  qord=2, rr=False, ho=True, gr=False)),
            ("dm_il32_ho_gr",               dict(abl=15, il=32, nb=8, qord=1, rr=False, ho=True, gr=True, fg=True, gm=True, fgd=1)),
            ("dm_il32_ho_q0_nb4",           dict(abl=15, il=32, nb=4, qord=0, rr=False, ho=True, gr=False, fg=True, gm=True, fgd=1)),
            # --- 3. Compute optimizations (ABL=112) ---
            ("cp_fg_nostall_il16",          dict(abl=112, il=16, nb=8, qord=1, ho=True, fg=True, gm=True)),
            ("cp_lnfast_il16",              dict(abl=112, il=16, nb=8, qord=1, ho=True, lnf=True)),
            ("cp_fg_nostall_lnfast_il16",   dict(abl=112, il=16, nb=8, qord=1, ho=True, fg=True, gm=True, lnf=True)),
            ("cp_fg_nostall_lnfast_il32",   dict(abl=112, il=32, nb=8, qord=1, ho=True, fg=True, gm=True, lnf=True, fgd=1)),
            # --- 4. Full E2E Wave 1 candidates (ABL=0, partial-padded mask, verified vs fp64!) ---
            ("e2e_fg_gm_il4",               dict(il=4,  nb=8, qord=1, fg=True, gm=True)),
            ("e2e_fg_gm_il8_ho_gr_lnf",     dict(il=8,  nb=8, qord=1, ho=True, gr=True, fg=True, gm=True, lnf=True)),
            ("e2e_fg_gm_il16_ho",           dict(il=16, nb=8, qord=1, ho=True, fg=True, gm=True)),
            ("e2e_fg_gm_il16_ho_gr",        dict(il=16, nb=8, qord=1, ho=True, gr=True, fg=True, gm=True)),
            ("e2e_fg_gm_il16_ho_lnf",       dict(il=16, nb=8, qord=1, ho=True, fg=True, gm=True, lnf=True)),
            ("e2e_fg_gm_il16_ho_gr_lnf",    dict(il=16, nb=8, qord=1, ho=True, gr=True, fg=True, gm=True, lnf=True)),
            ("e2e_fg_gm_il16_ho_q0_nb4_lnf",dict(il=16, nb=4, qord=0, ho=True, gr=False, fg=True, gm=True, lnf=True)),
            ("e2e_fg_gm_il16_ho_gr_q0_nb4", dict(il=16, nb=4, qord=0, ho=True, gr=True, fg=True, gm=True, lnf=True)),
            ("e2e_fg_gm_il16_ho_q2_nb4_lnf",dict(il=16, nb=4, qord=2, ho=True, gr=False, fg=True, gm=True, lnf=True)),
            ("e2e_fg_gm_il16_ho_rr_gr_lnf", dict(il=16, nb=8, qord=1, ho=True, rr=True, gr=True, fg=True, gm=True, lnf=True)),
            ("e2e_fg_gm_il16_ho_gr_gwr_lnf",dict(il=16, nb=8, qord=1, ho=True, gr=True, gwr=True, fg=True, gm=True, lnf=True)),
            ("e2e_fg_gm_il32_ho_gr_lnf",    dict(il=32, nb=8, qord=1, ho=True, gr=True, fg=True, gm=True, lnf=True, fgd=1)),
            ("e2e_fg_gm_il32_ho_q0_nb4_lnf",dict(il=32, nb=4, qord=0, ho=True, gr=False, fg=True, gm=True, lnf=True, fgd=1)),
        ]

        out = {}
        for name, cfg_d in arms:
            try:
                oa, ob, og = call_t1(cfg_d)
                ttnn.synchronize_device(dev)
                info = {}
                if cfg_d.get("abl", 0) == 0:
                    a_t = ttnn.to_torch(oa)
                    b_t = ttnn.to_torch(ob)
                    g_t = ttnn.to_torch(og)
                    # Check masked-out region of a is EXACTLY zero!
                    mask_zero_max = float(a_t[:, :, N_REAL:, :].abs().max()) + float(a_t[:, :, :, N_REAL:].abs().max())
                    info["rel64"] = [round(rel_rms(a_t, ref_a), 6), round(rel_rms(b_t, ref_b), 6), round(rel_rms(g_t, ref_g), 6)]
                    info["mask0_max"] = mask_zero_max
                for t in (oa, ob, og):
                    ttnn.deallocate(t)
                out[name] = info
                print(f"[check] {name:30s} {info}", flush=True)
            except Exception as e:
                print(f"[ERR] {name:30s} {e}", flush=True)
                out[name] = {"err": str(e)}

        ok_arms = [(n, c) for n, c in arms if "err" not in out[n]]

        calls = 12
        def run_one(spec):
            _, cfg_d = spec
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter_ns()
            clock = 0
            for i in range(calls):
                outs = call_t1(cfg_d)
                if i == calls // 2:
                    clock = clk()
                for t in outs:
                    ttnn.deallocate(t)
            ttnn.synchronize_device(dev)
            return (time.perf_counter_ns() - t0) / (1e6 * calls), clock, os.getloadavg()[0]

        stats = run_interleaved(dev, ttnn, ok_arms, run_one, reps=6, calls=calls)
        print("\n=== WAVE 1 SUMMARY ===", flush=True)
        for n, _ in ok_arms:
            st = stats[n]
            out[n].update(st)
            print(f"{n:32s}  ms={st['ms']:7.4f}  d={st['delta']:+7.4f}  mhz={st['mhz']:4.0f} (min {st['min_mhz']})  "
                  f"rel64={out[n].get('rel64')}  m0={out[n].get('mask0_max')}", flush=True)

        p = Path("/tmp/bzg_kl_t1_wave1.json")
        p.write_text(json.dumps(out, indent=2))
        print(f"wrote {p}", flush=True)


if __name__ == "__main__":
    main()
