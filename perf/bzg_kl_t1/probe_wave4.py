#!/usr/bin/env python3
"""Wave 4 surgical isolation: pinpoint the exact ms delta between dm_il16_ho_rr (0.69 ms),
cp_fg_il8/16 (0.60/0.66 ms), and e2e_il8/16 (mask=None vs all-1 N=512 vs ragged N=491, fg, gm, rr, ho, dl1a)."""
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
    mask491_t = torch.zeros((1, N, N), dtype=torch.bfloat16)
    mask491_t[:, :N_REAL, :N_REAL] = 1.0
    mask512_t = torch.ones((1, N, N), dtype=torch.bfloat16)

    put = lambda t: ttnn.from_torch(
        t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    z, lw, lb = put(z_t), put(lw_t), put(lb_t)
    wpT, wgT, wgo = put(wpT_t), put(wgT_t), put(wgo_t)
    masks = {"491": put(mask491_t), "512": put(mask512_t), "none": None}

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
            fgd = cfg_d.get("fgd", 2)
            mk_key = cfg_d.get("mk", "491")
            m = masks[mk_key]
            g = tuple(cfg_d.get("grid", grid))

            TT.SIGPOLY_OV = 2
            TT.T1_ABL = abl
            TT.T1_L1_OUTPUT = "auto"
            TT.T1_H_OUTER = ho
            TT.T1_G_READER = gr
            TT.T1_GATH_WR = False
            TT.T1_GATH_CPU = False
            TT.T1_LN_FAST = False
            TT.T1_FGD = fgd
            opts = (True, rr, dl1a, qord, dbl, wfl, True, zil)

            oa = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                                ttnn.L1_MEMORY_CONFIG)
            ob = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                                ttnn.DRAM_MEMORY_CONFIG)
            og = ttnn.allocate_tensor_on_device(ttnn.Shape([1, N, N, C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                                ttnn.DRAM_MEMORY_CONFIG)
            outs = [oa, ob, og]
            key = ("probe_w4", tuple(sorted(cfg_d.items())))
            entry = TT._CACHE.get(key)
            if entry is None:
                entry = TT._CACHE[key] = TT._build_t1(
                    z, lw, lb, wpT, wgT, wgo, outs, g, ckc, m, 1e-5,
                    il, nb, False, 0, 0, None, True, True, fg, False, (0, 8, 0, 4), None, gm, opts=opts)
            reader, writer, _ = entry["kernels"]
            m_arg = m if m is not None else z
            reader.common_runtime_args = [
                z.buffer_address(), wpT.buffer_address(), wgT.buffer_address(), wgo.buffer_address(),
                lw.buffer_address(), lb.buffer_address(), m_arg.buffer_address(),
                oa.buffer_address(), ob.buffer_address(),
            ] + ([og.buffer_address()] if gr else []) + entry["mc"]
            writer.common_runtime_args = [o.buffer_address() for o in outs] + ([m.buffer_address()] if gm else [])
            pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
            ttnn.generic_op([z, wpT, wgT, wgo, lw, lb] + ([m] if m is not None else []) + outs, pd)
            return oa, ob, og

        arms = [
            ("ship_il4_m491",              dict(il=4,  nb=8, qord=1, dl1a=True, mk="491")),
            ("ship_il4_m512",              dict(il=4,  nb=8, qord=1, dl1a=True, mk="512")),
            # --- True DM-only (ABL=15|512 skips sigmoid too!) ---
            ("dm_il16_nofg_nomk_ho_rr",    dict(abl=15 | 512, il=16, nb=8, qord=1, rr=True,  ho=True,  dl1a=True,  fg=False, gm=False, mk="none")),
            ("dm_il16_fg_nomk_ho_rr",      dict(abl=15 | 512, il=16, nb=8, qord=1, rr=True,  ho=True,  dl1a=True,  fg=True,  gm=False, mk="none")),
            ("dm_il16_fg_gm512_ho_rr",     dict(abl=15 | 512, il=16, nb=8, qord=1, rr=True,  ho=True,  dl1a=True,  fg=True,  gm=True,  mk="512")),
            ("dm_il16_fg_gm491_ho_rr",     dict(abl=15 | 512, il=16, nb=8, qord=1, rr=True,  ho=True,  dl1a=True,  fg=True,  gm=True,  mk="491")),
            ("dm_il16_fg_gm512_ho_rr_stga",dict(abl=15 | 512, il=16, nb=8, qord=0, rr=True,  ho=True,  dl1a=False, fg=True,  gm=True,  mk="512")),
            ("dm_il8_fg_nomk_ho_rr",       dict(abl=15 | 512, il=8,  nb=8, qord=1, rr=True,  ho=True,  dl1a=True,  fg=True,  gm=False, mk="none")),
            ("dm_il8_fg_gm512_ho_rr",      dict(abl=15 | 512, il=8,  nb=8, qord=1, rr=True,  ho=True,  dl1a=True,  fg=True,  gm=True,  mk="512")),
            ("dm_il8_fg_gm491_ho_rr",      dict(abl=15 | 512, il=8,  nb=8, qord=1, rr=True,  ho=True,  dl1a=True,  fg=True,  gm=True,  mk="491")),
            # --- Full E2E isolation at IL=16 ---
            ("e2e_il16_nofg_nomk_ho_rr",   dict(il=16, nb=8, qord=1, rr=True,  ho=True,  dl1a=True,  fg=False, gm=False, mk="none")),
            ("e2e_il16_fg_nomk_ho_rr",     dict(il=16, nb=8, qord=1, rr=True,  ho=True,  dl1a=True,  fg=True,  gm=False, mk="none")),
            ("e2e_il16_fg_gm512_ho_rr",    dict(il=16, nb=8, qord=1, rr=True,  ho=True,  dl1a=True,  fg=True,  gm=True,  mk="512")),
            ("e2e_il16_fg_gm491_ho_rr",    dict(il=16, nb=8, qord=1, rr=True,  ho=True,  dl1a=True,  fg=True,  gm=True,  mk="491")),
            ("e2e_il16_fg_gm512_norr",     dict(il=16, nb=8, qord=1, rr=False, ho=False, dl1a=True,  fg=True,  gm=True,  mk="512")),
            ("e2e_il16_fg_gm512_ho_norr",  dict(il=16, nb=8, qord=1, rr=False, ho=True,  dl1a=True,  fg=True,  gm=True,  mk="512")),
            ("e2e_il16_fg_gm512_ho_rr_stga",dict(il=16, nb=8, qord=0, rr=True, ho=True,  dl1a=False, fg=True,  gm=True,  mk="512")),
            ("e2e_il16_bitex_m512_ho_rr",  dict(il=16, nb=8, qord=1, rr=True,  ho=True,  dl1a=True,  fg=False, gm=False, mk="512")),
            # --- Full E2E isolation at IL=8 ---
            ("e2e_il8_fg_nomk_ho_rr",      dict(il=8,  nb=8, qord=1, rr=True,  ho=True,  dl1a=True,  fg=True,  gm=False, mk="none")),
            ("e2e_il8_fg_gm512_ho_rr",     dict(il=8,  nb=8, qord=1, rr=True,  ho=True,  dl1a=True,  fg=True,  gm=True,  mk="512")),
            ("e2e_il8_fg_gm491_ho_rr",     dict(il=8,  nb=8, qord=1, rr=True,  ho=True,  dl1a=True,  fg=True,  gm=True,  mk="491")),
            ("e2e_il8_fg_gm512_norr",      dict(il=8,  nb=8, qord=1, rr=False, ho=False, dl1a=True,  fg=True,  gm=True,  mk="512")),
            ("e2e_il8_fg_gm512_ho_rr_stga",dict(il=8,  nb=8, qord=0, rr=True,  ho=True,  dl1a=False, fg=True,  gm=True,  mk="512")),
            ("e2e_il8_bitex_m512_ho_rr",   dict(il=8,  nb=8, qord=1, rr=True,  ho=True,  dl1a=True,  fg=False, gm=False, mk="512")),
            ("e2e_il8_bitex_m512_norr",    dict(il=8,  nb=8, qord=1, rr=False, ho=False, dl1a=True,  fg=False, gm=False, mk="512")),
        ]

        ok_arms = []
        for name, cfg_d in arms:
            try:
                outs = call_t1(cfg_d)
                ttnn.synchronize_device(dev)
                for t in outs:
                    ttnn.deallocate(t)
                ok_arms.append((name, cfg_d))
            except Exception as e:
                print(f"[ERR] {name:30s} {e}", flush=True)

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
        print("\n=== WAVE 4 SURGICAL ISOLATION ===", flush=True)
        for n, _ in ok_arms:
            st = stats[n]
            print(f"{n:32s}  ms={st['ms']:7.4f}  d={st['delta']:+7.4f}  mhz={st['mhz']:4.0f} (min {st['min_mhz']})", flush=True)

        Path("/tmp/bzg_kl_t1_wave4.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
