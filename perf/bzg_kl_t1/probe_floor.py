#!/usr/bin/env python3
"""Stage 1 floor & per-stage ablation of current origin/main T1 (PR #64) at S=512, C=128 on Galaxy BH."""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "perf")]
from perf.bzg_kl_trimul.roofline_probe import clk, run_interleaved

N, C = 512, 128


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
    mask_t = torch.ones((1, N, N), dtype=torch.bfloat16)

    put = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(
        t, layout=ttnn.TILE_LAYOUT, dtype=dt, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    z, lw, lb = put(z_t), put(lw_t), put(lb_t)
    wpT, wgT, wgo, mask = put(wpT_t), put(wgT_t), put(wgo_t), put(mask_t)

    z64 = z_t.double()
    mean = z64.mean(-1, keepdim=True)
    var = ((z64 - mean) ** 2).mean(-1, keepdim=True)
    xn64 = (z64 - mean) * torch.rsqrt(var + 1e-5) * lw_t.double() + lb_t.double()
    ab64 = (xn64 @ wpT_t.double().T) * torch.sigmoid(xn64 @ wgT_t.double().T)
    refs = (ab64[..., :C].permute(0, 3, 1, 2), ab64[..., C:].permute(0, 3, 1, 2), xn64 @ wgo_t.double())

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg_h3 = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        ckc_h3 = T._mm_generic.ckc_args(cfg_h3)
        ckc_h2 = (ttnn.MathFidelity.HiFi2,) + ckc_h3[1:]
        grid = tuple(T.COMPUTE_GRID_MAIN)
        print(f"[INFO] grid={grid} ckc_h3={ckc_h3} mhz={clk()} load={os.getloadavg()[0]:.2f}", flush=True)

        def call_t1(cfg_d):
            il = cfg_d.get("il", 4)
            nb = cfg_d.get("nb", 8)
            sig = cfg_d.get("sig", 2)
            rr = cfg_d.get("rr", False)
            lnb = cfg_d.get("lnb", True)
            dl1a = cfg_d.get("dl1a", True)
            qord = cfg_d.get("qord", 1)
            dbl = cfg_d.get("dbl", True)
            wfl = cfg_d.get("wfl", 1)
            zil = cfg_d.get("zil", 1)
            nostall = cfg_d.get("nostall", True)
            abl = cfg_d.get("abl", 0)
            fg = cfg_d.get("fg", False)
            use_mask = cfg_d.get("mask", True)
            hifi2 = cfg_d.get("hifi2", False)
            ng = cfg_d.get("ng", 4)
            g = tuple(cfg_d.get("grid", grid))

            TT.SIGPOLY_OV = sig
            TT.T1_ABL = abl
            TT.T1_L1_OUTPUT = "auto"
            opts = (lnb, rr, dl1a, qord, dbl, wfl, nostall, zil)

            oa = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                                ttnn.L1_MEMORY_CONFIG)
            ob = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                                ttnn.DRAM_MEMORY_CONFIG)
            og = ttnn.allocate_tensor_on_device(ttnn.Shape([1, N, N, C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                                ttnn.DRAM_MEMORY_CONFIG)
            outs = [oa, ob, og]
            ckc = ckc_h2 if hifi2 else ckc_h3
            m_arg = mask if use_mask else None
            key = ("probe_floor", tuple(sorted(cfg_d.items())))
            entry = TT._CACHE.get(key)
            if entry is None:
                entry = TT._CACHE[key] = TT._build_t1(
                    z, lw, lb, wpT, wgT, wgo, outs, g, ckc, m_arg, 1e-5,
                    il, nb, False, 0, 0, None, True, True, fg, False, (0, 8, 0, ng), None, False, opts=opts)
            reader, writer, _ = entry["kernels"]
            reader.common_runtime_args = [
                z.buffer_address(), wpT.buffer_address(), wgT.buffer_address(), wgo.buffer_address(),
                lw.buffer_address(), lb.buffer_address(), (m_arg if m_arg is not None else z).buffer_address(),
                oa.buffer_address(), ob.buffer_address(),
            ] + entry["mc"]
            writer.common_runtime_args = [o.buffer_address() for o in outs]
            pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
            ttnn.generic_op([z, wpT, wgT, wgo, lw, lb] + ([m_arg] if m_arg is not None else []) + outs, pd)
            return oa, ob, og

        arms = [
            # Current shipping main (PR #64)
            ("ship_main",           dict()),
            ("ship_unmasked",       dict(mask=False)),
            ("ship_hifi2",          dict(hifi2=True)),
            ("ship_fg_unmasked",    dict(fg=True, mask=False, dl1a=False, qord=0)),
            ("ship_fg_h2_unmask",   dict(fg=True, mask=False, dl1a=False, qord=0, hifi2=True)),
            ("ship_fg_il8_unmask",  dict(fg=True, mask=False, il=8, nb=8, rr=True, dl1a=False, qord=0)),
            # Compute-only decomposition on CURRENT shipping main (LNB=1, sig=2, NOSTALL=1)
            ("cp_all_112",          dict(abl=112)),
            ("cp_no_ln",            dict(abl=112 | 1)),
            ("cp_no_gout",          dict(abl=112 | 2)),
            ("cp_no_abmm",          dict(abl=112 | 4)),
            ("cp_no_gate",          dict(abl=112 | 8)),
            ("cp_no_sig",           dict(abl=112 | 512)),
            ("cp_hifi2",            dict(abl=112, hifi2=True)),
            ("cp_fg_unmask",        dict(abl=112, fg=True, mask=False, dl1a=False, qord=0)),
            ("cp_fg_h2_unmask",     dict(abl=112, fg=True, mask=False, dl1a=False, qord=0, hifi2=True)),
            ("cp_fg_nosig_unmask",  dict(abl=112 | 512, fg=True, mask=False, dl1a=False, qord=0)),
            # DM-only decomposition on CURRENT shipping main (IL=4, nb=8, DL1A=1, Q1, DBL=1, WFL=1)
            ("dm_ship_il4",         dict(abl=15)),
            ("dm_il4_no_zrd",       dict(abl=15 | 16)),
            ("dm_il4_no_gath",      dict(abl=15 | 32)),
            ("dm_il4_no_wr",        dict(abl=15 | 64)),
            ("dm_il4_zrd_only",     dict(abl=15 | 32 | 64)),
            ("dm_il4_gath_only",    dict(abl=15 | 16 | 64)),
            ("dm_il4_wr_only",      dict(abl=15 | 16 | 32)),
            ("dm_il4_nog",          dict(abl=15, ng=0)),
            ("dm_il8_rr_nb8",       dict(abl=15, il=8, nb=8, rr=True)),
            ("dm_il8_rr_nb16",      dict(abl=15, il=8, nb=16, rr=True)),
            ("dm_il8_norr_nb8",     dict(abl=15, il=8, nb=8, rr=False)),
            ("dm_il16_rr_nb8",      dict(abl=15, il=16, nb=8, rr=True)),
            ("dm_il16_rr_nog",      dict(abl=15, il=16, nb=8, rr=True, ng=0)),
            ("floor_127",           dict(abl=127)),
        ]

        ref = None
        valid = []
        acc = {}
        for name, cfg_d in arms:
            try:
                outs = call_t1(cfg_d)
                ttnn.synchronize_device(dev)
                if cfg_d.get("abl", 0) == 0 and cfg_d.get("ng", 4) == 4:
                    ts = [ttnn.to_torch(o).clone() for o in outs]
                    if ref is None:
                        ref = ts
                    eq = [bool(torch.equal(t, p)) for t, p in zip(ts, ref)]
                    r64 = [round(float(((t.double() - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt()).item()), 6)
                           for t, r in zip(ts, refs)]
                    acc[name] = dict(eq=eq, rel64=r64)
                    print(f"[CHECK] {name:20s} eq={eq} rel64={r64}", flush=True)
                for o in outs:
                    ttnn.deallocate(o)
                valid.append((name, cfg_d))
            except Exception as e:
                print(f"[SKIP ] {name:20s} {e}", flush=True)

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
                for o in outs:
                    ttnn.deallocate(o)
            ttnn.synchronize_device(dev)
            return (time.perf_counter_ns() - t0) / (1e6 * calls), clock, os.getloadavg()[0]

        res = run_interleaved(dev, ttnn, valid, run_one, reps=5, calls=calls)
        for name, row in res.items():
            extra = acc.get(name, {})
            print(f"[TIME ] {name:20s} ms={row['ms']:7.4f}  delta={row['delta']:+7.4f}  mhz={row['mhz']:4.0f} (min {row['min_mhz']})  {extra}", flush=True)
        print(json.dumps({"event": "probe_floor", "res": res, "acc": acc}), flush=True)


if __name__ == "__main__":
    main()
