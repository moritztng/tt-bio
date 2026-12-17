#!/usr/bin/env python3
"""Stage 2 DM symmetry & schedule screen on untouched origin/main T1 (QORD 0/1/2 x DL1A x IL 4/8/16 x RR x NB)."""
from __future__ import annotations

import json
import os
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
            use_mask = cfg_d.get("mask", True)
            ng = cfg_d.get("ng", 4)
            g = tuple(cfg_d.get("grid", grid))

            TT.SIGPOLY_OV = 2
            TT.T1_ABL = abl
            TT.T1_L1_OUTPUT = "auto"
            opts = (True, rr, dl1a, qord, dbl, wfl, True, zil)

            oa = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                                ttnn.L1_MEMORY_CONFIG)
            ob = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                                ttnn.DRAM_MEMORY_CONFIG)
            og = ttnn.allocate_tensor_on_device(ttnn.Shape([1, N, N, C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                                ttnn.DRAM_MEMORY_CONFIG)
            outs = [oa, ob, og]
            m_arg = mask if use_mask else None
            key = ("probe_dm", tuple(sorted(cfg_d.items())))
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
            # Reference
            ("ship_il4_q1",         dict(il=4,  nb=8, qord=1, dl1a=True)),
            # Real full-op symmetric QORD=0/2 with DL1A=True
            ("il4_q0_dl1a",         dict(il=4,  nb=8, qord=0, dl1a=True)),
            ("il4_q2_dl1a",         dict(il=4,  nb=8, qord=2, dl1a=True)),
            ("il8_rr_q0_dl1a",      dict(il=8,  nb=8, qord=0, dl1a=True, rr=True)),
            ("il8_rr_q2_dl1a",      dict(il=8,  nb=8, qord=2, dl1a=True, rr=True)),
            ("il16_rr_q0_dl1a",     dict(il=16, nb=8, qord=0, dl1a=True, rr=True)),
            ("il16_rr_q2_dl1a",     dict(il=16, nb=8, qord=2, dl1a=True, rr=True)),
            # DM-only (ABL=15) across QORD 0/1/2 x DL1A x IL 4/8/16
            ("dm_il4_q1_dl1a",      dict(abl=15, il=4,  nb=8, qord=1, dl1a=True)),
            ("dm_il4_q0_dl1a",      dict(abl=15, il=4,  nb=8, qord=0, dl1a=True)),
            ("dm_il4_q2_dl1a",      dict(abl=15, il=4,  nb=8, qord=2, dl1a=True)),
            ("dm_il4_q0_nodl1a",    dict(abl=15, il=4,  nb=8, qord=0, dl1a=False)),
            ("dm_il8_rr_q1_dl1a",   dict(abl=15, il=8,  nb=8, qord=1, dl1a=True, rr=True)),
            ("dm_il8_rr_q0_dl1a",   dict(abl=15, il=8,  nb=8, qord=0, dl1a=True, rr=True)),
            ("dm_il8_rr_q2_dl1a",   dict(abl=15, il=8,  nb=8, qord=2, dl1a=True, rr=True)),
            ("dm_il8_rr_q0_nb4",    dict(abl=15, il=8,  nb=4, qord=0, dl1a=True, rr=True)),
            ("dm_il8_rr_q0_nb16",   dict(abl=15, il=8,  nb=16, qord=0, dl1a=True, rr=True)),
            ("dm_il16_rr_q1_dl1a",  dict(abl=15, il=16, nb=8, qord=1, dl1a=True, rr=True)),
            ("dm_il16_rr_q0_dl1a",  dict(abl=15, il=16, nb=8, qord=0, dl1a=True, rr=True)),
            ("dm_il16_rr_q2_dl1a",  dict(abl=15, il=16, nb=8, qord=2, dl1a=True, rr=True)),
            ("dm_il16_rr_q0_nb4",   dict(abl=15, il=16, nb=4, qord=0, dl1a=True, rr=True)),
            ("dm_il16_rr_q0_12x9",  dict(abl=15, il=16, nb=8, qord=0, dl1a=True, rr=True, grid=(12, 9))),
            # Gather-only (no zrd, no wr) under QORD=1 vs QORD=0
            ("gath_il4_q1",         dict(abl=15 | 16 | 64, il=4,  nb=8, qord=1, dl1a=True)),
            ("gath_il4_q0",         dict(abl=15 | 16 | 64, il=4,  nb=8, qord=0, dl1a=True)),
            ("gath_il16_q0",        dict(abl=15 | 16 | 64, il=16, nb=8, qord=0, dl1a=True, rr=True)),
            # Write-only (no zrd, no gath) under QORD=1 vs QORD=0
            ("wr_il4_q1",           dict(abl=15 | 16 | 32, il=4,  nb=8, qord=1, dl1a=True)),
            ("wr_il4_q0",           dict(abl=15 | 16 | 32, il=4,  nb=8, qord=0, dl1a=True)),
            ("wr_il8_rr_q0",        dict(abl=15 | 16 | 32, il=8,  nb=8, qord=0, dl1a=True, rr=True)),
            ("wr_il16_rr_q0",       dict(abl=15 | 16 | 32, il=16, nb=8, qord=0, dl1a=True, rr=True)),
            # T1FGATE with DL1A + Q0!
            ("fg_il4_q0_dl1a",      dict(fg=True, mask=False, il=4,  nb=8, qord=0, dl1a=True)),
            ("fg_il8_rr_q0_dl1a",   dict(fg=True, mask=False, il=8,  nb=8, qord=0, dl1a=True, rr=True)),
            ("fg_il16_rr_q0_dl1a",  dict(fg=True, mask=False, il=16, nb=8, qord=0, dl1a=True, rr=True)),
        ]

        ref = None
        valid = []
        eq_map = {}
        for name, cfg_d in arms:
            try:
                outs = call_t1(cfg_d)
                ttnn.synchronize_device(dev)
                if cfg_d.get("abl", 0) == 0:
                    ts = [ttnn.to_torch(o).clone() for o in outs]
                    if ref is None:
                        ref = ts
                    eq_map[name] = [bool(torch.equal(t, p)) for t, p in zip(ts, ref)]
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
            print(f"[TIME ] {name:20s} ms={row['ms']:7.4f}  delta={row['delta']:+7.4f}  mhz={row['mhz']:4.0f} (min {row['min_mhz']})  eq={eq_map.get(name, '')}", flush=True)
        print(json.dumps({"event": "probe_dm", "res": res}), flush=True)


if __name__ == "__main__":
    main()
