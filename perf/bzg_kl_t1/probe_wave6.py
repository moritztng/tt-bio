#!/usr/bin/env python3
"""Wave 6 probe: (part A) IL=8 DM/QORD=1,2,3/gwr=0,1,2/wpace/NB/GO_DEPTH sweep;
(part B) SFPU ABL=512 ceiling + exact-zero gate_lut2z (SIGPOLY=4) + IL=16 gwr sweep."""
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
    return a.permute(0, 3, 1, 2).contiguous(), b.permute(0, 3, 1, 2).contiguous(), g_out


def rel_rms(x, ref):
    import torch
    d = x.double() - ref
    return float(torch.sqrt((d * d).mean()) / torch.sqrt((ref * ref).mean()))


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "a"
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

    ref491 = fp64_ref(z_t, lw_t, lb_t, wpT_t, wgT_t, wgo_t, mask491_t)
    ref512 = fp64_ref(z_t, lw_t, lb_t, wpT_t, wgT_t, wgo_t, mask512_t)

    put = lambda t: ttnn.from_torch(
        t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    z, lw, lb = put(z_t), put(lw_t), put(lb_t)
    wpT, wgT, wgo = put(wpT_t), put(wgT_t), put(wgo_t)
    masks = {"491": put(mask491_t), "512": put(mask512_t)}

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        ckc = T._mm_generic.ckc_args(cfg)
        grid = tuple(T.COMPUTE_GRID_MAIN)

        def call_t1(cfg_d):
            il = cfg_d.get("il", 8)
            nb = cfg_d.get("nb", 8)
            rr = cfg_d.get("rr", True)
            dl1a = cfg_d.get("dl1a", True)
            qord = cfg_d.get("qord", 1)
            dbl = cfg_d.get("dbl", True)
            wfl = cfg_d.get("wfl", 1)
            zil = cfg_d.get("zil", 1)
            zpre = cfg_d.get("zpre", 2)
            abl = cfg_d.get("abl", 0)
            fg = cfg_d.get("fg", True)
            gm = cfg_d.get("gm", True)
            ho = cfg_d.get("ho", True)
            gwr = cfg_d.get("gwr", 0)
            wpace = cfg_d.get("wpace", False)
            godep = cfg_d.get("godep", 2)
            fgd = cfg_d.get("fgd", 4)
            sigp = cfg_d.get("sigp", 2)
            mk_key = cfg_d.get("mk", "512")
            m = masks[mk_key]

            TT.SIGPOLY_OV = sigp
            TT.T1_ABL = abl
            TT.T1_L1_OUTPUT = "auto"
            TT.T1_H_OUTER = ho
            TT.T1_G_READER = False
            TT.T1_GATH_WR = gwr
            TT.T1_WR_PACE = wpace
            TT.T1_GO_DEPTH = godep
            TT.T1_GATH_CPU = False
            TT.T1_LN_FAST = False
            TT.T1_FGD = fgd
            TT.T1_ZPRE = zpre
            opts = (True, rr, dl1a, qord, dbl, wfl, True, zil)

            oa = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                                ttnn.L1_MEMORY_CONFIG)
            ob = ttnn.allocate_tensor_on_device(ttnn.Shape([1, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                                ttnn.DRAM_MEMORY_CONFIG)
            og = ttnn.allocate_tensor_on_device(ttnn.Shape([1, N, N, C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                                ttnn.DRAM_MEMORY_CONFIG)
            outs = [oa, ob, og]
            key = ("probe_w6", part, tuple(sorted(cfg_d.items())))
            entry = TT._CACHE.get(key)
            if entry is None:
                entry = TT._CACHE[key] = TT._build_t1(
                    z, lw, lb, wpT, wgT, wgo, outs, grid, ckc, m, 1e-5,
                    il, nb, False, 0, 0, None, True, True, fg, False, (0, 8, 0, 4), None, gm, opts=opts)
            reader, writer, _ = entry["kernels"]
            reader.common_runtime_args = [
                z.buffer_address(), wpT.buffer_address(), wgT.buffer_address(), wgo.buffer_address(),
                lw.buffer_address(), lb.buffer_address(), m.buffer_address(),
                oa.buffer_address(), ob.buffer_address(),
            ] + entry["mc"]
            writer.common_runtime_args = [o.buffer_address() for o in outs] + ([m.buffer_address()] if gm else [])
            pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
            ttnn.generic_op([z, wpT, wgT, wgo, lw, lb, m] + outs, pd)
            return oa, ob, og

        ship = ("ship_il4_m512", dict(il=4, nb=8, rr=False, ho=False, fg=False, gm=False, qord=1, dl1a=True, mk="512"))
        if part == "a":
            arms = [
                ship,
                ("il8_q1_dl1a_gwr0",       dict(qord=1, dl1a=True,  gwr=0, nb=8)),
                ("il8_q1_dl1a_wpace",      dict(qord=1, dl1a=True,  gwr=0, wpace=True, nb=8)),
                ("il8_q1_dl1a_gwr1_nb4",   dict(qord=1, dl1a=True,  gwr=1, nb=4)),
                ("il8_q1_dl1a_gwr1_nb8",   dict(qord=1, dl1a=True,  gwr=1, nb=8)),
                ("il8_q1_dl1a_gwr1_nb16",  dict(qord=1, dl1a=True,  gwr=1, nb=16)),
                ("il8_q1_dl1a_gwr1_nb32",  dict(qord=1, dl1a=True,  gwr=1, nb=32)),
                ("il8_q1_dl1a_gwr2_nb8",   dict(qord=1, dl1a=True,  gwr=2, nb=8)),
                ("il8_q1_dl1a_gwr1_go8",   dict(qord=1, dl1a=True,  gwr=1, nb=8, godep=8)),
                ("il8_q2_stga_gwr1_nb8",   dict(qord=2, dl1a=False, gwr=1, nb=8)),
                ("il8_q2_stga_gwr1_nb16",  dict(qord=2, dl1a=False, gwr=1, nb=16)),
                ("il8_q2_stga_gwr2_nb8",   dict(qord=2, dl1a=False, gwr=2, nb=8)),
                ("il8_q3_dl1a_gwr0_nb8",   dict(qord=3, dl1a=True,  gwr=0, nb=8)),
                ("il8_q3_dl1a_gwr1_nb8",   dict(qord=3, dl1a=True,  gwr=1, nb=8)),
                ("il8_q3_dl1a_gwr1_nb16",  dict(qord=3, dl1a=True,  gwr=1, nb=16)),
                ("il8_q3_dl1a_gwr2_nb8",   dict(qord=3, dl1a=True,  gwr=2, nb=8)),
                ("il8_q3_dl1a_gwr1_m491",  dict(qord=3, dl1a=True,  gwr=1, nb=8, mk="491")),
                ("dm_il8_q1_gwr1",         dict(abl=15 | 512, qord=1, dl1a=True,  gwr=1, nb=8)),
                ("dm_il8_q2_stga_gwr1",    dict(abl=15 | 512, qord=2, dl1a=False, gwr=1, nb=8)),
                ("dm_il8_q3_gwr1",         dict(abl=15 | 512, qord=3, dl1a=True,  gwr=1, nb=8)),
            ]
        else:
            arms = [
                ship,
                ("cp_il8_poly6",           dict(abl=112,       il=8,  sigp=2)),
                ("cp_il8_lut2z",           dict(abl=112,       il=8,  sigp=4)),
                ("cp_il8_nosig",           dict(abl=112 | 512, il=8,  sigp=2)),
                ("il8_q1_gwr1_poly6",      dict(il=8,  qord=1, dl1a=True,  gwr=1, nb=8, sigp=2)),
                ("il8_q1_gwr1_nosig",      dict(il=8,  qord=1, dl1a=True,  gwr=1, nb=8, sigp=2, abl=512)),
                ("il8_q1_gwr1_lut2z",      dict(il=8,  qord=1, dl1a=True,  gwr=1, nb=8, sigp=4)),
                ("il8_q2_stga_gwr1_lut2z", dict(il=8,  qord=2, dl1a=False, gwr=1, nb=8, sigp=4)),
                ("il8_q3_dl1a_gwr1_lut2z", dict(il=8,  qord=3, dl1a=True,  gwr=1, nb=8, sigp=4)),
                ("il8_q3_dl1a_gwr1_nosig", dict(il=8,  qord=3, dl1a=True,  gwr=1, nb=8, sigp=2, abl=512)),
                ("il8_q3_gwr1_lut2z_m491", dict(il=8,  qord=3, dl1a=True,  gwr=1, nb=8, sigp=4, mk="491")),
                ("il16_q1_dl1a_gwr1_p6",   dict(il=16, qord=1, dl1a=True,  gwr=1, nb=8, sigp=2)),
                ("il16_q2_stga_gwr1_p6",   dict(il=16, qord=2, dl1a=False, gwr=1, nb=8, sigp=2)),
                ("il16_q3_dl1a_gwr1_p6",   dict(il=16, qord=3, dl1a=True,  gwr=1, nb=8, sigp=2)),
                ("il16_q2_stga_gwr1_l2z",  dict(il=16, qord=2, dl1a=False, gwr=1, nb=8, sigp=4)),
                ("il16_q3_dl1a_gwr1_l2z",  dict(il=16, qord=3, dl1a=True,  gwr=1, nb=8, sigp=4)),
            ]

        out = {}
        ok_arms = []
        for name, cfg_d in arms:
            try:
                oa, ob, og = call_t1(cfg_d)
                ttnn.synchronize_device(dev)
                info = {}
                if cfg_d.get("abl", 0) == 0:
                    a_t, b_t, g_t = ttnn.to_torch(oa), ttnn.to_torch(ob), ttnn.to_torch(og)
                    ref_a, ref_b, ref_g = ref491 if cfg_d.get("mk") == "491" else ref512
                    info["rel64"] = [round(rel_rms(a_t, ref_a), 6), round(rel_rms(b_t, ref_b), 6), round(rel_rms(g_t, ref_g), 6)]
                    if cfg_d.get("mk") == "491":
                        info["m0"] = float(a_t[:, :, N_REAL:, :].abs().max()) + float(a_t[:, :, :, N_REAL:].abs().max())
                for t in (oa, ob, og):
                    ttnn.deallocate(t)
                out[name] = info
                ok_arms.append((name, cfg_d))
                print(f"[check] {name:30s} {info}", flush=True)
            except Exception as e:
                print(f"[ERR] {name:30s} {e}", flush=True)
                out[name] = {"err": str(e)}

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
        print(f"\n=== WAVE 6{part.upper()} SUMMARY ===", flush=True)
        for n, _ in ok_arms:
            st = stats[n]
            out[n].update(st)
            print(f"{n:30s}  ms={st['ms']:7.4f}  d={st['delta']:+7.4f}  mhz={st['mhz']:4.0f} (min {st['min_mhz']})  "
                  f"rel64={out[n].get('rel64')}  m0={out[n].get('m0')}", flush=True)

        Path(f"/tmp/bzg_kl_t1_wave6{part}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
