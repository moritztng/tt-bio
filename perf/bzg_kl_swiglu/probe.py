#!/usr/bin/env python3
"""Per-pipe roofline and config probes for bzg-kl-swiglu on Galaxy .33 (chips 10, 13, 14, 15).

Modes:
  transition   -- Transition (#6 pair_swiglu_ws + #7 layer_norm) baseline, ablations, ws_lofi, ws_ln_resid
  pb           -- #8 permute_back_pk (L1 bfp8 -> L1 bfp8) baseline, ablations, WG/RR/WB/ORD sweep
  apb          -- #9/_l1_layer_norm + #12/_narrow_proj_linear + #18/permute vs apb_ln
  triatt_mask  -- #10/_attend_pair add + #21/typecast on [1, 4, 512, 512] bias
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "perf")]

N, C, H_TR, H_APB, H_TA = 512, 128, 512, 16, 4


def emit(event: str, **kw):
    print(json.dumps(dict(event=event, **kw)), flush=True)


_CLK_PATH = None


def clk() -> int:
    global _CLK_PATH
    if _CLK_PATH is None:
        from tt_bio.runtime import umd_index_to_dev_node, visible_device_indices
        nodes = umd_index_to_dev_node()
        idx = visible_device_indices(os.environ.get("TT_VISIBLE_DEVICES", ""))[0]
        _CLK_PATH = f"/sys/class/tenstorrent/tenstorrent!{nodes[idx]}/tt_aiclk"
    with open(_CLK_PATH) as f:
        v = int(f.read())
    if not 0 < v < 2000:
        raise RuntimeError(f"bad clock {v}")
    return v


def sha(t) -> str:
    import torch
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy()).hexdigest()[:16]


def run_transition(dev, torch, ttnn, T, boltz2, args):
    from tt_bio import pair_swiglu_ws as PWS, triatt_qkv
    emit("grid", kind="transition", grid=tuple(T.COMPUTE_GRID_MAIN), free=triatt_qkv._free_l1(dev))
    gen = torch.Generator().manual_seed(733)
    rand = lambda *s: torch.randn(*s, generator=gen)  # noqa: E731
    w = {
        "norm.weight": (1 + rand(C) / 10).bfloat16().float(),
        "norm.bias": (rand(C) / 10).bfloat16().float(),
        "fc1.weight": (rand(H_TR, C) / C**0.5).bfloat16().float(),
        "fc2.weight": (rand(H_TR, C) / C**0.5).bfloat16().float(),
        "fc3.weight": (rand(C, H_TR) / H_TR**0.5).bfloat16().float(),
    }
    z_t = rand(1, N, N, C).bfloat16().float()
    base = ttnn.from_torch(z_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        mod = T.Transition(w, cfg)
        # Ensure _ws weights are built
        x0 = ttnn.clone(base)
        y0 = mod(x0, add_to_input=True)
        ttnn.synchronize_device(dev)
        ctrl = ttnn.to_torch(y0).reshape(z_t.shape).contiguous()
        ttnn.deallocate(y0)
        parts = mod._ws
        w12, w3 = parts[0]

        # (1) End-to-end Transition arms (LN + pair_swiglu_ws)
        e2e_arms = [
            ("main_default", True, True, False, False),       # WS_LN_L1, ws_psilu, HiFi2, no ws_ln_resid
            ("main_lofi", True, True, True, False),           # + ws_lofi
            ("ln_resid_hifi2", False, True, False, True),     # ws_ln_resid (in-kernel LN, HiFi2)
            ("ln_resid_lofi", False, True, True, True),       # ws_ln_resid + ws_lofi
            ("ln_only_l1", True, True, False, False),         # separate LN time only (special)
        ]
        # Verify outputs first
        for name, l1, ps, lofi, lnr in e2e_arms[:4]:
            T.WS_LN_L1 = l1
            T.WS_PSILU = ps
            levs = set(boltz2.BH_LEVERS_NORMAL)
            if lofi:
                levs.add("ws_lofi")
            if lnr:
                levs.add("ws_ln_resid")
            with T.lever_scope(levs):
                x = ttnn.clone(base)
                y = mod(x, add_to_input=True)
                ttnn.synchronize_device(dev)
                raw = ttnn.to_torch(y).reshape(z_t.shape).contiguous()
                ttnn.deallocate(y)
                diff = (raw.float() - ctrl.float()).abs()
                rel = float(diff.pow(2).mean().sqrt() / ctrl.float().pow(2).mean().sqrt())
                emit("e2e_check", arm=name, sha=sha(raw), identical=bool(torch.equal(raw, ctrl)),
                     max_abs=round(float(diff.max()), 6), rel_rms=round(rel, 6))

        samples = {s[0]: [] for s in e2e_arms}
        for rep in range(args.reps + 1):
            for name, l1, ps, lofi, lnr in (e2e_arms if rep % 2 == 0 else e2e_arms[::-1]):
                T.WS_LN_L1 = l1
                T.WS_PSILU = ps
                levs = set(boltz2.BH_LEVERS_NORMAL)
                if lofi:
                    levs.add("ws_lofi")
                if lnr:
                    levs.add("ws_ln_resid")
                with T.lever_scope(levs):
                    if name == "ln_only_l1":
                        ttnn.synchronize_device(dev)
                        t0 = time.perf_counter_ns()
                        clock = 0
                        for i in range(args.calls):
                            xn = ttnn.layer_norm(base, weight=mod.norm_weight, bias=mod.norm_bias,
                                                 epsilon=1e-5, compute_kernel_config=cfg,
                                                 memory_config=ttnn.L1_MEMORY_CONFIG)
                            ttnn.deallocate(xn)
                            if i == args.calls // 2:
                                clock = clk()
                        ttnn.synchronize_device(dev)
                        ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
                    else:
                        xs = [ttnn.clone(base) for _ in range(args.calls)]
                        ttnn.synchronize_device(dev)
                        t0 = time.perf_counter_ns()
                        clock = 0
                        for i, x in enumerate(xs):
                            mod(x, add_to_input=True)
                            if i == args.calls // 2:
                                clock = clk()
                        ttnn.synchronize_device(dev)
                        ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
                        for x in xs:
                            ttnn.deallocate(x)
                    if rep:
                        samples[name].append((ms, clock, os.getloadavg()[0]))
        b_rows = samples["main_default"]
        for name, rows in samples.items():
            med = statistics.median(r[0] for r in rows)
            delta = statistics.median(r[0] - b[0] for r, b in zip(rows, b_rows))
            emit("e2e_summary", arm=name, ms=round(med, 4), delta_ms=round(delta, 4),
                 proj_s_288=round(delta * 288 / 1000, 4), mhz=statistics.median(r[1] for r in rows),
                 max_load=round(max(r[2] for r in rows), 2))

        # (2) Direct pair_swiglu_ws per-pipe ablations with x_norm in L1 (exact main input!)
        x_norm = ttnn.layer_norm(base, weight=mod.norm_weight, bias=mod.norm_bias, epsilon=1e-5,
                                 compute_kernel_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
        fid_h2, fid_lo = ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi
        abl_arms = [
            ("ws_hifi2_ps", fid_h2, True, ()),
            ("ws_hifi2_nops", fid_h2, False, ()),
            ("ws_lofi_ps", fid_lo, True, ()),
            ("ws_lofi_nops", fid_lo, False, ()),
            ("no_silu_h2", fid_h2, True, (("WS_NO_SILU", "1"),)),
            ("no_silu_lo", fid_lo, True, (("WS_NO_SILU", "1"),)),
            ("no_fc12", fid_h2, True, (("WS_NO_FC12", "1"),)),
            ("no_fc3", fid_h2, True, (("WS_NO_FC3", "1"),)),
            ("no_gate", fid_h2, True, (("WS_NO_GATE", "1"),)),
            ("no_compute", fid_h2, True, (("WS_NO_FC12", "1"), ("WS_NO_SILU", "1"),
                                          ("WS_NO_GATE", "1"), ("WS_NO_FC3", "1"))),
            ("no_xread", fid_h2, True, (("WS_NO_XREAD", "1"),)),
            ("no_write", fid_h2, True, (("WS_NO_WRITE", "1"),)),
            ("no_io", fid_h2, True, (("WS_NO_XREAD", "1"), ("WS_NO_WRITE", "1"))),
            ("no_all", fid_h2, True, (("WS_NO_FC12", "1"), ("WS_NO_SILU", "1"), ("WS_NO_GATE", "1"),
                                      ("WS_NO_FC3", "1"), ("WS_NO_XREAD", "1"), ("WS_NO_WRITE", "1"))),
        ]
        abl_samples = {s[0]: [] for s in abl_arms}
        for rep in range(args.reps + 1):
            for name, fid, ps, defs in (abl_arms if rep % 2 == 0 else abl_arms[::-1]):
                xs = [ttnn.clone(base) for _ in range(args.calls)]
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter_ns()
                clock = 0
                for i, x in enumerate(xs):
                    PWS.pair_swiglu(x_norm, w12, w3, fid, defines=defs, resid=x, pack_silu=ps)
                    if i == args.calls // 2:
                        clock = clk()
                ttnn.synchronize_device(dev)
                ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
                for x in xs:
                    ttnn.deallocate(x)
                if rep:
                    abl_samples[name].append((ms, clock, os.getloadavg()[0]))
        ttnn.deallocate(x_norm)
        b_abl = abl_samples["ws_hifi2_ps"]
        for name, rows in abl_samples.items():
            med = statistics.median(r[0] for r in rows)
            delta = statistics.median(r[0] - b[0] for r, b in zip(rows, b_abl))
            emit("ws_abl", arm=name, ms=round(med, 4), delta_ms=round(delta, 4),
                 proj_s_288=round(delta * 288 / 1000, 4), mhz=statistics.median(r[1] for r in rows))


def run_pb(dev, torch, ttnn, T, boltz2, args):
    from tt_bio import permute_back_pk as PB, triatt_qkv
    grid = tuple(T.COMPUTE_GRID_MAIN)
    emit("grid", kind="pb", grid=grid, free=triatt_qkv._free_l1(dev))
    gen = torch.Generator().manual_seed(735)
    x_t = torch.randn(1, C, N, N, generator=gen).bfloat16().float()
    x_l1 = ttnn.from_torch(x_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b,
                           device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    out_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, N, N, C]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT,
                                            dev, ttnn.L1_MEMORY_CONFIG)
    poison = ttnn.full(ttnn.Shape([1, N, N, C]), -13.5, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
                       device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    # (name, WG, RR, WB, ORD, OUT_TILES, ABL)
    arms = [
        ("default_wg4", 4, 0, 8, 1, 16, 0),
        ("wg1_wb8", 1, 0, 8, 1, 16, 0),
        ("wg1_wb16", 1, 0, 16, 1, 32, 0),
        ("wg1_wb32", 1, 0, 32, 1, 64, 0),
        ("wg2_wb8", 2, 0, 8, 1, 16, 0),
        ("wg1_rr1_wb8", 1, 1, 8, 1, 16, 0),
        ("wg4_rr1", 4, 1, 8, 1, 16, 0),
        ("wg1_ord0", 1, 0, 8, 0, 16, 0),
        ("abl_no_read", 4, 0, 8, 1, 16, 1),
        ("abl_no_til_tr", 4, 0, 8, 1, 16, 2),
        ("abl_no_write", 1, 0, 8, 1, 16, 4),
        ("abl_no_tr", 4, 0, 8, 1, 16, 8),
        ("abl_no_io", 1, 0, 8, 1, 16, 5),
        ("abl_no_all", 1, 0, 8, 1, 16, 7),
    ]

    def set_pb(wg, rr, wb, ord_, ot, abl):
        PB.WG, PB.RR, PB.WB, PB.ORD, PB.OUT_TILES, PB.ABL = wg, rr, wb, ord_, ot, abl

    ctrl = None
    for name, wg, rr, wb, ord_, ot, abl in arms:
        set_pb(wg, rr, wb, ord_, ot, abl)
        if abl == 0:
            ttnn.copy(poison, out_l1)
            PB.permute_back_pk(x_l1, out_l1, grid)
            ttnn.synchronize_device(dev)
            raw = ttnn.to_torch(out_l1).reshape(1, N, N, C).contiguous()
            if ctrl is None:
                ctrl = raw
            emit("pb_check", arm=name, sha=sha(raw), identical=bool(torch.equal(raw, ctrl)),
                 max_abs=float((raw.float() - ctrl.float()).abs().max()))

    samples = {s[0]: [] for s in arms}
    for rep in range(args.reps + 1):
        for name, wg, rr, wb, ord_, ot, abl in (arms if rep % 2 == 0 else arms[::-1]):
            set_pb(wg, rr, wb, ord_, ot, abl)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter_ns()
            clock = 0
            for i in range(args.calls):
                PB.permute_back_pk(x_l1, out_l1, grid)
                if i == args.calls // 2:
                    clock = clk()
            ttnn.synchronize_device(dev)
            ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
            if rep:
                samples[name].append((ms, clock, os.getloadavg()[0]))
    b_rows = samples["default_wg4"]
    for name, rows in samples.items():
        med = statistics.median(r[0] for r in rows)
        delta = statistics.median(r[0] - b[0] for r, b in zip(rows, b_rows))
        emit("pb_summary", arm=name, ms=round(med, 4), delta_ms=round(delta, 4),
             proj_s_544=round(delta * 544 / 1000, 4), mhz=statistics.median(r[1] for r in rows))


def run_apb(dev, torch, ttnn, T, boltz2, args):
    from tt_bio import triatt_ln as TLN, mm_generic as MG, triatt_qkv
    grid = tuple(T.COMPUTE_GRID_MAIN)
    emit("grid", kind="apb", grid=grid, free=triatt_qkv._free_l1(dev))
    gen = torch.Generator().manual_seed(737)
    rand = lambda *s: torch.randn(*s, generator=gen)  # noqa: E731
    w = {
        "proj_z.0.weight": (1 + rand(C) / 10).bfloat16().float(),
        "proj_z.0.bias": (rand(C) / 10).bfloat16().float(),
        "proj_z.1.weight": (rand(H_APB, C) / C**0.5).bfloat16().float(),
        "proj_q.weight": (rand(C, C) / C**0.5).bfloat16().float(),
        "proj_k.weight": (rand(C, C) / C**0.5).bfloat16().float(),
        "proj_v.weight": (rand(C, C) / C**0.5).bfloat16().float(),
        "proj_g.weight": (rand(C, C) / C**0.5).bfloat16().float(),
        "proj_o.weight": (rand(C, C) / C**0.5).bfloat16().float(),
        "proj_q.bias": (rand(C) / 10).bfloat16().float(),
        "proj_s.weight": (rand(C, C) / C**0.5).bfloat16().float(),
    }
    z_t = rand(1, N, N, C).bfloat16().float()
    z = ttnn.from_torch(z_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        apb = T.AttentionPairBias(C // H_APB, H_APB, True, False, w, cfg)

        # Check outputs of default vs apb_ln
        y_def = apb._pair_bias(z)
        ttnn.synchronize_device(dev)
        ctrl = ttnn.to_torch(y_def).reshape(1, H_APB, N, N).contiguous()
        ttnn.deallocate(y_def)

        with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | {"apb_ln"}):
            TLN.LN_BLK = 4
            y_fus = apb._pair_bias(z)
            ttnn.synchronize_device(dev)
            raw = ttnn.to_torch(y_fus).reshape(1, H_APB, N, N).contiguous()
            ttnn.deallocate(y_fus)
            diff = (raw.float() - ctrl.float()).abs()
            rel = float(diff.pow(2).mean().sqrt() / ctrl.float().pow(2).mean().sqrt())
            emit("apb_check", arm="apb_ln_blk4", sha=sha(raw), identical=bool(torch.equal(raw, ctrl)),
                 max_abs=round(float(diff.max()), 6), rel_rms=round(rel, 6))

        def run_stage(mode):
            if mode == "default_total":
                y = apb._pair_bias(z)
                ttnn.deallocate(y)
            elif mode == "stage_l1_ln":
                zn, _ = T._l1_layer_norm(z, 1.0, T._PAIR_L1_CONSUMER_RESERVE,
                                         weight=apb.z_norm_weight, bias=apb.z_norm_bias,
                                         epsilon=1e-5, compute_kernel_config=T.ln_compute_kernel_config(cfg))
                ttnn.deallocate(zn)
            elif mode == "stage_proj":
                zn, in_l1 = T._l1_layer_norm(z, 1.0, T._PAIR_L1_CONSUMER_RESERVE,
                                             weight=apb.z_norm_weight, bias=apb.z_norm_bias,
                                             epsilon=1e-5, compute_kernel_config=T.ln_compute_kernel_config(cfg))
                zb = T._narrow_proj_linear(zn, apb.z_weight, cfg, zn.dtype, l1_out=in_l1)
                ttnn.deallocate(zn)
                ttnn.deallocate(zb)
            elif mode == "apb_ln_blk1":
                TLN.LN_BLK = 1
                with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | {"apb_ln"}):
                    y = apb._pair_bias(z)
                    ttnn.deallocate(y)
            elif mode == "apb_ln_blk4":
                TLN.LN_BLK = 4
                with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | {"apb_ln"}):
                    y = apb._pair_bias(z)
                    ttnn.deallocate(y)
            elif mode == "apb_ln_only_blk4":
                TLN.LN_BLK = 4
                with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | {"apb_ln"}):
                    zr = ttnn.reshape(z, (N, N, C))
                    zb = TLN.ln_proj(zr, apb.z_norm_weight, apb.z_norm_bias, apb.z_weight,
                                     MG.ckc_args(cfg), grid)
                    ttnn.deallocate(zb)

        modes = ["default_total", "stage_l1_ln", "stage_proj", "apb_ln_blk1", "apb_ln_blk4", "apb_ln_only_blk4"]
        samples = {m: [] for m in modes}
        for rep in range(args.reps + 1):
            for m in (modes if rep % 2 == 0 else modes[::-1]):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter_ns()
                clock = 0
                for i in range(args.calls):
                    run_stage(m)
                    if i == args.calls // 2:
                        clock = clk()
                ttnn.synchronize_device(dev)
                ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
                if rep:
                    samples[m].append((ms, clock, os.getloadavg()[0]))
        b_rows = samples["default_total"]
        for m, rows in samples.items():
            med = statistics.median(r[0] for r in rows)
            delta = statistics.median(r[0] - b[0] for r, b in zip(rows, b_rows))
            emit("apb_summary", arm=m, ms=round(med, 4), delta_ms=round(delta, 4),
                 proj_s_272=round(delta * 272 / 1000, 4), mhz=statistics.median(r[1] for r in rows))


def run_triatt_mask(dev, torch, ttnn, T, boltz2, args):
    gen = torch.Generator().manual_seed(739)
    bias_t = torch.randn(1, H_TA, N, N, generator=gen).bfloat16().float()
    mask_t = torch.zeros(1, 1, 1, N, dtype=torch.float32)
    bias_l1_bf16 = ttnn.from_torch(bias_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                                   device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    bias_l1_b8 = ttnn.typecast(bias_l1_bf16, ttnn.bfloat8_b, memory_config=ttnn.L1_MEMORY_CONFIG)
    mask_tt = ttnn.from_torch(mask_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                              device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    # Check if bias_b8 + 0.0 == bias_b8 bit-identically!
    tb_dram = ttnn.add(bias_l1_b8, mask_tt)
    tb_l1 = ttnn.add(bias_l1_b8, mask_tt, memory_config=ttnn.L1_MEMORY_CONFIG)
    ttnn.synchronize_device(dev)
    r0 = ttnn.to_torch(bias_l1_b8).contiguous()
    r1 = ttnn.to_torch(tb_dram).contiguous()
    r2 = ttnn.to_torch(tb_l1).contiguous()
    ttnn.deallocate(tb_dram)
    ttnn.deallocate(tb_l1)
    emit("mask_check", b8_add0_dram_eq=bool(torch.equal(r0, r1)),
         b8_add0_dram_max=float((r0.float() - r1.float()).abs().max()),
         b8_add0_l1_eq=bool(torch.equal(r0, r2)),
         b8_add0_l1_max=float((r0.float() - r2.float()).abs().max()))

    modes = ["typecast_l1", "add_dram_main", "add_l1", "typecast_plus_add_dram", "typecast_plus_add_l1"]
    samples = {m: [] for m in modes}
    for rep in range(args.reps + 1):
        for m in (modes if rep % 2 == 0 else modes[::-1]):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter_ns()
            clock = 0
            for i in range(args.calls):
                if m == "typecast_l1":
                    t = ttnn.typecast(bias_l1_bf16, ttnn.bfloat8_b, memory_config=ttnn.L1_MEMORY_CONFIG)
                    ttnn.deallocate(t)
                elif m == "add_dram_main":
                    t = ttnn.add(bias_l1_b8, mask_tt)
                    ttnn.deallocate(t)
                elif m == "add_l1":
                    t = ttnn.add(bias_l1_b8, mask_tt, memory_config=ttnn.L1_MEMORY_CONFIG)
                    ttnn.deallocate(t)
                elif m == "typecast_plus_add_dram":
                    t1 = ttnn.typecast(bias_l1_bf16, ttnn.bfloat8_b, memory_config=ttnn.L1_MEMORY_CONFIG)
                    t2 = ttnn.add(t1, mask_tt)
                    ttnn.deallocate(t1); ttnn.deallocate(t2)
                elif m == "typecast_plus_add_l1":
                    t1 = ttnn.typecast(bias_l1_bf16, ttnn.bfloat8_b, memory_config=ttnn.L1_MEMORY_CONFIG)
                    t2 = ttnn.add(t1, mask_tt, memory_config=ttnn.L1_MEMORY_CONFIG)
                    ttnn.deallocate(t1); ttnn.deallocate(t2)
                if i == args.calls // 2:
                    clock = clk()
            ttnn.synchronize_device(dev)
            ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
            if rep:
                samples[m].append((ms, clock, os.getloadavg()[0]))
    for m, rows in samples.items():
        med = statistics.median(r[0] for r in rows)
        emit("mask_summary", arm=m, ms=round(med, 4), proj_s_512=round(med * 512 / 1000, 4),
             mhz=statistics.median(r[1] for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("transition", "pb", "apb", "triatt_mask"))
    ap.add_argument("--calls", type=int, default=16)
    ap.add_argument("--reps", type=int, default=6)
    args = ap.parse_args()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from tt_bio import boltz2, tenstorrent as T
    dev = T.get_device()
    try:
        {"transition": run_transition, "pb": run_pb, "apb": run_apb, "triatt_mask": run_triatt_mask}[args.mode](
            dev, torch, ttnn, T, boltz2, args)
    finally:
        T.shutdown()


if __name__ == "__main__":
    main()
