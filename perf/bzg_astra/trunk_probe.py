"""Probe bit-exact L1 placement for TriAtt & Transition, and stage breakdown for TriMul.

Run on one reserved Galaxy chip (13, 14, or 15) via run.sh probe <chip> <kind>.
"""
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

N, C, H, DH = 512, 128, 4, 32


def emit(event, **record):
    print(json.dumps(dict(event=event, **record)), flush=True)


_CLK_PATH = None


def clk():
    global _CLK_PATH
    if _CLK_PATH is None:
        from tt_bio.runtime import umd_index_to_dev_node, visible_device_indices
        nodes = umd_index_to_dev_node()
        vis = os.environ.get("TT_VISIBLE_DEVICES", "")
        idx = visible_device_indices(vis)[0]
        _CLK_PATH = f"/sys/class/tenstorrent/tenstorrent!{nodes[idx]}/tt_aiclk"
    with open(_CLK_PATH) as f:
        v = int(f.read())
    if not 0 < v < 2000:
        raise RuntimeError(f"invalid device clock {v}")
    return v


def sha(t):
    import torch
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy()).hexdigest()[:16]


def run_triatt(dev, torch, ttnn, T, boltz2, args):
    from tt_bio import triatt_ln, triatt_sdpa_tail, triatt_qkv
    emit("grid", kind="triatt", grid=tuple(T.COMPUTE_GRID_MAIN), free=triatt_qkv._free_l1(dev))
    gen = torch.Generator().manual_seed(731)
    rand = lambda *s: torch.randn(*s, generator=gen)  # noqa: E731
    def mk_w():
        w = {
            "layer_norm.weight": (1 + rand(C) / 10).bfloat16().float(),
            "layer_norm.bias": (rand(C) / 10).bfloat16().float(),
            "linear.weight": (rand(H, C) / C**0.5).bfloat16().float(),
            "linear_o.weight": (rand(C, C) / C**0.5).bfloat16().float(),
            "linear_g.weight": (rand(C, C) / C**0.5).bfloat16().float(),
        }
        for k in ("linear_q.weight", "linear_k.weight", "linear_v.weight"):
            w[k] = (rand(C, C) / C**0.5).bfloat16().float()
        return w

    z_t = rand(1, N, N, C).bfloat16().float()
    mask_t = torch.ones(1, N, N, dtype=torch.float32)
    base = ttnn.from_torch(z_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    mask = ttnn.from_torch(mask_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    # (name, L1_OUTS, ZT_R_OVERRIDE, Q_CHUNK_OVERRIDE, K_BUF_OVERRIDE)
    arms = [
        ("dram", "", 0, 0, 0),
        ("dram_r4", "", 4, 0, 0),
        ("l1_kv_r4", "kv", 4, 0, 0),
        ("l1_kvb_r4", "kvb", 4, 0, 0),
        ("l1_kvb_qc128_r4", "kvb", 4, 128, 0),
        ("l1_qkvb_qc128_r4", "qkvb", 4, 128, 0),
        ("l1_kvgb_qc128_r4", "kvgb", 4, 128, 0),
    ]

    def set_arm(l1, r, qc, kb):
        triatt_ln.L1_OUTS = l1
        triatt_sdpa_tail.ZT_R_OVERRIDE = r
        triatt_sdpa_tail.Q_CHUNK_OVERRIDE = qc
        triatt_sdpa_tail.K_BUF_OVERRIDE = kb

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        m_start = T.TriangleAttention(DH, H, False, mk_w(), cfg)
        m_end = T.TriangleAttention(DH, H, True, mk_w(), cfg)
        emit("config", levers=sorted(T._LEVERS))

        def call_pair(x):
            zt = []
            try:
                x = m_start(x, None, add_to_input=True, zt=zt)
                x = m_end(x, None, add_to_input=True, zt=zt)
            finally:
                for t in zt:
                    if isinstance(t, ttnn.Tensor) and t.is_allocated():
                        ttnn.deallocate(t)
            return x

        control = None
        live = []
        for spec in arms:
            name, l1, r, qc, kb = spec
            set_arm(l1, r, qc, kb)
            ln0, st0 = triatt_ln.STATS[0], triatt_sdpa_tail.STATS[0]
            x = ttnn.clone(base)
            try:
                y = call_pair(x)
                ttnn.synchronize_device(dev)
            except RuntimeError as exc:
                emit("no_fit", arm=name, err=str(exc)[:180])
                if x.is_allocated():
                    ttnn.deallocate(x)
                continue
            dln, dst = triatt_ln.STATS[0] - ln0, triatt_sdpa_tail.STATS[0] - st0
            raw = ttnn.to_torch(y).reshape(z_t.shape).contiguous()
            ttnn.deallocate(y)
            if name == "dram":
                control = raw
            eq = bool(torch.equal(raw, control))
            max_abs = float((raw.float() - control.float()).abs().max())
            emit("check", arm=name, sha=sha(raw), identical=eq, max_abs=max_abs, dln=dln, dst=dst)
            if dln == 2 and dst == 2:
                live.append(spec)
            else:
                emit("unserved", arm=name, dln=dln, dst=dst)

        samples = {s[0]: [] for s in live}
        for rep in range(args.reps + 1):
            order = live if rep % 2 == 0 else live[::-1]
            for name, l1, r, qc, kb in order:
                set_arm(l1, r, qc, kb)
                xs = [ttnn.clone(base) for _ in range(args.calls)]
                ln0, st0 = triatt_ln.STATS[0], triatt_sdpa_tail.STATS[0]
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter_ns()
                clock = 0
                for i, x in enumerate(xs):
                    call_pair(x)
                    if i == args.calls // 2:
                        clock = clk()
                ttnn.synchronize_device(dev)
                ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
                dln, dst = triatt_ln.STATS[0] - ln0, triatt_sdpa_tail.STATS[0] - st0
                for x in xs:
                    ttnn.deallocate(x)
                ld = os.getloadavg()[0]
                emit("sample", arm=name, rep=rep, ms_pair=round(ms, 4), ms_call=round(ms / 2, 4),
                     mhz=clock, load=round(ld, 2), dln=dln, dst=dst)
                if rep:
                    samples[name].append((ms, clock, ld))

        base_rows = samples["dram"]
        for name, rows in samples.items():
            med = statistics.median(r[0] for r in rows)
            delta = statistics.median(r[0] - b[0] for r, b in zip(rows, base_rows))
            emit("summary", arm=name, ms_pair=round(med, 4), delta_pair=round(delta, 4),
                 proj_s_280=round(delta * 280 / 1000, 4), mhz=statistics.median(r[1] for r in rows),
                 max_load=round(max(r[2] for r in rows), 2))


def run_transition(dev, torch, ttnn, T, boltz2, args):
    from tt_bio import pair_swiglu_ws, triatt_qkv
    emit("grid", kind="transition", grid=tuple(T.COMPUTE_GRID_MAIN), free=triatt_qkv._free_l1(dev))
    gen = torch.Generator().manual_seed(733)
    rand = lambda *s: torch.randn(*s, generator=gen)  # noqa: E731
    H_TR = 512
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
    arms = [
        ("dram", False, False, False, False),
        ("dram_wfl", False, False, False, True),
        ("l1_xnorm_psilu", True, True, False, False),
        ("l1_xnorm_psilu_wfl", True, True, False, True),
    ]
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        mod = T.Transition(w, cfg)
        control = None
        live = []
        for spec in arms:
            name, l1, ps, bfc1, wfl = spec
            T.WS_LN_L1 = l1
            pair_swiglu_ws.WS_BATCH_FC1 = bfc1
            pair_swiglu_ws.WFL = wfl
            levs = set(boltz2.BH_LEVERS_NORMAL) | ({"ws_psilu"} if ps else set())
            with T.lever_scope(levs):
                x = ttnn.clone(base)
                try:
                    y = mod(x, add_to_input=True)
                    ttnn.synchronize_device(dev)
                except RuntimeError as exc:
                    emit("no_fit", arm=name, err=str(exc)[:180])
                    if x.is_allocated():
                        ttnn.deallocate(x)
                    continue
                raw = ttnn.to_torch(y).reshape(z_t.shape).contiguous()
                ttnn.deallocate(y)
                if name == "dram":
                    control = raw
                eq = bool(torch.equal(raw, control))
                emit("check", arm=name, sha=sha(raw), identical=eq,
                     max_abs=float((raw.float() - control.float()).abs().max()))
                live.append(spec)

        samples = {s[0]: [] for s in live}
        for rep in range(args.reps + 1):
            for name, l1, ps, bfc1, wfl in (live if rep % 2 == 0 else live[::-1]):
                T.WS_LN_L1 = l1
                pair_swiglu_ws.WS_BATCH_FC1 = bfc1
                pair_swiglu_ws.WFL = wfl
                levs = set(boltz2.BH_LEVERS_NORMAL) | ({"ws_psilu"} if ps else set())
                with T.lever_scope(levs):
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
                    ld = os.getloadavg()[0]
                    emit("sample", arm=name, rep=rep, ms=round(ms, 4), mhz=clock, load=round(ld, 2))
                    if rep:
                        samples[name].append((ms, clock, ld))

        base_rows = samples["dram"]
        for name, rows in samples.items():
            med = statistics.median(r[0] for r in rows)
            delta = statistics.median(r[0] - b[0] for r, b in zip(rows, base_rows))
            emit("summary", arm=name, ms=round(med, 4), delta=round(delta, 4),
                 proj_s_288=round(delta * 288 / 1000, 4), mhz=statistics.median(r[1] for r in rows),
                 max_load=round(max(r[2] for r in rows), 2))

        # Per-stage breakdown: layer_norm vs pair_swiglu_ws (DRAM vs L1 x_norm)
        for label, mc in (("dram", ttnn.DRAM_MEMORY_CONFIG), ("l1", ttnn.L1_MEMORY_CONFIG)):
            ln_ts, ws_ts = [], []
            for rep in range(5):
                x = ttnn.clone(base)
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter_ns()
                xn = ttnn.layer_norm(x, weight=mod.norm_weight, bias=mod.norm_bias, epsilon=1e-5,
                                     compute_kernel_config=cfg, memory_config=mc)
                ttnn.synchronize_device(dev)
                t1 = time.perf_counter_ns()
                pair_swiglu_ws.pair_swiglu(xn, *mod._ws[0], ttnn.MathFidelity.HiFi2, resid=x)
                ttnn.synchronize_device(dev)
                t2 = time.perf_counter_ns()
                ttnn.deallocate(xn)
                ttnn.deallocate(x)
                if rep:
                    ln_ts.append((t1 - t0) / 1e6)
                    ws_ts.append((t2 - t1) / 1e6)
            emit("stage_split", arm=label, ln_ms=round(statistics.median(ln_ts), 4),
                 ws_ms=round(statistics.median(ws_ts), 4),
                 sum_ms=round(statistics.median(ln_ts) + statistics.median(ws_ts), 4), mhz=clk())


def run_trimul_split(dev, torch, ttnn, T, boltz2, args):
    from tt_bio import trimul_tail as TT, reblock_permute as RP, triatt_qkv
    from perf.bzg_astra import placement as PL
    emit("grid", kind="trimul_split", grid=tuple(T.COMPUTE_GRID_MAIN), free=triatt_qkv._free_l1(dev))
    weights, z_t, mask_t = PL.fixture(torch)
    mask_t.fill_(1)
    base = ttnn.from_torch(z_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    m = ttnn.from_torch(mask_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        mods = [T.TriangleMultiplication(e, weights, cfg) for e in (False, True)]
        for mod in mods:
            mod.mask01 = True

        # Monkey-patch the 4 stage entry points to capture synced per-stage duration.
        stage_ms = {}
        orig_t1 = TT.fused_in_ln
        orig_mm = ttnn.matmul
        orig_pb = RP.reblock_permute_back
        orig_t2 = TT.fused_tail_ln

        def wrap(name, fn):
            def inner(*a, **kw):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter_ns()
                r = fn(*a, **kw)
                ttnn.synchronize_device(dev)
                stage_ms.setdefault(name, []).append((time.perf_counter_ns() - t0) / 1e6)
                return r
            return inner

        for ending, mod in enumerate(mods):
            for arm in ("dram", "ps_split4_n32_mc_b+xy"):
                PL.select(T, TT, arm)
                # Warmup uninstrumented
                for _ in range(2):
                    x = ttnn.clone(base)
                    mod(x, m, add_to_input=True)
                    ttnn.synchronize_device(dev)
                    ttnn.deallocate(x)
                # Measure whole module unsynced-between-stages
                whole = []
                for _ in range(args.reps):
                    xs = [ttnn.clone(base) for _ in range(args.calls)]
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter_ns()
                    clock = 0
                    for i, x in enumerate(xs):
                        mod(x, m, add_to_input=True)
                        if i == args.calls // 2:
                            clock = clk()
                    ttnn.synchronize_device(dev)
                    whole.append((time.perf_counter_ns() - t0) / (1e6 * args.calls))
                    for x in xs:
                        ttnn.deallocate(x)
                # Measure synced per-stage
                stage_ms.clear()
                TT.fused_in_ln = wrap("t1", orig_t1)
                ttnn.matmul = wrap("mm", orig_mm)
                RP.reblock_permute_back = wrap("pb", orig_pb)
                TT.fused_tail_ln = wrap("t2", orig_t2)
                try:
                    for _ in range(8):
                        x = ttnn.clone(base)
                        mod(x, m, add_to_input=True)
                        ttnn.deallocate(x)
                finally:
                    TT.fused_in_ln, ttnn.matmul, RP.reblock_permute_back, TT.fused_tail_ln = (
                        orig_t1, orig_mm, orig_pb, orig_t2)
                meds = {k: round(statistics.median(v), 4) for k, v in stage_ms.items()}
                emit("trimul_stages", ending=ending, arm=arm, whole_ms=round(statistics.median(whole), 4),
                     stages=meds, sum_ms=round(sum(meds.values()), 4), mhz=clock, load=round(os.getloadavg()[0], 2))


def run_bmm_l1(dev, torch, ttnn, T, boltz2, args):
    from tt_bio import trimul_tail as TT, bmm_res as BR, triatt_qkv
    from perf.bzg_astra import placement as PL
    emit("grid", kind="bmm_l1", grid=tuple(T.COMPUTE_GRID_MAIN), free=triatt_qkv._free_l1(dev))
    weights, z_t, mask_t = PL.fixture(torch)
    mask_t.fill_(1)
    base = ttnn.from_torch(z_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    m = ttnn.from_torch(mask_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    # (name, t1_l1_out, back_l1, bres_split, depth, tail_split, a_depth, ta_ag, budget, gmask, t2mc)
    arms = [
        ("dram", "", "", 0, None, 1, 2, 0, 580 * 1024, False, False),
        ("b_xy_mm", "b", "xy", 0, None, 1, 2, 0, 580 * 1024, False, False),
        ("a_xy_bres2_d1_ts4", "a", "xy", 2, 1, 4, 2, 0, 580 * 1024, False, False),
        ("a_xy_bres2_d1_ts4_ag16", "a", "xy", 2, 1, 4, 1, 16, 580 * 1024, False, False),
        ("a_xy_bres2_d2_ts4_ad1_ag4", "a", "xy", 2, 2, 4, 1, 4, 600 * 1024, False, False),
        ("a_xy_bres2_d2_ts4_ad2_ag4", "a", "xy", 2, 2, 4, 2, 4, 600 * 1024, False, False),
        ("a_xy_bres2_d2_ts4_ad1_ag16", "a", "xy", 2, 2, 4, 1, 16, 602000, False, False),
        ("a_xy_bres2_d1_ts4_gm_mc", "a", "xy", 2, 1, 4, 2, 0, 580 * 1024, True, True),
        ("a_xy_bres2_d2_ts4_ag4_gm_mc", "a", "xy", 2, 2, 4, 2, 4, 600 * 1024, True, True),
        ("a_xy_bres2_d2_ts4_ag16_gm_mc", "a", "xy", 2, 2, 4, 1, 16, 602000, True, True),
    ]

    def set_arm(l1o, bl1, sp, dep, ts, ad, ag, bud, gm, t2mc, abl=0):
        if l1o == "":
            PL.select(T, TT, "dram")
            TT.T1_GMASK = False
            TT.T2_MCAST = {(8, 12)}
            BR.FORCE_SPLIT = 0
            BR.FORCE_DEPTH = None
            BR.FORCE_TAIL_SPLIT = 1
            BR.FORCE_A_DEPTH = 2
            BR.FORCE_TA_AG = 0
            BR.FORCE_BUDGET = 580 * 1024
            BR.FORCE_ABL = 0
        else:
            PL.select(T, TT, "ps_split4_n32_mc_b+xy")
            TT.T1_L1_OUTPUT = l1o
            TT.T1_L1_BACK = bl1
            TT.T1_GMASK = gm
            TT.T2_MCAST = {(8, 12), (4, 4)} if t2mc else {(8, 12)}
            BR.FORCE_SPLIT = sp
            BR.FORCE_DEPTH = dep
            BR.FORCE_TAIL_SPLIT = ts
            BR.FORCE_A_DEPTH = ad
            BR.FORCE_TA_AG = ag
            BR.FORCE_BUDGET = bud
            BR.FORCE_ABL = abl

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | {"trimul_t1_fgmask"}):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        mods = [T.TriangleMultiplication(e, weights, cfg) for e in (False, True)]
        for ending, mod in enumerate(mods):
            mod.mask01 = True
            control = None
            live = []
            for spec in arms:
                name, l1o, bl1, sp, dep, ts, ad, ag, bud, gm, t2mc = spec
                set_arm(l1o, bl1, sp, dep, ts, ad, ag, bud, gm, t2mc)
                br0 = BR.STATS[0]
                x = ttnn.clone(base)
                try:
                    y = mod(x, m, add_to_input=True)
                    ttnn.synchronize_device(dev)
                except RuntimeError as exc:
                    emit("no_fit", ending=ending, arm=name, err=str(exc)[:180])
                    if x.is_allocated():
                        ttnn.deallocate(x)
                    continue
                dbr = BR.STATS[0] - br0
                raw = ttnn.to_torch(y).reshape(z_t.shape).contiguous()
                ttnn.deallocate(y)
                if name == "dram":
                    control = raw
                eq = bool(torch.equal(raw, control))
                emit("check", ending=ending, arm=name, sha=sha(raw), identical=eq,
                     max_abs=float((raw.float() - control.float()).abs().max()), dbr=dbr)
                if sp == 0 or dbr == 1:
                    live.append(spec)
                else:
                    emit("unserved", ending=ending, arm=name, dbr=dbr)
            samples = {s[0]: [] for s in live}
            for rep in range(args.reps + 1):
                for name, l1o, bl1, sp, dep, ts, ad, ag, bud, gm, t2mc in (live if rep % 2 == 0 else live[::-1]):
                    set_arm(l1o, bl1, sp, dep, ts, ad, ag, bud, gm, t2mc)
                    xs = [ttnn.clone(base) for _ in range(args.calls)]
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter_ns()
                    clock = 0
                    for i, x in enumerate(xs):
                        mod(x, m, add_to_input=True)
                        if i == args.calls // 2:
                            clock = clk()
                    ttnn.synchronize_device(dev)
                    ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
                    for x in xs:
                        ttnn.deallocate(x)
                    ld = os.getloadavg()[0]
                    if rep:
                        samples[name].append((ms, clock, ld))
            base_rows = samples["dram"]
            bxy_rows = samples["b_xy_mm"]
            for name, rows in samples.items():
                med = statistics.median(r[0] for r in rows)
                d_dram = statistics.median(r[0] - b[0] for r, b in zip(rows, base_rows))
                d_bxy = statistics.median(r[0] - b[0] for r, b in zip(rows, bxy_rows))
                emit("summary", ending=ending, arm=name, ms=round(med, 4),
                     d_dram=round(d_dram, 4), d_bxy=round(d_bxy, 4),
                     proj_s_560=round(d_dram * 560 / 1000, 4),
                     mhz=statistics.median(r[1] for r in rows), max_load=round(max(r[2] for r in rows), 2))


def run_t2_probe(dev, torch, ttnn, T, boltz2, args):
    from tt_bio import trimul_tail as TT, triatt_qkv
    emit("grid", kind="t2_probe", grid=tuple(T.COMPUTE_GRID_MAIN), free=triatt_qkv._free_l1(dev))
    gen = torch.Generator().manual_seed(739)
    rand = lambda *s: torch.randn(*s, generator=gen)  # noqa: E731
    y_t = rand(1, N, N, C).bfloat16().float()
    g_t = rand(1, N, N, C).bfloat16().float()
    z_t = rand(1, N, N, C).bfloat16().float()
    wp_t = (rand(C, C) / C**0.5).bfloat16().float()
    lw_t = (1 + rand(C) / 10).bfloat16().float()
    lb_t = (rand(C) / 10).bfloat16().float()
    put = lambda t, dt=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(  # noqa: E731
        t, layout=ttnn.TILE_LAYOUT, dtype=dt, device=dev, memory_config=mc)
    y_l1 = put(y_t, ttnn.bfloat8_b, ttnn.L1_MEMORY_CONFIG)
    g_dr = put(g_t)
    z_base = put(z_t)
    wp, lw, lb = put(wp_t), put(lw_t.reshape(1, C)), put(lb_t.reshape(1, C))
    grid0 = tuple(T.COMPUTE_GRID_MAIN)
    TT.T1_L1_BACK = "xy"
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        ckc = T._mm_generic.ckc_args(cfg)
        why = TT.t2_eligible(y_l1, lw, lb, wp, g_dr, z_base)
        emit("t2_elig", why=why)
        # (name, mcast_set, psig, zw, abl, grid)
        configs = [
            ("default", set(), 0, False, 0, grid0),
            ("mcast", {(4, 4)}, 0, False, 0, grid0),
            ("zw", set(), 0, True, 0, grid0),
            ("grid_12x9", set(), 0, False, 0, (12, 9)),
            ("grid_11x10", set(), 0, False, 0, (11, 10)),
            ("abl_no_ln", set(), 0, False, 1, grid0),
            ("abl_no_mm", set(), 0, False, 2, grid0),
            ("abl_no_epil", set(), 0, False, 8, grid0),
            ("abl_no_write", set(), 0, False, 32, grid0),
            ("abl_no_read", set(), 0, False, 64, grid0),
            ("abl_no_rw", set(), 0, False, 96, grid0),
        ]
        control = None
        for name, mc, ps, zw, abl, gr in configs:
            TT.T2_MCAST = set(mc)
            TT.T2_PSIG = ps
            TT.T2_ZW = zw
            TT.T2_ABL = abl
            z = ttnn.clone(z_base)
            s0 = TT.T2_STATS[0]
            try:
                res = TT.fused_tail_ln(y_l1, lw, lb, wp, g_dr, z, ckc, gr)
                ttnn.synchronize_device(dev)
            except RuntimeError as exc:
                emit("no_fit", arm=name, err=str(exc)[:180])
                ttnn.deallocate(z)
                continue
            served = TT.T2_STATS[0] - s0
            raw = ttnn.to_torch(z).reshape(z_t.shape).contiguous()
            ttnn.deallocate(z)
            if name == "default":
                control = raw
            eq = bool(torch.equal(raw, control))
            ts = []
            clock = 0
            for rep in range(args.reps):
                zs = [ttnn.clone(z_base) for _ in range(args.calls)]
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter_ns()
                for i, z in enumerate(zs):
                    TT.fused_tail_ln(y_l1, lw, lb, wp, g_dr, z, ckc, gr)
                    if i == args.calls // 2:
                        clock = clk()
                ttnn.synchronize_device(dev)
                ts.append((time.perf_counter_ns() - t0) / (1e6 * args.calls))
                for z in zs:
                    ttnn.deallocate(z)
            emit("t2_arm", arm=name, served=served, res_ok=res is not None,
                 ms=round(statistics.median(ts), 4), identical=eq,
                 max_abs=float((raw.float() - control.float()).abs().max()), mhz=clock,
                 load=round(os.getloadavg()[0], 2))
        ttnn.deallocate(y_l1)
        # Now test T2CM reading channel-major bf16 xcm directly from L1 (no permute_back_pk!)
        xcm_t = y_t.permute(0, 3, 1, 2).contiguous()
        y_bf16_l1 = put(y_t, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
        TT.T2_MCAST = set()
        TT.T2_PSIG = 0
        TT.T2_ZW = False
        TT.T2_ABL = 0
        z_ref = ttnn.clone(z_base)
        TT.fused_tail_ln(y_bf16_l1, lw, lb, wp, g_dr, z_ref, ckc, grid0)
        ttnn.synchronize_device(dev)
        ref_bf16 = ttnn.to_torch(z_ref).reshape(z_t.shape).contiguous()
        ttnn.deallocate(z_ref)
        ttnn.deallocate(y_bf16_l1)
        xcm_l1 = put(xcm_t, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
        TT.T2CM = True
        TT.T2CM_L1_X = True
        # (name, min_p, s1k, grow, mcast, psig, gr)
        cm_configs = [
            ("t2cm_l1_p1", 1, 0, 0, set(), 0, grid0),
            ("t2cm_l1_p2", 2, 0, 0, set(), 0, grid0),
            ("t2cm_l1_p2_s1k", 2, 1, 0, set(), 0, grid0),
            ("t2cm_l1_p2_s1k_grow", 2, 1, 1, set(), 0, grid0),
            ("t2cm_l1_p2_s1k_mc", 2, 1, 1, {(4, 4)}, 0, grid0),
            ("t2cm_l1_p2_s1k_12x9", 2, 1, 1, {(4, 4)}, 0, (12, 9)),
            ("t2cm_l1_p4_grow", 4, 0, 1, {(4, 4)}, 0, grid0),
        ]
        for name, mp, s1k, grow, mc, ps, gr in cm_configs:
            TT.T2CM_MIN_P = mp
            TT.T2_S1K = s1k
            TT.T2_GROW = grow
            TT.T2_MCAST = set(mc)
            TT.T2_PSIG = ps
            z = ttnn.clone(z_base)
            s0 = TT.T2CM_STATS[0]
            try:
                res = TT.fused_tail_ln_cm(xcm_l1, lw, lb, wp, g_dr, z, ckc, gr)
                ttnn.synchronize_device(dev)
            except RuntimeError as exc:
                emit("no_fit", arm=name, err=str(exc)[:180])
                ttnn.deallocate(z)
                continue
            served = TT.T2CM_STATS[0] - s0
            if res is None:
                emit("t2cm_unserved", arm=name, why=TT.t2cm_eligible(xcm_l1, lw, lb, wp, g_dr, z, ckc))
                ttnn.deallocate(z)
                continue
            raw = ttnn.to_torch(z).reshape(z_t.shape).contiguous()
            ttnn.deallocate(z)
            ts = []
            clock = 0
            for rep in range(args.reps):
                zs = [ttnn.clone(z_base) for _ in range(args.calls)]
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter_ns()
                for i, z in enumerate(zs):
                    TT.fused_tail_ln_cm(xcm_l1, lw, lb, wp, g_dr, z, ckc, gr)
                    if i == args.calls // 2:
                        clock = clk()
                ttnn.synchronize_device(dev)
                ts.append((time.perf_counter_ns() - t0) / (1e6 * args.calls))
                for z in zs:
                    ttnn.deallocate(z)
            emit("t2cm_arm", arm=name, served=served, ms=round(statistics.median(ts), 4),
                 eq_bf16=bool(torch.equal(raw, ref_bf16)),
                 max_abs_bf16=float((raw.float() - ref_bf16.float()).abs().max()),
                 mhz=clock, load=round(os.getloadavg()[0], 2))


def run_t1_grid(dev, torch, ttnn, T, boltz2, args):
    from tt_bio import trimul_tail as TT, triatt_qkv
    from perf.bzg_astra import placement as PL
    emit("grid", kind="t1_grid", grid=tuple(T.COMPUTE_GRID_MAIN), free=triatt_qkv._free_l1(dev))
    weights, z_t, mask_t = PL.fixture(torch)
    mask_t.fill_(1)
    base = ttnn.from_torch(z_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    m = ttnn.from_torch(mask_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    # Test T1 standalone (via TriangleMultiplication stage timer or direct fused_in_ln) across grids + il + l1_out
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        mod = T.TriangleMultiplication(False, weights, cfg)
        mod.mask01 = True
        ckc = T._mm_generic.ckc_args(cfg)
        wpT_t, wgT_t, wgo_t = TT.t1_host_weights(
            mod._g_in_t.detach(), mod._p_in_t.detach(), mod.weights["g_out.weight"].detach().t())
        up = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)  # noqa: E731
        wpT, wgT, wgo = up(wpT_t), up(wgT_t), mod.g_out_weight
        # (name, grid, il, nb, split, psig, l1_out, gmask)
        arms = [
            ("dram_12x10_16", (12, 10), 16, 2, 0, 0, "", False),
            ("dram_12x9_16_sp", (12, 9), 16, 2, 1, 0, "", False),
            ("a_12x10_4_n32_ps", (12, 10), 4, 32, 1, 1, "a", False),
            ("a_12x9_4_n32_ps", (12, 9), 4, 32, 1, 1, "a", False),
            ("a_11x10_4_n32_ps", (11, 10), 4, 32, 1, 1, "a", False),
            ("a_10x10_4_n32_ps", (10, 10), 4, 32, 1, 1, "a", False),
            ("a_12x9_8_n32_ps", (12, 9), 8, 32, 1, 1, "a", False),
            ("a_11x10_8_n32_ps", (11, 10), 8, 32, 1, 1, "a", False),
            ("a_12x9_16_n32_ps", (12, 9), 16, 32, 1, 1, "a", False),
            ("a_12x10_4_n32_ps_gm", (12, 10), 4, 32, 1, 1, "a", True),
            ("a_12x9_4_n32_ps_gm", (12, 9), 4, 32, 1, 1, "a", True),
            ("a_12x9_4_n8_ps", (12, 9), 4, 8, 1, 1, "a", False),
        ]
        ctrl = None
        live = []
        for spec in arms:
            name, gr, il, nb, sp, ps, l1o, gm = spec
            TT.T1_GRID_OVERRIDE = gr
            TT.T1_ROWS = il
            TT.T1_NB = nb
            TT.T1_SPLIT[(4, 8, 4)] = sp
            TT.T1_PSIG = ps
            TT.T1_L1_OUTPUT = l1o
            TT.T1_GMASK = gm
            TT.T1_MCAST[(4, 8, 4)] = 1
            try:
                res = TT.fused_in_ln(base, mod.in_norm_weight, mod.in_norm_bias, wpT, wgT, wgo, ckc, gr, mask=m, mask01=True)
                assert res is not None, f"t1 declined {name}"
                a, b, gout = res
                ttnn.synchronize_device(dev)
            except Exception as exc:
                emit("no_fit", arm=name, err=str(exc)[:180])
                continue
            ra = ttnn.to_torch(a).contiguous()
            rb = ttnn.to_torch(b).contiguous()
            rg = ttnn.to_torch(gout).contiguous()
            for t in (a, b, gout):
                ttnn.deallocate(t)
            if name == "dram_12x10_16":
                ctrl = (ra, rb, rg)
            eq = bool(torch.equal(ra, ctrl[0]) and torch.equal(rb, ctrl[1]) and torch.equal(rg, ctrl[2]))
            emit("check", arm=name, eq=eq)
            live.append(spec)
        samples = {s[0]: [] for s in live}
        for rep in range(args.reps + 1):
            for name, gr, il, nb, sp, ps, l1o, gm in (live if rep % 2 == 0 else live[::-1]):
                TT.T1_GRID_OVERRIDE = gr
                TT.T1_ROWS = il
                TT.T1_NB = nb
                TT.T1_SPLIT[(4, 8, 4)] = sp
                TT.T1_PSIG = ps
                TT.T1_L1_OUTPUT = l1o
                TT.T1_GMASK = gm
                TT.T1_MCAST[(4, 8, 4)] = 1
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter_ns()
                clock = 0
                for i in range(args.calls):
                    a, b, gout = TT.fused_in_ln(base, mod.in_norm_weight, mod.in_norm_bias, wpT, wgT, wgo, ckc, gr, mask=m, mask01=True)
                    if i == args.calls // 2:
                        clock = clk()
                    for t in (a, b, gout):
                        ttnn.deallocate(t)
                ttnn.synchronize_device(dev)
                ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
                if rep:
                    samples[name].append((ms, clock, os.getloadavg()[0]))
        base_rows = samples["dram_12x10_16"]
        for name, rows in samples.items():
            med = statistics.median(r[0] for r in rows)
            d = statistics.median(r[0] - b[0] for r, b in zip(rows, base_rows))
            emit("summary", arm=name, ms=round(med, 4), d_dram=round(d, 4),
                 proj_s_560=round(d * 560 / 1000, 4),
                 mhz=statistics.median(r[1] for r in rows), max_load=round(max(r[2] for r in rows), 2))


def run_t19_bmm(dev, torch, ttnn, T, boltz2, args):
    """A/B bmm_res.READ_ROT (TB=1 8x DRAM bank conflict fix) + T1_PSIG_FIRST + full TriMul vs post-PR#50 main."""
    from tt_bio import bmm_res as br, trimul_tail as TT
    from perf.bzg_astra import placement as PL
    weights, z_t, mask_t = PL.fixture(torch)
    base = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)
    m = ttnn.from_torch(mask_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))

    def configure(name):
        T.set_trimul_subblock(None)
        TT.T2_PSIG = 0
        TT.T2_PSIG_FIRST = False
        TT.T2_ZW = False
        TT.T2_HIFI2 = False
        TT.T1_PSIG_FIRST = False
        TT.T1_GRID_TRIM = True
        br.READ_ROT = False
        if name == "main_dram":
            PL.select(T, TT, "dram")
            return
        if name == "bres_a+xy":
            PL.select(T, TT, "bres_a+xy")
            return
        PL.select(T, TT, "gm_bres_a+xy")
        if "_rot" in name:
            br.READ_ROT = True
        if "_psigf" in name:
            TT.T1_PSIG_FIRST = True

    arms = ["main_dram", "bres_a+xy"]
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | {"trimul_t1_fgmask"}):
        for ending in (0, 1):
            mod = T.TriangleMultiplication(bool(ending), weights, cfg)
            mod.mask01 = True
            ctrl = None
            live = []
            for name in arms:
                configure(name)
                x = ttnn.clone(base)
                y = mod(x, m, add_to_input=True)
                ttnn.synchronize_device(dev)
                raw = ttnn.to_torch(y).reshape(z_t.shape).contiguous()
                ttnn.deallocate(y)
                if name == "main_dram":
                    ctrl = raw
                eq = bool(torch.equal(raw, ctrl))
                max_abs = float((raw.float() - ctrl.float()).abs().max())
                emit("check", ending=ending, arm=name, identical=eq, max_abs=max_abs)
                assert eq, f"not bit-exact: {name} ending={ending} max_abs={max_abs}"
                live.append(name)
            samples = {n: [] for n in live}
            for rep in range(args.reps + 1):
                for name in (live if rep % 2 == 0 else live[::-1]):
                    configure(name)
                    xs = [ttnn.clone(base) for _ in range(args.calls)]
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter_ns()
                    clock = 0
                    for i, x in enumerate(xs):
                        mod(x, m, add_to_input=True)
                        if i == args.calls // 2:
                            clock = clk()
                    ttnn.synchronize_device(dev)
                    ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
                    for x in xs:
                        ttnn.deallocate(x)
                    if rep:
                        samples[name].append((ms, clock, os.getloadavg()[0]))
            main_rows = samples["main_dram"]
            for name, rows in samples.items():
                med = statistics.median(r[0] for r in rows)
                dm = statistics.median(r[0] - b[0] for r, b in zip(rows, main_rows))
                emit("summary", ending=ending, arm=name, ms=round(med, 4),
                     d_main=round(dm, 4), proj_s_main=round(dm * 560 / 1000, 4),
                     mhz=statistics.median(r[1] for r in rows), max_load=round(max(r[2] for r in rows), 2))


def run_t19_t1(dev, torch, ttnn, T, boltz2, args):
    """Standalone T1 A/B: post-PR#50 main_12x9_16 vs T1_PSIG_FIRST and 4/8-row schedules."""
    from tt_bio import trimul_tail as TT
    from perf.bzg_astra import placement as PL
    weights, z_t, mask_t = PL.fixture(torch)
    base = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)
    m = ttnn.from_torch(mask_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | {"trimul_t1_fgmask"}):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        mod = T.TriangleMultiplication(False, weights, cfg)
        mod.mask01 = True
        ckc = T._mm_generic.ckc_args(cfg)
        wpT_t, wgT_t, _ = TT.t1_host_weights(
            mod._g_in_t.detach(), mod._p_in_t.detach(), mod.weights["g_out.weight"].detach().t())
        up = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)  # noqa: E731
        wpT, wgT, wgo = up(wpT_t), up(wgT_t), mod.g_out_weight
        TT.T1_MCAST = 1
        TT.T1_ZPRE = 2
        TT.T1_WFL = 0
        TT.T1_LN_BLK = 1
        TT.T1_FG = False
        TT.T1_GRID_TRIM = True
        # (name, grid, il, nb, sp, ps, psigf, ns, l1o, gm)
        arms = [
            ("main_12x9_16_sp", (12, 10), 0, 0, 1, 0, False, False, "", False),
            ("a_12x10_4_ps", (12, 10), 4, 32, 1, 1, False, False, "a", False),
            ("a_12x10_4_psigf", (12, 10), 4, 32, 1, 1, True, False, "a", False),
            ("a_12x10_4_psigf_ns", (12, 10), 4, 32, 1, 1, True, True, "a", False),
            ("a_12x10_8_psigf_ns", (12, 10), 8, 32, 1, 1, True, True, "a", False),
        ]
        ctrl = None
        live = []
        for spec in arms:
            name, gr, il, nb, sp, ps, psigf, ns, l1o, gm = spec
            TT.T1_ROWS = il
            TT.T1_NB = nb
            TT.T1_SPLIT = sp
            TT.T1_PSIG = ps
            TT.T1_PSIG_FIRST = psigf
            TT.T1_PSIG_NOSTALL = ns
            TT.T1_L1_OUTPUT = l1o
            TT.T1_GMASK = gm
            res = TT.fused_in_ln(base, mod.in_norm_weight, mod.in_norm_bias, wpT, wgT, wgo, ckc, gr, mask=m, mask01=True)
            assert res is not None, f"T1 declined {name}"
            a, b, gout = res
            ttnn.synchronize_device(dev)
            ra, rb, rg = ttnn.to_torch(a).contiguous(), ttnn.to_torch(b).contiguous(), ttnn.to_torch(gout).contiguous()
            for t in (a, b, gout):
                ttnn.deallocate(t)
            if ctrl is None:
                ctrl = (ra, rb, rg)
            eq_a, eq_b, eq_g = bool(torch.equal(ra, ctrl[0])), bool(torch.equal(rb, ctrl[1])), bool(torch.equal(rg, ctrl[2]))
            ma = float((ra.float() - ctrl[0].float()).abs().max())
            mb = float((rb.float() - ctrl[1].float()).abs().max())
            mg = float((rg.float() - ctrl[2].float()).abs().max())
            emit("check", arm=name, eq=eq_a and eq_b and eq_g, eq_a=eq_a, eq_b=eq_b, eq_g=eq_g, ma=ma, mb=mb, mg=mg)
            live.append(spec)
        samples = {s[0]: [] for s in live}
        for rep in range(args.reps + 1):
            for name, gr, il, nb, sp, ps, psigf, ns, l1o, gm in (live if rep % 2 == 0 else live[::-1]):
                TT.T1_ROWS = il
                TT.T1_NB = nb
                TT.T1_SPLIT = sp
                TT.T1_PSIG = ps
                TT.T1_PSIG_FIRST = psigf
                TT.T1_PSIG_NOSTALL = ns
                TT.T1_L1_OUTPUT = l1o
                TT.T1_GMASK = gm
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter_ns()
                clock = 0
                for i in range(args.calls):
                    a, b, gout = TT.fused_in_ln(base, mod.in_norm_weight, mod.in_norm_bias, wpT, wgT, wgo, ckc, gr, mask=m, mask01=True)
                    if i == args.calls // 2:
                        clock = clk()
                    for t in (a, b, gout):
                        ttnn.deallocate(t)
                ttnn.synchronize_device(dev)
                ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
                if rep:
                    samples[name].append((ms, clock, os.getloadavg()[0]))
        main_rows = samples["main_12x9_16_sp"]
        cur_rows = samples["a_12x10_4_ps"]
        for name, rows in samples.items():
            med = statistics.median(r[0] for r in rows)
            dm = statistics.median(r[0] - b[0] for r, b in zip(rows, main_rows))
            dc = statistics.median(r[0] - b[0] for r, b in zip(rows, cur_rows))
            emit("summary", arm=name, ms=round(med, 4), d_main=round(dm, 4), d_cur=round(dc, 4),
                 proj_s_main=round(dm * 560 / 1000, 4), mhz=statistics.median(r[1] for r in rows),
                 max_load=round(max(r[2] for r in rows), 2))


def run_t19_t2(dev, torch, ttnn, T, boltz2, args):
    """Standalone T2 A/B on L1 bfp8 y: T2_PSIG=1/2, T2_PSIG_FIRST, T2_ZW, T2_HIFI2 + float64 parity."""
    from tt_bio import trimul_tail as TT
    grid = tuple(T.COMPUTE_GRID_MAIN)
    rng = torch.Generator().manual_seed(19)
    C = 128
    y_t = torch.randn((512, 512, C), generator=rng, dtype=torch.bfloat16) * 0.2
    g_t = torch.randn((512, 512, C), generator=rng, dtype=torch.bfloat16) * 0.5
    z_t = torch.randn((512, 512, C), generator=rng, dtype=torch.bfloat16) * 0.2
    wp_t = torch.randn((C, C), generator=rng, dtype=torch.bfloat16) * 0.1
    lw_t = torch.ones((C,), dtype=torch.bfloat16) + 0.1 * torch.randn((C,), generator=rng, dtype=torch.bfloat16)
    lb_t = torch.randn((C,), generator=rng, dtype=torch.bfloat16) * 0.1
    put = lambda t, dt=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(
        t, layout=ttnn.TILE_LAYOUT, dtype=dt, device=dev, memory_config=mc)
    y_l1 = put(y_t, ttnn.bfloat8_b, ttnn.L1_MEMORY_CONFIG)
    y_q = ttnn.to_torch(y_l1).double()  # exact quantized bfp8 input so ref isolates T2 math
    with torch.no_grad():
        ym = y_q.mean(-1, keepdim=True)
        yv = ((y_q - ym) ** 2).mean(-1, keepdim=True)
        yn = (y_q - ym) / torch.sqrt(yv + 1e-5) * lw_t.double() + lb_t.double()
        upd_ref = (yn @ wp_t.double()) * torch.sigmoid(g_t.double())
        z_ref = z_t.double() + upd_ref
    g_dr, z_base = put(g_t), put(z_t)
    wp, lw, lb = put(wp_t), put(lw_t.reshape(1, C)), put(lb_t.reshape(1, C))
    TT.T2_MCAST = {(8, 12), (4, 4)}
    TT.T1_L1_BACK = "xy"
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        ckc = T._mm_generic.ckc_args(cfg)
        # (name, psig, psig_first, zw, hifi2)
        arms = [
            ("t2_plain_mc", 0, False, False, False),
            ("t2_zw", 0, False, True, False),
            ("t2_hifi2", 0, False, False, True),
            ("t2_psig1", 1, False, False, False),
            ("t2_psig1_first", 1, True, False, False),
            ("t2_psig2_first", 2, True, False, False),
            ("t2_psig1_first_zw", 1, True, True, False),
            ("t2_psig1_first_h2", 1, True, False, True),
        ]
        ctrl = None
        live = []
        for spec in arms:
            name, psig, pf, zw, h2 = spec
            TT.T2_PSIG = psig
            TT.T2_PSIG_FIRST = pf
            TT.T2_ZW = zw
            TT.T2_HIFI2 = h2
            z_in = ttnn.clone(z_base)
            out = TT.fused_tail_ln(y_l1, lw, lb, wp, g_dr, z_in, ckc, grid)
            assert out is not None, f"T2 declined {name}"
            ttnn.synchronize_device(dev)
            raw = ttnn.to_torch(out).reshape(z_t.shape).contiguous()
            ttnn.deallocate(out)
            if ctrl is None:
                ctrl = raw
            eq = bool(torch.equal(raw, ctrl))
            rel_f64 = float((raw.double() - z_ref).norm() / upd_ref.norm())
            max_ctrl = float((raw.float() - ctrl.float()).abs().max())
            emit("check", arm=name, eq=eq, max_ctrl=round(max_ctrl, 6), rel_f64=round(rel_f64, 6))
            live.append(spec)
        samples = {s[0]: [] for s in live}
        for rep in range(args.reps + 1):
            for name, psig, pf, zw, h2 in (live if rep % 2 == 0 else live[::-1]):
                TT.T2_PSIG = psig
                TT.T2_PSIG_FIRST = pf
                TT.T2_ZW = zw
                TT.T2_HIFI2 = h2
                zs = [ttnn.clone(z_base) for _ in range(args.calls)]
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter_ns()
                clock = 0
                for i, zi in enumerate(zs):
                    TT.fused_tail_ln(y_l1, lw, lb, wp, g_dr, zi, ckc, grid)
                    if i == args.calls // 2:
                        clock = clk()
                ttnn.synchronize_device(dev)
                ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
                for zi in zs:
                    ttnn.deallocate(zi)
                if rep:
                    samples[name].append((ms, clock, os.getloadavg()[0]))
        base_rows = samples["t2_plain_mc"]
        for name, rows in samples.items():
            med = statistics.median(r[0] for r in rows)
            d = statistics.median(r[0] - b[0] for r, b in zip(rows, base_rows))
            emit("summary", arm=name, ms=round(med, 4), d_plain=round(d, 4),
                 proj_s_560=round(d * 560 / 1000, 4), mhz=statistics.median(r[1] for r in rows),
                 max_load=round(max(r[2] for r in rows), 2))


def run_sdpa_opt(dev, torch, ttnn, T, boltz2, args):
    """A/B bit-exact triatt_sdpa_tail optimizations (ALIGN1_PLAIN, QK_SEED_SRCB, SUBEXP_SPLIT, QK_TILEWISE_MAX, L1)."""
    from tt_bio import triatt_ln, triatt_sdpa_tail, triatt_qkv
    emit("grid", kind="sdpa_opt", grid=tuple(T.COMPUTE_GRID_MAIN), free=triatt_qkv._free_l1(dev))
    gen = torch.Generator().manual_seed(731)
    rand = lambda *s: torch.randn(*s, generator=gen)  # noqa: E731
    N, C, H, DH = 512, 128, 4, 32

    def mk_w():
        w = {
            "layer_norm.weight": (1 + rand(C) / 10).bfloat16().float(),
            "layer_norm.bias": (rand(C) / 10).bfloat16().float(),
            "linear.weight": (rand(H, C) / C**0.5).bfloat16().float(),
            "linear_o.weight": (rand(C, C) / C**0.5).bfloat16().float(),
            "linear_g.weight": (rand(C, C) / C**0.5).bfloat16().float(),
        }
        for k in ("linear_q.weight", "linear_k.weight", "linear_v.weight"):
            w[k] = (rand(C, C) / C**0.5).bfloat16().float()
        return w

    z_t = rand(1, N, N, C).bfloat16().float()
    base = ttnn.from_torch(z_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    # (name, align1, seed, xs, twmax, l1, kb)
    arms = [
        ("base", False, 0, 0, False, "", 0),
        ("a1_s3", True, 3, 0, False, "", 0),
        ("a1_s3_kv", True, 3, 0, False, "kv", 0),
        ("a1_s3_kvb", True, 3, 0, False, "kvb", 0),
        ("a1_s3_kgb", True, 3, 0, False, "kgb", 0),
        ("a1_s3_qgb", True, 3, 0, False, "qgb", 0),
    ]

    def set_arm(align1, seed, xs, twmax, l1, kb):
        triatt_ln.L1_OUTS = l1
        triatt_sdpa_tail.ZT_R_OVERRIDE = 0
        triatt_sdpa_tail.Q_CHUNK_OVERRIDE = 0
        triatt_sdpa_tail.K_BUF_OVERRIDE = kb
        triatt_sdpa_tail.ALIGN1_PLAIN = align1
        triatt_sdpa_tail.QK_SEED_SRCB = seed
        triatt_sdpa_tail.SUBEXP_SPLIT = xs
        triatt_sdpa_tail.SUBEXP_XSGATE = True
        triatt_sdpa_tail.QK_TILEWISE_MAX = twmax

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        m_start = T.TriangleAttention(DH, H, False, mk_w(), cfg)
        m_end = T.TriangleAttention(DH, H, True, mk_w(), cfg)

        def call_pair(x):
            zt = []
            try:
                x = m_start(x, None, add_to_input=True, zt=zt)
                x = m_end(x, None, add_to_input=True, zt=zt)
            finally:
                for t in zt:
                    if isinstance(t, ttnn.Tensor) and t.is_allocated():
                        ttnn.deallocate(t)
            return x

        ctrl = None
        live = []
        for spec in arms:
            name, align1, seed, xs, twmax, l1, kb = spec
            set_arm(align1, seed, xs, twmax, l1, kb)
            ln0, st0 = triatt_ln.STATS[0], triatt_sdpa_tail.STATS[0]
            x = ttnn.clone(base)
            try:
                y = call_pair(x)
                ttnn.synchronize_device(dev)
            except RuntimeError as exc:
                emit("no_fit", arm=name, err=str(exc)[:180])
                if x.is_allocated():
                    ttnn.deallocate(x)
                continue
            dln, dst = triatt_ln.STATS[0] - ln0, triatt_sdpa_tail.STATS[0] - st0
            raw = ttnn.to_torch(y).reshape(z_t.shape).contiguous()
            ttnn.deallocate(y)
            if name == "base":
                ctrl = raw
            eq = bool(torch.equal(raw, ctrl))
            max_abs = float((raw.float() - ctrl.float()).abs().max())
            emit("check", arm=name, identical=eq, max_abs=round(max_abs, 6), dln=dln, dst=dst)
            if dln == 2 and dst == 2:
                live.append(spec)
        samples = {s[0]: [] for s in live}
        for rep in range(args.reps + 1):
            for name, align1, seed, xs, twmax, l1, kb in (live if rep % 2 == 0 else live[::-1]):
                set_arm(align1, seed, xs, twmax, l1, kb)
                xs_in = [ttnn.clone(base) for _ in range(args.calls)]
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter_ns()
                clock = 0
                for i, x in enumerate(xs_in):
                    call_pair(x)
                    if i == args.calls // 2:
                        clock = clk()
                ttnn.synchronize_device(dev)
                ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
                for x in xs_in:
                    ttnn.deallocate(x)
                if rep:
                    samples[name].append((ms, clock, os.getloadavg()[0]))
        base_rows = samples["base"]
        for name, rows in samples.items():
            med = statistics.median(r[0] for r in rows)
            dp = statistics.median(r[0] - b[0] for r, b in zip(rows, base_rows))
            emit("summary", arm=name, ms_pair=round(med, 4), d_pair=round(dp, 4),
                 proj_s_272=round(dp * 272 / 1000, 4), mhz=statistics.median(r[1] for r in rows),
                 max_load=round(max(r[2] for r in rows), 2))

        # Quick TAIL_ABL stage breakdown on a1_s3_kvb
        set_arm(True, 3, 0, False, "kvb", 0)
        for label, abl in (("full", 0), ("no_wo", 1), ("no_ag", 2), ("no_gate", 4),
                           ("no_zio", 8), ("no_zt_dram", 64), ("no_l1_tr", 128)):
            triatt_sdpa_tail.TAIL_ABL = abl
            ts = []
            for rep in range(4):
                x = ttnn.clone(base)
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter_ns()
                call_pair(x)
                ttnn.synchronize_device(dev)
                ts.append((time.perf_counter_ns() - t0) / 1e6)
                ttnn.deallocate(x)
            emit("tail_abl", arm=label, ms_pair=round(statistics.median(ts[1:]), 4), mhz=clk())
        triatt_sdpa_tail.TAIL_ABL = 0


def run_ws_opt(dev, torch, ttnn, T, boltz2, args):
    """Profile Transition ws_ln_resid + pair_swiglu_ws stage ablations on Blackhole."""
    from tt_bio import pair_swiglu_ws, triatt_qkv
    emit("grid", kind="ws_opt", grid=tuple(T.COMPUTE_GRID_MAIN), free=triatt_qkv._free_l1(dev))
    gen = torch.Generator().manual_seed(733)
    rand = lambda *s: torch.randn(*s, generator=gen)  # noqa: E731
    N, C, H = 512, 128, 512
    w = {
        "norm.weight": (1 + rand(C) / 10).bfloat16().float(),
        "norm.bias": (rand(C) / 10).bfloat16().float(),
        "fc1.weight": (rand(H, C) / C**0.5).bfloat16().float(),
        "fc2.weight": (rand(H, C) / C**0.5).bfloat16().float(),
        "fc3.weight": (rand(C, H) / H**0.5).bfloat16().float(),
    }
    z_t = rand(1, N, N, C).bfloat16().float()
    base = ttnn.from_torch(z_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        mod = T.Transition(w, cfg)

        # (name, l1, ps, ns, ln_resid, wfl)
        arms = [
            ("dram", False, False, False, False, False),
            ("l1_psilu", True, True, False, False, True),
            ("l1_psilu_ns", True, True, True, False, True),
            ("dram_psilu_ns", False, True, True, False, True),
            ("ws_ln_res_ps_ns", False, True, True, True, True),
        ]
        ctrl = None
        live = []
        for spec in arms:
            name, l1, ps, ns, lnr, wfl = spec
            T.WS_LN_L1 = l1
            T.WS_PSILU = ps
            pair_swiglu_ws.PSILU_NOSTALL = ns
            pair_swiglu_ws.WFL = wfl
            levs = set(boltz2.BH_LEVERS_NORMAL) | ({"ws_ln_resid"} if lnr else set())
            with T.lever_scope(levs):
                x = ttnn.clone(base)
                y = mod(x, add_to_input=True)
                ttnn.synchronize_device(dev)
                raw = ttnn.to_torch(y).reshape(z_t.shape).contiguous()
                ttnn.deallocate(y)
                if ctrl is None:
                    ctrl = raw
                eq = bool(torch.equal(raw, ctrl))
                max_abs = float((raw.float() - ctrl.float()).abs().max())
                emit("check", arm=name, eq=eq, max_abs=round(max_abs, 6))
                live.append(spec)
        samples = {s[0]: [] for s in live}
        for rep in range(args.reps + 1):
            for name, l1, ps, ns, lnr, wfl in (live if rep % 2 == 0 else live[::-1]):
                T.WS_LN_L1 = l1
                T.WS_PSILU = ps
                pair_swiglu_ws.PSILU_NOSTALL = ns
                pair_swiglu_ws.WFL = wfl
                levs = set(boltz2.BH_LEVERS_NORMAL) | ({"ws_ln_resid"} if lnr else set())
                with T.lever_scope(levs):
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
        base_rows = samples["dram"]
        for name, rows in samples.items():
            med = statistics.median(r[0] for r in rows)
            d = statistics.median(r[0] - b[0] for r, b in zip(rows, base_rows))
            emit("summary", arm=name, ms=round(med, 4), delta=round(d, 4),
                 proj_s_288=round(d * 288 / 1000, 4), mhz=statistics.median(r[1] for r in rows),
                 max_load=round(max(r[2] for r in rows), 2))

        # Ablate stages of pair_swiglu_ws on L1 x_norm with WS_PACK_SILU + NOSTALL + WFL
        pair_swiglu_ws.WFL = True
        pair_swiglu_ws.PSILU_NOSTALL = True
        xn = ttnn.layer_norm(base, weight=mod.norm_weight, bias=mod.norm_bias, epsilon=1e-5,
                             compute_kernel_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
        for label, defs in (
            ("ws_full", ()),
            ("no_fc12", (("WS_NO_FC12", "1"),)),
            ("no_gate", (("WS_NO_GATE", "1"),)),
            ("no_fc3", (("WS_NO_FC3", "1"),)),
            ("no_silu", (("WS_NO_SILU", "1"),)),
            ("no_compute", (("WS_NO_FC12", "1"), ("WS_NO_GATE", "1"), ("WS_NO_FC3", "1"), ("WS_NO_SILU", "1"))),
        ):
            ts = []
            for rep in range(5):
                x = ttnn.clone(base)
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter_ns()
                pair_swiglu_ws.pair_swiglu(xn, *mod._ws[0], ttnn.MathFidelity.HiFi2,
                                           defines=defs, resid=x, pack_silu=True)
                ttnn.synchronize_device(dev)
                ts.append((time.perf_counter_ns() - t0) / 1e6)
                ttnn.deallocate(x)
            emit("ws_abl", arm=label, ms=round(statistics.median(ts[1:]), 4), mhz=clk())
        ttnn.deallocate(xn)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("triatt", "transition", "trimul_split", "bmm_l1", "t2_probe", "t1_grid",
                                           "t19_bmm", "t19_t1", "t19_t2", "sdpa_opt", "ws_opt"), required=True)
    parser.add_argument("--calls", type=int, default=6)
    parser.add_argument("--reps", type=int, default=6)
    args = parser.parse_args()
    if os.environ.get("TT_VISIBLE_DEVICES") not in {"0", "2", "3", "10", "12", "13", "14", "15"}:
        parser.error("set TT_VISIBLE_DEVICES to one assigned Galaxy chip")
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    import ttnn
    from tt_bio import boltz2, tenstorrent as T
    dev = T.get_device()
    try:
        {"triatt": run_triatt, "transition": run_transition, "trimul_split": run_trimul_split,
         "bmm_l1": run_bmm_l1, "t2_probe": run_t2_probe, "t1_grid": run_t1_grid,
         "t19_bmm": run_t19_bmm, "t19_t1": run_t19_t1, "t19_t2": run_t19_t2,
         "sdpa_opt": run_sdpa_opt, "ws_opt": run_ws_opt}[args.kind](
            dev, torch, ttnn, T, boltz2, args)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
