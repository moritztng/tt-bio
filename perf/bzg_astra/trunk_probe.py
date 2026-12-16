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


def clk():
    import clocksample
    v = clocksample._sysfs_reading()[0][0]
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
        ("l1_b_r4", "b", 4, 0, 0),
        ("l1_kv_r4", "kv", 4, 0, 0),
        ("l1_kvb_r4", "kvb", 4, 0, 0),
        ("l1_qg_r4", "qg", 4, 0, 0),
        ("l1_qgb_r4", "qgb", 4, 0, 0),
        ("dram_qc128_r4", "", 4, 128, 0),
        ("l1_qkvb_qc128_r4", "qkvb", 4, 128, 0),
        ("l1_qkvgb_qc128_r4", "qkvgb", 4, 128, 1),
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
            m_start._zt = zt
            m_end._zt = zt
            try:
                x = m_start(x, mask, add_to_input=True)
                x = m_end(x, mask, add_to_input=True)
            finally:
                for t in zt:
                    if isinstance(t, ttnn.Tensor) and t.is_allocated():
                        ttnn.deallocate(t)
                m_start._zt = m_end._zt = None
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
        ("dram", False, False),
        ("l1_xnorm", True, False),
        ("l1_xnorm_psilu", True, True),
    ]
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        mod = T.Transition(w, cfg)
        control = None
        live = []
        for spec in arms:
            name, l1, ps = spec
            T.WS_LN_L1 = l1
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
            for name, l1, ps in (live if rep % 2 == 0 else live[::-1]):
                T.WS_LN_L1 = l1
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("triatt", "transition", "trimul_split"), required=True)
    parser.add_argument("--calls", type=int, default=6)
    parser.add_argument("--reps", type=int, default=6)
    args = parser.parse_args()
    if os.environ.get("TT_VISIBLE_DEVICES") not in {"12", "13", "14", "15"}:
        parser.error("set TT_VISIBLE_DEVICES to one assigned Galaxy chip")
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    import ttnn
    from tt_bio import boltz2, tenstorrent as T
    dev = T.get_device()
    try:
        {"triatt": run_triatt, "transition": run_transition, "trimul_split": run_trimul_split}[args.kind](
            dev, torch, ttnn, T, boltz2, args)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
