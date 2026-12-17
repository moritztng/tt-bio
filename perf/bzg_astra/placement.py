"""Measure L1 placement with the normal, residual-writing triangle multiplication path.

Run on one reserved Galaxy chip. Each timed call consumes a fresh copy of the
same input. Copies, host validation and compilation are outside the timer.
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

N, C = 512, 128
# Keep placement and K blocking fixed. Vary work per core, the second gather
# engine, tiles per barrier, then the source of resident weights.
# Four rows is the minimum legal item. Isolate synchronization costs at
# that size before combining changes. (tiles/barrier, write flush, z prefetch, LN block)
FOUR_ROW = {
    "ps_split4_n4_mc": (4, 0, 2, 1),
    "ps_split4_n8_mc": (8, 0, 2, 1),
    "ps_split4_n16_mc": (16, 0, 2, 1),
    "ps_split4_n32_mc": (32, 0, 2, 1),
    "ps_split4_flush_mc": (8, 1, 2, 1),
    "ps_split4_prefetch_mc": (8, 0, 4, 1),
    "ps_split4_ln_mc": (8, 0, 2, 4),
    "ps_split4_pipe_mc": (8, 1, 4, 4),
    "ps_split4_wide_mc": (16, 1, 4, 4),
}
SCHEDULES = (*FOUR_ROW,"rows8", "split", "split8", "split8_n8", "split8_n8_mc", "split4_n8_mc",
             "fg_split8_n8_mc", "ps_split8_n8_mc", "gm_split8_n8_mc", "mc")
SCHEDULE_ARMS = tuple(f"{name}_b+xy" for name in SCHEDULES) + ("gm_bres_a+xy", "bres_a+xy", "bres_ta_a+xy", "default")
ARMS = ("a", "b", "g", "ab", "dram4", "dram_2x2", "ab_2x2",
        "fg", "fg_split", "fg_split8", "fg_b", "fg_split_b", "fg_split8_b",
        "x", "y", "xy", "b+x", "b+y", "b+xy", "fg_b+xy", "fg_split_b+xy", "fg_split8_b+xy", *SCHEDULE_ARMS)


def counters(tt):
    return tt.T1_STATS[0], tt.T2_STATS[0], *tt.T1_FG_STATS, tt.T1_MC_STATS[0]


def multicast(arm):
    # Main now multicasts the (4, 8, 4) weights at 512, including the control.
    return arm in ("dram", "gm_bres_a+xy", "bres_a+xy", "bres_ta_a+xy", "default") or arm.startswith("mc_") or "_mc" in arm


def verify_dispatch(tt, before, arm, calls):
    actual = tuple(end - start for end, start in zip(counters(tt), before))
    # Post-PR#50 origin/main enables T1_SPLIT on (4, 8, 4) by default, including dram control.
    split_on = "split" in arm or arm in ("dram", "gm_bres_a+xy", "bres_a+xy", "bres_ta_a+xy", "default")
    expected = (calls, calls, calls * arm.startswith("fg"), calls * split_on, calls * multicast(arm))
    if actual != expected:
        raise RuntimeError(f"{arm} input/output/register/split/multicast counts {actual}, expected {expected}")
    return actual


def emit(event, **record):
    print(json.dumps(dict(event=event, **record)), flush=True)


def fixture(torch):
    gen = torch.Generator().manual_seed(727)

    def rand(*shape):
        return torch.randn(*shape, generator=gen)

    weights = {}
    for name in ("norm_in", "norm_out"):
        weights[name + ".weight"] = 1 + rand(C) / 10
        weights[name + ".bias"] = rand(C) / 10
    for name in ("p_in", "g_in", "p_out", "g_out"):
        weights[name + ".weight"] = rand(2 * C if name.endswith("_in") else C, C) / C**0.5
    weights = {k: v.bfloat16().float() for k, v in weights.items()}
    z = rand(1, N, N, C).bfloat16().float()
    mask = (rand(1, N, N) > -1.5).float()
    return weights, z, mask


def reference(torch, weights, z, mask, ending):
    w = {k: v.double() for k, v in weights.items()}

    def norm(x, name):
        return torch.nn.functional.layer_norm(x, (C,), w[name + ".weight"], w[name + ".bias"], 1e-5)

    x = norm(z.double(), "norm_in")
    a, b = ((x @ w["p_in.weight"].T) * torch.sigmoid(x @ w["g_in.weight"].T)).chunk(2, dim=-1)
    product = torch.einsum("bkic,bkjc->bijc" if ending else "bikc,bjkc->bijc", a * mask[..., None], b)
    return (norm(product, "norm_out") @ w["p_out.weight"].T) * torch.sigmoid(x @ w["g_out.weight"].T)


def run(args):
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    import ttnn
    import clocksample
    from tt_bio import boltz2, tenstorrent as T, trimul_tail as TT, triatt_qkv

    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    emit("grid", grid=grid, free=triatt_qkv._free_l1(dev))
    weights, z, mask = fixture(torch)

    def put(t):
        return ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                               device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    # Mixed face rows stress the gather. The unpadded timing cell instead
    # supplies a dense mask, which still passes through the same kernel.
    if not args.check_only:
        mask.fill_(1)
    emit("mask", zeros=int((mask == 0).sum()))
    base, m = put(z), put(mask)
    TT.T1_FG_KEYS.add((4, 8, 4))  # experiment confined to this process
    arms = ["dram", *args.arms]
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | {"trimul_t1_fgmask"}):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        mods = [T.TriangleMultiplication(e, weights, cfg) for e in (False, True)]
        emit("config", fidelity=str(cfg.math_fidelity), levers=sorted(T._LEVERS))
        for ending, mod in enumerate(mods):
            mod.mask01 = True
            ref = reference(torch, weights, z, mask, bool(ending))
            control = fused_digest = None
            live = []
            for arm in arms:
                select(T, TT, arm)
                if arm.startswith("fg"):
                    if not TT.t1_fgate((4, 8, 4), m, mask01=mod.mask01 and T.lever("trimul_t1_fgmask")):
                        raise RuntimeError("gate fusion unavailable")
                    if TT.t1_dm((4, 8, 4), False, False)[1] != ("split" in arm):
                        raise RuntimeError("gather split unavailable")
                before = counters(TT)
                x = ttnn.clone(base)
                try:
                    y = mod(x, m, add_to_input=True)
                except ValueError as exc:
                    if "placement exceeds" not in str(exc):
                        raise
                    emit("no_fit", arm=arm, reason=str(exc))
                    ttnn.deallocate(x)
                    continue
                verify_dispatch(TT, before, arm, 1)
                if y is not x:
                    raise RuntimeError(f"unserved {arm}: {TT.REJECTS}, {TT.T1_WHY}")
                raw = ttnn.to_torch(y).reshape(z.shape).contiguous()
                digest = hashlib.sha256(raw.view(torch.uint8).numpy()).hexdigest()
                actual = raw.double()
                ttnn.deallocate(y)
                if arm == "dram":
                    control = actual
                if arm == "fg" or arm.startswith("fg_"):
                    if fused_digest is not None and digest != fused_digest:
                        raise RuntimeError(f"register gate digest changed in {arm}")
                    fused_digest = digest
                diff = actual - z - ref
                error = float(diff.norm() / ref.norm())
                emit("check", arm=arm, ending=ending, sha256=digest, rel_rms=error, max_abs=float(diff.abs().max()),
                     identical=torch.equal(actual, control), rows=TT.t1_rows(32, 256, grid[0] * grid[1]))
                if not error < 0.03 or (arm != "fg" and not arm.startswith(("ab", "fg_")) and not torch.equal(actual, control)):
                    raise RuntimeError(f"incorrect result in {arm}")
                live.append(arm)
            del ref, actual, diff, control
            if args.check_only:
                continue
            samples = {arm: [] for arm in live}
            for rep in range(args.reps + 1):
                for arm in (live if rep % 2 == 0 else live[::-1]):
                    select(T, TT, arm)
                    xs = [ttnn.clone(base) for _ in range(args.calls)]
                    before = counters(TT)
                    ttnn.synchronize_device(dev)
                    start = time.perf_counter_ns()
                    for i, x in enumerate(xs):
                        mod(x, m, add_to_input=True)
                        if i == args.calls // 2:
                            clock = clocksample._sysfs_reading()[0][0]
                            if not 0 < clock < 2000:
                                raise RuntimeError(f"invalid device clock {clock}")
                    ttnn.synchronize_device(dev)
                    ms = (time.perf_counter_ns() - start) / (1e6 * args.calls)
                    verify_dispatch(TT, before, arm, args.calls)
                    for x in xs:
                        ttnn.deallocate(x)
                    load = os.getloadavg()[0]
                    emit("sample", arm=arm, ending=ending, rep=rep, ms=ms, mhz=clock, load=load)
                    if rep:
                        samples[arm].append((ms, clock, load))
            for arm, rows in samples.items():
                mhz = statistics.median(r[1] for r in rows)
                valid = all(clk >= 1300 and ld < 10 for _, clk, ld in rows + samples["dram"])
                emit("summary", arm=arm, ending=ending, mhz=mhz, valid=valid,
                     ms=statistics.median(r[0] for r in rows),
                     delta=statistics.median(r[0] - b[0] for r, b in zip(rows, samples["dram"])))
    ttnn.close_device(dev)


def select(engine, tt, arm):
    # The compact plan can lower the contraction K block. Include the same
    # row count in DRAM and a 2x2 output subblock control for each placement.
    try:
        from tt_bio import bmm_res as br, pair_swiglu_ws as pws, triatt_ln as tln, triatt_sdpa_tail as tst
    except ModuleNotFoundError:
        br = pws = tln = tst = None
    if arm == "default":
        # Shipped defaults (no overrides beyond module defaults).
        tt.T1_MCAST = {(12, 16, 12): 1, (10, 20, 10): 1, (14, 28, 14): 1, (8, 16, 8): 2,
                       (16, 32, 16): 1, (12, 24, 12): 1, (4, 8, 4): 1}
        tt.T1_L1_OUTPUT = "auto"
        tt.T1_L1_BACK = "auto"
        tt.T1_GMASK = False
        tt.T1_FG = False
        tt.T1_PSIG = None
        tt.T1_PSIG_FIRST = True
        tt.T1_ROWS = 0
        tt.T1_SPLIT = {(12, 16, 12): 1, (8, 16, 8): 1, (4, 8, 4): 1}
        tt.T1_NB = 0
        tt.T1_WFL = 0
        tt.T1_ZPRE = 2
        tt.T1_LN_BLK = 1
        tt.T2_MCAST = {(8, 12), (4, 4)}
        tt.T2_ZW = False
        tt.T2_ZW_KEYS = {(10, 10), (4, 4)}
        if br is not None:
            br.FORCE_SPLIT = "auto_l1"
            br.READ_ROT = True
        engine.WS_LN_L1 = True
        engine.WS_PSILU = None
        if pws is not None:
            pws.WFL = True
        if tln is not None:
            tln.L1_OUTS = None
        if tst is not None:
            tst.ALIGN1_PLAIN = True
            tst.QK_SEED_SRCB = 3
        engine.set_trimul_subblock(None)
        return
    if arm in ("gm_bres_a+xy", "bres_a+xy", "bres_ta_a+xy"):
        is_v2 = arm in ("bres_a+xy", "bres_ta_a+xy")
        tt.T1_MCAST = 1
        tt.T1_L1_OUTPUT = "a"
        tt.T1_L1_BACK = "xy"
        tt.T1_GMASK = (arm == "gm_bres_a+xy")
        tt.T1_FG = False
        tt.T1_PSIG = 1
        tt.T1_PSIG_FIRST = is_v2
        tt.T1_ROWS = 4
        tt.T1_SPLIT = 1
        tt.T1_NB = 32
        tt.T1_WFL = 0
        tt.T1_ZPRE = 2
        tt.T1_LN_BLK = 1
        tt.T2_MCAST = {(8, 12), (4, 4)}
        tt.T2_ZW = is_v2
        tt.T2_ZW_KEYS = {(10, 10), (4, 4)} if is_v2 else {(10, 10)}
        if br is not None:
            br.FORCE_SPLIT = "auto_l1"
            br.READ_ROT = is_v2
        engine.WS_LN_L1 = True
        engine.WS_PSILU = True
        if pws is not None:
            pws.WFL = is_v2
        if tln is not None:
            tln.L1_OUTS = "qgb" if arm == "bres_ta_a+xy" else ""
        if tst is not None:
            tst.ALIGN1_PLAIN = (arm == "bres_ta_a+xy")
            tst.QK_SEED_SRCB = 3 if arm == "bres_ta_a+xy" else 0
        engine.set_trimul_subblock(None)
        return
    if br is not None:
        br.FORCE_SPLIT = 0
        br.READ_ROT = False
    if tln is not None:
        tln.L1_OUTS = ""
    if tst is not None:
        tst.ALIGN1_PLAIN = False
        tst.QK_SEED_SRCB = 0
    tt.T2_MCAST = {(8, 12)}
    tt.T2_ZW = False
    tt.T2_ZW_KEYS = {(10, 10)}
    tt.T1_PSIG_FIRST = False
    engine.WS_LN_L1 = False
    engine.WS_PSILU = False
    if pws is not None:
        pws.WFL = False
    if arm == "dram":
        # Pure post-PR#51 origin/main baseline (T1_SPLIT={(4,8,4):1}, t1_grid 12x9, DRAM)
        tt.T1_MCAST = 1
        tt.T1_L1_OUTPUT = ""
        tt.T1_L1_BACK = ""
        tt.T1_GMASK = False
        tt.T1_FG = False
        tt.T1_PSIG = 0
        tt.T1_ROWS = 0
        tt.T1_SPLIT = 1
        tt.T1_NB = 0
        tt.T1_WFL = 0
        tt.T1_ZPRE = 2
        tt.T1_LN_BLK = 1
        engine.set_trimul_subblock(None)
        return
    tt.T1_MCAST = int(multicast(arm))
    arm, _, back = arm.partition("+")
    if arm in ("x", "y", "xy"):
        arm, back = "dram", arm
    tt.T1_L1_BACK = back
    placement = arm.removesuffix("_2x2").removesuffix("_b")
    engine.set_trimul_subblock((2, 2) if arm.endswith("_2x2") else None)
    tt.T1_GMASK = placement.startswith("gm_")
    tt.T1_FG = placement.startswith("fg")
    tt.T1_PSIG = int(tt.T1_FG or tt.T1_GMASK or placement.startswith("ps_"))
    four = FOUR_ROW.get(placement)
    nb, tt.T1_WFL, tt.T1_ZPRE, tt.T1_LN_BLK = four or (0, 0, 2, 1)
    placement = "split4" if four else placement.removeprefix("gm_").removeprefix("ps_")
    tt.T1_SPLIT = int("split" in placement)
    tt.T1_NB = nb or (8 if "_n8" in placement else 0)
    placement = placement.removesuffix("_mc").removesuffix("_n8")
    tt.T1_L1_OUTPUT = "b" if arm.endswith("_b") else (placement if placement in ("a", "b", "g", "ab") else "")
    tt.T1_ROWS = {"ab": 4, "dram4": 4, "split4": 4, "rows8": 8, "split8": 8, "fg_split8": 8}.get(placement, 0)
    if tt.T1_NB and tt.t1_dm((4, 8, 4), not (tt.T1_FG or tt.T1_GMASK), False)[0] != tt.T1_NB:
        raise RuntimeError("requested gather width unavailable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--check-only", action="store_true", help="compile and validate without timing")
    parser.add_argument("--calls", type=int, default=12)
    parser.add_argument("--reps", type=int, default=8)
    args = parser.parse_args()
    if args.calls < 2 or args.reps < 2 or len(set(args.arms)) != len(args.arms):
        parser.error("use distinct arms and at least two calls and repetitions")
    if os.environ.get("TT_VISIBLE_DEVICES") not in {"0", "2", "3", "10", "12", "13", "14", "15"}:
        parser.error("set TT_VISIBLE_DEVICES to one assigned Galaxy chip")
    run(args)
