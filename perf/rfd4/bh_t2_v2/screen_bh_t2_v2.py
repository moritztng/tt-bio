"""Blackhole tri_t2pk v2 micro-screen + T2_ABL decomposition for rfn-bh-t2-v2.

Runs one shape per process (512x4, 256x32, 128x128) and measures:
  1. Device grid, L1 bank bytes, exact bfp8 bytes, and DRAM floor.
  2. T2_ABL stage decomposition (LN, p GEMM, epilogue, sigmoid, write, retile_unit, pure DRAM IO).
  3. Parity vs fp64 (rel_rms, upd_rel_rms, mean_bias, shifted-mean) + 3-round interleaved timing with AICLK.
"""
import argparse, json, os, statistics, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ap = argparse.ArgumentParser()
ap.add_argument("--shape", required=True, help="NxB, e.g. 512x4")
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--out", required=True)
ap.add_argument("--skip-abl", action="store_true")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT, mm_generic as MG
from tt_bio.rfd4.trunk import BH_NORMAL_LEVERS, BH_T2_LEVERS, compute_kernel_config

SCREEN_LEVERS = BH_NORMAL_LEVERS - BH_T2_LEVERS  # let explicit bench knobs control mb/pk_in/no_gb/rt_alias/drop_var

dev = T.get_device()
ckc = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
grid = tuple(T.COMPUTE_GRID_MAIN)
l1_bank = T._l1_bank_bytes()
K, N = 256, 384
CARD = int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])


def sample_aiclk():
    try:
        out = subprocess.check_output(["tt-smi", "-s"], stderr=subprocess.DEVNULL, text=True, timeout=5)
        devs = json.loads(out).get("device_info", [])
        if CARD < len(devs):
            tel = devs[CARD].get("telemetry", {})
            return int(tel.get("aiclk", 0)), float(tel.get("power", 0.0))
    except Exception:
        pass
    return 0, 0.0


def emit(rec):
    line = json.dumps(rec)
    print(line, flush=True)
    with open(A.out, "a") as f:
        f.write(line + "\n")


def up(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


KNOBS = (
    "T2PK_MB", "T2PK_IN", "T2_SBW", "T2_LN_BATCH", "T2_LN_FUSED", "T2_LN_BLK", "T2_LN_FAST",
    "T2_LN_NO_GB", "T2_RETILE_BATCH", "T2_RT_ALIAS", "T2_DROP_VAR", "T2_Z8_FP32", "T2_PK_PIPE",
    "T2_LOFI", "T2_PSIG_FIRST", "SIGPOLY_OV", "T2_GPACE", "T2_WPACE", "T2_ABL",
)
DEFS = {k: getattr(TT, k) for k in KNOBS}

BASE_M2_GB = dict(
    T2PK_MB=2, T2PK_IN=2, T2_SBW=4, T2_LN_BATCH=True, T2_LN_FUSED=3, T2_LN_BLK=1, T2_LN_FAST=False,
    T2_LN_NO_GB=0, T2_RETILE_BATCH=0, T2_RT_ALIAS=0, T2_DROP_VAR=0, T2_Z8_FP32=None, T2_PK_PIPE=1,
    T2_LOFI=False, T2_PSIG_FIRST=True, SIGPOLY_OV=None, T2_GPACE=None, T2_WPACE=None,
)
M4_PK1_LNB1 = dict(
    **{k: v for k, v in BASE_M2_GB.items() if k not in ("T2PK_MB", "T2PK_IN", "T2_LN_FUSED", "T2_LN_NO_GB", "T2_RT_ALIAS", "T2_DROP_VAR")},
    T2PK_MB=4, T2PK_IN=1, T2_LN_FUSED=1, T2_LN_NO_GB=1, T2_RT_ALIAS=1, T2_DROP_VAR=1,
)
M4_PK1_LNB0 = dict(
    **{k: v for k, v in M4_PK1_LNB1.items() if k not in ("T2_LN_BATCH", "T2_LN_FUSED", "T2_DROP_VAR")},
    T2_LN_BATCH=False, T2_LN_FUSED=0, T2_DROP_VAR=0,
)
M2_PK4_LNB1 = dict(
    **{k: v for k, v in M4_PK1_LNB1.items() if k not in ("T2PK_MB", "T2PK_IN")},
    T2PK_MB=2, T2PK_IN=4,
)


def with_cfg(base, **kw):
    d = dict(base)
    d.update(kw)
    return d


def build_arms(n):
    # First arm is always the current BH_61 default for this shape
    if n > 256:
        cur = M4_PK1_LNB1
        arms = [
            ("cur_m4_pk1_lnb1", cur, True),
            ("old56_m2_pk2_gb", BASE_M2_GB, False),
            ("cur_lofi", with_cfg(cur, T2_LOFI=True), True),
            ("cur_z8off", with_cfg(cur, T2_Z8_FP32=0), True),
            ("cur_lut2", with_cfg(cur, SIGPOLY_OV=3), True),
            ("cur_lofi_z8off_lut2", with_cfg(cur, T2_LOFI=True, T2_Z8_FP32=0, SIGPOLY_OV=3), True),
            ("cur_lofi_lut2", with_cfg(cur, T2_LOFI=True, SIGPOLY_OV=3), True),
            ("m4_pk2_lnb1", with_cfg(cur, T2PK_IN=2), True),
            ("m4_pk2_lnb1_pipe2", with_cfg(cur, T2PK_IN=2, T2_PK_PIPE=2), True),
            ("m4_pk2_lnb1_pipe2_all", with_cfg(cur, T2PK_IN=2, T2_PK_PIPE=2, T2_LOFI=True, T2_Z8_FP32=0, SIGPOLY_OV=3), True),
            ("m4_pk1_lnb1_rt", with_cfg(cur, T2_RETILE_BATCH=1), True),
            ("m4_pk1_lnb1_pf0", with_cfg(cur, T2_PSIG_FIRST=False), True),
            ("m4_pk1_lnb1_sbw2", with_cfg(cur, T2_SBW=2), True),
            ("m4_pk1_lnb0", M4_PK1_LNB0, True),
            ("m4_pk1_lnb0_all", with_cfg(M4_PK1_LNB0, T2_LOFI=True, T2_Z8_FP32=0, SIGPOLY_OV=3), True),
            ("m2_pk4_pipe4", with_cfg(M2_PK4_LNB1, T2_PK_PIPE=4), True),
            ("m2_pk4_pipe4_all", with_cfg(M2_PK4_LNB1, T2_PK_PIPE=4, T2_LOFI=True, T2_Z8_FP32=0, SIGPOLY_OV=3), True),
        ]
    else:
        arms = [
            ("cur_m2_pk2_gb", BASE_M2_GB, False),
            ("cur_lofi", with_cfg(BASE_M2_GB, T2_LOFI=True), False),
            ("cur_z8off", with_cfg(BASE_M2_GB, T2_Z8_FP32=0), False),
            ("cur_lut2", with_cfg(BASE_M2_GB, SIGPOLY_OV=3), False),
            ("cur_lofi_z8off_lut2", with_cfg(BASE_M2_GB, T2_LOFI=True, T2_Z8_FP32=0, SIGPOLY_OV=3), False),
            ("m4_pk1_lnb1", M4_PK1_LNB1, True),
            ("m4_pk1_lnb1_all", with_cfg(M4_PK1_LNB1, T2_LOFI=True, T2_Z8_FP32=0, SIGPOLY_OV=3), True),
            ("m4_pk1_lnb0", M4_PK1_LNB0, True),
            ("m4_pk1_lnb0_fast", with_cfg(M4_PK1_LNB0, T2_LN_FAST=True), True),
            ("m4_pk1_lnb0_lofi", with_cfg(M4_PK1_LNB0, T2_LOFI=True), True),
            ("m4_pk1_lnb0_z8off", with_cfg(M4_PK1_LNB0, T2_Z8_FP32=0), True),
            ("m4_pk1_lnb0_lut2", with_cfg(M4_PK1_LNB0, SIGPOLY_OV=3), True),
            ("m4_pk1_lnb0_all", with_cfg(M4_PK1_LNB0, T2_LOFI=True, T2_Z8_FP32=0, SIGPOLY_OV=3), True),
            ("m4_pk1_lnb0_fast_all", with_cfg(M4_PK1_LNB0, T2_LN_FAST=True, T2_LOFI=True, T2_Z8_FP32=0, SIGPOLY_OV=3), True),
            ("m4_pk2_lnb0_pipe2_all", with_cfg(M4_PK1_LNB0, T2PK_IN=2, T2_PK_PIPE=2, T2_LOFI=True, T2_Z8_FP32=0, SIGPOLY_OV=3), True),
            ("m4_pk1_lnb0_rt", with_cfg(M4_PK1_LNB0, T2_RETILE_BATCH=1), True),
            ("m2_pk4_pipe4_all", with_cfg(M2_PK4_LNB1, T2_PK_PIPE=4, T2_LOFI=True, T2_Z8_FP32=0, SIGPOLY_OV=3), True),
            ("m2_pk2_nogb_rt_all", with_cfg(BASE_M2_GB, T2_LN_NO_GB=1, T2_LN_FUSED=1, T2_RETILE_BATCH=1, T2_LOFI=True, T2_Z8_FP32=0, SIGPOLY_OV=3), True),
        ]
    return arms


ABL_ARMS = [
    ("abl_none", 0),
    ("abl_no_ln", 1),
    ("abl_no_mm", 2),
    ("abl_no_epi", 8),
    ("abl_no_sig", 16),
    ("abl_no_wr", 32),
    ("abl_no_rt", 128),
    ("abl_io_only", 1 + 2 + 8 + 16 + 128),
]


def bench_shape(n, B):
    units = B * (n // 32) ** 2
    exact_bytes = units * (256 + 384 * 3) * 1088
    emit({"kind": "meta", "shape": f"{n}x{B}", "grid": grid, "ncores": grid[0] * grid[1],
          "l1_bank_bytes": l1_bank, "l1_cap_91": int(0.91 * l1_bank), "units": units,
          "exact_rw_bytes": exact_bytes, "dram_flr_435_ms": round(exact_bytes / 435.2e6, 4),
          "ckc": [str(c) for c in ckc]})

    gen = torch.Generator().manual_seed(n * 31 + B)
    x = (torch.randn(B, n, n, K, generator=gen) * 2.0 + torch.randn(B, n, n, 1, generator=gen)).to(torch.bfloat16)
    zh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
    gh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
    wh = (torch.randn(K, N, generator=gen) / (K ** 0.5)).to(torch.bfloat16)
    gamh = (1.1 + 0.35 * torch.randn(1, K, generator=gen)).clamp(0.31, 2.14).to(torch.bfloat16)
    beth = torch.zeros(1, K, dtype=torch.bfloat16)

    x64 = x.to(torch.float64)
    mu64 = x64.mean(dim=-1, keepdim=True)
    var64 = ((x64 - mu64) ** 2).mean(dim=-1, keepdim=True)
    xn64 = (x64 - mu64) * torch.rsqrt(var64 + 1e-5) * gamh.to(torch.float64)
    ref64 = zh.to(torch.float64) + (xn64 @ wh.to(torch.float64)) * torch.sigmoid(gh.to(torch.float64))
    ref_rms = float(ref64.pow(2).mean().sqrt())
    upd_ref = ref64 - zh.to(torch.float64)
    upd_rms_ref = float(upd_ref.pow(2).mean().sqrt())

    xcm = up(x.permute(0, 3, 1, 2), ttnn.bfloat8_b)
    xo = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n, K]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev,
                                        ttnn.DRAM_MEMORY_CONFIG)
    g = up(gh, ttnn.bfloat8_b)
    w_base = up(wh)
    w_nogb = up(TT.t2_host_weights(wh, gamh), w_base.dtype)
    gamma, beta = up(gamh), up(beth)

    def run_once(cfg, no_gb, z, abl=0):
        for k, v in DEFS.items():
            setattr(TT, k, cfg.get(k, v))
        TT.T2_ABL = abl
        try:
            with T.lever_scope(SCREEN_LEVERS):
                r = TT.fused_tail_ln(xo, gamma, beta, w_nogb if no_gb else w_base, g, z, ckc, grid,
                                     stream16=True, xcm=xcm, no_gb=no_gb)
            assert r is not None, f"declined: {dict(TT.T2PK_WHY)} {dict(TT.REJECTS)}"
            return r
        finally:
            for k, v in DEFS.items():
                setattr(TT, k, v)

    TT.set_t2(True)
    arms = build_arms(n)
    valid = []
    base_out = None
    for name, cfg, no_gb in arms:
        TT.T2PK_WHY.clear()
        TT.REJECTS.clear()
        cb_b = TT._t2pk_cb_bytes(8, 12, cfg["T2PK_MB"], ttnn.bfloat8_b, ttnn.bfloat8_b, ttnn.bfloat8_b,
                                 psig=2, ln_batch=cfg["T2_LN_BATCH"], pk_in=cfg["T2PK_IN"],
                                 no_gb=no_gb, ln_fused=cfg["T2_LN_FUSED"],
                                 rt_alias=bool(cfg["T2_RT_ALIAS"]), drop_var=bool(cfg["T2_DROP_VAR"]))
        try:
            z = up(zh, ttnn.bfloat8_b)
            out = run_once(cfg, no_gb, z)
            ttnn.synchronize_device(dev)
            got = ttnn.to_torch(out).to(torch.float64)
            err = got - ref64
            rel_rms = float(err.pow(2).mean().sqrt() / ref_rms)
            upd_rel_rms = float(((got - zh.to(torch.float64)) - upd_ref).pow(2).mean().sqrt() / upd_rms_ref)
            mean_bias = float(err.mean())
            finite = bool(torch.isfinite(got).all())
            max_abs_base = 0.0
            if base_out is None:
                base_out = got
            else:
                max_abs_base = float((got - base_out).abs().max())
            ttnn.deallocate(z)
            ok = finite and rel_rms < 0.05
            emit({"kind": "parity", "shape": f"{n}x{B}", "arm": name, "cb_bytes": cb_b,
                  "finite": finite, "rel_rms_fp64": round(rel_rms, 6),
                  "upd_rel_rms_fp64": round(upd_rel_rms, 6),
                  "mean_bias": round(mean_bias, 6),
                  "max_abs_vs_base": round(max_abs_base, 6), "ok": ok})
            if ok:
                valid.append((name, cfg, no_gb, cb_b))
        except Exception as e:
            emit({"kind": "error", "shape": f"{n}x{B}", "arm": name, "cb_bytes": cb_b, "err": str(e)[:400]})

    # Interleaved timing
    samples = {name: [] for name, *_ in valid}
    clks = {name: [] for name, *_ in valid}
    pwrs = {name: [] for name, *_ in valid}
    for rnd in range(A.rounds):
        order = valid if rnd % 2 == 0 else list(reversed(valid))
        for name, cfg, no_gb, cb_b in order:
            z_time = up(zh, ttnn.bfloat8_b)
            run_once(cfg, no_gb, z_time)
            ttnn.synchronize_device(dev)
            c0, p0 = sample_aiclk()
            ms = []
            for _ in range(A.reps):
                t0 = time.perf_counter()
                run_once(cfg, no_gb, z_time)
                ttnn.synchronize_device(dev)
                ms.append((time.perf_counter() - t0) * 1e3)
            c1, p1 = sample_aiclk()
            ttnn.deallocate(z_time)
            med = statistics.median(ms)
            samples[name].append(med)
            clks[name].extend([c for c in (c0, c1) if c > 0])
            pwrs[name].extend([p for p in (p0, p1) if p > 0])
            emit({"kind": "time", "shape": f"{n}x{B}", "round": rnd, "arm": name,
                  "ms": round(med, 4), "aiclk_mhz": [c0, c1], "power_w": [round(p0, 1), round(p1, 1)]})

    base_name = valid[0][0]
    base_med = statistics.median(samples[base_name])
    base_clk = statistics.median(clks[base_name]) if clks[base_name] else 1350.0
    base_1350 = base_med * base_clk / 1350.0
    calls_per_design = 2520.0 / B
    for name, cfg, no_gb, cb_b in valid:
        med = statistics.median(samples[name])
        clk = statistics.median(clks[name]) if clks[name] else 0.0
        pwr = statistics.median(pwrs[name]) if pwrs[name] else 0.0
        ms_1350 = med * clk / 1350.0 if clk else 0.0
        d_ms = med - base_med
        d_1350 = ms_1350 - base_1350 if clk else 0.0
        bw_1350 = (exact_bytes / (ms_1350 * 1e6)) if ms_1350 else 0.0
        emit({"kind": "summary", "shape": f"{n}x{B}", "arm": name, "cb_bytes": cb_b,
              "ms_med": round(med, 4), "aiclk_med": clk, "power_w": round(pwr, 1),
              "ms_1350": round(ms_1350, 4), "gbps_1350": round(bw_1350, 1),
              "delta_pct_raw": round(100.0 * d_ms / base_med, 2),
              "delta_pct_1350": round(100.0 * d_1350 / base_1350, 2) if base_1350 else 0.0,
              "delta_sd_1350": round(d_1350 * calls_per_design / 1e3, 4)})

    if not A.skip_abl:
        abl_targets = [(arms[0][0], arms[0][1], arms[0][2])]
        if n <= 256:
            abl_targets.append(("m4_pk1_lnb0", M4_PK1_LNB0, True))
        for tname, tcfg, tng in abl_targets:
            z_a = up(zh, ttnn.bfloat8_b)
            abls = {an: [] for an, _ in ABL_ARMS}
            aclks = {an: [] for an, _ in ABL_ARMS}
            for rnd in range(2):
                order = ABL_ARMS if rnd % 2 == 0 else list(reversed(ABL_ARMS))
                for an, av in order:
                    run_once(tcfg, tng, z_a, abl=av)
                    ttnn.synchronize_device(dev)
                    c0, _ = sample_aiclk()
                    ms = []
                    for _ in range(A.reps):
                        t0 = time.perf_counter()
                        run_once(tcfg, tng, z_a, abl=av)
                        ttnn.synchronize_device(dev)
                        ms.append((time.perf_counter() - t0) * 1e3)
                    c1, _ = sample_aiclk()
                    abls[an].append(statistics.median(ms))
                    aclks[an].extend([c for c in (c0, c1) if c > 0])
            ttnn.deallocate(z_a)
            res = {}
            for an, av in ABL_ARMS:
                mm = statistics.median(abls[an])
                cc = statistics.median(aclks[an]) if aclks[an] else 1350.0
                res[an] = {"ms": round(mm, 4), "aiclk": cc, "ms_1350": round(mm * cc / 1350.0, 4)}
            emit({"kind": "abl", "shape": f"{n}x{B}", "target": tname, "stages": res})

    ttnn.deallocate(xcm); ttnn.deallocate(xo); ttnn.deallocate(g)
    ttnn.deallocate(w_base); ttnn.deallocate(w_nogb); ttnn.deallocate(gamma); ttnn.deallocate(beta)


n_s, b_s = A.shape.split("x")
bench_shape(int(n_s), int(b_s))
emit({"kind": "done", "shape": A.shape})
