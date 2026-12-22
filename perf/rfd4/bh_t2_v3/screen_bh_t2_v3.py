"""Blackhole tri_t2pk v3 Stage 1 micro-screen for rfn-bh-t2-v3.

Uses TRUE BH 69 defaults (BH_NORMAL_LEVERS with module defaults untouched, including T2_ZW=True
and sbw=4) as `bh69_base`. Each candidate arm overrides ONLY its delta knob(s):
  - T2_MR_ALIAS + T2_XC_P_ALIAS (and pk_in=2/4 unlocked)
  - T2_PK_PIPE and fixed T2_PK_PREFETCH (reader_ln.cpp T2_RETILE loop)
  - T2_RETILE_BATCH, T2_SBW=2, T2_LOFI_WH=True (non-bit-exact), rot=True, T2PK_MB=2,
    T2_PSIG_FIRST=False, T2_ZW=False (sanity check vs prior buggy base)
  - T2_XPACE / T2_GPACE / T2_WPACE pacing knobs
  - T2_Z8_FP32=0 variants on <=256
Samples live sysfs tt_aiclk during every timed leg; flags <1200 MHz thermal artifacts.
"""
import argparse, json, os, statistics, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ap = argparse.ArgumentParser()
ap.add_argument("--shape", required=True, help="NxB, e.g. 512x4")
ap.add_argument("--suite", default="s1", choices=("s1", "combo", "fine"))
ap.add_argument("--reps", type=int, default=8)
ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--out", required=True)
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT, mm_generic as MG
from tt_bio.rfd4.trunk import BH_NORMAL_LEVERS, compute_kernel_config

dev = T.get_device()
ckc = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
grid = tuple(T.COMPUTE_GRID_MAIN)
l1_bank = T._l1_bank_bytes()
K, N = 256, 384
CARD = int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])


def _resolve_aiclk_path(card):
    """Map logical tt-smi card index to /sys/class/tenstorrent/tenstorrent!N/tt_aiclk via bus_id."""
    try:
        out = subprocess.check_output(["tt-smi", "-s"], stderr=subprocess.DEVNULL, text=True, timeout=10)
        devs = json.loads(out).get("device_info", [])
        if card < len(devs):
            bus = devs[card].get("board_info", {}).get("bus_id", "").strip()
            if bus:
                for p in Path("/sys/class/tenstorrent").glob("tenstorrent!*"):
                    devlink = p / "device"
                    if devlink.exists() and devlink.resolve().name == bus:
                        clk_p = p / "tt_aiclk"
                        if clk_p.exists():
                            return clk_p
    except Exception:
        pass
    direct = Path(f"/sys/class/tenstorrent/tenstorrent!{card}/tt_aiclk")
    return direct if direct.exists() else None


AICLK_PATH = _resolve_aiclk_path(CARD)


def sample_aiclk():
    if AICLK_PATH is not None:
        try:
            return int(AICLK_PATH.read_text().strip())
        except Exception:
            pass
    return 0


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
    "T2_LN_NO_GB", "T2_RETILE_BATCH", "T2_RT_ALIAS", "T2_DROP_VAR", "T2_MR_ALIAS", "T2_XC_P_ALIAS",
    "T2_Z8_FP32", "T2_PK_PIPE", "T2_PK_PREFETCH", "T2_LOFI", "T2_LOFI_WH", "T2_PSIG_FIRST",
    "SIGPOLY_OV", "T2_XPACE", "T2_GPACE", "T2_WPACE", "T2_ABL", "T2_ZW", "T2PK_ROT",
)
DEFS = {k: getattr(TT, k) for k in KNOBS}


def arm_levers(cfg):
    if "_levers" in cfg:
        return BH_NORMAL_LEVERS | frozenset(cfg["_levers"])
    # If an arm explicitly overrides T2PK_IN, drop t2_pk_in1/t2_pk_in2 so _t2pk_ins honors T2PK_IN.
    if "T2PK_IN" in cfg:
        return BH_NORMAL_LEVERS - frozenset({"t2_pk_in1", "t2_pk_in2"})
    return BH_NORMAL_LEVERS


def build_arms(n):
    if A.suite == "fine":
        mr = dict(T2_MR_ALIAS=1, T2_XC_P_ALIAS=1)
        rt = dict(T2_RETILE_BATCH=1)
        lofi = dict(T2_LOFI_WH=True)
        return [
            ("bh69_base", {}),
            ("mr_xcp_pk4_xp1", {**mr, "T2PK_IN": 4, "T2_XPACE": 1}),
            ("mr_xcp_pk4_xp2", {**mr, "T2PK_IN": 4, "T2_XPACE": 2}),
            ("mr_xcp_pk4_xp3", {**mr, "T2PK_IN": 4, "T2_XPACE": 3}),
            ("mr_xcp_pk4_xp4", {**mr, "T2PK_IN": 4, "T2_XPACE": 4}),
            ("mr_xcp_pk4_xp2_rt", {**mr, "T2PK_IN": 4, "T2_XPACE": 2, **rt}),
            ("mr_xcp_pk4_xp4_rt", {**mr, "T2PK_IN": 4, "T2_XPACE": 4, **rt}),
            ("mr_xcp_pk4_xp4_lofi", {**mr, "T2PK_IN": 4, "T2_XPACE": 4, **lofi}),
            ("mr_xcp_pk4_xp4_rt_lofi", {**mr, "T2PK_IN": 4, "T2_XPACE": 4, **rt, **lofi}),
            ("mr_xcp_pk4_xp2_rt_lofi", {**mr, "T2PK_IN": 4, "T2_XPACE": 2, **rt, **lofi}),
            ("mr_xcp_pk4_xp8_rt_lofi", {**mr, "T2PK_IN": 4, "T2_XPACE": 8, **rt, **lofi}),
            ("lever_bh_v3", {"_levers": ("t2_bh_v3",)}),
            ("lever_bh_v3_rt", {"_levers": ("t2_bh_v3", "t2_retile_batch")}),
        ]
    if A.suite == "combo":
        mr = dict(T2_MR_ALIAS=1, T2_XC_P_ALIAS=1)
        rt = dict(T2_RETILE_BATCH=1)
        xp8 = dict(T2_XPACE=8)
        ll = dict(T2_LOFI_WH=True, SIGPOLY_OV=3)
        g4w4 = dict(T2_GPACE=4, T2_WPACE=4)
        arms = [
            ("bh69_base", {}),
            # Pacing & pk_in sweep with mr_xcp
            ("mr_xcp_pk4_xp4", {**mr, "T2PK_IN": 4, "T2_XPACE": 4}),
            ("mr_xcp_pk4_xp8", {**mr, "T2PK_IN": 4, **xp8}),
            ("mr_xcp_pk4_xp16", {**mr, "T2PK_IN": 4, "T2_XPACE": 16}),
            ("mr_xcp_pk6_xp8", {**mr, "T2PK_IN": 6, **xp8}),
            ("mr_xcp_pk2_xp8", {**mr, "T2PK_IN": 2, **xp8}),
            # Bit-exact combos
            ("rt_batch", {**rt}),
            ("mr_xcp_pk4_xp8_rt", {**mr, "T2PK_IN": 4, **xp8, **rt}),
            ("mr_xcp_pk4_xp4_rt", {**mr, "T2PK_IN": 4, "T2_XPACE": 4, **rt}),
            ("mr_xcp_pk4_xp8_rt_pf1", {**mr, "T2PK_IN": 4, **xp8, **rt, "T2_PK_PREFETCH": 1}),
            ("mr_xcp_pk4_xp8_rt_pf2", {**mr, "T2PK_IN": 4, **xp8, **rt, "T2_PK_PREFETCH": 2}),
            ("mr_xcp_pk4_xp8_rt_p2", {**mr, "T2PK_IN": 4, **xp8, **rt, "T2_PK_PIPE": 2}),
            ("mr_xcp_pk4_xp8_rt_g4w4", {**mr, "T2PK_IN": 4, **xp8, **rt, **g4w4}),
            ("mr_xcp_pk6_xp8_rt", {**mr, "T2PK_IN": 6, **xp8, **rt}),
            ("mr_xcp_pk2_xp8_rt", {**mr, "T2PK_IN": 2, **xp8, **rt}),
            # Non-bit-exact (require grade128 n=64 if promoted)
            ("lofi", {"T2_LOFI_WH": True}),
            ("lut2", {"SIGPOLY_OV": 3}),
            ("lofi_lut2", {**ll}),
            ("mr_xcp_pk4_xp8_rt_lofi", {**mr, "T2PK_IN": 4, **xp8, **rt, "T2_LOFI_WH": True}),
            ("mr_xcp_pk4_xp8_rt_lut2", {**mr, "T2PK_IN": 4, **xp8, **rt, "SIGPOLY_OV": 3}),
            ("mr_xcp_pk4_xp8_rt_ll", {**mr, "T2PK_IN": 4, **xp8, **rt, **ll}),
            ("mr_xcp_pk4_xp8_rt_ll_pf1", {**mr, "T2PK_IN": 4, **xp8, **rt, **ll, "T2_PK_PREFETCH": 1}),
            ("mr_xcp_pk6_xp8_rt_ll", {**mr, "T2PK_IN": 6, **xp8, **rt, **ll}),
            ("mr_xcp_pk4_xp8_rt_ll_g4w4", {**mr, "T2PK_IN": 4, **xp8, **rt, **ll, **g4w4}),
        ]
        if n <= 256:
            arms.append(("mr_xcp_pk1_xp8_rt", {**mr, "T2PK_IN": 1, **xp8, **rt}))
            arms.append(("mr_xcp_pk1_xp8_rt_ll", {**mr, "T2PK_IN": 1, **xp8, **rt, **ll}))
        return arms
    arms = [
        ("bh69_base", {}),
        # CB aliasing + pk_in
        ("mr_xcp", dict(T2_MR_ALIAS=1, T2_XC_P_ALIAS=1)),
        ("mr_xcp_pk4", dict(T2_MR_ALIAS=1, T2_XC_P_ALIAS=1, T2PK_IN=4)),
        # Pipelined reader barriers & fixed prefetch
        ("pk_pipe2", dict(T2PK_IN=2, T2_PK_PIPE=2)),
        ("pk_pref1", dict(T2_PK_PREFETCH=1)),
        ("pk_pref2", dict(T2_MR_ALIAS=1, T2_XC_P_ALIAS=1, T2PK_IN=2, T2_PK_PREFETCH=2)),
        ("mr_xcp_pk4_pipe2", dict(T2_MR_ALIAS=1, T2_XC_P_ALIAS=1, T2PK_IN=4, T2_PK_PIPE=2)),
        ("mr_xcp_pk4_pref2", dict(T2_MR_ALIAS=1, T2_XC_P_ALIAS=1, T2PK_IN=4, T2_PK_PREFETCH=2)),
        # retile_batch, sbw, lofi, rot, mb2, psig_last, zw_off sanity
        ("rt_batch", dict(T2_RETILE_BATCH=1)),
        ("sbw2", dict(T2_SBW=2)),
        ("lofi", dict(T2_LOFI_WH=True)),
        ("rot", dict(T2PK_ROT=True)),
        ("mb2", dict(T2PK_MB=2)),
        ("psig_last", dict(T2_PSIG_FIRST=False)),
        ("zw_off", dict(T2_ZW=False)),
        # Pacing on true BH 69 (T2_ZW=True)
        ("xp4", dict(T2_XPACE=4)),
        ("xp8", dict(T2_XPACE=8)),
        ("xp16", dict(T2_XPACE=16)),
        ("gp2_wp2", dict(T2_GPACE=2, T2_WPACE=2)),
        ("gp4_wp4", dict(T2_GPACE=4, T2_WPACE=4)),
        ("mr_xcp_pk4_xp8", dict(T2_MR_ALIAS=1, T2_XC_P_ALIAS=1, T2PK_IN=4, T2_XPACE=8)),
        ("mb2_xp8", dict(T2PK_MB=2, T2_XPACE=8)),
    ]
    if n <= 256:
        arms.insert(2, ("mr_xcp_pk2", dict(T2_MR_ALIAS=1, T2_XC_P_ALIAS=1, T2PK_IN=2)))
        arms.extend([
            ("z8off", dict(T2_Z8_FP32=0)),
            ("z8off_pk2", dict(T2PK_IN=2, T2_Z8_FP32=0)),
            ("mr_xcp_pk4_z8off", dict(T2_MR_ALIAS=1, T2_XC_P_ALIAS=1, T2PK_IN=4, T2_Z8_FP32=0)),
        ])
    return arms


def bench_shape(n, B):
    units = B * (n // 32) ** 2
    exact_bytes = units * (256 + 384 * 3) * 1088
    gen = torch.Generator().manual_seed(n * 31 + B)
    x = (torch.randn(B, n, n, K, generator=gen) * 2.0 + torch.randn(B, n, n, 1, generator=gen)).to(torch.bfloat16)
    x_sh = (torch.randn(B, n, n, K, generator=gen) * 1.0 + 10.0).to(torch.bfloat16)
    zh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
    gh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
    wh = (torch.randn(K, N, generator=gen) / (K ** 0.5)).to(torch.bfloat16)
    gamh = (1.1 + 0.35 * torch.randn(1, K, generator=gen)).clamp(0.31, 2.14).to(torch.bfloat16)
    beth = torch.zeros(1, K, dtype=torch.bfloat16)

    # Chunked fp32 reference stats to keep RAM modest on 128x128 while staying ~1e-7 accurate.
    def make_ref_stats(xt, got_t):
        sum_sq_err = 0.0
        sum_sq_ref = 0.0
        sum_sq_upd_err = 0.0
        sum_sq_upd = 0.0
        sum_err = 0.0
        total = 0
        wf = wh.to(torch.float32)
        gmf = gamh.to(torch.float32)
        cs = 8 if B >= 32 else B
        for b0 in range(0, B, cs):
            b1 = min(B, b0 + cs)
            xf = xt[b0:b1].to(torch.float32)
            mu = xf.mean(dim=-1, keepdim=True)
            var = ((xf - mu) ** 2).mean(dim=-1, keepdim=True)
            xn = (xf - mu) * torch.rsqrt(var + 1e-5) * gmf
            zf = zh[b0:b1].to(torch.float32)
            upd = (xn @ wf) * torch.sigmoid(gh[b0:b1].to(torch.float32))
            ref = zf + upd
            gf = got_t[b0:b1].to(torch.float32)
            err = gf - ref
            uerr = (gf - zf) - upd
            sum_sq_err += float(err.pow(2).sum())
            sum_sq_ref += float(ref.pow(2).sum())
            sum_sq_upd_err += float(uerr.pow(2).sum())
            sum_sq_upd += float(upd.pow(2).sum())
            sum_err += float(err.sum())
            total += err.numel()
        rel = (sum_sq_err / sum_sq_ref) ** 0.5
        urel = (sum_sq_upd_err / sum_sq_upd) ** 0.5
        return rel, urel, sum_err / total

    xcm = up(x.permute(0, 3, 1, 2), ttnn.bfloat8_b)
    xcm_sh = up(x_sh.permute(0, 3, 1, 2), ttnn.bfloat8_b)
    xo = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n, K]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev,
                                        ttnn.DRAM_MEMORY_CONFIG)
    g = up(gh, ttnn.bfloat8_b)
    z_ref_dev = up(zh, ttnn.bfloat8_b)
    z_work = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev,
                                            ttnn.DRAM_MEMORY_CONFIG)
    w_nogb = up(TT.t2_host_weights(wh, gamh), ttnn.bfloat16)
    gamma, beta = up(gamh), up(beth)

    def resolve_effective(cfg):
        for k, v in DEFS.items():
            setattr(TT, k, cfg.get(k, v))
        try:
            with T.lever_scope(arm_levers(cfg)):
                retile = n // 32
                bh_t2_ok = TT._t2_bh_retile_ok(retile)
                bh_v3 = TT._t2_bh_v3_ok(resid=z_ref_dev, retile=xcm)
                ins = TT._t2pk_ins(bh_t2_ok, retile, bh_v3=bh_v3)
                mb = int(TT.T2PK_MB) if TT.T2PK_MB is not None else 4
                mr_a = bool(TT.T2_MR_ALIAS or bh_v3)
                xc_a = bool(TT.T2_XC_P_ALIAS or bh_v3)
                rt_a = bool(TT.T2_RT_ALIAS or bh_v3 or (T.lever("t2_rt_alias") and bh_t2_ok))
                dv = bool(TT.T2_DROP_VAR or bh_v3 or (T.lever("t2_rt_alias") and bh_t2_ok))
                pk_in = ins[0]
                cb_b = TT._t2pk_cb_bytes(
                    8, 12, mb, ttnn.bfloat8_b, ttnn.bfloat8_b, ttnn.bfloat8_b,
                    psig=2, ln_batch=True, pk_in=pk_in, no_gb=True, ln_fused=1,
                    rt_alias=rt_a, drop_var=dv, mr_alias=mr_a, xc_p_alias=xc_a,
                )
                l1_cap = int(0.91 * l1_bank)
                if cb_b > l1_cap and len(ins) > 1:
                    pk_in = ins[1]
                    cb_b = TT._t2pk_cb_bytes(
                        8, 12, mb, ttnn.bfloat8_b, ttnn.bfloat8_b, ttnn.bfloat8_b,
                        psig=2, ln_batch=True, pk_in=pk_in, no_gb=True, ln_fused=1,
                        rt_alias=rt_a, drop_var=dv, mr_alias=mr_a, xc_p_alias=xc_a,
                    )
                zw = TT._t2_zw(8, 12, xo, resid=z_ref_dev, retile=xcm)
                z8 = (False if (T.lever("t2_z8_fpu") and TT._t2_bh_v2_hi_ok(retile)) else None) \
                    if TT.T2_Z8_FP32 is None else bool(TT.T2_Z8_FP32)
                pace = TT._t2_pace(8, 12, xo, g, None, psig=2, retile=xcm, resid=z_ref_dev)
                sbw = int(TT.T2_SBW) if TT.T2_SBW is not None else (4 if T.lever("trimul_ln_fused") else None)
                pk_pipe = (int(TT.T2_PK_PIPE) if (int(TT.T2_PK_PIPE) > 1 and pk_in % int(TT.T2_PK_PIPE) == 0 and 8 % int(TT.T2_PK_PIPE) == 0) else 1)
                pk_pref = (min(int(TT.T2_PK_PREFETCH), pk_in, 8) if int(TT.T2_PK_PREFETCH) > 0 else 0)
                if pk_pref and pk_pref % pk_pipe != 0:
                    pk_pref = 0
                return dict(mb=mb, pk_in=pk_in, cb_bytes=cb_b, zw=zw, z8_fp32=z8, pace=list(pace),
                            sbw=sbw, rt_alias=rt_a, drop_var=dv, mr_alias=mr_a, xc_p_alias=xc_a,
                            rt_batch=bool(TT._t2_wh_z8_lever("t2_retile_batch", z_ref_dev, TT.T2_RETILE_BATCH)),
                            lofi=bool(TT.T2_LOFI_WH or T.lever("t2_lofi")),
                            sigpoly=TT._sigpoly(True, t2=True, resid=z_ref_dev, retile=True),
                            pk_pipe=pk_pipe, pk_prefetch=pk_pref, rot=bool(TT.T2PK_ROT))
        finally:
            for k, v in DEFS.items():
                setattr(TT, k, v)

    base_eff = resolve_effective({})
    emit({"kind": "meta", "shape": f"{n}x{B}", "grid": grid, "ncores": grid[0] * grid[1],
          "l1_bank_bytes": l1_bank, "l1_cap_91": int(0.91 * l1_bank), "units": units,
          "exact_rw_bytes": exact_bytes, "dram_flr_435_ms": round(exact_bytes / 435.2e6, 4),
          "ckc": [str(c) for c in ckc], "aiclk_path": str(AICLK_PATH),
          "bh69_levers": sorted(BH_NORMAL_LEVERS), "bh69_eff": base_eff})

    def run_once(cfg, z, x_in=None, abl=0):
        for k, v in DEFS.items():
            setattr(TT, k, cfg.get(k, v))
        TT.T2_ABL = abl
        try:
            with T.lever_scope(arm_levers(cfg)):
                r = TT.fused_tail_ln(xo, gamma, beta, w_nogb, g, z, ckc, grid,
                                     stream16=True, xcm=(xcm if x_in is None else x_in),
                                     no_gb=True, rot=bool(TT.T2PK_ROT))
            assert r is not None, f"declined: {dict(TT.T2PK_WHY)} {dict(TT.REJECTS)}"
            return r
        finally:
            for k, v in DEFS.items():
                setattr(TT, k, v)

    TT.set_t2(True)
    TT.T2PK = True
    arms = build_arms(n)
    valid = []
    base_out = None
    l1_cap = int(0.91 * l1_bank)
    for name, cfg in arms:
        TT.T2PK_WHY.clear()
        TT.REJECTS.clear()
        eff = resolve_effective(cfg)
        cb_b = eff["cb_bytes"]
        if cb_b > l1_cap:
            emit({"kind": "skip_l1", "shape": f"{n}x{B}", "arm": name, "cb_bytes": cb_b, "cap": l1_cap})
            continue
        cache_before = len(TT._CACHE)
        try:
            ttnn.copy(z_ref_dev, z_work)
            out = run_once(cfg, z_work)
            ttnn.synchronize_device(dev)
            cache_delta = len(TT._CACHE) - cache_before
            got = ttnn.to_torch(out)
            finite = bool(torch.isfinite(got).all())
            max_abs_base = 0.0
            bit_eq = True
            if base_out is None:
                base_out = got.clone()
            else:
                bit_eq = bool(torch.equal(got, base_out))
                if not bit_eq:
                    max_abs_base = float((got.to(torch.float32) - base_out.to(torch.float32)).abs().max())
            # Always run full fp32 ref check on base or non-bit-exact arms (and shifted input)
            if name == "bh69_base" or not bit_eq:
                rel_rms, upd_rel_rms, mean_bias = make_ref_stats(x, got)
                ttnn.copy(z_ref_dev, z_work)
                out_sh = run_once(cfg, z_work, x_in=xcm_sh)
                ttnn.synchronize_device(dev)
                got_sh = ttnn.to_torch(out_sh)
                finite = finite and bool(torch.isfinite(got_sh).all())
                rel_rms_sh, _, _ = make_ref_stats(x_sh, got_sh)
                del got_sh
                if name == "bh69_base":
                    base_ref_cache = (rel_rms, upd_rel_rms, rel_rms_sh, mean_bias)
            else:
                rel_rms, upd_rel_rms, rel_rms_sh, mean_bias = base_ref_cache
            del got
            ok = finite and rel_rms < 0.05
            emit({"kind": "parity", "shape": f"{n}x{B}", "arm": name, "eff": eff,
                  "cache_new": cache_delta, "cb_bytes": cb_b,
                  "finite": finite, "bit_eq_base": bit_eq,
                  "rel_rms_f32": round(rel_rms, 6), "upd_rel_rms_f32": round(upd_rel_rms, 6),
                  "shift_rel_rms_f32": round(rel_rms_sh, 6), "mean_bias": round(mean_bias, 6),
                  "max_abs_vs_base": round(max_abs_base, 6), "ok": ok})
            if ok:
                valid.append((name, cfg, cb_b, eff))
        except Exception as e:
            emit({"kind": "error", "shape": f"{n}x{B}", "arm": name, "cb_bytes": cb_b, "err": str(e)[:400]})
    del base_out

    # Interleaved timing with live sysfs AICLK sampled before and after each leg
    samples = {name: [] for name, *_ in valid}
    clks = {name: [] for name, *_ in valid}
    for rnd in range(A.rounds):
        order = valid if rnd % 2 == 0 else list(reversed(valid))
        for name, cfg, cb_b, eff in order:
            run_once(cfg, z_work)
            ttnn.synchronize_device(dev)
            c0 = sample_aiclk()
            ms = []
            for _ in range(A.reps):
                t0 = time.perf_counter()
                run_once(cfg, z_work)
                ttnn.synchronize_device(dev)
                ms.append((time.perf_counter() - t0) * 1e3)
            c1 = sample_aiclk()
            med = statistics.median(ms)
            samples[name].append(med)
            clks[name].extend([c for c in (c0, c1) if c > 0])
            emit({"kind": "time", "shape": f"{n}x{B}", "round": rnd, "arm": name,
                  "ms": round(med, 4), "aiclk_mhz": [c0, c1]})

    base_name = valid[0][0]
    base_med = statistics.median(samples[base_name])
    base_clk = statistics.median(clks[base_name]) if clks[base_name] else 1350.0
    base_1350 = base_med * base_clk / 1350.0
    calls_per_design = 2520.0 / B
    BASE_SD_1350 = {"512x4": 9.7507, "256x32": 2.4711, "128x128": 0.6559}
    step_sd = BASE_SD_1350.get(f"{n}x{B}", 0.0)
    for name, cfg, cb_b, eff in valid:
        med = statistics.median(samples[name])
        clk = statistics.median(clks[name]) if clks[name] else 0.0
        ms_1350 = med * clk / 1350.0 if clk else 0.0
        d_ms = med - base_med
        d_1350 = ms_1350 - base_1350 if clk else 0.0
        d_sd = d_1350 * calls_per_design / 1e3
        bw_1350 = (exact_bytes / (ms_1350 * 1e6)) if ms_1350 else 0.0
        emit({"kind": "summary", "shape": f"{n}x{B}", "arm": name, "cb_bytes": cb_b,
              "ms_med": round(med, 4), "aiclk_med": clk,
              "ms_1350": round(ms_1350, 4), "gbps_1350": round(bw_1350, 1),
              "delta_op_pct_raw": round(100.0 * d_ms / base_med, 2),
              "delta_op_pct_1350": round(100.0 * d_1350 / base_1350, 2) if base_1350 else 0.0,
              "delta_sd_1350": round(d_sd, 4),
              "est_model_pct_1350": round(-100.0 * d_sd / step_sd, 2) if step_sd else 0.0,
              "thermal_warn": bool(clk and clk < 1200)})

    # Diagnostic ablation on true BH 69 base: NOWRITE (32) and NOREAD (64) to isolate limiter
    for abl_name, abl_mask in (("abl_nowr", 32), ("abl_nord", 64)):
        try:
            run_once({}, z_work, abl=abl_mask)
            ttnn.synchronize_device(dev)
            c0 = sample_aiclk()
            ms = []
            for _ in range(A.reps):
                t0 = time.perf_counter()
                run_once({}, z_work, abl=abl_mask)
                ttnn.synchronize_device(dev)
                ms.append((time.perf_counter() - t0) * 1e3)
            c1 = sample_aiclk()
            emit({"kind": "abl", "shape": f"{n}x{B}", "arm": abl_name, "mask": abl_mask,
                  "ms_med": round(statistics.median(ms), 4), "aiclk_mhz": [c0, c1]})
        except Exception as e:
            emit({"kind": "abl_err", "shape": f"{n}x{B}", "arm": abl_name, "err": str(e)[:200]})

    ttnn.deallocate(xcm); ttnn.deallocate(xcm_sh); ttnn.deallocate(xo)
    ttnn.deallocate(g); ttnn.deallocate(z_ref_dev); ttnn.deallocate(z_work)
    ttnn.deallocate(w_nogb); ttnn.deallocate(gamma); ttnn.deallocate(beta)


n_s, b_s = A.shape.split("x")
bench_shape(int(n_s), int(b_s))
emit({"kind": "done", "shape": A.shape})
