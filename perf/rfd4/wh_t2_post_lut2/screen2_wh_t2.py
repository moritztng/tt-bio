"""Wormhole 352 b4 bfp8 T2PK post-LUT2 Stage 1b screen: pure IO/compute decomposition + new WH levers."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--b", type=int, default=4)
ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--out")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()
import torch  # noqa: E402
import ttnn  # noqa: E402
from tt_bio import mm_generic as MG, tenstorrent as T, trimul_tail as TT  # noqa: E402
from tt_bio.rfd4.trunk import WH_NORMAL_LEVERS, compute_kernel_config  # noqa: E402


def emit(rec):
    line = json.dumps(rec, sort_keys=True)
    print(line, flush=True)
    if A.out:
        with open(A.out, "a") as f:
            f.write(line + "\n")


dev = T.get_device()
try:
    ckc = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
    grid = tuple(T.COMPUTE_GRID_MAIN)
    B, n, K, N = A.b, A.n, 256, 384
    bank_b = int(T._l1_bank_bytes())
    emit({"start": True, "n": n, "b": B, "grid": list(grid), "arch": T.arch_name(),
          "l1_bank_bytes": bank_b, "cap85": int(0.85 * bank_b), "cap91": int(0.91 * bank_b)})

    def up(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def timed(f, warm=3, reps=A.reps):
        for _ in range(warm):
            f()
        ttnn.synchronize_device(dev)
        ms = []
        for _ in range(reps):
            t0 = time.perf_counter()
            f()
            ttnn.synchronize_device(dev)
            ms.append((time.perf_counter() - t0) * 1e3)
        return round(statistics.median(ms), 4)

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

    xdt = ttnn.bfloat8_b
    xcm = up(x.permute(0, 3, 1, 2).contiguous(), xdt)
    xo = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n, K]), xdt, ttnn.TILE_LAYOUT, dev,
                                        ttnn.DRAM_MEMORY_CONFIG)
    g = up(gh, ttnn.bfloat8_b)
    w_nogb = up(TT.t2_host_weights(wh, gamh), ttnn.bfloat16)
    gamma, beta = up(gamh), up(beth)

    KNOBS = ("T2_SBW", "T2_RETILE_BATCH", "T2_ABL", "T2_LN_NO_GB", "T2_ZW", "T2_GW",
             "T2PK_MB", "T2PK_IN", "T2_RT_ALIAS", "T2_DROP_VAR", "T2_MR_ALIAS", "T2_XC_P_ALIAS",
             "T2_LN_BATCH", "T2_LN_FUSED", "T2_LN_FAST", "T2_PSIG_FIRST", "T2_PSIG",
             "T2_G_SPLIT", "T2_CB_G_DEPTH", "T2_CB_Z_DEPTH", "T2_CB_OUT_DEPTH",
             "T2_PK_NOC", "T2_PK_MM_FID", "T2_XPACE", "T2_GPACE", "T2_WPACE")
    DEFS = {k: getattr(TT, k) for k in KNOBS}

    def arm(mb=2, pk_in=2, rta=0, dv=0, mra=0, xcp=0, gsplit=0, gw=False,
            gd=2, zd=2, od=2, noc=0, mmfid=None, lnf=None, lnfast=False,
            xp=None, gp=None, wp=None):
        return {
            "T2PK_MB": mb, "T2PK_IN": pk_in, "T2_SBW": 4, "T2_RETILE_BATCH": 1,
            "T2_LN_NO_GB": 1, "T2_RT_ALIAS": rta, "T2_DROP_VAR": dv, "T2_MR_ALIAS": mra,
            "T2_XC_P_ALIAS": xcp, "T2_G_SPLIT": gsplit, "T2_GW": gw,
            "T2_CB_G_DEPTH": gd, "T2_CB_Z_DEPTH": zd, "T2_CB_OUT_DEPTH": od,
            "T2_PK_NOC": noc, "T2_PK_MM_FID": mmfid, "T2_LN_FUSED": lnf, "T2_LN_FAST": lnfast,
            "T2_XPACE": xp, "T2_GPACE": gp, "T2_WPACE": wp,
        }

    H3 = ttnn.MathFidelity.HiFi3
    ARMS = [
        ("wh63_base",        arm(2, 2)),
        ("m2_gsplit1",       arm(2, 2, gsplit=1)),
        ("m2_gsplit2",       arm(2, 2, gsplit=2)),
        ("m2_gsplit3",       arm(2, 2, gsplit=3)),
        ("m2_gw",            arm(2, 2, gw=True)),
        ("m2_noc1",          arm(2, 2, noc=1)),
        ("m2_noc2",          arm(2, 2, noc=2)),
        ("m2_noc3",          arm(2, 2, noc=3)),
        ("m2_rta_d3",        arm(2, 2, rta=1, dv=1, mra=1, gd=3, zd=3, od=3)),
        ("m2_rta_d4",        arm(2, 2, rta=1, dv=1, mra=1, gd=4, zd=4, od=4)),
        ("m2_rta_d3_g4w4",   arm(2, 2, rta=1, dv=1, mra=1, gd=3, zd=3, od=3, gp=4, wp=4)),
        ("m2_hifi3",         arm(2, 2, mmfid=H3)),
        ("m2_ln_nofuse",     arm(2, 2, lnf=0)),
        ("m2_lnfast",        arm(2, 2, lnf=0, lnfast=True)),
        ("m4_pk2_xcp",       arm(4, 2, rta=1, dv=1, mra=1, xcp=1)),
        ("m4_xcp_gsplit1",   arm(4, 2, rta=1, dv=1, mra=1, xcp=1, gsplit=1)),
        ("m4_xcp_gsplit3",   arm(4, 2, rta=1, dv=1, mra=1, xcp=1, gsplit=3)),
        ("m4_xcp_gw",        arm(4, 2, rta=1, dv=1, mra=1, xcp=1, gw=True)),
        ("m4_xcp_noc1",      arm(4, 2, rta=1, dv=1, mra=1, xcp=1, noc=1)),
        ("m4_xcp_g4_w4",     arm(4, 2, rta=1, dv=1, mra=1, xcp=1, gp=4, wp=4)),
        ("m4_xcp_g8_w8",     arm(4, 2, rta=1, dv=1, mra=1, xcp=1, gp=8, wp=8)),
        ("m4_xcp_hifi3",     arm(4, 2, rta=1, dv=1, mra=1, xcp=1, mmfid=H3)),
        ("m4_xcp_gw_hifi3",  arm(4, 2, rta=1, dv=1, mra=1, xcp=1, gw=True, mmfid=H3)),
        ("m4_xcp_noc1_hifi3", arm(4, 2, rta=1, dv=1, mra=1, xcp=1, noc=1, mmfid=H3)),
    ]

    def run_arm(z, knobs, abl=0):
        for k, v in DEFS.items():
            setattr(TT, k, knobs.get(k, v))
        TT.T2_ABL = abl
        try:
            return TT.fused_tail_ln(xo, gamma, beta, w_nogb, g, z, ckc, grid,
                                    stream16=True, xcm=xcm, no_gb=True)
        finally:
            for k, v in DEFS.items():
                setattr(TT, k, v)

    with T.lever_scope(WH_NORMAL_LEVERS):
        TT.set_t2(True)
        TT.T2PK = True

        active = []
        ref_ht = None
        for name, knobs in ARMS:
            z = up(zh, ttnn.bfloat8_b)
            try:
                r = run_arm(z, knobs)
                if r is None:
                    emit({"parity": name, "declined": True, "t2pk_why": dict(TT.T2PK_WHY)})
                    continue
                ttnn.synchronize_device(dev)
                ht = ttnn.to_torch(z).float()
                finite = bool(torch.isfinite(ht).all())
                assert finite, f"non-finite output in {name}"
                err64 = (ht.double() - ref64).pow(2).mean().sqrt().item() / ref64.pow(2).mean().sqrt().item()
                upd_ref = ref64 - zh.to(torch.float64)
                upd_got = ht.double() - zh.to(torch.float64)
                upd_err64 = (upd_got - upd_ref).pow(2).mean().sqrt().item() / upd_ref.pow(2).mean().sqrt().item()
                if ref_ht is None:
                    ref_ht = ht
                emit({
                    "parity": name, "finite": finite,
                    "bit_equal_base": bool(torch.equal(ref_ht, ht)),
                    "max_abs_base": round(float((ref_ht - ht).abs().max()), 6),
                    "rel_rms_fp64": round(err64, 6),
                    "upd_rel_rms_fp64": round(upd_err64, 6),
                })
                active.append((name, knobs))
            except Exception as e:
                emit({"parity": name, "error": f"{type(e).__name__}: {e}"})
            finally:
                ttnn.deallocate(z)

        zt = up(zh, ttnn.bfloat8_b)
        times = {name: [] for name, _ in active}
        for rnd in range(A.rounds):
            order = active if rnd % 2 == 0 else list(reversed(active))
            for name, knobs in order:
                ms = timed(lambda k=knobs: run_arm(zt, k))
                times[name].append(ms)
            emit({"round": rnd, "ms": {k: v[-1] for k, v in times.items() if v}})

        meds = {name: round(statistics.median(v), 4) for name, v in times.items() if v}
        base_ms = meds.get("wh63_base")
        emit({"summary_ms": meds, "base_ms": base_ms,
              "delta_s_per_d_est": {k: round((v - base_ms) * 0.630, 4) for k, v in meds.items()} if base_ms else {}})

        # Part A: definitive pure IO and pure compute decomposition (warm=2, reps=10)
        IO_ABL = [
            ("io_x_only",    155 | 1024 | 2048 | 32),
            ("io_g_only",    155 | 512 | 2048 | 32),
            ("io_z_rd_only", 155 | 512 | 1024 | 32),
            ("io_z_wr_only", 155 | 256),
            ("io_gz_rd",     155 | 512 | 32),
            ("io_xgz_rd",    155 | 32),
            ("io_rw",        155),
        ]
        CMP_ABL = [
            ("c_zero",        288 | 155),
            ("c_retile_only", 288 | 1 | 2 | 8 | 16),
            ("c_ln_only",     288 | 2 | 8 | 16 | 128),
            ("c_mm_only",     288 | 1 | 8 | 16 | 128),
            ("c_epi_only",    288 | 1 | 2 | 16 | 128),
            ("c_no_sig",      288 | 16),
            ("c_no_epi",      288 | 8),
            ("c_no_mm",       288 | 2),
            ("c_no_ln",       288 | 1),
            ("c_no_retile",   288 | 128),
            ("c_full",        288),
        ]
        amap = dict(active)
        for tag in ("wh63_base", "m4_pk2_xcp"):
            if tag not in amap:
                continue
            kn = amap[tag]
            out = {}
            for aname, aval in IO_ABL + CMP_ABL:
                out[aname] = timed(lambda k=kn, av=aval: run_arm(zt, k, abl=av), warm=2, reps=10)
            emit({"iso": tag, "ms": out})

        # Pure IO R+W check on gw / noc variants to isolate pure DRAM BW impact
        rw_cmp = {}
        for tag in ("wh63_base", "m2_gw", "m2_noc1", "m2_noc2", "m2_noc3", "m4_pk2_xcp", "m4_xcp_gw", "m4_xcp_noc1"):
            if tag in amap:
                kn = amap[tag]
                rw_cmp[tag] = timed(lambda k=kn: run_arm(zt, k, abl=155), warm=2, reps=10)
        emit({"io_rw_cmp": rw_cmp})

        ttnn.deallocate(zt)
    emit({"all_done": True})
finally:
    T.cleanup()
