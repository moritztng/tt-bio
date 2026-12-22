"""Wormhole 352 b4 bfp8 T2PK post-LUT2 Stage 1c screen: HiFi3 MM, LN fidelities, batched LN_ONEPASS, PSIG=0, pacing."""
import argparse
import contextlib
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
    x_shift = (torch.randn(B, n, n, K, generator=gen) * 1.0 + 10.0).to(torch.bfloat16)
    zh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
    gh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
    wh = (torch.randn(K, N, generator=gen) / (K ** 0.5)).to(torch.bfloat16)
    gamh = (1.1 + 0.35 * torch.randn(1, K, generator=gen)).clamp(0.31, 2.14).to(torch.bfloat16)
    beth = torch.zeros(1, K, dtype=torch.bfloat16)

    def make_ref(xt):
        x64 = xt.to(torch.float64)
        mu64 = x64.mean(dim=-1, keepdim=True)
        var64 = ((x64 - mu64) ** 2).mean(dim=-1, keepdim=True)
        xn64 = (x64 - mu64) * torch.rsqrt(var64 + 1e-5) * gamh.to(torch.float64)
        return zh.to(torch.float64) + (xn64 @ wh.to(torch.float64)) * torch.sigmoid(gh.to(torch.float64))

    ref64 = make_ref(x)
    ref64_shift = make_ref(x_shift)

    xdt = ttnn.bfloat8_b
    xcm = up(x.permute(0, 3, 1, 2).contiguous(), xdt)
    xcm_shift = up(x_shift.permute(0, 3, 1, 2).contiguous(), xdt)
    xo = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n, K]), xdt, ttnn.TILE_LAYOUT, dev,
                                        ttnn.DRAM_MEMORY_CONFIG)
    g = up(gh, ttnn.bfloat8_b)
    w_nogb = up(TT.t2_host_weights(wh, gamh), ttnn.bfloat16)
    gamma, beta = up(gamh), up(beth)

    KNOBS = ("T2_SBW", "T2_RETILE_BATCH", "T2_ABL", "T2_LN_NO_GB", "T2_ZW", "T2_GW",
             "T2PK_MB", "T2PK_IN", "T2_RT_ALIAS", "T2_DROP_VAR", "T2_MR_ALIAS", "T2_XC_P_ALIAS",
             "T2_LN_BATCH", "T2_LN_FUSED", "T2_LN_FAST", "T2_PSIG_FIRST", "T2_PSIG",
             "T2_G_SPLIT", "T2_CB_G_DEPTH", "T2_CB_Z_DEPTH", "T2_CB_OUT_DEPTH",
             "T2_PK_NOC", "T2_PK_MM_FID", "T2_XPACE", "T2_GPACE", "T2_WPACE",
             "T2_LN_ONEPASS", "T2_LN_RFID", "T2_LN_QFID", "T2_LN_CFID")
    DEFS = {k: getattr(TT, k) for k in KNOBS}

    H3 = ttnn.MathFidelity.HiFi3
    LO = ttnn.MathFidelity.LoFi

    def arm(mb=2, pk_in=2, rta=0, dv=0, mra=0, xcp=0, gsplit=0,
            gd=2, zd=2, od=2, noc=0, mmfid=None, gp=None, wp=None,
            op=0, rfid=None, qfid=None, cfid=None, psig_off=False):
        return {
            "T2PK_MB": mb, "T2PK_IN": pk_in, "T2_SBW": 4, "T2_RETILE_BATCH": 1,
            "T2_LN_NO_GB": 1, "T2_RT_ALIAS": rta, "T2_DROP_VAR": dv, "T2_MR_ALIAS": mra,
            "T2_XC_P_ALIAS": xcp, "T2_G_SPLIT": gsplit,
            "T2_CB_G_DEPTH": gd, "T2_CB_Z_DEPTH": zd, "T2_CB_OUT_DEPTH": od,
            "T2_PK_NOC": noc, "T2_PK_MM_FID": mmfid, "T2_GPACE": gp, "T2_WPACE": wp,
            "T2_LN_ONEPASS": op, "T2_LN_RFID": rfid, "T2_LN_QFID": qfid, "T2_LN_CFID": cfid,
            "_psig_off": psig_off,
        }

    ARMS = [
        ("wh63_base",               arm(2, 2)),
        ("m2_hifi3",                arm(2, 2, mmfid=H3)),
        ("m2_hifi3_g4w4",           arm(2, 2, mmfid=H3, gp=4, wp=4)),
        ("m2_hifi3_rta_g4w4",       arm(2, 2, rta=1, dv=1, mra=1, mmfid=H3, gp=4, wp=4)),
        ("m2_hifi3_psig0",          arm(2, 2, mmfid=H3, psig_off=True)),
        ("m2_hifi3_psig0_g4w4",     arm(2, 2, mmfid=H3, gp=4, wp=4, psig_off=True)),
        ("m2_ln_lofi",              arm(2, 2, rfid=LO, qfid=LO, cfid=LO)),
        ("m2_hifi3_ln_lofi",        arm(2, 2, mmfid=H3, rfid=LO, qfid=LO, cfid=LO)),
        ("m2_hifi3_ln_rlo_qh3",     arm(2, 2, mmfid=H3, rfid=LO, qfid=H3, cfid=H3)),
        ("m2_hifi3_ln_rlo_qh3_g4",  arm(2, 2, mmfid=H3, rfid=LO, qfid=H3, cfid=H3, gp=4, wp=4)),
        ("m2_onepass",              arm(2, 2, op=1)),
        ("m2_op_hifi3",             arm(2, 2, op=1, mmfid=H3)),
        ("m2_op_hifi3_g4w4",        arm(2, 2, op=1, mmfid=H3, gp=4, wp=4)),
        ("m2_op_hifi3_lnlofi",      arm(2, 2, op=1, mmfid=H3, rfid=LO, qfid=LO, cfid=LO)),
        ("m2_op_hifi3_lnlofi_g4",   arm(2, 2, op=1, mmfid=H3, rfid=LO, qfid=LO, cfid=LO, gp=4, wp=4)),
        ("m2_op_hifi3_lnlofi_p0",   arm(2, 2, op=1, mmfid=H3, rfid=LO, qfid=LO, cfid=LO, psig_off=True)),
        ("m2_op_hifi3_lnlofi_p0g4", arm(2, 2, op=1, mmfid=H3, rfid=LO, qfid=LO, cfid=LO, gp=4, wp=4, psig_off=True)),
        ("m2_op_hifi3_lnlofi_gs3",  arm(2, 2, op=1, mmfid=H3, rfid=LO, qfid=LO, cfid=LO, gsplit=3)),
        ("m2_op_hifi3_lnlofi_d3",   arm(2, 2, rta=1, dv=1, gd=3, zd=3, od=3, op=1, mmfid=H3, rfid=LO, qfid=LO, cfid=LO)),
        ("m2_op_hifi3_lnlofi_n1",   arm(2, 2, op=1, mmfid=H3, rfid=LO, qfid=LO, cfid=LO, noc=1)),
        ("m4_xcp_hifi3_g4w4",       arm(4, 2, rta=1, dv=1, mra=1, xcp=1, mmfid=H3, gp=4, wp=4)),
        ("m4_xcp_op_hifi3_g4w4",    arm(4, 2, rta=1, dv=1, xcp=1, op=1, mmfid=H3, gp=4, wp=4)),
        ("m4_xcp_op_hifi3_lnlofi",  arm(4, 2, rta=1, dv=1, xcp=1, op=1, mmfid=H3, rfid=LO, qfid=LO, cfid=LO)),
        ("m4_xcp_op_hifi3_ll_g4",   arm(4, 2, rta=1, dv=1, xcp=1, op=1, mmfid=H3, rfid=LO, qfid=LO, cfid=LO, gp=4, wp=4)),
        ("m4_xcp_op_hifi3_ll_p0",   arm(4, 2, rta=1, dv=1, xcp=1, op=1, mmfid=H3, rfid=LO, qfid=LO, cfid=LO, psig_off=True)),
        ("m4_xcp_op_hifi3_ll_p0g4", arm(4, 2, rta=1, dv=1, xcp=1, op=1, mmfid=H3, rfid=LO, qfid=LO, cfid=LO, gp=4, wp=4, psig_off=True)),
    ]

    LEVS_BASE = WH_NORMAL_LEVERS
    LEVS_P0 = WH_NORMAL_LEVERS - {"trimul_t2_psig"}

    def run_arm(z, knobs, abl=0, x_in=None):
        for k, v in DEFS.items():
            setattr(TT, k, knobs.get(k, v))
        TT.T2_ABL = abl
        cm = T.lever_scope(LEVS_P0) if knobs.get("_psig_off") else contextlib.nullcontext()
        try:
            with cm:
                return TT.fused_tail_ln(xo, gamma, beta, w_nogb, g, z, ckc, grid,
                                        stream16=True, xcm=(xcm if x_in is None else x_in), no_gb=True)
        finally:
            for k, v in DEFS.items():
                setattr(TT, k, v)

    with T.lever_scope(LEVS_BASE):
        TT.set_t2(True)
        TT.T2PK = True

        active = []
        ref_ht = None
        for name, knobs in ARMS:
            z = up(zh, ttnn.bfloat8_b)
            z_sh = up(zh, ttnn.bfloat8_b)
            try:
                r = run_arm(z, knobs)
                if r is None:
                    emit({"parity": name, "declined": True, "t2pk_why": dict(TT.T2PK_WHY)})
                    continue
                r_sh = run_arm(z_sh, knobs, x_in=xcm_shift)
                ttnn.synchronize_device(dev)
                ht = ttnn.to_torch(z).float()
                ht_sh = ttnn.to_torch(z_sh).float()
                finite = bool(torch.isfinite(ht).all() and torch.isfinite(ht_sh).all())
                assert finite, f"non-finite output in {name}"
                err64 = (ht.double() - ref64).pow(2).mean().sqrt().item() / ref64.pow(2).mean().sqrt().item()
                upd_ref = ref64 - zh.to(torch.float64)
                upd_got = ht.double() - zh.to(torch.float64)
                upd_err64 = (upd_got - upd_ref).pow(2).mean().sqrt().item() / upd_ref.pow(2).mean().sqrt().item()
                err64_sh = (ht_sh.double() - ref64_shift).pow(2).mean().sqrt().item() / ref64_shift.pow(2).mean().sqrt().item()
                upd_ref_sh = ref64_shift - zh.to(torch.float64)
                upd_got_sh = ht_sh.double() - zh.to(torch.float64)
                upd_err64_sh = (upd_got_sh - upd_ref_sh).pow(2).mean().sqrt().item() / upd_ref_sh.pow(2).mean().sqrt().item()
                if ref_ht is None:
                    ref_ht = ht
                emit({
                    "parity": name, "finite": finite,
                    "bit_equal_base": bool(torch.equal(ref_ht, ht)),
                    "rel_rms_fp64": round(err64, 6),
                    "upd_rel_rms_fp64": round(upd_err64, 6),
                    "shift_rel_rms_fp64": round(err64_sh, 6),
                    "shift_upd_rel_rms_fp64": round(upd_err64_sh, 6),
                })
                active.append((name, knobs))
            except Exception as e:
                emit({"parity": name, "error": f"{type(e).__name__}: {e}"})
            finally:
                ttnn.deallocate(z)
                ttnn.deallocate(z_sh)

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

        CMP_ABL = [
            ("c_zero",        288 | 155),
            ("c_retile_only", 288 | 1 | 2 | 8 | 16),
            ("c_ln_only",     288 | 2 | 8 | 16 | 128),
            ("c_mm_only",     288 | 1 | 8 | 16 | 128),
            ("c_epi_only",    288 | 1 | 2 | 16 | 128),
            ("c_full",        288),
            ("io_rw",         155),
        ]
        amap = dict(active)
        for tag in ("wh63_base", "m2_hifi3", "m2_op_hifi3_lnlofi", "m4_xcp_op_hifi3_lnlofi"):
            if tag not in amap:
                continue
            kn = amap[tag]
            out = {}
            for aname, aval in CMP_ABL:
                out[aname] = timed(lambda k=kn, av=aval: run_arm(zt, k, abl=av), warm=2, reps=10)
            emit({"iso": tag, "ms": out})

        ttnn.deallocate(zt)
    emit({"all_done": True})
finally:
    T.cleanup()
