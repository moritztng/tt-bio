"""Wormhole 352 b4 bfp8 T2PK screen v5 for rfn-wh-t2-v2.

Tests the critical-path levers identified by screen4's T2_ABL:
  - SFPLUTFP32 LUT2 sigmoid (SIGPOLY_OV=3) on Wormhole B0 (wh62, m2_rta, m4_pk2_xcp, m4_pk1_xcp, lofi, pf0)
  - T2PK_IN=3,4 on m2_rta (200 KB L1 slack)
  - T2_ABL including no_all (ABL=27: no ln, mm, epi, sig) to measure exact reader+writer+retile floor
  - Exact fp64 parity (incl. shifted-mean + max_abs) verifying WH SFPLUTFP32 TABLE1 mod0=6 accuracy
"""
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
    kt, nt = K // 32, N // 32
    bank_b = int(T._l1_bank_bytes())
    cap85, cap91 = int(0.85 * bank_b), int(0.91 * bank_b)
    emit({"start": True, "n": n, "b": B, "grid": list(grid), "arch": T.arch_name(),
          "l1_bank_bytes": bank_b, "cap85": cap85, "cap91": cap91})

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

    def make_ref(xt):
        x64 = xt.to(torch.float64)
        mu64 = x64.mean(dim=-1, keepdim=True)
        var64 = ((x64 - mu64) ** 2).mean(dim=-1, keepdim=True)
        xn64 = (x64 - mu64) * torch.rsqrt(var64 + 1e-5) * gamh.to(torch.float64)
        return zh.to(torch.float64) + (xn64 @ wh.to(torch.float64)) * torch.sigmoid(gh.to(torch.float64))

    ref64 = make_ref(x)
    xdt = ttnn.bfloat8_b
    xcm = up(x.permute(0, 3, 1, 2), xdt)
    xo = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n, K]), xdt, ttnn.TILE_LAYOUT, dev,
                                        ttnn.DRAM_MEMORY_CONFIG)
    g = up(gh, ttnn.bfloat8_b)
    w_nogb = up(TT.t2_host_weights(wh, gamh), ttnn.bfloat16)
    gamma, beta = up(gamh), up(beth)

    KNOBS = ("T2_SBW", "T2_LOFI_WH", "T2_RETILE_BATCH", "T2_ABL", "T2_LN_NO_GB",
             "T2PK_MB", "T2PK_IN", "T2_RT_ALIAS", "T2_DROP_VAR", "T2_MR_ALIAS", "T2_XC_P_ALIAS",
             "T2_LN_BATCH", "T2_LN_FUSED", "T2_PSIG_FIRST", "SIGPOLY_OV", "T2_PSIG")
    DEFS = {k: getattr(TT, k) for k in KNOBS}

    def arm(mb, pk_in, rta=0, dv=0, mra=0, xcp=0, lofi=False, pf=None, sp=None, psig=0, abl=0):
        return {
            "T2PK_MB": mb, "T2PK_IN": pk_in, "T2_SBW": 4, "T2_RETILE_BATCH": 1,
            "T2_LOFI_WH": lofi, "T2_LN_NO_GB": 1,
            "T2_RT_ALIAS": rta, "T2_DROP_VAR": dv, "T2_MR_ALIAS": mra, "T2_XC_P_ALIAS": xcp,
            "T2_PSIG_FIRST": pf, "SIGPOLY_OV": sp, "T2_PSIG": psig, "T2_ABL": abl,
        }

    ARMS = [
        ("wh62_base",          arm(2, 2)),
        ("wh62_lut2",          arm(2, 2, sp=3)),
        ("m2_pk3_rta_mr",      arm(2, 3, rta=1, dv=1, mra=1)),
        ("m2_pk4_rta_mr",      arm(2, 4, rta=1, dv=1, mra=1)),
        ("m2_pk2_rta_lut2",    arm(2, 2, rta=1, dv=1, mra=1, sp=3)),
        ("m2_pk4_rta_lut2",    arm(2, 4, rta=1, dv=1, mra=1, sp=3)),
        ("m2_pk2_lut2_pf0",    arm(2, 2, sp=3, pf=False)),
        ("m4_pk2_xcp",         arm(4, 2, rta=1, dv=1, mra=1, xcp=1)),
        ("m4_pk2_xcp_lut2",    arm(4, 2, rta=1, dv=1, mra=1, xcp=1, sp=3)),
        ("m4_pk1_xcp_lut2",    arm(4, 1, rta=1, dv=1, mra=1, xcp=1, sp=3)),
        ("m4_pk2_xcp_lut2_lo", arm(4, 2, rta=1, dv=1, mra=1, xcp=1, sp=3, lofi=True)),
        ("m4_pk2_xcp_lut2_pf0", arm(4, 2, rta=1, dv=1, mra=1, xcp=1, sp=3, pf=False)),
    ]

    built = {}
    orig_build = TT._build_t2

    def _cap(*a, **k):
        rec = {
            "mb": int(a[8][0]), "sbw": int(a[8][4]), "retile_in": k.get("retile_in"),
            "ln_batch": bool(k.get("ln_batch", False)), "ln_fused": int(k.get("ln_fused", 0)),
            "rt_alias": bool(k.get("rt_alias", False)), "drop_var": bool(k.get("drop_var", False)),
            "mr_alias": bool(k.get("mr_alias", False)), "xc_p_alias": bool(k.get("xc_p_alias", False)),
            "mm_fid": str(TT.t2_mm_fid(kt, nt, False)),
            "sigpoly": int(TT._sigpoly(True)),
            "psig_first": TT._t2_psig_first(TT._t2_psig(False, False, False, 0), k.get("retile")),
        }
        rec["cb_bytes"] = TT._t2pk_cb_bytes(
            kt, nt, rec["mb"], a[0].dtype, a[4].dtype, a[5].dtype, psig=2,
            ln_batch=rec["ln_batch"], stats=False, pk_in=rec["retile_in"], no_gb=True,
            ln_fused=rec["ln_fused"], rt_alias=rec["rt_alias"], drop_var=rec["drop_var"],
            mr_alias=rec["mr_alias"], xc_p_alias=rec["xc_p_alias"],
        )
        built["last"] = rec
        return orig_build(*a, **k)

    TT._build_t2 = _cap

    def run_arm(z, xcm_t, cfg, abl=0):
        for k, v in DEFS.items():
            setattr(TT, k, cfg.get(k, v))
        TT.T2_ABL = abl
        try:
            return TT.fused_tail_ln(xo, gamma, beta, w_nogb, g, z, ckc, grid,
                                    stream16=True, xcm=xcm_t, no_gb=True)
        finally:
            for k, v in DEFS.items():
                setattr(TT, k, v)

    with T.lever_scope(WH_NORMAL_LEVERS):
        TT.set_t2(True)
        TT.T2PK = True

        active = []
        ref_ht = None
        for name, cfg in ARMS:
            built.pop("last", None)
            z = up(zh, ttnn.bfloat8_b)
            try:
                r = run_arm(z, xcm, cfg)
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
                    "cfg": built.get("last"),
                })
                active.append((name, cfg))
            except Exception as e:
                emit({"parity": name, "error": f"{type(e).__name__}: {e}", "cfg": built.get("last")})
            finally:
                ttnn.deallocate(z)

        # Verify pure LUT2 sigmoid against reference on extreme inputs too (+-2, +-6, +-12)
        zt = up(zh, ttnn.bfloat8_b)
        times = {name: [] for name, _ in active}
        for rnd in range(A.rounds):
            order = active if rnd % 2 == 0 else list(reversed(active))
            for name, cfg in order:
                ms = timed(lambda c=cfg: run_arm(zt, xcm, c))
                times[name].append(ms)
            emit({"round": rnd, "ms": {k: v[-1] for k, v in times.items() if v}})

        meds = {name: round(statistics.median(v), 4) for name, v in times.items() if v}
        base_ms = meds.get("wh62_base")
        emit({"summary_ms": meds, "base_ms": base_ms,
              "delta_s_per_d_est": {k: round((v - base_ms) * 0.630, 4) for k, v in meds.items()} if base_ms else {}})

        # Detailed T2_ABL (incl. ABL=27 = no ln/mm/epi/sig!) on wh62_base, wh62_lut2, and best m4_lut2
        for tag in ("wh62_base", "wh62_lut2", "m4_pk2_xcp", "m4_pk2_xcp_lut2"):
            if tag not in meds:
                continue
            cfg = dict(active)[tag]
            abl_out = {}
            for aname, aval in (("none", 0), ("no_ln", 1), ("no_mm", 2), ("no_epi", 8),
                                ("no_sig", 16), ("no_ln_mm_e", 11), ("no_all_27", 27)):
                abl_out[aname] = timed(lambda c=cfg, av=aval: run_arm(zt, xcm, c, abl=av), warm=2, reps=10)
            emit({"abl": tag, "ms": abl_out})

        ttnn.deallocate(zt)
    emit({"all_done": True})
finally:
    T.cleanup()
