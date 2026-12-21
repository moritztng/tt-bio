"""Stage 2 Wormhole micro-screen for T1OR v2 (`trimul_t1_or`) at 352 b4 bfp8 (padded 336 mask).

Compares standalone `base` (`outer_residual(stats_eps=1e-5)` + `fused_in_ln(stats=stats)`) interleaved at
start/mid/end against opt-in `rb=1/2/4` x `xc_bfp8` x `ln_mb` x `pj_dbl` x `pair4` x `fgd` x `wr_mode` x
`zo_op` x `fast_copy` x `no_pre` x `pfid/qfid` arms, with in-loop AICLK sampling via clocksample and
float64 parity checks on both zero_mean and nonzero_mean cases.

Usage:
  TT_VISIBLE_DEVICES=<chip> timeout 900 python perf/rfd4/wh_t1_or_v2/screen_wh_t1_or_v2.py --out out.json
"""
import argparse
import json
import statistics
import sys
import time
import traceback
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--valid", type=int, default=336)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--reps", type=int, default=12)
ap.add_argument("--warmup", type=int, default=3)
ap.add_argument("--out", required=True)
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch
import ttnn
from tt_bio import mm_generic as MG, outer_residual as OR, tenstorrent as T, trimul_tail as TT
from tt_bio.rfd4.trunk import compute_kernel_config
import clocksample

dev = T.get_device()
ckc_base = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
ckc_lo = (ttnn.MathFidelity.LoFi,) + ckc_base[1:]
grid = tuple(T.COMPUTE_GRID_MAIN)
B, S, C, H = A.batch, A.n, 384, 256
EPS = 1e-5
SD_PER_MS = 21.0 * 0.015  # 0.315 s/d per ms/call at 336 b4

# (name, kind, cfg)
# cfg keys: rb, xc, mb, pj, p4, fgd, wp, wr, zo, pf, qf, np, eps, fc
def _c(rb=2, xc=1, mb=1, pj=0, p4=True, fgd=2, wp=True, wr=0, zo=0, pf=0, qf=0, np=0, eps=1, fc=1):
    return dict(rb=rb, xc=xc, mb=mb, pj=pj, p4=p4, fgd=fgd, wp=wp, wr=wr, zo=zo, pf=pf, qf=qf, np=np, eps=eps, fc=fc)

ARMS = [
    ("base_start",             "base", {}),
    ("v1_rb1_xc0_fc0",         "or", _c(rb=1, xc=0, mb=1, pj=0, p4=True,  fgd=2, wp=True,  wr=0, zo=0, pf=0, qf=0, np=0, eps=0, fc=0)),
    ("r1_xc1_pj1_fc1",         "or", _c(rb=1, xc=1, mb=1, pj=1, p4=True,  fgd=2, wp=True,  wr=0, zo=0, pf=0, qf=0, np=0, eps=1, fc=1)),
    ("r2_xc1_mb1_pj0_p4_fc1",  "or", _c(rb=2, xc=1, mb=1, pj=0, p4=True,  fgd=2, wp=True,  wr=0, zo=0, pf=0, qf=0, np=0, eps=1, fc=1)),
    ("r2_xc1_mb1_pj0_p4_fc0",  "or", _c(rb=2, xc=1, mb=1, pj=0, p4=True,  fgd=2, wp=True,  wr=0, zo=0, pf=0, qf=0, np=0, eps=1, fc=0)),
    ("r2_xc1_mb1_pj0_p4_wr1",  "or", _c(rb=2, xc=1, mb=1, pj=0, p4=True,  fgd=2, wp=True,  wr=1, zo=0, pf=0, qf=0, np=0, eps=1, fc=1)),
    ("r2_xc1_mb1_pj0_p4_wr2",  "or", _c(rb=2, xc=1, mb=1, pj=0, p4=True,  fgd=2, wp=True,  wr=2, zo=0, pf=0, qf=0, np=0, eps=1, fc=1)),
    ("r2_xc1_mb1_pj0_p4_zo1",  "or", _c(rb=2, xc=1, mb=1, pj=0, p4=True,  fgd=2, wp=True,  wr=2, zo=1, pf=0, qf=0, np=0, eps=1, fc=1)),
    ("r2_xc1_mb1_pj1_p4_fg1",  "or", _c(rb=2, xc=1, mb=1, pj=1, p4=True,  fgd=1, wp=True,  wr=0, zo=0, pf=0, qf=0, np=0, eps=1, fc=1)),
    ("r2_xc1_mb1_pj1_np_fg2",  "or", _c(rb=2, xc=1, mb=1, pj=1, p4=False, fgd=2, wp=True,  wr=0, zo=0, pf=0, qf=0, np=0, eps=1, fc=1)),
    ("base_mid",               "base", {}),
    ("r2_xc1_mb2_pj0_p4_fg1",  "or", _c(rb=2, xc=1, mb=2, pj=0, p4=True,  fgd=1, wp=True,  wr=0, zo=0, pf=0, qf=0, np=0, eps=1, fc=1)),
    ("r2_xc1_mb2_pj0_np_fg2",  "or", _c(rb=2, xc=1, mb=2, pj=0, p4=False, fgd=2, wp=True,  wr=0, zo=0, pf=0, qf=0, np=0, eps=1, fc=1)),
    ("r2_xc0_mb1_pj0_np_fg1",  "or", _c(rb=2, xc=0, mb=1, pj=0, p4=False, fgd=1, wp=True,  wr=0, zo=0, pf=0, qf=0, np=0, eps=1, fc=1)),
    ("r2_xc1_mb1_pj0_p4_np1",  "or", _c(rb=2, xc=1, mb=1, pj=0, p4=True,  fgd=2, wp=True,  wr=0, zo=0, pf=0, qf=0, np=1, eps=1, fc=1)),
    ("r4_xc1_mb4_pj1_nw_fg2",  "or", _c(rb=4, xc=1, mb=4, pj=1, p4=False, fgd=2, wp=False, wr=0, zo=0, pf=0, qf=0, np=0, eps=1, fc=1)),
    ("r2_xc1_mb1_pj0_p4_hifi", "or", _c(rb=2, xc=1, mb=1, pj=0, p4=True,  fgd=2, wp=True,  wr=0, zo=0, pf=4, qf=4, np=0, eps=1, fc=1)),
    ("r2_xc1_mb1_pj0_p4_wr1z", "or", _c(rb=2, xc=1, mb=1, pj=0, p4=True,  fgd=2, wp=True,  wr=1, zo=1, pf=0, qf=0, np=0, eps=1, fc=1)),
    ("base_end",               "base", {}),
]

WH_LEVERS = frozenset({
    "pair_bf16z", "pair_bfp8z", "pair_batch", "trimul_t1", "trimul_t1w8",
    "trimul_t1b8", "trimul_t1b8_near", "trimul_t1g8", "trimul_t1_fgate",
    "trimul_t1_fgmask", "trimul_t1_psig", "trimul_sig6", "trimul_ln_fused",
    "trimul_t1_lofi", "t1_ln_nogb", "trimul_t1_xn8", "trimul_t1_wpair",
    "trimul_t1_gwrp4", "trimul_t1split", "trimul_t1_stats",
})


def up(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


def rel_rms(a, ref64):
    d = a.to(torch.float64) - ref64
    return round(float(torch.sqrt((d * d).mean()) / torch.sqrt((ref64 * ref64).mean()).clamp(min=1e-12)), 6)


def reset_knobs():
    TT.T1_OR_RB = 0
    TT.T1_OR_PJ_DBL = -1
    TT.T1_OR_XC_BFP8 = 0
    TT.T1_OR_WR_MODE = 0
    TT.T1_OR_ZO_OP = 0
    TT.T1_OR_PFID = 0
    TT.T1_OR_QFID = 0
    TT.T1_OR_NO_PRE = 0
    TT.T1_OR_LN_MB = 0
    TT.T1_OR_DROP_EPS = 0
    TT.T1_OR_FAST_COPY = 0
    TT.T1_FGD = 2
    TT.T1_PAIR4 = 0


def apply_cfg(cfg):
    reset_knobs()
    TT.T1_OR_RB = cfg["rb"]
    TT.T1_OR_XC_BFP8 = cfg["xc"]
    TT.T1_OR_LN_MB = cfg["mb"]
    TT.T1_OR_PJ_DBL = cfg["pj"]
    TT.T1_OR_WR_MODE = cfg["wr"]
    TT.T1_OR_ZO_OP = cfg["zo"]
    TT.T1_OR_PFID = cfg["pf"]
    TT.T1_OR_QFID = cfg["qf"]
    TT.T1_OR_NO_PRE = cfg["np"]
    TT.T1_OR_DROP_EPS = cfg["eps"]
    TT.T1_OR_FAST_COPY = cfg["fc"]
    TT.T1_FGD = cfg["fgd"]


def timed(fn, warmup=A.warmup, reps=A.reps):
    for _ in range(warmup):
        outs = fn()
        ttnn.synchronize_device(dev)
        for t in outs:
            ttnn.deallocate(t)
    ms = []
    with clocksample.during(period=0.2) as clk:
        for _ in range(reps):
            t0 = time.perf_counter()
            outs = fn()
            ttnn.synchronize_device(dev)
            ms.append((time.perf_counter() - t0) * 1e3)
            for t in outs:
                ttnn.deallocate(t)
    return round(statistics.median(ms), 4), [round(x, 4) for x in ms], clk.summary()


def main():
    gen = torch.Generator().manual_seed(1234)
    g_in = (torch.randn(C, 2 * H, generator=gen) * (C ** -0.5)).to(torch.bfloat16)
    p_in = (torch.randn(C, 2 * H, generator=gen) * (C ** -0.5)).to(torch.bfloat16)
    g_out = (torch.randn(C, C, generator=gen) * (C ** -0.5)).to(torch.bfloat16)
    gamma = (1.0 + 0.25 * torch.randn(C, generator=gen)).to(torch.bfloat16)
    ln_b = torch.zeros(C, dtype=torch.bfloat16)

    wpT, wgT, wgo = TT.t1_host_weights(g_in, p_in, g_out, ln_w=gamma)
    d_wp = up(wpT, ttnn.bfloat8_b)
    d_wg = up(wgT, ttnn.bfloat8_b)
    d_wgo = up(wgo, ttnn.bfloat8_b)
    d_lnw = up(gamma.view(1, 1, 1, C))
    d_lnb = up(ln_b.view(1, 1, 1, C))

    valid = torch.ones(B, S, S, dtype=torch.bfloat16)
    valid[:, A.valid:, :] = 0
    valid[:, :, A.valid:] = 0
    d_mask = up(valid, ttnn.bfloat16)

    cases = {}
    for case, shift in (("zero_mean", 0.0), ("nonzero_mean", 3.5)):
        z_t = (shift + 0.5 * torch.randn(B, S, S, C, generator=gen)).to(torch.bfloat16)
        pi_t = (0.3 * torch.randn(B, S, C, generator=gen)).to(torch.bfloat16)
        pj_t = (0.3 * torch.randn(B, S, C, generator=gen)).to(torch.bfloat16)
        z_or = z_t.double() + pj_t.double().unsqueeze(2) * pi_t.double().unsqueeze(1)
        mu = z_or.mean(dim=-1, keepdim=True)
        xc = z_or - mu
        xn_g = (xc * torch.rsqrt(xc.pow(2).mean(dim=-1, keepdim=True) + EPS)) * gamma.double().view(1, 1, 1, C)
        ab = (xn_g @ p_in.double()) * torch.sigmoid(xn_g @ g_in.double())
        cases[case] = dict(
            d_z=up(z_t, ttnn.bfloat8_b),
            d_pi=up(pi_t, ttnn.bfloat16),
            d_pj=up(pj_t, ttnn.bfloat16),
            z_orig=z_t.float(),
            z_or_ref=z_or,
            a_ref=(ab[..., :H] * valid.double().unsqueeze(-1)).permute(0, 3, 1, 2),
            b_ref=ab[..., H:].permute(0, 3, 1, 2),
            go_ref=xn_g @ g_out.double(),
        )
    zm = cases["zero_mean"]
    z_orig_dev = ttnn.to_torch(zm["d_z"]).float().clone()

    def run_base_case(cs):
        zo, _, st = OR.outer_residual(cs["d_z"], cs["d_pi"], cs["d_pj"], stats_eps=EPS)
        oo = TT.fused_in_ln(
            zo, d_lnw, d_lnb, d_wp, d_wg, d_wgo, ckc_lo, grid,
            mask=d_mask, eps=EPS, b8=True, g8=True, fg=True, sp=True, stats=st,
            mask01=True, b8_near=True, no_gb=1, xn8=True, wpair=True, gwrp4=True,
        )
        return list(oo) + [zo, st]

    def run_or_case(cs, cfg):
        return TT.fused_in_ln_or(
            cs["d_z"], d_lnw, d_lnb, d_wp, d_wg, d_wgo, ckc_lo, grid, cs["d_pi"], cs["d_pj"],
            mask=d_mask, eps=EPS, b8=True, g8=True, fg=True, sp=True,
            mask01=True, b8_near=True, no_gb=1, xn8=True, wpair=cfg["wp"], gwrp4=cfg["p4"],
        )

    out_rows = []
    parity_seen = set()
    with T.levers(WH_LEVERS):
        for name, kind, cfg in ARMS:
            row = {"name": name, "kind": kind, "cfg": cfg}
            try:
                if kind == "base":
                    reset_knobs()
                    med, all_ms, clk = timed(lambda: run_base_case(zm))
                    row.update(ms=med, all_ms=all_ms, aiclk=clk, ok=True)
                    if name == "base_start":
                        par = {}
                        for cname, cs in cases.items():
                            oo = run_base_case(cs)
                            ttnn.synchronize_device(dev)
                            a_h, b_h, g_h, z_h = (ttnn.to_torch(oo[i]).float() for i in (0, 1, 2, 3))
                            for t in oo:
                                ttnn.deallocate(t)
                            par[cname] = {
                                "z_out": rel_rms(z_h, cs["z_or_ref"]),
                                "a": rel_rms(a_h, cs["a_ref"]),
                                "b": rel_rms(b_h, cs["b_ref"]),
                                "g_out": rel_rms(g_h, cs["go_ref"]),
                            }
                        row["parity"] = par
                else:
                    apply_cfg(cfg)
                    TT.T1_OR_STATS[:] = [0, 0]
                    # Check exact CB bytes for this config before timing
                    eff_cfg = TT._t1_or_select_cfg(
                        (12, 16, 12), "gather", nb=8, w8=True, split=True, b8=True, il=8, fg=True,
                        dbl_out=False, fgd=cfg["fgd"], zpre=2, no_gb=1, xn8=True, b8b=False,
                        wpair=2 if cfg["wp"] else 0, g8=True, x8=True, pair4=cfg["p4"],
                        l1_gate=0.85 * T._l1_bank_bytes(),
                    )
                    row["eff_cfg"] = list(eff_cfg) if eff_cfg is not None else None
                    if eff_cfg is None:
                        row.update(ok=False, error="l1_declined")
                        out_rows.append(row)
                        print(json.dumps(row), flush=True)
                        continue
                    row["cb_bytes"] = TT.t1_cb_bytes(
                        12, 16, 12, "gather", nb=8, il=8, w8=True, split=True, b8=True, fg=True,
                        plan=(1, 8), dbl_out=False, fgd=cfg["fgd"], zpre=2, no_gb=1, t1_lnf=0,
                        xn8=True, wpair=2 if cfg["wp"] else 0, g8=True, x8=True, pair4=cfg["p4"],
                        t1_or=True, t1_or_rb=eff_cfg[0], t1_or_pj_dbl=eff_cfg[1],
                        t1_or_xc_bfp8=eff_cfg[2], t1_or_ln_mb=cfg["mb"], t1_or_drop_eps=cfg["eps"],
                    )
                    med, all_ms, clk = timed(lambda c=cfg: run_or_case(zm, c))
                    served, declined = list(TT.T1_OR_STATS)
                    assert served >= 1 and declined == 0, f"{name}: T1_OR_STATS={[served, declined]}"
                    z_after = ttnn.to_torch(zm["d_z"]).float()
                    mutated = bool((z_after - z_orig_dev).abs().max().item() > 0.0)
                    assert not mutated, f"{name}: input z mutated!"
                    row.update(ms=med, all_ms=all_ms, aiclk=clk, t1_or_stats=[served, declined],
                               input_mutated=mutated, ok=True)
                    # Parity on every distinct arithmetic signature (plus always zero_mean check)
                    akey = (eff_cfg[0], eff_cfg[2], cfg["mb"], cfg["pf"], cfg["qf"], cfg["wp"], cfg["p4"])
                    p_cases = ("zero_mean", "nonzero_mean") if akey not in parity_seen else ("zero_mean",)
                    parity_seen.add(akey)
                    par = {}
                    for cname in p_cases:
                        cs = cases[cname]
                        oo = run_or_case(cs, cfg)
                        assert oo is not None
                        ttnn.synchronize_device(dev)
                        a_h, b_h, g_h, z_h = (ttnn.to_torch(oo[i]).float() for i in range(4))
                        for t in oo:
                            ttnn.deallocate(t)
                        par[cname] = {
                            "z_out": rel_rms(z_h, cs["z_or_ref"]),
                            "a": rel_rms(a_h, cs["a_ref"]),
                            "b": rel_rms(b_h, cs["b_ref"]),
                            "g_out": rel_rms(g_h, cs["go_ref"]),
                        }
                        for k, v in par[cname].items():
                            assert v < 0.15, f"{name} {cname} {k}={v}"
                    row["parity"] = par
            except Exception as e:
                row.update(ok=False, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-400:])
            out_rows.append(row)
            print(f"{name:24s} ok={row.get('ok')} ms={row.get('ms')} cfg={row.get('eff_cfg')} "
                  f"cb={row.get('cb_bytes')} aiclk={row.get('aiclk', {}).get('median')}", flush=True)

    reset_knobs()
    base_ms = [r["ms"] for r in out_rows if r["kind"] == "base" and r.get("ok")]
    base_mean = statistics.mean(base_ms) if base_ms else None
    for r in out_rows:
        if r["kind"] == "or" and r.get("ok") and base_mean is not None:
            r["delta_ms"] = round(base_mean - r["ms"], 4)
            r["est_sd"] = round((base_mean - r["ms"]) * SD_PER_MS, 4)

    summary = {
        "shape": [B, S, S, C],
        "valid": A.valid,
        "base_mean_ms": round(base_mean, 4) if base_mean is not None else None,
        "base_arms_ms": {r["name"]: r["ms"] for r in out_rows if r["kind"] == "base" and r.get("ok")},
        "rows": out_rows,
    }
    Path(A.out).parent.mkdir(parents=True, exist_ok=True)
    Path(A.out).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== SUMMARY (base_mean={summary['base_mean_ms']} ms) ===", flush=True)
    ok_or = sorted([r for r in out_rows if r["kind"] == "or" and r.get("ok")], key=lambda x: x["ms"])
    for r in ok_or:
        print(f"  {r['name']:24s} {r['ms']:7.4f} ms  delta={r['delta_ms']:+7.4f} ms  "
              f"est={r['est_sd']:+6.4f} s/d  cb={r['cb_bytes']:,}  cfg={r['eff_cfg']}", flush=True)


if __name__ == "__main__":
    main()
