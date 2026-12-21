"""Standalone Wormhole unit parity + latency benchmark for T1OR (`trimul_t1_or`).

Compares:
  base = outer_residual(z, pi, pj, stats_eps=1e-5) + fused_in_ln(z_or, ..., stats=stats)
  cand = fused_in_ln_or(z, ..., pi, pj)
at 352 b4 bfp8 (exact WH RFD4 shape), reporting rel_rms vs float64 and median latency (ms).

Usage:
  TT_VISIBLE_DEVICES=<chip> timeout 300 python perf/rfd4/wh_t1_or/bench_t1_or.py --out out.json
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--out")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import outer_residual as OR, tenstorrent as T, trimul_tail as TT, mm_generic as MG
from tt_bio.rfd4.trunk import compute_kernel_config
import clocksample

dev = T.get_device()
ckc_base = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
ckc_lo = (ttnn.MathFidelity.LoFi,) + ckc_base[1:]
grid = tuple(T.COMPUTE_GRID_MAIN)
B, S, C, H = A.batch, A.n, 384, 256
EPS = 1e-5


def up(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


def rel_rms(a, ref64):
    d = a.to(torch.float64) - ref64
    return round(float(torch.sqrt((d * d).mean()) / torch.sqrt((ref64 * ref64).mean()).clamp(min=1e-12)), 6)


def timed(fn, reps=A.reps):
    outs = fn()
    ttnn.synchronize_device(dev)
    for t in outs:
        ttnn.deallocate(t)
    ms = []
    for _ in range(reps):
        t0 = time.perf_counter()
        outs = fn()
        ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
        for t in outs:
            ttnn.deallocate(t)
    return round(statistics.median(ms), 4), [round(x, 4) for x in ms]


def main():
    gen = torch.Generator().manual_seed(1234)
    # Build realistic weights matching WH_T1_LEVERS (no_gb=1, w8=True, lofi=True).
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

    # Pair mask with realistic valid/padded structure (0/1).
    valid = torch.ones(B, S, S, dtype=torch.bfloat16)
    valid[:, -16:, :] = 0
    valid[:, :, -16:] = 0
    d_mask = up(valid, ttnn.bfloat16)

    # Enable WH_T1_LEVERS baseline knobs.
    levers = frozenset({
        "pair_bf16z", "pair_bfp8z", "pair_batch", "trimul_t1", "trimul_t1w8",
        "trimul_t1b8", "trimul_t1b8_near", "trimul_t1g8", "trimul_t1_fgate",
        "trimul_t1_fgmask", "trimul_t1_psig", "trimul_sig6", "trimul_ln_fused",
        "trimul_t1_lofi", "t1_ln_nogb", "trimul_t1_xn8", "trimul_t1_wpair",
        "trimul_t1_gwrp4", "trimul_t1split", "trimul_t1_stats",
    })
    TT.T1_OR_STATS[:] = [0, 0]

    results = {}
    with T.levers(levers):
        for case, mean_shift in (("zero_mean", 0.0), ("nonzero_mean", 3.5)):
            z_t = (mean_shift + 0.5 * torch.randn(B, S, S, C, generator=gen)).to(torch.bfloat16)
            pi_t = (0.3 * torch.randn(B, S, C, generator=gen)).to(torch.bfloat16)
            pj_t = (0.3 * torch.randn(B, S, C, generator=gen)).to(torch.bfloat16)

            d_z = up(z_t, ttnn.bfloat8_b)
            d_pi = up(pi_t, ttnn.bfloat16)
            d_pj = up(pj_t, ttnn.bfloat16)
            z_orig_copy = ttnn.to_torch(d_z).float().clone()

            # Float64 reference.
            z_or_ref = z_t.double() + pj_t.double().unsqueeze(2) * pi_t.double().unsqueeze(1)
            mu = z_or_ref.mean(dim=-1, keepdim=True)
            xc = z_or_ref - mu
            xn_ref = xc * torch.rsqrt(xc.pow(2).mean(dim=-1, keepdim=True) + EPS)
            xn_g = xn_ref * gamma.double().view(1, 1, 1, C)
            p_ref = xn_g @ p_in.double()
            g_ref = xn_g @ g_in.double()
            ab_ref = p_ref * torch.sigmoid(g_ref)
            a_ref = (ab_ref[..., :H] * valid.double().unsqueeze(-1)).permute(0, 3, 1, 2)
            b_ref = ab_ref[..., H:].permute(0, 3, 1, 2)
            go_ref = xn_g @ g_out.double()

            # Standalone base path: outer_residual + fused_in_ln(stats=stats)
            z_b, _, st_b = OR.outer_residual(d_z, d_pi, d_pj, stats_eps=EPS)
            outs_b = TT.fused_in_ln(
                z_b, d_lnw, d_lnb, d_wp, d_wg, d_wgo, ckc_lo, grid,
                mask=d_mask, eps=EPS, b8=True, g8=True, fg=True, sp=True, stats=st_b,
                mask01=True, b8_near=True, no_gb=1, xn8=True, wpair=True, gwrp4=True,
            )
            assert outs_b is not None, "base fused_in_ln returned None"
            ttnn.synchronize_device(dev)

            # Fused T1OR path
            outs_c = TT.fused_in_ln_or(
                d_z, d_lnw, d_lnb, d_wp, d_wg, d_wgo, ckc_lo, grid, d_pi, d_pj,
                mask=d_mask, eps=EPS, b8=True, g8=True, fg=True, sp=True,
                mask01=True, b8_near=True, no_gb=1, xn8=True, wpair=True, gwrp4=True,
            )
            assert outs_c is not None, f"fused_in_ln_or returned None (T1_OR_STATS={TT.T1_OR_STATS})"
            ttnn.synchronize_device(dev)

            z_after_input = ttnn.to_torch(d_z).float()
            input_mutated = bool((z_after_input - z_orig_copy).abs().max().item() > 0.0)

            a_b, b_b, go_b = (ttnn.to_torch(t).float() for t in outs_b)
            zb_h = ttnn.to_torch(z_b).float()
            a_c, b_c, go_c, zc_h = (ttnn.to_torch(t).float() for t in outs_c)

            for t in list(outs_b) + [z_b, st_b] + list(outs_c):
                ttnn.deallocate(t)

            # Timing (only on zero_mean to keep wall short).
            timing = None
            if case == "zero_mean":
                def run_base():
                    zo, _, st = OR.outer_residual(d_z, d_pi, d_pj, stats_eps=EPS)
                    oo = TT.fused_in_ln(
                        zo, d_lnw, d_lnb, d_wp, d_wg, d_wgo, ckc_lo, grid,
                        mask=d_mask, eps=EPS, b8=True, g8=True, fg=True, sp=True, stats=st,
                        mask01=True, b8_near=True, no_gb=1, xn8=True, wpair=True, gwrp4=True,
                    )
                    return list(oo) + [zo, st]

                def run_cand():
                    return TT.fused_in_ln_or(
                        d_z, d_lnw, d_lnb, d_wp, d_wg, d_wgo, ckc_lo, grid, d_pi, d_pj,
                        mask=d_mask, eps=EPS, b8=True, g8=True, fg=True, sp=True,
                        mask01=True, b8_near=True, no_gb=1, xn8=True, wpair=True, gwrp4=True,
                    )

                spot_before = clocksample.spot()
                with clocksample.during(period=0.5) as clk:
                    base_ms, base_all = timed(run_base)
                    spot_mid = clocksample.spot()
                    cand_ms, cand_all = timed(run_cand)
                spot_after = clocksample.spot()
                timing = {
                    "base_ms": base_ms,
                    "cand_ms": cand_ms,
                    "delta_ms": round(base_ms - cand_ms, 4),
                    "est_saved_s_per_design_21calls": round((base_ms - cand_ms) * 21 / 1000.0, 4),
                    "base_all_ms": base_all,
                    "cand_all_ms": cand_all,
                    "aiclk": clk.summary(),
                    "aiclk_spot": {"before": spot_before, "mid": spot_mid, "after": spot_after},
                }

            results[case] = {
                "input_mutated": input_mutated,
                "base_vs_fp64": {
                    "z_out": rel_rms(zb_h, z_or_ref),
                    "a": rel_rms(a_b, a_ref),
                    "b": rel_rms(b_b, b_ref),
                    "g_out": rel_rms(go_b, go_ref),
                },
                "cand_vs_fp64": {
                    "z_out": rel_rms(zc_h, z_or_ref),
                    "a": rel_rms(a_c, a_ref),
                    "b": rel_rms(b_c, b_ref),
                    "g_out": rel_rms(go_c, go_ref),
                },
                "cand_vs_base": {
                    "z_out": rel_rms(zc_h, zb_h.double()),
                    "a": rel_rms(a_c, a_b.double()),
                    "b": rel_rms(b_c, b_b.double()),
                    "g_out": rel_rms(go_c, go_b.double()),
                },
                "timing": timing,
            }
            ttnn.deallocate(d_z); ttnn.deallocate(d_pi); ttnn.deallocate(d_pj)

    rec = {
        "shape": [B, S, S, C],
        "t1_or_stats": list(TT.T1_OR_STATS),
        "results": results,
    }
    print(json.dumps(rec, indent=2), flush=True)
    if A.out:
        Path(A.out).parent.mkdir(parents=True, exist_ok=True)
        Path(A.out).write_text(json.dumps(rec, indent=2) + "\n")

    # Sanity gate: no input mutation and cand matches fp64 within bfp8 tolerances.
    for case, r in results.items():
        assert not r["input_mutated"], f"{case}: input z mutated!"
        for k in ("z_out", "a", "b", "g_out"):
            assert r["cand_vs_fp64"][k] < 0.15, f"{case} cand_vs_fp64[{k}]={r['cand_vs_fp64'][k]}"


if __name__ == "__main__":
    main()
