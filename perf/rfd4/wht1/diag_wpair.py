"""Diagnose trimul_t1_wpair inside RFD4 336 b4 and on bfloat8_b vs bfloat16 T1 inputs.

Logs every _build_t1 decision during a real TriangleMultiplication call under WH_NORMAL_LEVERS + trimul_t1_wpair,
then times base vs wpair1 vs wpair2 vs abl_wr vs abl_wpair_noexp for x in (bfloat8_b, bfloat16) and stats in (False, True).
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--out", required=True)
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT, mm_generic as MG
from tt_bio.rfd4.trunk import WH_NORMAL_LEVERS, compute_kernel_config
import clocksample

dev = T.get_device()
l1 = T._l1_bank_bytes()
unres = int(ttnn.get_max_worker_l1_unreserved_size())
print(json.dumps({"l1_bank_bytes": l1, "l1_gate_085": int(0.85 * l1), "max_unreserved": unres,
                  "arch": T.arch_name(), "grid": tuple(T.COMPUTE_GRID_MAIN)}), flush=True)

builds = []
orig_build = TT._build_t1
def spy_build(*args, **kwargs):
    x = args[0]
    info = {
        "x_shape": [int(d) for d in x.shape],
        "x_dtype": str(x.dtype),
        "il": args[11], "nb": args[12], "b8": args[13],
        "split": args[17], "fg": args[19],
        "stats": args[22] is not None,
        "gm": args[23],
        "no_gb": kwargs.get("no_gb", 0),
        "xn8": kwargs.get("xn8", False),
        "wstream": kwargs.get("wstream", False),
        "wpair": kwargs.get("wpair", 0),
    }
    res = orig_build(*args, **kwargs)
    cb_bytes = 0
    for c in res["cbs"]:
        cb_bytes += int(c.total_size)
    info["cb_bytes"] = cb_bytes
    info["fits_085"] = cb_bytes <= 0.85 * l1
    info["t1_wpair_def"] = [d for d in res["kernels"][1].defines if "WPAIR" in d[0] or "LN_FUSED" in d[0] or "NO_GB" in d[0]]
    builds.append(info)
    print(json.dumps({"build": info}), flush=True)
    return res

TT._build_t1 = spy_build

ckc_base = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
ckc_lo = (ttnn.MathFidelity.LoFi,) + ckc_base[1:]
grid = tuple(T.COMPUTE_GRID_MAIN)
B, n, C, H = A.batch, A.n, 384, 256

def up(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

def timed_t1(f):
    out = f(); ttnn.synchronize_device(dev)
    for t in out:
        ttnn.deallocate(t)
    ms = []
    for _ in range(A.reps):
        t0 = time.perf_counter()
        out = f(); ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
        for t in out:
            ttnn.deallocate(t)
    return round(statistics.median(ms), 4)

gen = torch.Generator().manual_seed(n * 13 + B)
xh = torch.randn(B, n, n, C, generator=gen).to(torch.bfloat16)
gamh = (1.3 + 0.3 * torch.randn(C, generator=gen)).clamp(0.5, 2.5).to(torch.bfloat16)
beth = torch.zeros(C, dtype=torch.bfloat16)
g_in_t = (torch.randn(C, 2 * H, generator=gen) / C ** 0.5).to(torch.bfloat16)
p_in_t = (torch.randn(C, 2 * H, generator=gen) / C ** 0.5).to(torch.bfloat16)
g_out_t = (torch.randn(C, C, generator=gen) / C ** 0.5).to(torch.bfloat16)
mh = torch.ones(B, n, n, dtype=torch.bfloat16)
mh[:, 336:, :] = 0
mh[:, :, 336:] = 0

wp_fld, wg_fld, wgo_fld = TT.t1_host_weights(g_in_t, p_in_t, g_out_t, ln_w=gamh)
w_fld = (up(wp_fld, ttnn.bfloat8_b), up(wg_fld, ttnn.bfloat8_b), up(wgo_fld, ttnn.bfloat8_b))
ln_w, ln_b = up(gamh.view(1, C)), up(beth.view(1, C))
mask = up(mh)
xf = xh.float()
mu_f = xf.mean(dim=-1)
rstd_f = torch.rsqrt(((xf - mu_f.unsqueeze(-1)) ** 2).mean(dim=-1) + 1e-5)
stats_t = up(torch.cat([mu_f.view(B, n, n // 32, 32), rstd_f.view(B, n, n // 32, 32)], dim=-1),
             ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)

x_bf16 = up(xh, ttnn.bfloat16)
x_bfp8 = up(xh, ttnn.bfloat8_b)

# Match WH_NORMAL_LEVERS + trimul_t1_wpair exactly
LEVS = WH_NORMAL_LEVERS | {"trimul_t1_wpair"}
ARMS = [
    ("base",            0, 0),
    ("wpair1",          1, 0),
    ("wpair2",          2, 0),
    ("abl_wpair_noexp", 1, 65536),
    ("abl_wr",          0, 64),
]

out_p = Path(A.out)
out_p.parent.mkdir(parents=True, exist_ok=True)
with open(out_p, "w") as fout:
    fout.write(json.dumps({"l1_bank_bytes": l1, "l1_gate_085": int(0.85 * l1), "max_unreserved": unres,
                           "arch": T.arch_name(), "grid": grid}) + "\n")
    for xname, x in (("bfp8", x_bfp8), ("bf16", x_bf16)):
        for use_stats in (False, True):
            st = stats_t if use_stats else None
            builds.clear()
            with T.lever_scope(LEVS):
                TT.set_t1(True)
                def make_call(wp, abl):
                    def run():
                        TT.T1_WPAIR = wp
                        TT.T1_ABL = abl
                        try:
                            out = TT.fused_in_ln(
                                x, ln_w, ln_b, *w_fld, ckc_lo, grid, mask=mask,
                                b8=True, g8=True, fg=True, sp=True, stats=st,
                                mask01=True, b8_near=True, no_gb=1, xn8=True, wpair=(wp > 0))
                            assert out is not None, f"T1 declined: {TT.REJECTS}"
                            return out
                        finally:
                            TT.T1_WPAIR = 0
                            TT.T1_ABL = 0
                    return run

                # Warm + parity
                ref = None
                parity = {}
                for nm, wp, abl in ARMS:
                    out = make_call(wp, abl)()
                    ttnn.synchronize_device(dev)
                    ht = [ttnn.to_torch(t) for t in out]
                    for t in out:
                        ttnn.deallocate(t)
                    if not nm.startswith("abl_"):
                        if ref is None:
                            ref = ht
                        parity[nm] = all(torch.equal(a, b) for a, b in zip(ref, ht))
                ms = {nm: [] for nm, _, _ in ARMS}
                clks = []
                for r in range(A.rounds):
                    order = ARMS if r % 2 == 0 else list(reversed(ARMS))
                    for nm, wp, abl in order:
                        ms[nm].append(timed_t1(make_call(wp, abl)))
                        rd = clocksample.spot()
                        if rd and rd[0][0] is not None:
                            clks.append(rd[0][0])
                med = {nm: round(statistics.median(v), 4) for nm, v in ms.items()}
                srt = sorted(clks)
                cpd = 7 * 180 / B
                rec = {
                    "x": xname, "stats": use_stats, "batch": B, "n": n,
                    "ms": med, "ms_rounds": ms,
                    "saved_s_per_design": {k: round((med["base"] - med[k]) * cpd / 1e3, 3) for k in med},
                    "parity": parity,
                    "aiclk": {"min": srt[0], "median": srt[len(srt)//2], "max": srt[-1], "n": len(srt)} if srt else {},
                    "builds": list(builds),
                }
                line = json.dumps(rec)
                print(line, flush=True)
                fout.write(line + "\n")
                fout.flush()
    # Also test calling via TriangleMultiplication._t1_in path (wpair=lever("trimul_t1_wpair"), T1_WPAIR=0)
    builds.clear()
    TT._CACHE.clear()
    with T.lever_scope(LEVS):
        TT.set_t1(True)
        TT.T1_WPAIR = 0
        TT.T1_ABL = 0
        t0 = time.perf_counter()
        out = TT.fused_in_ln(
            x_bfp8, ln_w, ln_b, *w_fld, ckc_lo, grid, mask=mask,
            b8=True, g8=True, fg=True, sp=True, stats=None,
            mask01=True, b8_near=True, no_gb=1, xn8=True, wpair=T.lever("trimul_t1_wpair"))
        ttnn.synchronize_device(dev)
        for t in out:
            ttnn.deallocate(t)
        rec = {"check": "via_lever_bfp8_nostats", "builds": list(builds), "t1_stats": list(TT.T1_STATS),
               "t1_why": dict(TT.T1_WHY), "rejects": {str(k): v for k, v in TT.REJECTS.items()}}
        line = json.dumps(rec)
        print(line, flush=True)
        fout.write(line + "\n")
        fout.flush()
