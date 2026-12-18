"""T1 (one kernel: layer_norm -> [a | b] = (xn @ Wp) * sigmoid(xn @ Wg) [* mask on a], written in the
einsum's [1, C, S, S] layout, plus g_out = xn @ Wg_out) against the incumbent c_z = 128 trimul input
side: rel rms and max abs against a float64 torch reference for both, for each of a, b and g_out, T1
finite, and median ms of 10 warm synchronized calls each. One JSON line per N.

The incumbent is the call site's own ops at 512 aa in normal mode: ttnn.layer_norm
(ln_compute_kernel_config), `_in_proj_matmul` with g_out's columns appended and split off (the fused
gate), two `reblock_permute_gated` moves, and the moved mask multiply on a.

T1 has NEVER RUN on a device before this script: run it under `timeout`, smallest N first, so a hang
costs one bounded run (synchronize_device does not return to a SIGALRM).

usage: TT_VISIBLE_DEVICES=<chip> timeout 900 python perf/spd_trimul/in_t1.py [--ns 64,128,512]
"""
import argparse, json, statistics, sys, time, traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # perf/ for clocksample
ap = argparse.ArgumentParser()
ap.add_argument("--ns", default="64,128,512")
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--c", type=int, default=128, help="c_z")
ap.add_argument("--hidden", type=int, default=128)
ap.add_argument("--no-mask", action="store_true")
ap.add_argument("--ln1-ab", action="store_true", help="also run T1 with T1_LN1 off: bit-equality of a, b, g_out and its time")
ap.add_argument("--abl", default="", help="comma list of T1_ABL stage-skip masks to time after the real T1"
                " (kernels/trimul_in_t1: 1 LN, 2 g_out mm, 4 [a|b] mm, 8 gate, 16 z reads, 32 gather, 64 writes, 512 gate sigmoid)")
ap.add_argument("--set", default="", help="comma list NAME=INT of trimul_tail knobs for T1 (T1_RB, T1_SBW, GIN_MOVE_NB, T1_ROWS, SIGPOLY, T1_PSIG)")
ap.add_argument("--ab", default="", help="comma list NAME=INT: after the default T1 (bfp8 weights with --w8), each"
                " trimul_tail knob value alone, its bit-equality to the default's a, b, g_out and its time")
ap.add_argument("--grid", default="", help="gx,gy: run T1 on this core grid instead of COMPUTE_GRID_MAIN")
ap.add_argument("--w8", action="store_true", help="also run T1 on bfp8 weights (lever trimul_t1w8): its error and time")
ap.add_argument("--fid", default="", help="HiFi4/HiFi3/HiFi2/LoFi: run T1 at this fidelity instead of the trunk's")
ap.add_argument("--save", default="", help="DIR: torch.save inc_{a,b,g} and t1_{a,b,g} of the --save-n call here, to locate wrong values offline")
ap.add_argument("--save-n", type=int, default=0, help="the --ns entry (its first occurrence) whose outputs --save writes")
ap.add_argument("--z8", action="store_true", help="z as bfp8_b (lever pair_bfp8z, the RFD4 trunk at unpadded sizes)")
ap.add_argument("--stats", action="store_true", help="with --w8, also run T1 on row statistics computed on the host"
                " (fused_in_ln stats, what a producer kernel would forward): its error and time, and --abl 128 on top")
ap.add_argument("--stats-diag", action="store_true", help="with --stats: g_out's per-row error vs float64 for the computed"
                " and forwarded statistics, by row position in the tile and against the row mean / rstd, and with the"
                " forwarded mean or rstd rounded to bf16, to tell a layout fault from a precision one")
ap.add_argument("--out", help="also append each JSON line here (the qb runner passes it)")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT, mm_generic as MG, reblock_permute as RB
from tt_bio.af2 import compute_kernel_config
import clocksample

dev = T.get_device()
kcfg = T.trunk_compute_kernel_config(compute_kernel_config())
ckc = MG.ckc_args(kcfg)
if A.fid:
    ckc = (getattr(ttnn.MathFidelity, A.fid),) + tuple(ckc[1:])
grid = tuple(int(v) for v in A.grid.split(",")) if A.grid else tuple(T.COMPUTE_GRID_MAIN)
TT.set_t1(True)
TT.T1_C256 = 1
for kv in [v for v in A.set.split(",") if v]:
    k, v = kv.split("=")
    assert k in ("T1_RB", "T1_SBW", "GIN_MOVE_NB", "T1_NB", "T1_B8", "T1_ROWS", "SIGPOLY", "T1_PSIG", "T1_SPLIT", "T1_MCAST", "T1_G8", "T1_FG", "T1_FGD", "T1_ZPRE", "T1_ZIL", "T1_LN1", "T1_LNPASS", "T1_B8_IL16", "T1_XN8", "T1_WSTREAM", "SIGPOLY_OV"), k
    setattr(TT, k, int(v))
C, h = A.c, A.hidden
gen = torch.Generator().manual_seed(0)


def digest(ts):
    """sha256 (16 hex) over the raw bytes of a, b, g_out: equal across trees means bit-identical outputs."""
    import hashlib
    h = hashlib.sha256()
    for t in ts:
        h.update(t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32).numpy().tobytes())
    return h.hexdigest()[:16]


up = lambda t: ttnn.from_torch(t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
print(json.dumps({"set": A.set, "grid": grid, "ckc": [str(c) for c in ckc], "c": C, "hidden": h,
                  "mask": not A.no_mask}), flush=True)


def rel(a, r):
    a = a.double()
    return (float((a - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt()),
            float((a - r).abs().max()))


def stats_diag(t1w, t1st, mu, rs, ref_g, n, zd):
    """g_out row errors with computed (w8) vs forwarded (st) statistics, see --stats-diag. The _nat variants are stats
    with T1's own reduce scaler, 1/K truncated to bf16 (trimul_tail inv): mean and variance biased low by the same factor."""
    def row_err(outs):
        g = ttnn.to_torch(outs[2]).double().reshape(ref_g.shape)
        free(outs)
        return (g - ref_g).pow(2).mean(-1).sqrt().reshape(-1)        # one value per pair row
    def run_st(m_, r_):
        st = torch.cat([m_.reshape(1, n, n // 32, 32), r_.reshape(1, n, n // 32, 32)], -1)
        dst = ttnn.from_torch(st.to(torch.float32), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        e = row_err(t1st(dst))
        free([dst])
        return e
    e0 = row_err(t1w())
    e1 = run_st(mu, rs)
    bf = lambda t: t.to(torch.bfloat16).double()  # noqa: E731
    bfc = lambda t: ((t.to(torch.float32).view(torch.int32) + 0xFFFF) & ~0xFFFF).view(torch.float32).double()  # noqa: E731,E501

    def tf32(t):   # round to nearest at TF32's 10 mantissa bits (what the unpacker keeps of an fp32 operand)
        i = t.to(torch.float32).view(torch.int32)
        return ((i + 0xFFF + ((i >> 13) & 1)) & ~0x1FFF).view(torch.float32).double()
    rms = lambda m_, r_: float(run_st(m_, r_).pow(2).mean().sqrt())  # noqa: E731
    out = {"dg_rms_w8": float(e0.pow(2).mean().sqrt()), "dg_rms_st": float(e1.pow(2).mean().sqrt()),
           "dg_rms_st_mbf16": rms(bf(mu), rs), "dg_rms_st_rbf16": rms(mu, bf(rs)),
           "dg_rms_st_mbf16_rbf16": rms(bf(mu), bf(rs)), "dg_rms_st_mtf32_rbf16": rms(tf32(mu), bf(rs)),
           "dg_rms_st_mtf32_rtf32": rms(tf32(mu), tf32(rs)), "dg_rms_st_rbf16ceil": rms(mu, bfc(rs))}
    K = zd.shape[-1]
    sb = float(torch.tensor(1.0 / K, dtype=torch.float32).view(torch.int32).bitwise_and(~0xFFFF).view(torch.float32))
    mu_n = zd.sum(-1) * sb
    rs_n = ((zd - mu_n[..., None]).pow(2).sum(-1) * sb + 1e-5).rsqrt()
    out.update({"dg_rms_st_nat": rms(mu_n, rs_n), "dg_rms_st_nat_rbf16": rms(mu_n, bf(rs_n)),
                "dg_rms_st_nat_mbf16_rbf16": rms(bf(mu_n), bf(rs_n)), "dg_rms_st_rbf16_up": rms(mu, bf(rs * (K * sb) ** -0.5))})
    pos = torch.arange(e0.numel()) % 32
    out["dg_ratio_by_pos"] = [round(float(e1[pos == k].pow(2).mean().sqrt() / e0[pos == k].pow(2).mean().sqrt()), 3)
                              for k in range(32)]
    d2 = (e1.pow(2) - e0.pow(2))
    for name, v in (("absmean", mu.reshape(-1).abs().double()), ("rstd", rs.reshape(-1).double())):
        v = v - v.mean()
        out[f"dg_corr_{name}"] = round(float((d2 - d2.mean()).mul(v).mean() / (d2.std() * v.std())), 3)
    return out


def bad_units(a, r, il):
    """The units (xt, h, yt) of `a` [1, h, n, n] whose rel rms vs `r` exceeds 0.02, each with its
    core and its position among that core's units (the order the kernels run them in)."""
    n = r.shape[-1]
    St, H = n // 32, 32 // il
    e = (a.double() - r).pow(2).reshape(-1, St, H, il, St, 32).sum((0, 3, 5))
    s = r.pow(2).reshape(-1, St, H, il, St, 32).sum((0, 3, 5)).clamp_min(1e-30)
    cores = TT.t1_split(St * St * H, grid[0] * grid[1])
    out = []
    for xt, hh, yt in (e / s).sqrt().gt(0.02).nonzero().tolist():
        u = (xt * H + hh) * St + yt
        c = next(i for i, (u0, k) in enumerate(cores) if u0 <= u < u0 + k)
        out.append([u, xt, hh, yt, c, u - cores[c][0], cores[c][1]])
    return out


def unit_map(a, r, il, units):
    """For each (xt, h, yt) unit: rel rms of `a` by channel tile and by row of the unit (where in the
    unit the error sits: the last channel tile only would mean the unit's tail races the next unit)."""
    out = []
    for _, xt, hh, yt, *_ in units:
        rows = slice(xt * 32 + hh * il, xt * 32 + hh * il + il)
        e = (a[0, :, rows, yt * 32:yt * 32 + 32].double() - r[0, :, rows, yt * 32:yt * 32 + 32])
        rr = r[0, :, rows, yt * 32:yt * 32 + 32]
        ct = e.shape[0] // 32
        q = (e.reshape(ct, -1).pow(2).sum(1) / rr.reshape(ct, -1).pow(2).sum(1).clamp_min(1e-30)).sqrt()
        rw = (e.pow(2).sum((0, 2)) / rr.pow(2).sum((0, 2)).clamp_min(1e-30)).sqrt()
        out.append({"unit": [xt, hh, yt], "by_q": [round(float(v), 4) for v in q],
                    "by_row": [round(float(v), 4) for v in rw]})
    return out


def timed(f, reps):
    f(); ttnn.synchronize_device(dev)
    ms = []
    for _ in range(reps):
        t0 = time.perf_counter()
        f(); ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
    return round(statistics.median(ms), 4)


def free(ts):
    for t in ts:
        if t is not None and t.is_allocated():
            ttnn.deallocate(t)


# Checkpoint-shaped weights (torch Linear [out, in]), as TriangleMultiplication holds them.
w = {"g_in": torch.randn(2 * h, C, generator=gen) / C ** 0.5,
     "p_in": torch.randn(2 * h, C, generator=gen) / C ** 0.5,
     "g_out": torch.randn(C, C, generator=gen) / C ** 0.5,
     "gamma": 1 + 0.1 * torch.randn(C, generator=gen), "beta": 0.1 * torch.randn(C, generator=gen)}
w = {k: v.to(torch.bfloat16) for k, v in w.items()}
g_in_t, p_in_t = w["g_in"].t(), w["p_in"].t()
(fused,) = T.TriangleMultiplication._gp_fused_order(None, (g_in_t, p_in_t), h, 1)
wpT, wgT, wgo = TT.t1_host_weights(g_in_t, p_in_t, w["g_out"].t())
dw = {"gamma": up(w["gamma"]), "beta": up(w["beta"]), "wpT": up(wpT), "wgT": up(wgT),
      "wgo": up(wgo), "w_fused": up(torch.cat([fused, w["g_out"].t()], -1)), "w_gp": up(fused)}
off = lambda r: T.gp_off(r, h)  # noqa: E731
up8 = lambda t: ttnn.from_torch(t.to(torch.bfloat16), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,  # noqa: E731
                                device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
dw8 = {"wpT": up8(wpT), "wgT": up8(wgT), "wgo": up8(wgo)} if A.w8 else {}

bad = 0
for n in [int(s) for s in A.ns.split(",") if s]:
    rec = {"n": n}
    clk = clocksample.during(period=0.5).__enter__()   # AICLK during this N's timed calls
    # z O(1) with a per-row offset the norm must remove.
    z = (torch.randn(1, n, n, C, generator=gen) * 2 + torch.randn(1, n, n, 1, generator=gen)).to(torch.bfloat16)
    m = None if A.no_mask else (torch.rand(1, n, n, generator=gen) > 0.1).to(torch.bfloat16)
    dz = up8(z) if A.z8 else up(z)
    if A.z8:   # the reference normalises the z T1 reads
        z = ttnn.to_torch(dz).reshape(z.shape).to(torch.bfloat16)
    dm = None if m is None else up(m)
    d = torch.float64
    zn = torch.nn.functional.layer_norm(z.to(d), (C,), w["gamma"].to(d), w["beta"].to(d), 1e-5)
    gi, pi = zn @ w["g_in"].to(d).t(), zn @ w["p_in"].to(d).t()
    a_ref = pi[..., :h] * torch.sigmoid(gi[..., :h])
    if m is not None:
        a_ref = a_ref * m.to(d)[..., None]
    ref = {"a": a_ref.permute(0, 3, 1, 2), "b": (pi[..., h:] * torch.sigmoid(gi[..., h:])).permute(0, 3, 1, 2),
           "g": zn @ w["g_out"].to(d).t()}
    P = n * n * C * 2

    def incumbent():
        xn = ttnn.layer_norm(dz, weight=dw["gamma"], bias=dw["beta"], epsilon=1e-5,
                             compute_kernel_config=T.ln_compute_kernel_config(kcfg))
        pair = T._in_proj_matmul(xn, dw["w_fused"], kcfg, ttnn.DRAM_MEMORY_CONFIG, None,
                                 split=(4 * h, C))
        if pair is None:      # the split refused: the gate's own projection, as the tail would run it
            gp = T._in_proj_matmul(xn, dw["w_gp"], kcfg, ttnn.DRAM_MEMORY_CONFIG, None)
            g = T._trimul_out_proj(xn, dw["wgo"], kcfg, None)
        else:
            gp, g = pair
        ttnn.deallocate(xn)
        a = RB.reblock_permute_gated(gp, off("p_a"), off("g_a"), h, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        b = RB.reblock_permute_gated(gp, off("p_b"), off("g_b"), h, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(gp)
        if dm is not None:
            a = ttnn.multiply_(a, ttnn.unsqueeze(dm, 1))
        return [a, b, g]

    def t1():
        return TT.fused_in_ln(dz, dw["gamma"], dw["beta"], dw["wpT"], dw["wgT"], dw["wgo"], ckc, grid,
                              mask=dm)

    try:
        outs = incumbent()
        inc = [ttnn.to_torch(o).reshape(ref[k].shape) for k, o in zip("abg", outs)]
        if A.save and n == A.save_n:
            Path(A.save).mkdir(parents=True, exist_ok=True)
            torch.save({k: t for k, t in zip("abg", inc)}, f"{A.save}/inc_{n}.pt")
        for k, t in zip("abg", inc):
            rec[f"inc_{k}_rel_rms_f64"], rec[f"inc_{k}_max_abs"] = rel(t, ref[k])
        if m is not None:
            il_ = TT.T1_PLANS.get((C // 32, 2 * h // 32, C // 32), (1, 32))[1]
            bi = bad_units(inc[0], ref["a"], il_)
            rec["inc_a_bad_units"], rec["inc_a_bad_first"] = len(bi), bi[:24]
        free(outs)
        rec["inc_ms"] = timed(lambda: free(incumbent()), A.reps)
    except Exception as e:                                                    # noqa: BLE001
        rec["inc_err"] = str(e).splitlines()[0][:300]

    try:
        rec["t1_why"] = TT.t1_eligible(dz, dw["gamma"], dw["beta"], dw["wpT"], dw["wgT"], dw["wgo"], dm)
        outs = t1()
        if outs is None:
            rec["t1_err"] = f"declined: {rec['t1_why']}"
        else:
            ttnn.synchronize_device(dev)
            host = [ttnn.to_torch(o) for o in outs]
            if A.save and n == A.save_n:
                torch.save({k: t.reshape(ref[k].shape) for k, t in zip("abg", host)}, f"{A.save}/t1_{n}.pt")
                A.save_n = -1
            rec["t1_finite"] = all(bool(torch.isfinite(t).all()) for t in host)
            rec["t1_digest"] = digest(host)
            for k, t in zip("abg", host):
                rec[f"t1_{k}_rel_rms_f64"], rec[f"t1_{k}_max_abs"] = rel(t.reshape(ref[k].shape), ref[k])
            if m is not None:
                il = TT.T1_PLANS.get((C // 32, 2 * h // 32, C // 32), (1, 32))[1]
                bu = bad_units(host[0].reshape(ref["a"].shape), ref["a"], il)
                rec["a_bad_units"], rec["a_bad_first"] = len(bu), bu[:24]   # [u, xt, h, yt, core, pos, units on core]
                rec["a_bad_map"] = unit_map(host[0].reshape(ref["a"].shape), ref["a"], il, bu[:3])
                # The 6 worst elements of T1's a: (c, i, j), reference, T1, incumbent, mask, z row mean/std.
                ea = (host[0].reshape(ref["a"].shape).double() - ref["a"]).abs()
                worst = []
                for f in ea.flatten().topk(6).indices.tolist():
                    _, c_, i_, j_ = torch.unravel_index(torch.tensor(f), ea.shape)
                    zr = z[0, i_, j_].double()
                    worst.append([int(c_), int(i_), int(j_), round(float(ref["a"][0, c_, i_, j_]), 4),
                                  round(float(host[0].reshape(ref["a"].shape)[0, c_, i_, j_]), 4),
                                  round(float(inc[0][0, c_, i_, j_]), 4), float(m[0, i_, j_]),
                                  round(float(zr.mean()), 3), round(float(zr.std()), 3)])
                rec["a_worst"] = worst
            free(outs)
            rec["t1_ms"] = timed(lambda: free(t1()), A.reps)
            rec["t1_GBps"] = round(4 * P / rec["t1_ms"] / 1e6, 1)
            if "inc_ms" in rec:
                rec["speedup"] = round(rec["inc_ms"] / rec["t1_ms"], 3)
            for m_ in [int(v) for v in A.abl.split(",") if v]:
                TT.T1_ABL = m_
                rec[f"abl{m_}_ms"] = timed(lambda: free(t1()), A.reps)
            TT.T1_ABL = 0
            if A.ln1_ab:
                prev, TT.T1_LN1 = TT.T1_LN1, not TT.T1_LN1
                outs = t1()
                ttnn.synchronize_device(dev)
                rec["ln1_flip_equal"] = [bool(torch.equal(ttnn.to_torch(o), t)) for o, t in zip(outs, host)]
                free(outs)
                rec["ln1_flip_ms"] = timed(lambda: free(t1()), A.reps)
                TT.T1_LN1 = prev
            if A.w8:
                t1w = lambda: TT.fused_in_ln(dz, dw["gamma"], dw["beta"], dw8["wpT"], dw8["wgT"],  # noqa: E731
                                             dw8["wgo"], ckc, grid, mask=dm)
                rec["w8_why"] = TT.t1_eligible(dz, dw["gamma"], dw["beta"], dw8["wpT"], dw8["wgT"], dw8["wgo"], dm)
                outs = t1w()
                if outs is None:
                    rec["w8_err"] = f"declined: {rec['w8_why']}"
                else:
                    ttnn.synchronize_device(dev)
                    rec["w8_digest"] = digest([ttnn.to_torch(o) for o in outs])
                    for k, o in zip("abg", outs):
                        t = ttnn.to_torch(o)
                        rec[f"w8_{k}_finite"] = bool(torch.isfinite(t).all())
                        rec[f"w8_{k}_rel_rms_f64"], rec[f"w8_{k}_max_abs"] = rel(t.reshape(ref[k].shape), ref[k])
                    free(outs)
                    rec["w8_ms"] = timed(lambda: free(t1w()), A.reps)
                    for m_ in [int(v) for v in A.abl.split(",") if v]:
                        TT.T1_ABL = m_
                        rec[f"w8_abl{m_}_ms"] = timed(lambda: free(t1w()), A.reps)
                    TT.T1_ABL = 0
                    if A.stats:
                        zd = z.to(d)
                        mu = zd.mean(-1)
                        rs = (zd.var(-1, unbiased=False) + 1e-5).rsqrt()
                        st = torch.cat([mu.reshape(1, n, n // 32, 32), rs.reshape(1, n, n // 32, 32)], -1)
                        dst = ttnn.from_torch(st.to(torch.float32), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                              device=dev)
                        t1s = lambda: TT.fused_in_ln(dz, dw["gamma"], dw["beta"], dw8["wpT"], dw8["wgT"],  # noqa: E731
                                                     dw8["wgo"], ckc, grid, mask=dm, stats=dst)
                        rnd0 = TT.T1_STATS_RND
                        for r_ in (0, 1, 2):        # forwarded rstd fp32 / bf16 nearest / bf16 up (reader T1STATS_RND)
                            TT.T1_STATS_RND = r_
                            pf = "w8st" if r_ == rnd0 else f"w8st_rnd{r_}"
                            outs = t1s()
                            ttnn.synchronize_device(dev)
                            rec[f"{pf}_digest"] = digest([ttnn.to_torch(o) for o in outs])
                            for k, o in zip("abg", outs):
                                t = ttnn.to_torch(o)
                                rec[f"{pf}_{k}_finite"] = bool(torch.isfinite(t).all())
                                rec[f"{pf}_{k}_rel_rms_f64"], rec[f"{pf}_{k}_max_abs"] = rel(t.reshape(ref[k].shape),
                                                                                            ref[k])
                            free(outs)
                        TT.T1_STATS_RND = rnd0
                        if A.stats_diag:
                            TT.T1_STATS_RND = 0     # host-side rounding variants need the reader to pass fp32 through
                            rec.update(stats_diag(t1w, lambda st_: TT.fused_in_ln(
                                dz, dw["gamma"], dw["beta"], dw8["wpT"], dw8["wgT"], dw8["wgo"], ckc, grid, mask=dm,
                                stats=st_), mu, rs, ref["g"], n, zd))
                            TT.T1_STATS_RND = rnd0
                        rec["w8st_ms"] = timed(lambda: free(t1s()), A.reps)
                        TT.T1_ABL = 128
                        rec["w8st_abl128_ms"] = timed(lambda: free(t1s()), A.reps)
                        TT.T1_ABL = 0
                        free([dst])
            if A.ab:
                f = t1w if A.w8 else t1
                outs = f()
                ttnn.synchronize_device(dev)
                base = [ttnn.to_torch(o) for o in outs]
                free(outs)
                for kv in A.ab.split(","):
                    k, v = kv.split("=")
                    prev = getattr(TT, k)
                    setattr(TT, k, int(v))
                    outs = f()
                    if outs is None:          # the knob does not fit (L1): T1 declines, the tail would run
                        rec[f"ab_{k}={v}_declined"] = True
                        setattr(TT, k, prev)
                        continue
                    ttnn.synchronize_device(dev)
                    rec[f"ab_{k}={v}_equal"] = [bool(torch.equal(ttnn.to_torch(o), t)) for o, t in zip(outs, base)]
                    free(outs)
                    rec[f"ab_{k}={v}_ms"] = timed(lambda: free(f()), A.reps)
                    setattr(TT, k, prev)
    except Exception as e:                                                    # noqa: BLE001
        rec["t1_err"] = str(e).splitlines()[0][:300]
        traceback.print_exc()
    rec["t1_stats"] = list(TT.T1_STATS)
    bad += "t1_err" in rec or "inc_err" in rec
    clk.__exit__(None, None, None)
    rec["aiclk"] = clk.summary()
    print(json.dumps(rec), flush=True)
    if A.out:
        with open(A.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
    free([dz, dm])
free(dw.values())
free(dw8.values())
sys.exit(1 if bad else 0)
