"""Masked vs unmasked T1 (trimul_tail.fused_in_ln) at Boltz-2's shape on Wormhole, under WH_LEVERS_FAST.

spd-m-boltz2-9 lever 6: the served deep cell (b506d, 506 tokens padded to 512) pays 5,573 us per T1 call against
2,100 us on the 512-token bench (whose all-ones mask trimul_skip_ones_mask drops). This isolates the cause:
  nomask       mask=None (what the bench shape runs)
  ones         all-ones mask passed (gather-mask path, nothing to zero): the GM machinery's own cost
  pad480       rows/cols >= 480 zero (whole tiles only, no partial face rows)
  pad506       rows/cols >= 506 zero (the served case: partial face rows in the last tile)
  pad506_nofg  same mask, mask01=False: fused gate off, compute multiplies the mask (the normal-mode route)
Each arm: warm median ms, parity against nomask x mask, and with --prof the T1PROF per-RISC stage cycles.

Usage: TT_VISIBLE_DEVICES=<chip> python perf/spd_m_boltz2_9/t1mask_probe.py --prof --out f.jsonl
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
sys.path.append(str(Path(__file__).resolve().parents[1] / "rfd4" / "wht1"))

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--legs", default="in,out")
ap.add_argument("--arms", default="nomask,ones,pad480,pad506,pad506_nofg")
ap.add_argument("--prof", action="store_true")
ap.add_argument("--out")
A = ap.parse_args()

import torch, ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT, mm_generic as MG, boltz2 as B2

dev = T.get_device()
grid = tuple(T.COMPUTE_GRID_MAIN)
PROF_K = ("total", "wait_src", "gath", "gath_bar", "wr_flush", "wr_issue", "wr_bar", "gout_wait", "gout_wr",
          "z_resv", "z_issue", "z_bar", "mask", "fin", "tiles", "units")


def emit(rec):
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        Path(A.out).parent.mkdir(parents=True, exist_ok=True)
        with open(A.out, "a") as f:
            f.write(line + "\n")


def up(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def prof_arm(call):
    pt = ttnn.from_torch(torch.zeros(512, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                         device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    TT.T1_PROF = pt
    try:
        for _ in range(2):
            for t in call():
                ttnn.deallocate(t)
            ttnn.synchronize_device(dev)
        h = ttnn.to_torch(pt).to(torch.int64) & 0xFFFFFFFF
    finally:
        TT.T1_PROF = None
        ttnn.deallocate(pt)
    out = {}
    for risc, nm in ((0, "reader"), (1, "writer")):
        rows = h[risc::2]
        rows = rows[rows[:, 0] > 0]
        if not len(rows):
            continue
        med = rows.median(dim=0).values
        out[nm] = {"cores": len(rows), "median": {k: int(med[i]) for i, k in enumerate(PROF_K)},
                   "max": {k: int(rows[:, i].max()) for i, k in enumerate(PROF_K)}}
    return out


def timed(f):
    for t in f():
        ttnn.deallocate(t)
    ttnn.synchronize_device(dev)
    ms = []
    for _ in range(A.reps):
        t0 = time.perf_counter()
        out = f()
        ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
        for t in out:
            ttnn.deallocate(t)
    return statistics.median(ms)


n, C, H = A.n, 128, 128
gen = torch.Generator().manual_seed(506)
xh = torch.randn(1, n, n, C, generator=gen).to(torch.bfloat16)
gamh = (1.0 + 0.2 * torch.randn(C, generator=gen)).to(torch.bfloat16)
beth = (0.1 * torch.randn(C, generator=gen)).to(torch.bfloat16)
g_in_t = (torch.randn(C, 2 * H, generator=gen) / C ** 0.5).to(torch.bfloat16)
p_in_t = (torch.randn(C, 2 * H, generator=gen) / C ** 0.5).to(torch.bfloat16)
g_out_t = (torch.randn(C, C, generator=gen) / C ** 0.5).to(torch.bfloat16)


def pad_mask(L):
    m = torch.ones(1, n, n, dtype=torch.bfloat16)
    m[:, L:, :] = 0
    m[:, :, L:] = 0
    return m


MASKS = {"ones": pad_mask(n), "pad480": pad_mask(480), "pad506": pad_mask(506), "pad506_nofg": pad_mask(506)}
xf = xh.float()
mu_f = xf.mean(dim=-1)
rstd_f = torch.rsqrt(((xf - mu_f.unsqueeze(-1)) ** 2).mean(dim=-1) + 1e-5)

lev = B2.WH_LEVERS_FAST
emit({"start": True, "n": n, "grid": grid, "arch": T.arch_name(), "arms": A.arms})
with T.lever_scope(lev):
    base = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                            fp32_dest_acc_en=True, packer_l1_acc=True)
    ckc = MG.ckc_args(T.trunk_compute_kernel_config(base))
    x = up(xh)
    ln_w, ln_b = up(gamh.view(1, C)), up(beth.view(1, C))
    wpT, wgT, wgo = (up(w) for w in TT.t1_host_weights(g_in_t, p_in_t, g_out_t))
    masks = {k: up(v) for k, v in MASKS.items()}
    stats_t = up(torch.cat([mu_f.view(1, n, n // 32, 32), rstd_f.view(1, n, n // 32, 32)], dim=-1),
                 ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
    flags = dict(b8=T.lever("trimul_t1b8"), g8=T.lever("trimul_t1g8"), fg=T.lever("trimul_t1_fgate"),
                 sp=T.lever("trimul_t1split"), b8_near=T.lever("trimul_t1b8_near"),
                 b8_il16=T.lever("trimul_t1b8_il16"), xn8=T.lever("trimul_t1_xn8"))
    emit({"ckc": [str(c) for c in ckc], "flags": flags})
    arms = [a for a in A.arms.split(",") if a]
    for leg in A.legs.split(","):
        st = stats_t if leg == "out" else None

        def mk(arm):
            def run():
                mask = None if arm == "nomask" else masks[arm]
                g0, w0 = TT.T1_GMASK_STATS[0], TT.T1_STATS[0]
                out = TT.fused_in_ln(x, ln_w, ln_b, wpT, wgT, wgo, ckc, grid, mask=mask, stats=st,
                                     mask01=arm != "pad506_nofg", **flags)
                assert out is not None, f"T1 declined ({arm}): {TT.REJECTS}"
                run.gm = TT.T1_GMASK_STATS[0] - g0
                return out
            return run

        rec = {"leg": leg, "ms": {}, "parity": {}, "gm": {}, "prof": {}}
        ref = None
        ok = []
        for arm in arms:
            try:
                f = mk(arm)
                out = f()
                ttnn.synchronize_device(dev)
                ht = [ttnn.to_torch(t).float() for t in out]
                for t in out:
                    ttnn.deallocate(t)
                rec["gm"][arm] = f.gm
                if arm == "nomask":
                    ref = ht
                elif ref is not None:
                    m = MASKS[arm].float()
                    # a is channel-major [1, H, S, S] (or the module's layout): broadcast the pair mask over channels.
                    a_ref = ref[0] * (m.view(1, 1, n, n) if ref[0].dim() == 4 and ref[0].shape[-1] == n else 1)
                    rec["parity"][arm] = {"shapes": [list(t.shape) for t in ht],
                                          "a_maxdiff_vs_ref_x_mask": float((ht[0] - a_ref).abs().max()),
                                          "b_equal": bool(torch.equal(ht[1], ref[1])),
                                          "g_equal": bool(torch.equal(ht[-1], ref[-1]))}
                ok.append(arm)
            except Exception as exc:
                rec["parity"][arm] = {"error": str(exc)[:300]}
        ms = {a: [] for a in ok}
        for r in range(A.rounds):
            for arm in (ok if r % 2 == 0 else ok[::-1]):
                ms[arm].append(timed(mk(arm)))
        rec["ms"] = {a: round(statistics.median(v), 4) for a, v in ms.items()}
        if A.prof:
            for arm in ok:
                try:
                    rec["prof"][arm] = prof_arm(mk(arm))
                except Exception as exc:
                    rec["prof"][arm] = {"error": str(exc)[:300]}
        rec["t1_rejects"] = {str(k): v for k, v in TT.REJECTS.items()}
        emit(rec)
emit({"done": True})
