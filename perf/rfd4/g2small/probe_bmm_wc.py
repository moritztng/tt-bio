#!/usr/bin/env python3
"""Bit-exactness + speed probe for bmm_res whole-channel pipelining, outer_residual WRITE_FLUSH,
PairUpdate._factors minimal_matmul, and BH minimal_matmul configs on Blackhole."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "Error")
os.environ.setdefault("LOGURU_LEVEL", "ERROR")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()

import clocksample  # noqa: E402
import probe_run9 as P9  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="/home/ttuser/.cache/rfd4/rfd4_v1.ckpt")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--skip-trunk", action="store_true")
    args = ap.parse_args()

    from tt_bio import bmm_res, outer_residual, tenstorrent as T
    from tt_bio.rfd4 import network as N, trunk as TR

    dev = T.get_device(trace="rfd4")
    gs = dev.compute_with_storage_grid_size()
    print(f"[probe] arch={T.arch_name()} grid={gs.x}x{gs.y}", flush=True)

    res: dict = {"grid": [int(gs.x), int(gs.y)]}

    # 1. Bit-exactness suite for bmm_res whole_ch
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    torch.manual_seed(42)
    parity = []
    cases = [
        (64, 128, 128, 128, 128, ttnn.bfloat8_b, ttnn.bfloat8_b, False, True, True, (4, 2)),
        (64, 128, 128, 128, 128, ttnn.bfloat8_b, ttnn.bfloat8_b, True, False, True, (4, 2)),
        (64, 128, 128, 128, 128, ttnn.bfloat8_b, ttnn.bfloat8_b, False, True, False, (8, 4)),
        (64, 128, 128, 128, 128, ttnn.bfloat8_b, ttnn.bfloat8_b, True, False, False, (8, 4)),
        (16, 128, 256, 256, 256, ttnn.bfloat8_b, ttnn.bfloat8_b, False, True, True, (2, 2)),
        (16, 128, 256, 256, 256, ttnn.bfloat8_b, ttnn.bfloat8_b, True, False, True, (2, 2)),
        (1, 113, 128, 128, 128, ttnn.bfloat16, ttnn.bfloat16, False, False, False, (4, 2)),
        (1, 113, 128, 128, 128, ttnn.bfloat16, ttnn.bfloat16, True, True, True, (4, 2)),
        (1, 113, 128, 128, 128, ttnn.bfloat8_b, ttnn.bfloat16, True, False, False, (4, 2)),
    ]
    for B, C, M, K, N_, dt, odt, ta, tb, rot, wc in cases:
        a_pt = torch.randn(B, C, K if ta else M, M if ta else K, dtype=torch.bfloat16) * 0.25
        b_pt = torch.randn(B, C, N_ if tb else K, K if tb else N_, dtype=torch.bfloat16) * 0.25
        a_tt = ttnn.from_torch(a_pt, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
        b_tt = ttnn.from_torch(b_pt, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
        ref = bmm_res.matmul(a_tt, b_tt, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                             rot=rot, out_dtype=odt, whole_ch=False)
        got = bmm_res.matmul(a_tt, b_tt, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                             rot=rot, out_dtype=odt, whole_ch=wc)
        ttnn.synchronize_device(dev)
        assert ref is not None and got is not None
        r_pt = ttnn.to_torch(ref)
        g_pt = ttnn.to_torch(got)
        exact = bool(torch.equal(r_pt, g_pt))
        max_diff = float((r_pt.float() - g_pt.float()).abs().max().item())
        ttnn.deallocate(a_tt); ttnn.deallocate(b_tt); ttnn.deallocate(ref); ttnn.deallocate(got)
        rec = dict(B=B, C=C, M=M, ta=ta, tb=tb, rot=rot, wc=list(wc), exact=exact, max_diff=max_diff)
        parity.append(rec)
        print(f"[parity] B={B} C={C} M={M} ta={int(ta)} tb={int(tb)} rot={int(rot)} wc={wc}: exact={exact} max_diff={max_diff:.3e}", flush=True)
        assert exact, f"PARITY FAIL: {rec}"
    res["parity"] = parity

    # 2. Micro-benchmark bmm_res on 128 b64 and 256 b32
    def time_call(fn, warm=3, iters=args.iters):
        for _ in range(warm):
            o = fn()
            ttnn.deallocate(o)
        ttnn.synchronize_device(dev)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            o = fn()
            ttnn.synchronize_device(dev)
            ts.append((time.perf_counter() - t0) * 1e3)
            ttnn.deallocate(o)
        return round(statistics.median(ts), 4), round(min(ts), 4)

    micro = {}
    with clocksample.during(period=0.2) as clk_m:
        for label, B, C, L, wc_list in [
            ("128_b64", 64, 128, 128, [False, "res_a", (1, 1), (2, 1), (2, 2), (4, 1), (4, 2), (4, 4), (8, 2), (8, 4)]),
            ("256_b32", 32, 128, 256, [False, "res_a", (1, 1), (2, 1), (2, 2)]),
        ]:
            a_pt = torch.randn(B, C, L, L, dtype=torch.bfloat16) * 0.25
            b_pt = torch.randn(B, C, L, L, dtype=torch.bfloat16) * 0.25
            a_tt = ttnn.from_torch(a_pt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
            b_tt = ttnn.from_torch(b_pt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
            rows = {}
            for dname, ta, tb in [("tri_out", False, True), ("tri_in", True, False)]:
                drows = {}
                for cfg in wc_list:
                    if cfg == "res_a":
                        fn = lambda ta=ta, tb=tb: bmm_res.matmul(
                            a_tt, b_tt, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                            rot=True, out_dtype=ttnn.bfloat8_b, res_a=True)
                        cname = "res_a"
                    else:
                        fn = lambda ta=ta, tb=tb, cfg=cfg: bmm_res.matmul(
                            a_tt, b_tt, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                            rot=True, out_dtype=ttnn.bfloat8_b, whole_ch=cfg)
                        cname = "base" if cfg is False else f"wc_{cfg[0]}_{cfg[1]}"
                    med, mn = time_call(fn)
                    drows[cname] = {"med_ms": med, "min_ms": mn}
                    print(f"[micro {label} {dname}] {cname:10s}: med={med:.4f} ms  min={mn:.4f} ms", flush=True)
                best_wc = (4, 2) if L == 128 else (2, 2)
                abl_res = {}
                for aname, abl in [("full", 0), ("no_mm", 1), ("no_wr", 2), ("no_a", 4), ("no_b", 8), ("no_ab", 12)]:
                    med, _ = time_call(lambda ta=ta, tb=tb, abl=abl: bmm_res.matmul(
                        a_tt, b_tt, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                        rot=True, out_dtype=ttnn.bfloat8_b, whole_ch=best_wc, abl=abl), warm=2, iters=10)
                    abl_res[aname] = med
                drows["abl"] = abl_res
                print(f"[abl   {label} {dname} wc={best_wc}] {abl_res}", flush=True)
                rows[dname] = drows
            ttnn.deallocate(a_tt); ttnn.deallocate(b_tt)
            micro[label] = rows
    res["bmm_res_micro"] = micro
    res["micro_clk"] = P9._clk(clk_m)

    # 3. outer_residual WRITE_FLUSH A/B on 128 b64
    or_res = {}
    z_tt = ttnn.from_torch(torch.randn(64, 128, 128, 384, dtype=torch.bfloat16) * 0.25,
                           dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    pi_tt = ttnn.from_torch(torch.randn(64, 128, 384, dtype=torch.bfloat16) * 0.25,
                            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    pj_tt = ttnn.from_torch(torch.randn(64, 128, 384, dtype=torch.bfloat16) * 0.25,
                            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    for wfl in (False, True):
        outer_residual.WRITE_FLUSH = wfl
        outer_residual._CACHE.clear()
        for _ in range(3):
            z1, zb1, st = outer_residual.outer_residual(z_tt, pi_tt, pj_tt, stats_eps=1e-5)
            ttnn.deallocate(z1); ttnn.deallocate(st)
        ttnn.synchronize_device(dev)
        ts = []
        for _ in range(args.iters):
            t0 = time.perf_counter()
            z1, zb1, st = outer_residual.outer_residual(z_tt, pi_tt, pj_tt, stats_eps=1e-5)
            ttnn.synchronize_device(dev)
            ts.append((time.perf_counter() - t0) * 1e3)
            ttnn.deallocate(z1); ttnn.deallocate(st)
        or_res[f"wfl_{int(wfl)}"] = round(statistics.median(ts), 4)
        print(f"[outer_residual 128_b64] wfl={int(wfl)}: med={or_res[f'wfl_{int(wfl)}']:.4f} ms", flush=True)
    outer_residual.WRITE_FLUSH = False
    outer_residual._CACHE.clear()
    ttnn.deallocate(z_tt); ttnn.deallocate(pi_tt); ttnn.deallocate(pj_tt)
    res["outer_residual_128_b64"] = or_res

    # Pick best wc for 128 and 256
    def pick_best(label):
        best, bt = (4, 2), 1e9
        for cname, d in micro[label]["tri_out"].items():
            if not cname.startswith("wc_"):
                continue
            tot = d["med_ms"] + micro[label]["tri_in"][cname]["med_ms"]
            if tot < bt:
                bt = tot
                p = cname.split("_")
                best = (int(p[1]), int(p[2]))
        return best, round(bt, 4)

    best_wc_128, bt128 = pick_best("128_b64")
    best_wc_256, bt256 = pick_best("256_b32")
    res["best_wc_128"] = list(best_wc_128)
    res["best_wc_256"] = list(best_wc_256)
    print(f"[pick] best_wc_128={best_wc_128} ({bt128} ms)  best_wc_256={best_wc_256} ({bt256} ms)", flush=True)

    # Land everything Part B needs NOW: the trunk A/B below is the long tail of this probe and a
    # timeout there used to throw away the measured wc picks and the OR_WFL verdict with it.
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    def dump(tag):
        out_p.write_text(json.dumps(res, indent=2) + "\n")
        print(f"[probe] wrote {out_p} ({tag})", flush=True)

    dump("pre-trunk checkpoint")

    # 4. Full depth=3 Trunk.__call__ traced + eager A/B on 128 b64 and 256 b16
    if not args.skip_trunk and Path(args.weights).exists():
        state, config = N.load_checkpoint(args.weights)
        cfg = config["nn"]
        state_nn = {k: v.float() for k, v in N._sub(state, "nn.").items()}
        trunk, levs = P9._build_v6_trunk(state_nn, cfg)
        del state, state_nn

        orig_minmm = TR._tok_min_mm_linear

        def make_lofi_minmm():
            def patched(mod, x, w, bias=None, dtype=None, **kw):
                ckc_in = kw.get("compute_kernel_config") or mod.compute_kernel_config
                kw = dict(kw)
                kw["compute_kernel_config"] = type(ckc_in)(
                    math_fidelity=ttnn.MathFidelity.LoFi,
                    math_approx_mode=ckc_in.math_approx_mode,
                    fp32_dest_acc_en=ckc_in.fp32_dest_acc_en,
                    packer_l1_acc=ckc_in.packer_l1_acc,
                )
                return orig_minmm(mod, x, w, bias=bias, dtype=dtype, **kw)
            return patched

        trunk_ab = {}
        for n, b, wc_use in ((128, 64, best_wc_128), (256, 16, best_wc_256)):
            print(f"\n=== TRUNK DEPTH=3 A/B n={n} b={b} wc={wc_use} ===", flush=True)
            s, z, conds_host, mask_host, masks = P9._make_inputs(dev, cfg, n, b, trunk.pair_residual_dtype)
            pk = trunk.pack_conds_host(conds_host, mask_host, dev)
            assert pk is not None
            c_tt, cond_packed = pk
            cs = [c_tt]

            arms = [
                ("V6_start", False, False, False, False),
                ("V6+bmm_wc", wc_use, False, False, False),
                ("V6+bmm_wc+OR_WFL", wc_use, True, False, False),
                ("V6+bmm_wc+OR_WFL+BH_HiFi2", wc_use, True, True, False),
                ("V6+bmm_wc+OR_WFL+BH_LoFi", wc_use, True, True, True),
                ("V6_end", False, False, False, False),
            ]
            ref_s = None
            rows = []
            for aname, wc, wfl, bh_mm, bh_lofi in arms:
                P9._clear_caches()
                bmm_res.WHOLE_CH = wc
                outer_residual.WRITE_FLUSH = wfl
                outer_residual._CACHE.clear()
                TR._TOK_MIN_MM_USE_BH = bh_mm
                TR._tok_min_mm_linear = make_lofi_minmm() if bh_lofi else orig_minmm
                try:
                    def run_one():
                        return trunk(s, z, cs, masks, need_pair=False, cond_packed=cond_packed)

                    with T.lever_scope(levs):
                        o0 = run_one()
                        ttnn.synchronize_device(dev)
                        out_s = ttnn.to_torch(o0[0]).float().cpu()
                        P9._free_tensors(o0)
                        if ref_s is None:
                            ref_s = out_s
                            s_err, s_max = 0.0, 0.0
                        else:
                            s_err = P9._rel_rms(ref_s, out_s)
                            s_max = float((ref_s - out_s).abs().max().item())

                        e_ms = []
                        for _ in range(3):
                            t0 = time.perf_counter()
                            oe = run_one()
                            ttnn.synchronize_device(dev)
                            e_ms.append(1e3 * (time.perf_counter() - t0))
                            P9._free_tensors(oe)

                        tid = ttnn.begin_trace_capture(dev, cq_id=0)
                        tres = run_one()
                        ttnn.end_trace_capture(dev, tid, cq_id=0)
                        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                        t_ms = []
                        with clocksample.during(period=0.2) as clk:
                            for _ in range(6):
                                t0 = time.perf_counter()
                                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                                t_ms.append(1e3 * (time.perf_counter() - t0))
                        ttnn.release_trace(dev, tid)
                        P9._free_tensors(tres)
                        ttnn.synchronize_device(dev)

                    med_t = round(statistics.median(t_ms), 2)
                    med_e = round(statistics.median(e_ms), 2)
                    base_ms = rows[0]["traced_ms"] if rows else med_t
                    pct = round(100.0 * (base_ms - med_t) / base_ms, 2)
                    row = {
                        "name": aname,
                        "traced_ms": med_t,
                        "traced_min": round(min(t_ms), 2),
                        "eager_ms": med_e,
                        "pct_vs_start": pct,
                        "est60_s": round(60.0 * med_t / 1e3, 2),
                        "s_rel_rms": round(s_err, 6),
                        "s_max": s_max,
                        "clk": P9._clk(clk),
                    }
                    rows.append(row)
                    print(f"  {aname:28s}: traced={med_t:7.2f} ms ({pct:+5.2f}%) eager={med_e:7.2f} "
                          f"est60={row['est60_s']:5.2f}s s_err={s_err:.6f} s_max={s_max:.2e}", flush=True)
                finally:
                    TR._tok_min_mm_linear = orig_minmm
                    bmm_res.WHOLE_CH = False
                    outer_residual.WRITE_FLUSH = False
                    outer_residual._CACHE.clear()
                    TR._TOK_MIN_MM_USE_BH = False
                    P9._clear_caches()

            P9._free_tensors([s, z, c_tt, cond_packed, masks])
            ttnn.synchronize_device(dev)
            trunk_ab[f"{n}_b{b}"] = rows
            res["trunk_ab"] = trunk_ab
            dump(f"trunk {n}_b{b}")

    dump("final")


if __name__ == "__main__":
    main()
