"""Round-2 BH micro-screen: mm_gate o8+rfd4_sfpu+blocking, mm_gres_tr x8+blocking, qkvg x8o8+blocking."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))

ap = argparse.ArgumentParser()
ap.add_argument("--m", type=int, default=16384)
ap.add_argument("--reps", type=int, default=6)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--out", default="")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402
ensure_p300_mesh_descriptor()
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import ttnn  # noqa: E402
from tt_bio import mm_gate as MG  # noqa: E402
from tt_bio import mm_gres as MGR  # noqa: E402
import clocksample  # noqa: E402

_DEV_ARCH = None


def emit(rec: dict) -> None:
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        with open(A.out, "a") as f:
            f.write(line + "\n")


def ckc(fid: str, fp32_dest: bool, approx: bool = False, l1_acc: bool = True):
    fm = {"hifi2": ttnn.MathFidelity.HiFi2, "lofi": ttnn.MathFidelity.LoFi}[fid]
    return ttnn.init_device_compute_kernel_config(
        _DEV_ARCH, math_fidelity=fm, math_approx_mode=approx,
        fp32_dest_acc_en=fp32_dest, packer_l1_acc=l1_acc,
    )


def up(t: torch.Tensor, dev, dtype):
    return ttnn.from_torch(
        t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def err_stats(got: torch.Tensor, ref: torch.Tensor) -> dict:
    g, r = got.float(), ref.float()
    denom = float(r.norm().item()) or 1e-12
    finite = bool(torch.isfinite(g).all().item())
    return {
        "rel_rms": round(float((g - r).norm().item()) / denom, 6),
        "max_abs": round(float((g - r).abs().max().item()), 6),
        "finite": finite,
    }


def bench_arms(dev, site: str, arms, ref_t, n_calls: int, tot_1350: float):
    ok = []
    for name, fn in arms:
        try:
            o = fn()
            ttnn.synchronize_device(dev)
            got = ttnn.to_torch(o).float()
            ttnn.deallocate(o)
            es = err_stats(got, ref_t)
            emit({"site": site, "arm": name, "event": "check", "vs_f32": es})
            if es["finite"]:
                ok.append((name, fn))
        except Exception as e:
            emit({"site": site, "arm": name, "event": "skip", "error": f"{type(e).__name__}: {str(e)[:200]}"})
    if not ok:
        return
    for _, fn in ok:
        o = fn(); ttnn.synchronize_device(dev); ttnn.deallocate(o)
    timings = {n: [] for n, _ in ok}
    clocks = {n: [] for n, _ in ok}
    with clocksample.during(period=0.5) as clk_box:
        for r in range(A.rounds):
            order = ok if r % 2 == 0 else list(reversed(ok))
            for name, fn in order:
                t0s = time.time()
                ms = []
                for _ in range(A.reps):
                    t0 = time.perf_counter()
                    o = fn()
                    ttnn.synchronize_device(dev)
                    ms.append((time.perf_counter() - t0) * 1e3)
                    ttnn.deallocate(o)
                t1s = time.time()
                timings[name].append(statistics.median(ms))
                xs = [x for x, ts in zip(clk_box.clocks.get(0, ()), clk_box.stamps.get(0, ())) if t0s <= ts <= t1s]
                sp = clocksample.spot()
                if sp and sp[0][0] is not None:
                    xs.append(sp[0][0])
                clocks[name].extend(xs)
    bm = statistics.median(timings["base"]) if "base" in timings else None
    bc = statistics.median(clocks["base"]) if "base" in clocks and clocks["base"] else None
    b1350 = bm * bc / 1350.0 if (bm and bc) else None
    rows = []
    for name, _ in ok:
        m = statistics.median(timings[name])
        c = statistics.median(clocks[name]) if clocks[name] else None
        a1350 = m * c / 1350.0 if c else None
        save = (b1350 - a1350) * n_calls if (b1350 and a1350) else 0.0
        pct = 100.0 * save / tot_1350 if tot_1350 else 0.0
        rows.append({"site": site, "arm": name, "event": "timing", "ms_call": round(m, 4),
                     "aiclk_med": round(c, 1) if c else None, "ms_at1350": round(a1350, 4) if a1350 else None,
                     "saved_ms_at1350": round(save, 2), "saved_pct_step": round(pct, 3)})
    rows.sort(key=lambda x: x["ms_at1350"] or x["ms_call"])
    for row in rows:
        emit(row)


def main():
    global _DEV_ARCH
    torch.manual_seed(42)
    M = A.m
    tot_1350 = {16384: 1614.30 * 1275 / 1350, 8192: 1556.19 * 1262 / 1350}.get(M, 1500.0)
    dev = ttnn.open_device(device_id=0)
    _DEV_ARCH = dev.arch()
    try:
        gs = dev.compute_with_storage_grid_size()
        grid = (int(gs.x), int(gs.y))

        # --- 1. mm_gate (o8 + rfd4_sfpu + blocking) ---
        K, N2 = 768, 6144
        x_t = torch.randn(M, K) * 0.5
        w_raw = torch.randn(N2, K) * (K ** -0.5)
        inner = N2 // 2
        w_g, w_a = w_raw[inner:].t().contiguous(), w_raw[:inner].t().contiguous()
        w12_t = MG.interleave(w_g, w_a, 32)
        ref_t = (x_t @ w_a) * F.silu(x_t @ w_g)
        x16, x8, w12_8 = up(x_t, dev, ttnn.bfloat16), up(x_t, dev, ttnn.bfloat8_b), up(w12_t, dev, ttnn.bfloat8_b)
        b_cfg = (4, 8, 6, 4, 1) if M >= 16384 else (2, 8, 6, 2, 2)
        def g_go(xt, cfg, fid, odt):
            return MG.gated(xt, w12_8, cfg, ckc(fid, True), grid, odt,
                            pair_interleave=True, rfd4_sfpu=True, gate_group=2)
        arms = [
            ("base", lambda: g_go(x16, b_cfg, "hifi2", ttnn.bfloat16)),
            ("lofi_bf16", lambda: g_go(x16, b_cfg, "lofi", ttnn.bfloat16)),
            ("o8_rfd4_hifi2", lambda: g_go(x16, b_cfg, "hifi2", ttnn.bfloat8_b)),
            ("o8_rfd4_lofi", lambda: g_go(x16, b_cfg, "lofi", ttnn.bfloat8_b)),
            ("x8_rfd4_lofi", lambda: g_go(x8, b_cfg, "lofi", ttnn.bfloat16)),
            ("x8o8_rfd4_hifi2", lambda: g_go(x8, b_cfg, "hifi2", ttnn.bfloat8_b)),
            ("x8o8_rfd4_lofi", lambda: g_go(x8, b_cfg, "lofi", ttnn.bfloat8_b)),
            ("o8_k12_4x6_lofi", lambda: g_go(x16, (4, 12, 6, 4, 1), "lofi", ttnn.bfloat8_b)),
            ("o8_k16_4x6_lofi", lambda: g_go(x16, (4, 16, 6, 4, 1), "lofi", ttnn.bfloat8_b)),
            ("o8_k24_4x6_lofi", lambda: g_go(x16, (4, 24, 6, 4, 1), "lofi", ttnn.bfloat8_b)),
            ("x8o8_k12_4x6_lofi", lambda: g_go(x8, (4, 12, 6, 4, 1), "lofi", ttnn.bfloat8_b)),
            ("x8o8_k16_4x6_lofi", lambda: g_go(x8, (4, 16, 6, 4, 1), "lofi", ttnn.bfloat8_b)),
            ("x8o8_k24_4x6_lofi", lambda: g_go(x8, (4, 24, 6, 4, 1), "lofi", ttnn.bfloat8_b)),
            ("x8o8_m8_k8_n6_lofi", lambda: g_go(x8, (8, 8, 6, 4, 1), "lofi", ttnn.bfloat8_b)),
            ("x8o8_m8_k12_n6_lofi", lambda: g_go(x8, (8, 12, 6, 4, 1), "lofi", ttnn.bfloat8_b)),
            ("x8o8_m4_k8_n10_lofi", lambda: g_go(x8, (4, 8, 10, 4, 1), "lofi", ttnn.bfloat8_b)),
            ("x8o8_m4_k8_n12_lofi", lambda: g_go(x8, (4, 8, 12, 4, 1), "lofi", ttnn.bfloat8_b)),
            ("x8o8_m6_k8_n6_lofi", lambda: g_go(x8, (6, 8, 6, 2, 2), "lofi", ttnn.bfloat8_b)),
            ("x8o8_m8_k8_n6_hifi2", lambda: g_go(x8, (8, 8, 6, 4, 1), "hifi2", ttnn.bfloat8_b)),
            ("x8o8_m4_k4_n6_lofi", lambda: g_go(x8, (4, 4, 6, 4, 1), "lofi", ttnn.bfloat8_b)),
            ("bf16_m8_k8_n6_lofi", lambda: g_go(x16, (8, 8, 6, 4, 1), "lofi", ttnn.bfloat16)),
            ("bf16_m4_k4_n6_lofi", lambda: g_go(x16, (4, 4, 6, 4, 1), "lofi", ttnn.bfloat16)),
        ]
        bench_arms(dev, "mm_gate_r2", arms, ref_t, 42, tot_1350)
        ttnn.deallocate(x16); ttnn.deallocate(x8); ttnn.deallocate(w12_8)

        # --- 2. mm_gres_tr (K=3072, N=768) ---
        K, N = 3072, 768
        x_t = torch.randn(M, K) * 0.5
        w_t = torch.randn(K, N) * (K ** -0.5)
        nt_rows = 4 if M >= 16384 else 8
        n_designs = max(1, (M // 32) // nt_rows)
        g_rows = ((n_designs + 31) // 32) * 32
        g_vals = torch.sigmoid(torch.randn(g_rows, 21504))
        g_t = g_vals.repeat_interleave(32, dim=0).view(1, 1, g_rows * 32, 21504)
        g_row = g_vals[:n_designs, :N].repeat_interleave(nt_rows * 32, dim=0)[:M]
        r_t = torch.randn(M, N) * 0.5
        ref_t = r_t + g_row * (x_t @ w_t)
        x16, x8, w8 = up(x_t, dev, ttnn.bfloat16), up(x_t, dev, ttnn.bfloat8_b), up(w_t, dev, ttnn.bfloat8_b)
        g16, r16 = up(g_t, dev, ttnn.bfloat16), up(r_t, dev, ttnn.bfloat16)
        bp = (g16, 0, 1, 0, nt_rows)
        def gr(xt, cfg, fid, fp32_d):
            return MGR.matmul_gate_add(xt, w8, None, None, r16, cfg, grid, ckc(fid, fp32_d),
                                       out_dtype=ttnn.bfloat16, transpose=True, bcast_packed=bp)
        arms = [
            ("base", lambda: gr(x16, (8, 4, 4, 2, 2), "hifi2", True)),
            ("m12_k16_nb3_f16_lofi", lambda: gr(x16, (12, 16, 3, 2, 3), "lofi", False)),
            ("m12_k16_nb3_fp32_lofi", lambda: gr(x16, (12, 16, 3, 4, 1), "lofi", True)),
            ("x8_m12_k16_nb3_f16_lofi", lambda: gr(x8, (12, 16, 3, 2, 3), "lofi", False)),
            ("x8_m12_k24_nb3_f16_lofi", lambda: gr(x8, (12, 24, 3, 2, 3), "lofi", False)),
            ("x8_m16_k24_nb3_f16_lofi", lambda: gr(x8, (16, 24, 3, 2, 3), "lofi", False)),
            ("x8_m8_k16_nb3_f16_lofi", lambda: gr(x8, (8, 16, 3, 2, 3), "lofi", False)),
            ("x8_m8_k24_nb3_f16_lofi", lambda: gr(x8, (8, 24, 3, 2, 3), "lofi", False)),
            ("x8_m12_k16_nb3_fp32_lofi", lambda: gr(x8, (12, 16, 3, 4, 1), "lofi", True)),
            ("x8_m12_k24_nb3_fp32_lofi", lambda: gr(x8, (12, 24, 3, 4, 1), "lofi", True)),
            ("x8_m16_k16_nb3_fp32_lofi", lambda: gr(x8, (16, 16, 3, 4, 1), "lofi", True)),
            ("x8_m8_k16_nb3_fp32_lofi", lambda: gr(x8, (8, 16, 3, 4, 1), "lofi", True)),
            ("x8_m12_k16_nb3_f16_hifi2", lambda: gr(x8, (12, 16, 3, 2, 3), "hifi2", False)),
            ("x8_m12_k16_nb3_fp32_hifi2", lambda: gr(x8, (12, 16, 3, 4, 1), "hifi2", True)),
            ("x8_m12_k32_nb3_f16_lofi", lambda: gr(x8, (12, 32, 3, 2, 3), "lofi", False)),
        ]
        bench_arms(dev, "mm_gres_tr_r2", arms, ref_t, 39, tot_1350)
        for t in (x16, x8, w8, g16, r16):
            ttnn.deallocate(t)

        # --- 3. qkvg (K=768, N=3072) ---
        K, N = 768, 3072
        x_t = torch.randn(M, K) * 0.5
        w_t = torch.randn(K, N) * (K ** -0.5)
        b_t = torch.randn(1, N) * 0.1
        ref_t = x_t @ w_t + b_t
        x16, x8 = up(x_t, dev, ttnn.bfloat16), up(x_t, dev, ttnn.bfloat8_b)
        w8, b16 = up(w_t, dev, ttnn.bfloat8_b), up(b_t, dev, ttnn.bfloat16)
        def mm(xt, cfg_t, fid, odt):
            mb, kb, nb, sh, sw = cfg_t
            mc = ttnn.MinimalMatmulConfig(M_block_size=mb, K_block_size=kb, N_block_size=nb,
                                          subblock_h=sh, subblock_w=sw,
                                          compute_with_storage_grid_size=ttnn.CoreCoord(*grid))
            return ttnn.experimental.minimal_matmul(xt, w8, bias_tensor=b16, dtype=odt,
                                                    compute_kernel_config=ckc(fid, False), config=mc)
        arms = [
            ("base", lambda: mm(x16, (4, 4, 6, 2, 2), "hifi2", ttnn.bfloat16)),
            ("o8_n10_m16_k4_lofi", lambda: mm(x16, (16, 4, 10, 4, 2), "lofi", ttnn.bfloat8_b)),
            ("o8_n10_m16_k8_lofi", lambda: mm(x16, (16, 8, 10, 4, 2), "lofi", ttnn.bfloat8_b)),
            ("o8_n10_m16_k8_hifi2", lambda: mm(x16, (16, 8, 10, 4, 2), "hifi2", ttnn.bfloat8_b)),
            ("x8o8_n10_m16_k4_lofi", lambda: mm(x8, (16, 4, 10, 4, 2), "lofi", ttnn.bfloat8_b)),
            ("x8o8_n10_m16_k8_lofi", lambda: mm(x8, (16, 8, 10, 4, 2), "lofi", ttnn.bfloat8_b)),
            ("x8o8_n10_m16_k12_lofi", lambda: mm(x8, (16, 12, 10, 4, 2), "lofi", ttnn.bfloat8_b)),
            ("x8o8_n10_m16_k8_hifi2", lambda: mm(x8, (16, 8, 10, 4, 2), "hifi2", ttnn.bfloat8_b)),
            ("x8o8_n12_m16_k8_lofi", lambda: mm(x8, (16, 8, 12, 4, 2), "lofi", ttnn.bfloat8_b)),
            ("x8o8_n10_m12_k8_lofi", lambda: mm(x8, (12, 8, 10, 4, 2), "lofi", ttnn.bfloat8_b)),
            ("x8o8_n10_m12_k12_lofi", lambda: mm(x8, (12, 12, 10, 4, 2), "lofi", ttnn.bfloat8_b)),
            ("x8o8_n10_m24_k8_lofi", lambda: mm(x8, (24, 8, 10, 4, 2), "lofi", ttnn.bfloat8_b)),
            ("x8o8_n10_m24_k4_lofi", lambda: mm(x8, (24, 4, 10, 4, 2), "lofi", ttnn.bfloat8_b)),
        ]
        bench_arms(dev, "qkvg_r2", arms, ref_t, 42, tot_1350)
        for t in (x16, x8, w8, b16):
            ttnn.deallocate(t)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
