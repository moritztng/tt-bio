"""Standalone Blackhole micro-screen for RFD4 token-track W8 HiFi2 matmuls (`mm_gate`, `mm_gres`, `qkvg`).

Measures exact single-call latency (interleaved forward/reverse rounds, synced, warmed, AICLK sampled during
every round) and numerical deviation vs `base` (`float32` matmul reference and `base` arm) for:
  1. `mm_gate.gated` (`fc_xg`: `[M, 768] @ [768, 6144] -> [M, 3072]`, `n=42`)
  2. `mm_gres.matmul_gate_add` (`tr_bf16`: `[M, 3072] @ [3072, 768]`, `n=39`; `tr_fp32`, `n=3`; `attn`: `[M, 768] @ [768, 768]`, `n=42`)
  3. `ttnn.experimental.minimal_matmul` (`qkvg`: `[M, 768] @ [768, 3072]`, `n=42`)

usage:
  TT_VISIBLE_DEVICES=0 timeout 900 /home/ttuser/tt-bio-dev/env/bin/python \\
      perf/rfd4/bh_tok_w8/screen_tok_w8.py --m 16384 --out out_128b128.jsonl
"""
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
ap.add_argument("--m", type=int, default=16384, help="16384=128b128, 8192=256b32, 2048=512b4")
ap.add_argument("--reps", type=int, default=12)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--sites", default="mm_gate,mm_gres_tr,mm_gres_attn,mm_gres_tr_fp32,qkvg")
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


def emit(rec: dict) -> None:
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        with open(A.out, "a") as f:
            f.write(line + "\n")


_DEV_ARCH = None


def ckc(fid: str, fp32_dest: bool, approx: bool = False, l1_acc: bool = True):
    fm = {"hifi2": ttnn.MathFidelity.HiFi2, "lofi": ttnn.MathFidelity.LoFi, "hifi4": ttnn.MathFidelity.HiFi4}[fid]
    return ttnn.init_device_compute_kernel_config(
        _DEV_ARCH,
        math_fidelity=fm,
        math_approx_mode=approx,
        fp32_dest_acc_en=fp32_dest,
        packer_l1_acc=l1_acc,
    )


def up(t: torch.Tensor, dev, dtype):
    return ttnn.from_torch(
        t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def err_stats(got: torch.Tensor, ref: torch.Tensor) -> dict:
    g = got.float()
    r = ref.float()
    diff = g - r
    denom = float(r.norm().item()) or 1e-12
    rel = float(diff.norm().item()) / denom
    mx = float(diff.abs().max().item())
    finite = bool(torch.isfinite(g).all().item())
    cos = float(F.cosine_similarity(g.flatten(), r.flatten(), dim=0).item()) if finite else 0.0
    return {"rel_rms": round(rel, 6), "max_abs": round(mx, 6), "cos": round(cos, 7), "finite": finite}


def bench_arms(dev, site: str, arms: list[tuple[str, callable]], ref_t: torch.Tensor, base_t: torch.Tensor | None = None,
               n_calls: int = 42, tot_ms: float = 1614.30):
    emit({"site": site, "event": "start", "m": A.m, "n_arms": len(arms)})
    ok_arms = []
    out_cache = {}
    for name, fn in arms:
        try:
            # Cold compile + parity check
            out = fn()
            ttnn.synchronize_device(dev)
            got = ttnn.to_torch(out).float()
            ttnn.deallocate(out)
            es_ref = err_stats(got, ref_t)
            rec = {"site": site, "arm": name, "event": "check", "vs_f32": es_ref}
            if base_t is not None:
                rec["vs_base"] = err_stats(got, base_t)
            if name == "base":
                base_t = got
                rec["vs_base"] = {"rel_rms": 0.0, "max_abs": 0.0, "cos": 1.0, "finite": es_ref["finite"]}
            out_cache[name] = es_ref["finite"]
            emit(rec)
            if es_ref["finite"]:
                ok_arms.append((name, fn))
        except Exception as e:
            emit({"site": site, "arm": name, "event": "skip", "error": f"{type(e).__name__}: {str(e)[:240]}"})

    if not ok_arms:
        return

    # Warm all ok arms once more
    for _, fn in ok_arms:
        o = fn()
        ttnn.synchronize_device(dev)
        ttnn.deallocate(o)

    timings: dict[str, list[float]] = {n: [] for n, _ in ok_arms}
    clocks: dict[str, list[float]] = {n: [] for n, _ in ok_arms}
    with clocksample.during(period=0.5) as clk_box:
        for r in range(A.rounds):
            order = ok_arms if r % 2 == 0 else list(reversed(ok_arms))
            for name, fn in order:
                t_start = time.time()
                ms = []
                for _ in range(A.reps):
                    t0 = time.perf_counter()
                    o = fn()
                    ttnn.synchronize_device(dev)
                    ms.append((time.perf_counter() - t0) * 1e3)
                    ttnn.deallocate(o)
                t_end = time.time()
                med = statistics.median(ms)
                timings[name].append(med)
                # Prefer background samples inside [t_start, t_end]; always append a calling-thread spot reading
                # because tight synchronize_device loops can starve the background sampler on the GIL.
                xs = [
                    x for x, ts in zip(clk_box.clocks.get(0, ()), clk_box.stamps.get(0, ()))
                    if t_start <= ts <= t_end
                ]
                sp = clocksample.spot()
                if sp and sp[0][0] is not None:
                    xs.append(sp[0][0])
                clocks[name].extend(xs)

    # Summarize
    base_med = statistics.median(timings["base"]) if "base" in timings and timings["base"] else None
    base_clk = statistics.median(clocks["base"]) if "base" in clocks and clocks["base"] else None
    base_1350 = (base_med * base_clk / 1350.0) if (base_med and base_clk) else None
    rows = []
    for name, _ in ok_arms:
        med = statistics.median(timings[name])
        clk = statistics.median(clocks[name]) if clocks[name] else None
        at1350 = (med * clk / 1350.0) if clk else None
        d_ms = (base_med - med) * n_calls if base_med else 0.0
        d_1350_ms = (base_1350 - at1350) * n_calls if (base_1350 and at1350) else 0.0
        d_pct = 100.0 * d_1350_ms / tot_ms if tot_ms else 0.0
        row = {
            "site": site, "arm": name, "event": "timing",
            "ms_call": round(med, 4),
            "all_rounds": [round(x, 4) for x in timings[name]],
            "aiclk_med": round(clk, 1) if clk else None,
            "ms_at1350": round(at1350, 4) if at1350 else None,
            "saved_ms_raw": round(d_ms, 2),
            "saved_ms_at1350": round(d_1350_ms, 2),
            "saved_pct_step": round(d_pct, 3),
        }
        rows.append(row)
        emit(row)
    rows.sort(key=lambda r: r["ms_at1350"] or r["ms_call"])
    emit({"site": site, "event": "best", "top3": [(r["arm"], r["ms_call"], r["ms_at1350"], r["saved_pct_step"]) for r in rows[:3]]})


def main():
    torch.manual_seed(42)
    sites = set(s.strip() for s in A.sites.split(",") if s.strip())
    M = A.m
    # Tot step ms @ ~1275 / 1262 / 1206 MHz -> normalize to 1350 MHz for % estimates
    tot_1350 = {16384: 1614.30 * 1275 / 1350, 8192: 1556.19 * 1262 / 1350, 2048: 798.10 * 1206 / 1350}.get(M, 1500.0)

    dev = ttnn.open_device(device_id=0)
    global _DEV_ARCH
    _DEV_ARCH = dev.arch()
    try:
        gs = dev.compute_with_storage_grid_size()
        grid = (int(gs.x), int(gs.y))
        emit({"event": "device", "grid": grid, "m": M, "overlay": os.environ.get("TT_BIO_METAL_OVERLAY", "")})

        # --- 1. mm_gate (fc_xg: [M, 768] @ [768, 6144] -> [M, 3072]) ---
        if "mm_gate" in sites:
            K, N2 = 768, 6144
            x_t = torch.randn(M, K) * 0.5
            w_raw = torch.randn(N2, K) * (K ** -0.5)
            inner = N2 // 2
            w_g = w_raw[inner:].t().contiguous()
            w_a = w_raw[:inner].t().contiguous()
            w12_t = MG.interleave(w_g, w_a, 32)
            # CPU ref: a * silu(g)
            ref_t = (x_t @ w_a) * F.silu(x_t @ w_g)
            x16 = up(x_t, dev, ttnn.bfloat16)
            x8 = up(x_t, dev, ttnn.bfloat8_b)
            w12_8 = up(w12_t, dev, ttnn.bfloat8_b)
            base_cfg = (4, 8, 6, 4, 1) if M >= 16384 else (2, 8, 6, 2, 2)
            base_f16_cfg = (4, 8, 6, 2, 4) if M >= 16384 else (2, 8, 6, 2, 4)
            arms = [
                ("base", lambda: MG.gated(x16, w12_8, base_cfg, ckc("hifi2", True), grid, ttnn.bfloat16, pair_interleave=True, rfd4_sfpu=True, gate_group=2)),
                ("lofi_fp32", lambda: MG.gated(x16, w12_8, base_cfg, ckc("lofi", True), grid, ttnn.bfloat16, pair_interleave=True, rfd4_sfpu=True, gate_group=2)),
                ("f16_hifi2", lambda: MG.gated(x16, w12_8, base_f16_cfg, ckc("hifi2", False), grid, ttnn.bfloat16, pair_interleave=True, rfd4_sfpu=False, gate_group=4)),
                ("f16_lofi", lambda: MG.gated(x16, w12_8, base_f16_cfg, ckc("lofi", False), grid, ttnn.bfloat16, pair_interleave=True, rfd4_sfpu=False, gate_group=4)),
                ("f16_lofi_gg2", lambda: MG.gated(x16, w12_8, base_f16_cfg, ckc("lofi", False), grid, ttnn.bfloat16, pair_interleave=True, rfd4_sfpu=False, gate_group=2)),
                ("o8_base_hifi2", lambda: MG.gated(x16, w12_8, base_cfg, ckc("hifi2", True), grid, ttnn.bfloat8_b, pair_interleave=True, rfd4_sfpu=False, gate_group=2)),
                ("o8_f16_hifi2", lambda: MG.gated(x16, w12_8, base_f16_cfg, ckc("hifi2", False), grid, ttnn.bfloat8_b, pair_interleave=True, rfd4_sfpu=False, gate_group=4)),
                ("o8_f16_lofi", lambda: MG.gated(x16, w12_8, base_f16_cfg, ckc("lofi", False), grid, ttnn.bfloat8_b, pair_interleave=True, rfd4_sfpu=False, gate_group=4)),
                ("x8_base_hifi2", lambda: MG.gated(x8, w12_8, base_cfg, ckc("hifi2", True), grid, ttnn.bfloat16, pair_interleave=True, rfd4_sfpu=True, gate_group=2)),
                ("x8o8_f16_lofi", lambda: MG.gated(x8, w12_8, base_f16_cfg, ckc("lofi", False), grid, ttnn.bfloat8_b, pair_interleave=True, rfd4_sfpu=False, gate_group=4)),
            ]
            if M >= 16384:
                arms += [
                    ("kb12_fp32_lofi_4x6", lambda: MG.gated(x16, w12_8, (4, 12, 6, 4, 1), ckc("lofi", True), grid, ttnn.bfloat16, pair_interleave=True, rfd4_sfpu=True, gate_group=2)),
                    ("kb12_f16_lofi_4x6", lambda: MG.gated(x16, w12_8, (4, 12, 6, 2, 3), ckc("lofi", False), grid, ttnn.bfloat16, pair_interleave=True, rfd4_sfpu=False, gate_group=3)),
                    ("m13_k8_n6_fp32_hifi2", lambda: MG.gated(x16, w12_8, (13, 8, 6, 1, 3), ckc("hifi2", True), grid, ttnn.bfloat16, pair_interleave=True, rfd4_sfpu=True, gate_group=2)),
                    ("m13_k8_n6_fp32_lofi", lambda: MG.gated(x16, w12_8, (13, 8, 6, 1, 3), ckc("lofi", True), grid, ttnn.bfloat16, pair_interleave=True, rfd4_sfpu=True, gate_group=2)),
                    ("m13_k8_n6_f16_lofi", lambda: MG.gated(x16, w12_8, (13, 8, 6, 1, 6), ckc("lofi", False), grid, ttnn.bfloat16, pair_interleave=True, rfd4_sfpu=False, gate_group=3)),
                    ("o8_m13_k8_n6_f16_lofi", lambda: MG.gated(x16, w12_8, (13, 8, 6, 1, 6), ckc("lofi", False), grid, ttnn.bfloat8_b, pair_interleave=True, rfd4_sfpu=False, gate_group=3)),
                    ("kb24_fp32_lofi_6x6", lambda: MG.gated(x16, w12_8, (6, 24, 6, 2, 2), ckc("lofi", True), grid, ttnn.bfloat16, pair_interleave=True, rfd4_sfpu=True, gate_group=2)),
                    ("kb24_f16_lofi_6x6", lambda: MG.gated(x16, w12_8, (6, 24, 6, 2, 3), ckc("lofi", False), grid, ttnn.bfloat16, pair_interleave=True, rfd4_sfpu=False, gate_group=3)),
                    ("kb24_f16_hifi2_6x6", lambda: MG.gated(x16, w12_8, (6, 24, 6, 2, 3), ckc("hifi2", False), grid, ttnn.bfloat16, pair_interleave=True, rfd4_sfpu=False, gate_group=3)),
                    ("o8_kb24_f16_lofi_6x6", lambda: MG.gated(x16, w12_8, (6, 24, 6, 2, 3), ckc("lofi", False), grid, ttnn.bfloat8_b, pair_interleave=True, rfd4_sfpu=False, gate_group=3)),
                    ("x8o8_kb24_f16_lofi_9x6", lambda: MG.gated(x8, w12_8, (9, 24, 6, 3, 2), ckc("lofi", False), grid, ttnn.bfloat8_b, pair_interleave=True, rfd4_sfpu=False, gate_group=3)),
                    ("x8o8_kb24_f16_hifi2_9x6", lambda: MG.gated(x8, w12_8, (9, 24, 6, 3, 2), ckc("hifi2", False), grid, ttnn.bfloat8_b, pair_interleave=True, rfd4_sfpu=False, gate_group=3)),
                    ("x8o8_m13_k12_n6_f16_lofi", lambda: MG.gated(x8, w12_8, (13, 12, 6, 1, 6), ckc("lofi", False), grid, ttnn.bfloat8_b, pair_interleave=True, rfd4_sfpu=False, gate_group=3)),
                ]
            else:
                arms += [
                    ("kb24_fp32_lofi_4x6", lambda: MG.gated(x16, w12_8, (4, 24, 6, 2, 2), ckc("lofi", True), grid, ttnn.bfloat16, pair_interleave=True, rfd4_sfpu=True, gate_group=2)),
                    ("kb24_f16_lofi_4x6", lambda: MG.gated(x16, w12_8, (4, 24, 6, 2, 3), ckc("lofi", False), grid, ttnn.bfloat16, pair_interleave=True, rfd4_sfpu=False, gate_group=3)),
                    ("kb24_f16_lofi_9x6", lambda: MG.gated(x16, w12_8, (9, 24, 6, 3, 2), ckc("lofi", False), grid, ttnn.bfloat16, pair_interleave=True, rfd4_sfpu=False, gate_group=3)),
                    ("o8_kb24_f16_lofi_9x6", lambda: MG.gated(x16, w12_8, (9, 24, 6, 3, 2), ckc("lofi", False), grid, ttnn.bfloat8_b, pair_interleave=True, rfd4_sfpu=False, gate_group=3)),
                    ("x8o8_kb24_f16_lofi_9x6", lambda: MG.gated(x8, w12_8, (9, 24, 6, 3, 2), ckc("lofi", False), grid, ttnn.bfloat8_b, pair_interleave=True, rfd4_sfpu=False, gate_group=3)),
                ]
            bench_arms(dev, "mm_gate", arms, ref_t, n_calls=42, tot_ms=tot_1350)
            ttnn.deallocate(x16); ttnn.deallocate(x8); ttnn.deallocate(w12_8)

        # --- 2. mm_gres ---
        def run_gres_site(label: str, K: int, N: int, resid_dt, n_calls: int):
            x_t = torch.randn(M, K) * 0.5
            w_t = torch.randn(K, N) * (K ** -0.5)
            b_t = torch.randn(1, N) * 0.1 if label == "mm_gres_attn" else None
            # Realistic bcast_packed: 128b128 -> B=128, nt_rows=4; 256b32 -> B=32, nt_rows=8; 512b4 -> B=4, nt_rows=16
            nt_rows = {16384: 4, 8192: 8, 2048: 16}.get(M, 4)
            n_designs = max(1, (M // 32) // nt_rows)
            g_rows = ((n_designs + 31) // 32) * 32
            # Broadcast gate tile-row d has the same row value repeated across all 32 rows of the tile (matches kernel)
            g_vals = torch.sigmoid(torch.randn(g_rows, 21504))
            g_t = g_vals.repeat_interleave(32, dim=0).view(1, 1, g_rows * 32, 21504)
            col_off = 0
            g_row = g_vals[:n_designs, col_off * 32:(col_off + N // 32) * 32].repeat_interleave(nt_rows * 32, dim=0)[:M]
            r_t = torch.randn(M, N) * 0.5
            proj = x_t @ w_t + (b_t if b_t is not None else 0.0)
            ref_t = r_t + g_row * proj
            x16 = up(x_t, dev, ttnn.bfloat16)
            x8 = up(x_t, dev, ttnn.bfloat8_b)
            w8 = up(w_t, dev, ttnn.bfloat8_b)
            b16 = up(b_t, dev, ttnn.bfloat16) if b_t is not None else None
            g16 = up(g_t, dev, ttnn.bfloat16)
            r_d = up(r_t, dev, resid_dt)
            bp = (g16, 0, 1, col_off, nt_rows)
            dual_lo = ttnn.bfloat16 if resid_dt == ttnn.float32 else None
            # Helper
            def go(xt, cfg, fid, fp32_d, tr=True):
                res = MGR.matmul_gate_add(xt, w8, b16, None, r_d, cfg, grid, ckc(fid, fp32_d),
                                          out_dtype=resid_dt, transpose=tr, low_dtype=dual_lo, bcast_packed=bp)
                if isinstance(res, tuple):
                    ttnn.deallocate(res[1])
                    return res[0]
                return res
            arms = [
                ("base", lambda: go(x16, (8, 4, 4, 2, 2), "hifi2", True)),
                ("lofi_fp32", lambda: go(x16, (8, 4, 4, 2, 2), "lofi", True)),
                ("f16_hifi2", lambda: go(x16, (8, 4, 4, 2, 4), "hifi2", False)),
                ("f16_lofi", lambda: go(x16, (8, 4, 4, 2, 4), "lofi", False)),
                ("nb3_fp32_hifi2", lambda: go(x16, (8, 4, 3, 4, 1), "hifi2", True)),
                ("nb3_fp32_lofi", lambda: go(x16, (8, 4, 3, 4, 1), "lofi", True)),
                ("nb3_f16_hifi2", lambda: go(x16, (8, 4, 3, 2, 3), "hifi2", False)),
                ("nb3_f16_lofi", lambda: go(x16, (8, 4, 3, 2, 3), "lofi", False)),
                ("m16_k4_nb3_f16_lofi", lambda: go(x16, (16, 4, 3, 2, 3), "lofi", False)),
                ("m16_k8_nb3_f16_hifi2", lambda: go(x16, (16, 8, 3, 2, 3), "hifi2", False)),
                ("m16_k8_nb3_f16_lofi", lambda: go(x16, (16, 8, 3, 2, 3), "lofi", False)),
                ("m16_k8_nb3_fp32_lofi", lambda: go(x16, (16, 8, 3, 4, 1), "lofi", True)),
                ("m12_k8_nb3_f16_lofi", lambda: go(x16, (12, 8, 3, 2, 3), "lofi", False)),
                ("m12_k12_nb3_f16_lofi", lambda: go(x16, (12, 12, 3, 2, 3), "lofi", False)),
                ("x8_base_hifi2", lambda: go(x8, (8, 4, 4, 2, 2), "hifi2", True)),
                ("x8_m16_k8_nb3_f16_hifi2", lambda: go(x8, (16, 8, 3, 2, 3), "hifi2", False)),
                ("x8_m16_k8_nb3_f16_lofi", lambda: go(x8, (16, 8, 3, 2, 3), "lofi", False)),
                ("x8_m16_k12_nb3_f16_hifi2", lambda: go(x8, (16, 12, 3, 2, 3), "hifi2", False)),
                ("x8_m16_k12_nb3_f16_lofi", lambda: go(x8, (16, 12, 3, 2, 3), "lofi", False)),
                ("x8_m16_k12_nb3_fp32_lofi", lambda: go(x8, (16, 12, 3, 4, 1), "lofi", True)),
            ]
            if label == "mm_gres_tr":
                arms += [
                    ("x8_m16_k16_nb3_f16_lofi", lambda: go(x8, (16, 16, 3, 2, 3), "lofi", False)),
                    ("x8_m12_k16_nb3_f16_lofi", lambda: go(x8, (12, 16, 3, 2, 3), "lofi", False)),
                ]
            if resid_dt == ttnn.float32:
                # fp32 residual keeps fp32_dest=True for accuracy
                arms = [(n, f) for n, f in arms if "f16" not in n]
            bench_arms(dev, label, arms, ref_t, n_calls=n_calls, tot_ms=tot_1350)
            for t in (x16, x8, w8, g16, r_d):
                ttnn.deallocate(t)
            if b16 is not None:
                ttnn.deallocate(b16)

        if "mm_gres_tr" in sites:
            run_gres_site("mm_gres_tr", 3072, 768, ttnn.bfloat16, 39)
        if "mm_gres_tr_fp32" in sites:
            run_gres_site("mm_gres_tr_fp32", 3072, 768, ttnn.float32, 3)
        if "mm_gres_attn" in sites:
            run_gres_site("mm_gres_attn", 768, 768, ttnn.bfloat16, 42)

        # --- 3. qkvg (experimental.minimal_matmul: [M, 768] @ [768, 3072] -> [M, 3072]) ---
        if "qkvg" in sites:
            K, N = 768, 3072
            x_t = torch.randn(M, K) * 0.5
            w_t = torch.randn(K, N) * (K ** -0.5)
            b_t = torch.randn(1, N) * 0.1
            ref_t = x_t @ w_t + b_t
            x16 = up(x_t, dev, ttnn.bfloat16)
            x8 = up(x_t, dev, ttnn.bfloat8_b)
            w8 = up(w_t, dev, ttnn.bfloat8_b)
            b16 = up(b_t, dev, ttnn.bfloat16)
            def mm(xt, cfg_t, fid, fp32_d, odt=ttnn.bfloat16):
                mb, kb, nb, sh, sw = cfg_t
                mc = ttnn.MinimalMatmulConfig(M_block_size=mb, K_block_size=kb, N_block_size=nb,
                                              subblock_h=sh, subblock_w=sw,
                                              compute_with_storage_grid_size=ttnn.CoreCoord(*grid))
                return ttnn.experimental.minimal_matmul(xt, w8, bias_tensor=b16, dtype=odt,
                                                        compute_kernel_config=ckc(fid, fp32_d), config=mc)
            arms = [
                ("base", lambda: mm(x16, (4, 4, 6, 2, 2), "hifi2", False)),
                ("lofi", lambda: mm(x16, (4, 4, 6, 2, 2), "lofi", False)),
                ("bh_hifi2", lambda: mm(x16, (8, 8, 8, 2, 4), "hifi2", False)),
                ("bh_lofi", lambda: mm(x16, (8, 8, 8, 2, 4), "lofi", False)),
                ("n10_m8_k4_hifi2", lambda: mm(x16, (8, 4, 10, 4, 2), "hifi2", False)),
                ("n10_m8_k4_lofi", lambda: mm(x16, (8, 4, 10, 4, 2), "lofi", False)),
                ("n10_m8_k8_lofi", lambda: mm(x16, (8, 8, 10, 4, 2), "lofi", False)),
                ("n10_m12_k4_hifi2", lambda: mm(x16, (12, 4, 10, 4, 2), "hifi2", False)),
                ("n10_m12_k4_lofi", lambda: mm(x16, (12, 4, 10, 4, 2), "lofi", False)),
                ("n10_m12_k6_lofi", lambda: mm(x16, (12, 6, 10, 4, 2), "lofi", False)),
                ("o8_n10_m12_k6_lofi", lambda: mm(x16, (12, 6, 10, 4, 2), "lofi", False, ttnn.bfloat8_b)),
                ("o8_n10_m16_k4_lofi", lambda: mm(x16, (16, 4, 10, 4, 2), "lofi", False, ttnn.bfloat8_b)),
                ("x8_n10_m12_k8_lofi", lambda: mm(x8, (12, 8, 10, 4, 2), "lofi", False)),
                ("x8o8_n10_m16_k8_lofi", lambda: mm(x8, (16, 8, 10, 4, 2), "lofi", False, ttnn.bfloat8_b)),
            ]
            bench_arms(dev, "qkvg", arms, ref_t, n_calls=42, tot_ms=tot_1350)
            for t in (x16, x8, w8, b16):
                ttnn.deallocate(t)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
