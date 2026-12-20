"""Device parity and micro-benchmark probe for `tok_fc_mm_gate` (pairwise `mm_gate.gated` + `rfd4_sfpu`).

Compares shipped `fc_xg (minimal_matmul) + swiglu_packed` against pairwise-interleaved `mm_gate.gated`
across fp32+rfd4_sfpu and bf16+group4 block configs at BH 128 b64 (`8192 x 768 x 6144 -> 8192 x 3072`).
Checks every arm against a float64 host reference (`rel_l2`, `max_abs`, `finite`) and times synced warm
median latency per call (delta * 42 = projected ms/step at depth 3).

Usage: TT_VISIBLE_DEVICES=<card> python probe_mm_gate.py
"""
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import ttnn  # noqa: E402

from tt_bio import mm_gate as MG  # noqa: E402
from tt_bio import tenstorrent as T  # noqa: E402
from tt_bio.rfd4 import swiglu_fused as SF  # noqa: E402


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


def bench(dev, fn, warm=3, iters=15):
    for _ in range(warm):
        y = fn()
        ttnn.deallocate(y)
    ttnn.synchronize_device(dev)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        y = fn()
        ttnn.synchronize_device(dev)
        t1 = time.perf_counter()
        ttnn.deallocate(y)
        ts.append((t1 - t0) * 1e6)
    return statistics.median(ts)


def _read_aiclk_mhz():
    import json, subprocess
    try:
        out = subprocess.check_output(["tt-smi", "-s"], text=True, timeout=5, stderr=subprocess.DEVNULL)
        d = json.loads(out)
        vals = [int(str(x.get("telemetry", {}).get("aiclk", "")).strip())
                for x in d.get("device_info", [])
                if str(x.get("telemetry", {}).get("aiclk", "")).strip().isdigit()]
        return vals or None
    except Exception:
        return None


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=("bh", "wh"), default="bh")
    ap.add_argument("--m", type=int, default=0)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--h", type=int, default=0)
    args = ap.parse_args()

    dev = T.get_device()
    gs = dev.compute_with_storage_grid_size()
    grid = (int(gs.x), int(gs.y))
    if args.preset == "wh":
        m, k, h = args.m or 1408, args.k or 768, args.h or 3072
    else:
        m, k, h = args.m or 8192, args.k or 768, args.h or 3072
    print(f"PROBE_MM_GATE preset={args.preset} grid={grid} shape=({m},{k},{2*h})->{h} aiclk_start={_read_aiclk_mhz()}")

    g = torch.Generator().manual_seed(42)
    x_h = torch.randn(m, k, generator=g, dtype=torch.bfloat16) * 0.5
    wa_h = torch.randn(k, h, generator=g, dtype=torch.bfloat16) * 0.05
    wg_h = torch.randn(k, h, generator=g, dtype=torch.bfloat16) * 0.05
    w_packed_h = torch.cat([wa_h, wg_h], dim=1).contiguous()
    w_pair_h = MG.interleave(wg_h, wa_h, 32).contiguous()

    # float64 reference
    a_ref = x_h.double() @ wa_h.double()
    g_ref = x_h.double() @ wg_h.double()
    ref = a_ref * F.silu(g_ref)

    tx = ttnn.from_torch(x_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    tw_pk = ttnn.from_torch(w_packed_h, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    tw_pr = ttnn.from_torch(w_pair_h, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)

    ckc_f16 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True,
    )
    ckc_f32 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    ckc_f32_lofi = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    ckc_f16_lofi = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True,
    )

    # Shipped baseline(s): minimal_matmul + swiglu_packed
    def _make_base(cfg, ckc):
        mm_cfg = ttnn.MinimalMatmulConfig(
            M_block_size=cfg[0], K_block_size=cfg[1], N_block_size=cfg[2],
            subblock_h=cfg[3], subblock_w=cfg[4],
            compute_with_storage_grid_size=ttnn.CoreCoord(*grid),
        )
        def _fn():
            xg = ttnn.experimental.minimal_matmul(tx, tw_pk, dtype=ttnn.bfloat16, compute_kernel_config=ckc, config=mm_cfg)
            out = SF.swiglu_fwd_packed(xg)
            ttnn.deallocate(xg)
            return out
        return _fn

    if args.preset == "wh":
        base_arms = [
            ("wh_ship_4x4x8_f16",  (4, 4, 8, 2, 2),   ckc_f16),
            ("wh_wide_11x4x12_f16", (11, 4, 12, 1, 4), ckc_f16),
            ("wh_wide_11x4x12_f32", (11, 4, 12, 1, 4), ckc_f32),
        ]
    else:
        base_arms = [("ship_4x4x8_f16", (4, 4, 8, 2, 2), ckc_f16)]

    ship_us = None
    ship_err = None
    for blabel, bcfg, bckc in base_arms:
        bfn = _make_base(bcfg, bckc)
        bout = bfn()
        bh = ttnn.to_torch(bout).float()
        ttnn.deallocate(bout)
        berr = rel(bh, ref)
        bus = bench(dev, bfn)
        print(f"BASE {blabel:22s} us={bus:6.1f} rel_f64={berr:.4e}")
        # Reference for deltas: tok_mm_wide f16 on WH, shipped 4x4x8 f16 on BH.
        if ship_us is None or blabel == "wh_wide_11x4x12_f16":
            ship_us, ship_err = bus, berr

    if args.preset == "wh":
        cands = [
            ("f32_rfd4_5x4x12",   (5, 4, 12, 1, 4),  ckc_f32, True,  2),
            ("f32_rfd4_5x4x12_s2", (5, 4, 12, 1, 2), ckc_f32, True,  2),
            ("f32_rfd4_5x8x12",   (5, 8, 12, 1, 4),  ckc_f32, True,  2),
            ("f32_rfd4_5x4x8",    (5, 4, 8, 1, 4),   ckc_f32, True,  2),
            ("f32_rfd4_5x8x8",    (5, 8, 8, 1, 4),   ckc_f32, True,  2),
            ("f32_rfd4_5x4x6",    (5, 4, 6, 1, 2),   ckc_f32, True,  2),
            ("f32_rfd4_5x4x4",    (5, 4, 4, 1, 4),   ckc_f32, True,  2),
            ("f32_rfd4_5x4x24",   (5, 4, 24, 1, 4),  ckc_f32, True,  2),
            ("f32_rfd4_4x4x12",   (4, 4, 12, 2, 2),  ckc_f32, True,  2),
            ("f32_rfd4_4x4x12_14", (4, 4, 12, 1, 4), ckc_f32, True,  2),
            ("f32_rfd4_4x4x8",    (4, 4, 8, 2, 2),   ckc_f32, True,  2),
            ("f32_rfd4_4x8x8",    (4, 8, 8, 2, 2),   ckc_f32, True,  2),
            ("f32_rfd4_4x8x12",   (4, 8, 12, 1, 4),  ckc_f32, True,  2),
            ("f32_rfd4_2x4x12",   (2, 4, 12, 2, 2),  ckc_f32, True,  2),
            ("f32_rfd4_2x4x8",    (2, 4, 8, 2, 2),   ckc_f32, True,  2),
            ("f32_rfd4_1x4x12",   (1, 4, 12, 1, 4),  ckc_f32, True,  2),
            ("f32_rfd4_1x4x24",   (1, 4, 24, 1, 4),  ckc_f32, True,  2),
            ("f16_g4_5x4x12",     (5, 4, 12, 1, 4),  ckc_f16, False, 4),
            ("f16_g4_5x4x8",      (5, 4, 8, 1, 4),   ckc_f16, False, 4),
            ("f16_g4_4x4x12",     (4, 4, 12, 2, 4),  ckc_f16, False, 4),
            ("f32_rfd4_5x4x12lo", (5, 4, 12, 1, 4),  ckc_f32_lofi, True, 2),
        ]
    else:
        cands = [
        # (label, cfg, ckc, rfd4_sfpu, gate_group)
        ("f32_rfd4_8x8x6",    (8, 8, 6, 2, 2),  ckc_f32, True,  2),
        ("f32_rfd4_8x12x6",   (8, 12, 6, 2, 2), ckc_f32, True,  2),
        ("f32_rfd4_8x8x10",   (8, 8, 10, 2, 2), ckc_f32, True,  2),
        ("f32_rfd4_8x12x10",  (8, 12, 10, 2, 2), ckc_f32, True, 2),
        ("f32_rfd4_8x4x10",   (8, 4, 10, 2, 2), ckc_f32, True,  2),
        ("f32_rfd4_12x4x10",  (12, 4, 10, 2, 2), ckc_f32, True, 2),
        ("f32_rfd4_10x4x10",  (10, 4, 10, 2, 2), ckc_f32, True, 2),
        ("f32_rfd4_5x8x10",   (5, 8, 10, 1, 2), ckc_f32, True,  2),
        ("f32_rfd4_4x8x10",   (4, 8, 10, 2, 2), ckc_f32, True,  2),
        ("f32_rfd4_4x12x10",  (4, 12, 10, 2, 2), ckc_f32, True, 2),
        ("f32_rfd4_8x8x10lo", (8, 8, 10, 2, 2), ckc_f32_lofi, True, 2),
        ("f32_rfd4_4x8x10lo", (4, 8, 10, 2, 2), ckc_f32_lofi, True, 2),
        ("f32_rfd4_8x8x8",    (8, 8, 8, 2, 2),  ckc_f32, True,  2),
        ("f32_rfd4_8x4x6",    (8, 4, 6, 2, 2),  ckc_f32, True,  2),
        ("f32_rfd4_4x8x6",    (4, 8, 6, 2, 2),  ckc_f32, True,  2),
        ("f32_rfd4_4x12x6",   (4, 12, 6, 2, 2), ckc_f32, True,  2),
        ("f32_rfd4_4x6x6",    (4, 6, 6, 2, 2),  ckc_f32, True,  2),
        ("f32_rfd4_4x4x6",    (4, 4, 6, 2, 2),  ckc_f32, True,  2),
        ("f32_rfd4_2x8x6",    (2, 8, 6, 2, 2),  ckc_f32, True,  2),
        ("f32_rfd4_2x12x6",   (2, 12, 6, 2, 2), ckc_f32, True,  2),
        ("f32_rfd4_6x8x6",    (6, 8, 6, 2, 2),  ckc_f32, True,  2),
        ("f32_rfd4_4x8x18",   (4, 8, 18, 2, 2), ckc_f32, True,  2),
        ("f32_rfd4_4x4x18",   (4, 4, 18, 2, 2), ckc_f32, True,  2),
        ("f32_rfd4_4x12x18",  (4, 12, 18, 2, 2), ckc_f32, True, 2),
        ("f32_rfd4_2x8x18",   (2, 8, 18, 2, 2), ckc_f32, True,  2),
        ("f32_rfd4_2x12x18",  (2, 12, 18, 2, 2), ckc_f32, True, 2),
        ("f32_rfd4_2x4x18",   (2, 4, 18, 2, 2), ckc_f32, True,  2),
        ("f32_rfd4_2x8x10",   (2, 8, 10, 2, 2), ckc_f32, True,  2),
        ("f32_rfd4_4x4x10",   (4, 4, 10, 2, 2), ckc_f32, True,  2),
        ("f32_rfd4_6x8x10",   (6, 8, 10, 2, 2), ckc_f32, True,  2),
        ("f32_rfd4_2x8x18_g1", (2, 8, 18, 2, 2), ckc_f32, True, 1),
        ("f32_rfd4_4x8x18_s1", (4, 8, 18, 1, 2), ckc_f32, True, 2),
        ("f16_g4_8x8x6",      (8, 8, 6, 4, 2),  ckc_f16, False, 4),
        ("f16_g4_8x12x6",     (8, 12, 6, 4, 2), ckc_f16, False, 4),
        ("f16_g4_8x8x10",     (8, 8, 10, 4, 2), ckc_f16, False, 4),
        ("f16_g4_8x12x10",    (8, 12, 10, 4, 2), ckc_f16, False, 4),
        ("f16_g4_8x4x10",     (8, 4, 10, 4, 2), ckc_f16, False, 4),
        ("f16_g4_10x4x10",    (10, 4, 10, 2, 2), ckc_f16, False, 4),
        ("f16_g4_4x12x10",    (4, 12, 10, 4, 2), ckc_f16, False, 4),
        ("f16_g4_8x8x10lo",   (8, 8, 10, 4, 2), ckc_f16_lofi, False, 4),
        ("f16_g4_8x8x8",      (8, 8, 8, 2, 4),  ckc_f16, False, 4),
    ]
    ok_any = False
    for label, cfg, ckc, rfd4_sfpu, grp in cands:
        try:
            def run_cand():
                return MG.gated(
                    tx, tw_pr, cfg, ckc, grid, out_dtype=ttnn.bfloat16,
                    pair_interleave=True, rfd4_sfpu=rfd4_sfpu, gate_group=grp,
                )
            y = run_cand()
            if y is None:
                print(f"CAND {label:18s} DECLINED")
                continue
            yh = ttnn.to_torch(y).float()
            ttnn.deallocate(y)
            err = rel(yh, ref)
            finite = bool(torch.isfinite(yh).all())
            us = bench(dev, run_cand)
            d_us = us - ship_us
            d_ms = d_us * 42 / 1000.0
            ok = finite and err <= 1.5 * ship_err + 1e-3
            ok_any = ok_any or ok
            print(f"CAND {label:18s} us={us:6.1f} delta_us={d_us:+7.1f} step_ms={d_ms:+6.2f} "
                  f"rel_f64={err:.4e} finite={finite} {'PASS' if ok else 'FAIL'}")
        except Exception as e:
            print(f"CAND {label:18s} ERR: {e}")

    for t in (tx, tw_pk, tw_pr):
        ttnn.deallocate(t)
    print(f"PROBE_MM_GATE_DONE {'PASS' if ok_any else 'FAIL'} aiclk_end={_read_aiclk_mhz()}")
    sys.exit(0 if ok_any else 1)


if __name__ == "__main__":
    main()
