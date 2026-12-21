"""Phase 2 Blackhole p300c micro-benchmark & parity probe for ``bres_t2_fuse``.

Runs purely opt-in against ``tt_bio.bres_t2_fuse.fused_bres_t2`` on a single Blackhole
p300c card (11x10 = 110 cores). Verifies numerical parity (``max_abs``, ``rel_rms``,
and ``sha256`` digest) against a float64 PyTorch reference and measures warmed device
wall time with live ``AICLK`` sampling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import torch


def _sample_aiclk_mhz(card: int) -> int | None:
    try:
        with open(f"/sys/class/tenstorrent/tenstorrent!{card}/tt_aiclk") as fh:
            return int(fh.read().strip())
    except Exception:
        pass
    try:
        smi = os.path.expanduser("~/.local/bin/tt-smi")
        cmd = smi if os.path.exists(smi) else "tt-smi"
        out = subprocess.check_output(
            [cmd, "-s"], text=True, timeout=5, stderr=subprocess.DEVNULL
        )
        data = json.loads(out)
        info = data.get("device_info", [])
        if card < len(info):
            t = info[card].get("telemetry", {})
            val = t.get("aiclk")
            if val is not None:
                return int(val)
    except Exception:
        pass
    return None


def _parity_metrics(got: torch.Tensor, ref: torch.Tensor) -> dict:
    nan_count = int(torch.isnan(got).sum().item())
    inf_count = int(torch.isinf(got).sum().item())
    fin = torch.isfinite(got) & torch.isfinite(ref)
    total = int(got.numel())
    fin_n = int(fin.sum().item())
    if fin_n == 0:
        return {
            "nan_count": nan_count,
            "inf_count": inf_count,
            "finite_frac": 0.0,
            "pcc": None,
            "max_abs": None,
            "rel_rms": None,
        }
    g = got[fin].double()
    r = ref[fin].double()
    diff = (g - r).abs()
    max_abs = float(diff.max().item())
    rel_rms = float((diff.pow(2).mean().sqrt() / (r.pow(2).mean().sqrt() + 1e-12)).item())
    gc = g - g.mean()
    rc = r - r.mean()
    denom = float((gc.norm() * rc.norm()).item())
    pcc = float((gc @ rc).item() / denom) if denom > 0 else 1.0
    return {
        "nan_count": nan_count,
        "inf_count": inf_count,
        "finite_frac": round(fin_n / total, 6),
        "pcc": round(pcc, 6),
        "max_abs": round(max_abs, 5),
        "rel_rms": round(rel_rms, 5),
    }


def _digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.float().contiguous().numpy().tobytes()).hexdigest()[:16]


def _ref_bres_t2(
    a: torch.Tensor,
    b: torch.Tensor,
    wp: torch.Tensor,
    g: torch.Tensor,
    z: torch.Tensor,
    *,
    transpose_a: bool = False,
    transpose_b: bool = False,
    eps: float = 1e-5,
) -> torch.Tensor:
    a64 = a.double()
    b64 = b.double()
    if transpose_a:
        a64 = a64.transpose(-2, -1)
    if transpose_b:
        b64 = b64.transpose(-2, -1)
    x = torch.matmul(a64, b64)  # [B, C_x, S, S]
    x_ch = x.permute(0, 2, 3, 1)  # [B, S, S, C_x]
    mean = x_ch.mean(dim=-1, keepdim=True)
    var = ((x_ch - mean) ** 2).mean(dim=-1, keepdim=True)
    xn = (x_ch - mean) * torch.rsqrt(var + eps)
    p = torch.matmul(xn, wp.double())
    out = z.double() + p * torch.sigmoid(g.double())
    return out.float()


def _parse_shapes(raw: str) -> list[tuple[int, int]]:
    out = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        s, b = item.lower().split("x")
        out.append((int(s), int(b)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", type=int, default=int(os.environ.get("TT_VISIBLE_DEVICES", "2")))
    ap.add_argument("--shapes", default="128x4,256x4,128x128,256x32")
    ap.add_argument("--mb", type=int, default=2)
    ap.add_argument("--c-x", type=int, default=256)
    ap.add_argument("--c-z", type=int, default=384)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--ta", action="store_true")
    ap.add_argument("--tb", action="store_true")
    ap.add_argument("--no-ref", action="store_true", help="skip full float64 CPU ref (use for large G2 timing)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.environ["TT_VISIBLE_DEVICES"] = str(args.card)
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()

    import ttnn
    from tt_bio import bres_t2_fuse as f

    shapes = _parse_shapes(args.shapes)
    dev = ttnn.open_device(device_id=0)
    results = []
    try:
        for s, b in shapes:
            torch.manual_seed(0)
            a_t = torch.randn(b, args.c_x, s, s, dtype=torch.float32) * 0.25
            b_t = torch.randn(b, args.c_x, s, s, dtype=torch.float32) * 0.25
            wp_t = torch.randn(args.c_x, args.c_z, dtype=torch.float32) * 0.1
            g_t = torch.randn(b, s, s, args.c_z, dtype=torch.float32) * 0.5
            z_t = torch.randn(b, s, s, args.c_z, dtype=torch.float32) * 0.25

            ref = None if args.no_ref else _ref_bres_t2(a_t, b_t, wp_t, g_t, z_t, transpose_a=args.ta, transpose_b=args.tb)

            def _to_dev(t, dt):
                return ttnn.from_torch(
                    t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )

            a_d = _to_dev(a_t, ttnn.bfloat8_b)
            b_d = _to_dev(b_t, ttnn.bfloat8_b)
            wp_d = _to_dev(wp_t, ttnn.bfloat16)
            g_d = _to_dev(g_t, ttnn.bfloat8_b)
            z_d = _to_dev(z_t, ttnn.bfloat8_b)

            # Parity run on fresh z_d
            out_d = f.fused_bres_t2(
                a_d, b_d, wp_d, g_d, z_d,
                transpose_a=args.ta, transpose_b=args.tb,
                mb=args.mb, grid=f.BH_GRID, l1_cap=f.BH_L1_CAP_85,
            )
            if out_d is None:
                rec = {"shape": f"{s}x{b}", "mb": args.mb, "status": "declined"}
                print(json.dumps(rec), flush=True)
                results.append(rec)
                continue

            ttnn.synchronize_device(dev)
            if ref is not None:
                got = ttnn.to_torch(out_d).float()
                pm = _parity_metrics(got, ref)
                dig = _digest(got)
            else:
                pm = {"nan_count": None, "inf_count": None, "finite_frac": None, "pcc": None, "max_abs": None, "rel_rms": None}
                dig = None

            # Warmup
            for _ in range(args.warmup):
                f.fused_bres_t2(
                    a_d, b_d, wp_d, g_d, z_d,
                    transpose_a=args.ta, transpose_b=args.tb,
                    mb=args.mb, grid=f.BH_GRID, l1_cap=f.BH_L1_CAP_85,
                )
            ttnn.synchronize_device(dev)

            clk_before = _sample_aiclk_mhz(args.card)
            t0 = time.perf_counter()
            for _ in range(args.iters):
                f.fused_bres_t2(
                    a_d, b_d, wp_d, g_d, z_d,
                    transpose_a=args.ta, transpose_b=args.tb,
                    mb=args.mb, grid=f.BH_GRID, l1_cap=f.BH_L1_CAP_85,
                )
            ttnn.synchronize_device(dev)
            t1 = time.perf_counter()
            clk_after = _sample_aiclk_mhz(args.card)
            ms = (t1 - t0) * 1000.0 / args.iters

            rec = {
                "shape": f"{s}x{b}",
                "mb": args.mb,
                "ta": args.ta,
                "tb": args.tb,
                "status": "ok",
                "ms": round(ms, 4),
                "aiclk_before": clk_before,
                "aiclk_after": clk_after,
                **pm,
                "digest": dig,
            }
            print(json.dumps(rec), flush=True)
            results.append(rec)

            for x in (a_d, b_d, wp_d, g_d, z_d):
                ttnn.deallocate(x)
    finally:
        ttnn.close_device(dev)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"card": args.card, "results": results}, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
