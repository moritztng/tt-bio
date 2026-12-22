#!/usr/bin/env python3
"""In-process WH bmm_res split-B sweep for [1, 256, 512, 512] bfp8 (tri_in & tri_out).

Tests BH-proven b_split_cols flags (m2n2, ta_rows, a_first, defer_bwait, out_depth,
out_batch, a_half_b0, bs_a_chunk, b_pace, a_pace) against current _wh_dram_512_b1.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _live_aiclk():
    try:
        out = subprocess.check_output(["tt-smi", "-s"], text=True, timeout=10, stderr=subprocess.DEVNULL)
        data = json.loads(out)
        clks = []
        for d in data.get("device_info", []):
            tel = d.get("telemetry", {})
            if "aiclk" in tel:
                clks.append(float(tel["aiclk"]))
        return clks
    except Exception:
        return []


def _bench_cfg(ttnn, BMM, a, b, ckc, ta, tb, out_dt, kwargs, reps):
    # Warmup / compile
    out = BMM.matmul(a, b, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb, out_dtype=out_dt, **kwargs)
    if out is None:
        return None, None
    ttnn.synchronize_device(a.device())
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        y = BMM.matmul(a, b, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb, out_dtype=out_dt, **kwargs)
        ttnn.synchronize_device(a.device())
        times.append((time.perf_counter() - t0) * 1000.0)
        if y is not out:
            ttnn.deallocate(y)
    times.sort()
    return times, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c", type=int, default=256)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--in-dtype", choices=("bfp8", "bf16"), default="bfp8")
    ap.add_argument("--out-dtype", choices=("bfp8", "bf16"), default="bfp8")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--mode", choices=("both", "tri_in", "tri_out"), default="both")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    import ttnn
    from tt_bio import bmm_res as BMM, tenstorrent as T

    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    in_dt = ttnn.bfloat8_b if args.in_dtype == "bfp8" else ttnn.bfloat16
    out_dt = ttnn.bfloat8_b if args.out_dtype == "bfp8" else ttnn.bfloat16
    ckc = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi3, fp32_dest_acc_en=True,
        math_approx_mode=False, packer_l1_acc=True,
    )

    torch.manual_seed(0)
    a_pt = torch.randn(1, args.c, args.n, args.n, dtype=torch.float32) * 0.25
    b_pt = torch.randn(1, args.c, args.n, args.n, dtype=torch.float32) * 0.25
    a_d = ttnn.from_torch(a_pt, dtype=in_dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    b_d = ttnn.from_torch(b_pt, dtype=in_dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    results = {
        "grid": list(grid),
        "shape": [1, args.c, args.n, args.n],
        "in_dtype": args.in_dtype,
        "out_dtype": args.out_dtype,
        "aiclk_start": _live_aiclk(),
        "modes": {},
    }
    print(f"BRES_SWEEP grid={grid} shape=[1,{args.c},{args.n},{args.n}] in={args.in_dtype} out={args.out_dtype} aiclk={results['aiclk_start']}", flush=True)

    modes = []
    if args.mode in ("both", "tri_out"):
        modes.append(("tri_out", False, True, [
            ("wh_cur", dict(b_split_cols=8, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, b_pace=4, a_pace=16)),
            ("m2n2_od2", dict(b_split_cols=8, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, b_pace=4, a_pace=16, m2n2=True)),
            ("m2n2_od4_ob", dict(b_split_cols=8, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, b_pace=8, a_pace=16, m2n2=True, out_depth=4, out_batch=True)),
            ("b6_m2n2", dict(b_split_cols=6, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, b_pace=4, a_pace=16, m2n2=True)),
            ("b6_ad2_m2n2", dict(b_split_cols=6, tail_split=8, a_depth=2, b_ovlp=True, b0_ovlp=True, b_pace=16, m2n2=True)),
            ("b8_ad2_m2n2", dict(b_split_cols=8, tail_split=8, a_depth=2, b_ovlp=True, b0_ovlp=True, b_pace=16, m2n2=True)),
            ("b10_m2n2", dict(b_split_cols=10, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, b_pace=4, a_pace=16, m2n2=True)),
            ("b8_bsac2", dict(b_split_cols=8, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, b_pace=4, a_pace=16, bs_a_chunk=2)),
            ("b8_bsac4", dict(b_split_cols=8, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, b_pace=4, a_pace=16, bs_a_chunk=4)),
            ("b8_od4_ob", dict(b_split_cols=8, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, b_pace=8, a_pace=32, out_depth=4, out_batch=True)),
            ("b8_bp16_ap32", dict(b_split_cols=8, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, b_pace=16, a_pace=32, m2n2=True)),
            ("b8_ts4", dict(b_split_cols=8, tail_split=4, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, b_pace=4, a_pace=16, m2n2=True)),
        ]))
    if args.mode in ("both", "tri_in"):
        modes.append(("tri_in", True, True, [
            ("wh_cur", dict(b_split_cols=8, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, b_pace=8)),
            ("m2n2", dict(b_split_cols=8, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, b_pace=8, m2n2=True)),
            ("m2n2_ap16", dict(b_split_cols=8, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, b_pace=16, a_pace=32, m2n2=True)),
            ("ta4_m2n2", dict(b_split_cols=8, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, b_pace=8, a_pace=16, ta_rows=4, m2n2=True)),
            ("ta8_od4_ob", dict(b_split_cols=8, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, b_pace=16, a_pace=32, ta_rows=8, out_depth=4, out_batch=True, m2n2=True)),
            ("ta8_af_dbw", dict(b_split_cols=8, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, ta_rows=8, out_depth=4, out_batch=True, a_first=True, defer_bwait=True, b_pace=16, a_pace=32, m2n2=True)),
            ("ta8_ahalf", dict(b_split_cols=8, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, ta_rows=8, out_depth=4, out_batch=True, a_half_b0=True, b_pace=16, a_pace=32, m2n2=True)),
            ("b6_ta8_m2n2", dict(b_split_cols=6, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, ta_rows=8, out_depth=4, out_batch=True, b_pace=16, a_pace=32, m2n2=True)),
            ("b10_ta4_m2n2", dict(b_split_cols=10, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, ta_rows=4, b_pace=8, a_pace=16, m2n2=True)),
            ("ta2_b0ov", dict(b_split_cols=8, tail_split=8, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, ta_rows=2, b_pace=8, a_pace=16, m2n2=True)),
            ("b8_ts4_ta8", dict(b_split_cols=8, tail_split=4, a_depth=16, a_bulk=True, b_ovlp=True, b0_ovlp=True, ta_rows=8, out_depth=4, out_batch=True, b_pace=16, a_pace=32, m2n2=True)),
        ]))

    for mname, ta, tb, cfgs in modes:
        ref_t = None
        rows = []
        print(f"\n=== {mname} (ta={ta}, tb={tb}) ===", flush=True)
        for tag, kw in cfgs:
            try:
                times, out = _bench_cfg(ttnn, BMM, a_d, b_d, ckc, ta, tb, out_dt, kw, args.reps)
            except Exception as exc:
                print(f"  {tag:16s} ERROR: {exc}", flush=True)
                rows.append({"tag": tag, "error": str(exc), "kwargs": kw})
                continue
            if times is None:
                print(f"  {tag:16s} DECLINED", flush=True)
                rows.append({"tag": tag, "declined": True, "kwargs": kw})
                continue
            y_pt = ttnn.to_torch(out).float()
            ttnn.deallocate(out)
            if ref_t is None:
                ref_t = y_pt
                max_abs = 0.0
            else:
                max_abs = float((y_pt - ref_t).abs().max().item())
            med = times[len(times) // 2]
            mn = times[0]
            rows.append({"tag": tag, "med_ms": round(med, 4), "min_ms": round(mn, 4), "max_abs": max_abs, "kwargs": kw})
            print(f"  {tag:16s} med={med:.4f}ms min={mn:.4f}ms max_abs={max_abs:.6g}", flush=True)
        results["modes"][mname] = rows

    results["aiclk_end"] = _live_aiclk()
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(results, indent=2))
    print(f"\nSAVED {p} aiclk_end={results['aiclk_end']}", flush=True)


if __name__ == "__main__":
    main()
