#!/usr/bin/env python3
"""Bit-exact Blackhole bmm_res split-B sweep for Mol-1 512 shapes:
(1, 320, 512, 512) and (1, 448, 512, 512) bfloat8_b -> bfloat8_b (or bfloat16).
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", type=int, required=True)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--out-dtype", choices=["bfp8", "bf16"], default="bfp8")
    ap.add_argument("--rot", action="store_true")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    tree = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "perf"))

    import torch
    import ttnn
    import clocksample
    from tt_bio import bmm_res as BR, tenstorrent as T

    dev = T.get_device()
    grid = dev.compute_with_storage_grid_size()
    ckc = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
        fp32_dest_acc_en=True, packer_l1_acc=True)
    out_dt = ttnn.bfloat8_b if a.out_dtype == "bfp8" else ttnn.bfloat16
    B, C, N = a.batch, a.channels, a.n
    elem_b = (1088.0 / 1024.0) if a.out_dtype == "bfp8" else 2.0
    total_gb = B * C * N * N * (2.0 * (1088.0 / 1024.0) + elem_b) / 1e9

    def up(t):
        return ttnn.from_torch(
            t.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def timed(fn):
        o = fn()
        ttnn.synchronize_device(dev)
        if o is None:
            return None
        ttnn.deallocate(o)
        ms = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            o = fn()
            ttnn.synchronize_device(dev)
            ms.append((time.perf_counter() - t0) * 1000.0)
            ttnn.deallocate(o)
        return round(statistics.median(ms), 4)

    arms_out = [
        ("base", {"tail_split": 1, "a_depth": 2}),
        ("ts2", {"tail_split": 2, "a_depth": 2}),
        ("ts4", {"tail_split": 4, "a_depth": 2}),
        ("ts8", {"tail_split": 8, "a_depth": 2}),
        ("bs4_ts1", {"b_split_cols": 4, "tail_split": 1, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs6_ts1", {"b_split_cols": 6, "tail_split": 1, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs6_ts2", {"b_split_cols": 6, "tail_split": 2, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs6_ts2_bp16", {"b_split_cols": 6, "tail_split": 2, "a_depth": 2, "b_pace": 16, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs6_ts2_bp32", {"b_split_cols": 6, "tail_split": 2, "a_depth": 2, "b_pace": 32, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs6_ts2_ad16b", {"b_split_cols": 6, "tail_split": 2, "a_depth": 16, "a_bulk": True, "b_pace": 16, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs8_ts1", {"b_split_cols": 8, "tail_split": 1, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs8_ts2", {"b_split_cols": 8, "tail_split": 2, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs8_ts2_bp16", {"b_split_cols": 8, "tail_split": 2, "a_depth": 2, "b_pace": 16, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs8_ts2_bp32", {"b_split_cols": 8, "tail_split": 2, "a_depth": 2, "b_pace": 32, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs8_ts2_ad16b", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "b_pace": 16, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs8_ts2_ad16b_bp4_ap16", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "b_pace": 4, "a_pace": 16, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs8_ts4_bp16", {"b_split_cols": 8, "tail_split": 4, "a_depth": 2, "b_pace": 16, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs10_ts2_bp16", {"b_split_cols": 10, "tail_split": 2, "a_depth": 2, "b_pace": 16, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs6_ts2_od4_ob", {"b_split_cols": 6, "tail_split": 2, "a_depth": 2, "out_depth": 4, "out_batch": True, "b_pace": 16, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs8_ts2_od4_ob", {"b_split_cols": 8, "tail_split": 2, "a_depth": 2, "out_depth": 4, "out_batch": True, "b_pace": 16, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs8_ts2_rrot", {"b_split_cols": 8, "tail_split": 2, "a_depth": 2, "row_rot": True, "b_pace": 16, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs6_ts2_nom2", {"b_split_cols": 6, "tail_split": 2, "a_depth": 2, "b_pace": 16, "b_ovlp": True, "b0_ovlp": True}),
        ("bs8_ts2_nom2", {"b_split_cols": 8, "tail_split": 2, "a_depth": 2, "b_pace": 16, "b_ovlp": True, "b0_ovlp": True}),
    ]
    arms_in = [
        ("base", {"tail_split": 1, "a_depth": 2}),
        ("ts2", {"tail_split": 2, "a_depth": 2}),
        ("ts4", {"tail_split": 4, "a_depth": 2}),
        ("ts8", {"tail_split": 8, "a_depth": 2}),
        ("bs6_ts2_b0", {"b_split_cols": 6, "tail_split": 2, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs8_ts2_b0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs8_ts2_ad16b_b0_bp16", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "b_pace": 16, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs8_ts2_ad16b_b0_bp8", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "b_pace": 8, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
        ("bs8_ts2_ad16b_tr8_od4_ob_af_dbw", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "out_depth": 4, "out_batch": True, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "m2n2": True, "a_first": True, "defer_bwait": True}),
        ("bs8_ts1_ad16b_tr8_od4_ob_af_dbw", {"b_split_cols": 8, "tail_split": 1, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "out_depth": 4, "out_batch": True, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "m2n2": True, "a_first": True, "defer_bwait": True}),
        ("bs6_ts2_ad16b_tr8_od4_ob_af_dbw", {"b_split_cols": 6, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "out_depth": 4, "out_batch": True, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "m2n2": True, "a_first": True, "defer_bwait": True}),
        ("bs8_ts2_ad16b_tr4_od4_ob_af_dbw", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 4, "out_depth": 4, "out_batch": True, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "m2n2": True, "a_first": True, "defer_bwait": True}),
        ("bs8_ts2_ad16b_tr8_od4_ob_bp16_ap32", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "out_depth": 4, "out_batch": True, "b_pace": 16, "a_pace": 32, "b_ovlp": True, "m2n2": True, "a_first": True, "defer_bwait": True}),
        ("bs8_ts2_ad16b_tr8_od4_ob_b0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "out_depth": 4, "out_batch": True, "b_pace": 16, "b_ovlp": True, "b0_ovlp": True, "m2n2": True, "defer_bwait": True}),
        ("bs8_ts2_ad16b_tr8_od4_ob_hb0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "out_depth": 4, "out_batch": True, "b_pace": 16, "b_ovlp": True, "a_half_b0": True, "m2n2": True, "defer_bwait": True}),
        ("bs10_ts2_ad16b_tr8_od4_ob_af_dbw", {"b_split_cols": 10, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "out_depth": 4, "out_batch": True, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "m2n2": True, "a_first": True, "defer_bwait": True}),
        ("bs8_ts4_ad16b_tr8_od4_ob_af_dbw", {"b_split_cols": 8, "tail_split": 4, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "out_depth": 4, "out_batch": True, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "m2n2": True, "a_first": True, "defer_bwait": True}),
        ("bs6_ts2_ad16b_tr8_od4_ob_hb0", {"b_split_cols": 6, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "out_depth": 4, "out_batch": True, "b_pace": 16, "b_ovlp": True, "a_half_b0": True, "m2n2": True, "defer_bwait": True}),
    ]

    gen = torch.Generator().manual_seed(N * 19 + C)
    x = up(torch.randn(B, C, N, N, generator=gen) * 0.2)
    y = up(torch.randn(B, C, N, N, generator=gen) * 0.2)

    out_all = {
        "shape": [B, C, N, N], "out_dtype": a.out_dtype, "rot": a.rot,
        "grid": [grid.x, grid.y], "total_gb": round(total_gb, 4),
        "dirs": {},
    }
    for dlabel, ta, tb, arms in (("tri_out", False, True, arms_out), ("tri_in", True, False, arms_in)):
        print(f"=== {dlabel} shape={[B,C,N,N]} out={a.out_dtype} rot={a.rot} ===", flush=True)
        ref = BR.matmul(x, y, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                        out_dtype=out_dt, rot=a.rot, tail_split=1, a_depth=2)
        ref_h = ttnn.to_torch(ref)
        ttnn.deallocate(ref)

        ok_arms = []
        skipped = {}
        for name, cfg in arms:
            try:
                o = BR.matmul(x, y, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                              out_dtype=out_dt, rot=a.rot, **cfg)
            except Exception as e:
                skipped[name] = str(e)[:120]
                continue
            if o is None:
                skipped[name] = "declined"
                continue
            oh = ttnn.to_torch(o)
            ttnn.deallocate(o)
            eq = bool(torch.equal(oh, ref_h))
            if not eq:
                md = float((oh.float() - ref_h.float()).abs().max())
                skipped[name] = f"NOT_BIT_EQUAL max_diff={md:.6g}"
                continue
            ok_arms.append((name, cfg))

        # Interleaved timing across rounds
        readings = {name: [] for name, _ in ok_arms}
        with clocksample.during(period=0.5) as clk:
            for r in range(a.rounds):
                order = ok_arms if (r % 2 == 0) else list(reversed(ok_arms))
                for name, cfg in order:
                    ms = timed(lambda c=cfg: BR.matmul(
                        x, y, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                        out_dtype=out_dt, rot=a.rot, **c))
                    if ms is not None:
                        readings[name].append(ms)
        meds = {name: round(statistics.median(v), 4) for name, v in readings.items() if v}
        ranked = sorted(meds.items(), key=lambda kv: kv[1])
        base_ms = meds.get("base")
        for name, ms in ranked:
            gbs = round(total_gb / (ms / 1e3), 2)
            spd = round(base_ms / ms, 4) if base_ms else None
            print(f"  {name:36s} {ms:7.4f} ms  {gbs:6.2f} GB/s  x{spd}", flush=True)
        if skipped:
            print(f"  skipped: {skipped}", flush=True)
        out_all["dirs"][dlabel] = {
            "base_ms": base_ms,
            "best": ranked[0] if ranked else None,
            "best_cfg": dict(ok_arms)[ranked[0][0]] if ranked else None,
            "meds_ms": meds,
            "gb_per_s": {n: round(total_gb / (m / 1e3), 2) for n, m in meds.items()},
            "skipped": skipped,
            "aiclk": clk.summary(),
        }
    ttnn.deallocate(x); ttnn.deallocate(y)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out_all, indent=2) + "\n")


if __name__ == "__main__":
    main()
