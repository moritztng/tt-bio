"""Interleaved Wormhole 336 b4 ([4, 256, 352, 352] bfloat8_b) bmm_res balanced-NOC split-B sweep.

Tests tail_split (1..4), b_split_cols, m2n2 (with TAIL_MN for mt=kt=nt=11), a_depth/a_bulk,
b_depth, out_depth/out_batch, b_ovlp, b0_ovlp, b_pace, a_pace, ta_rows, a_first, defer_bwait,
a_half_b0, row_rot, a_rot, and bs_a_chunk on Wormhole HiFi4. Verifies torch.equal bit-exactness
(max_abs == 0.0) against default bmm_res.matmul and records AICLK during timing.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))

import torch
import ttnn
from tt_bio import bmm_res as BR, tenstorrent as T
from tt_bio.rfd4.trunk import compute_kernel_config
import clocksample


def up(t, dev):
    return ttnn.from_torch(
        t.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def timed(dev, f, reps=12):
    o = f()
    ttnn.synchronize_device(dev)
    if o is not None:
        ttnn.deallocate(o)
    ms = []
    for _ in range(reps):
        t0 = time.perf_counter()
        o = f()
        ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
        if o is not None:
            ttnn.deallocate(o)
    return round(statistics.median(ms), 4)


ARMS_OUT = [
    ("base", {"tail_split": 1, "a_depth": 2}),
    ("base_ts4", {"tail_split": 4, "a_depth": 2}),
    ("base_ab", {"tail_split": 1, "a_depth": 11, "a_bulk": True}),
    # Balanced-NOC split-B sweep (CT=4, RT=1, TAIL_MN)
    ("bs0_ts4", {"b_split_cols": 0, "tail_split": 4, "a_depth": 2}),
    ("bs4_ts4", {"b_split_cols": 4, "tail_split": 4, "a_depth": 2}),
    ("bs5_ts4", {"b_split_cols": 5, "tail_split": 4, "a_depth": 2}),
    ("bs6_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2}),
    ("bs7_ts4", {"b_split_cols": 7, "tail_split": 4, "a_depth": 2}),
    ("bs11_ts4", {"b_split_cols": 11, "tail_split": 4, "a_depth": 2}),
    # m2n2 (CT=2, RT=2, TAIL_MN; nb0 must be even)
    ("bs4_m2n2_ts4", {"b_split_cols": 4, "tail_split": 4, "a_depth": 2, "m2n2": True}),
    ("bs6_m2n2_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "m2n2": True}),
    ("bs8_m2n2_ts4", {"b_split_cols": 8, "tail_split": 4, "a_depth": 2, "m2n2": True}),
    ("bs4_m2n2_ovlp_ts4", {"b_split_cols": 4, "tail_split": 4, "a_depth": 2, "m2n2": True, "b_ovlp": True}),
    ("bs6_m2n2_ovlp_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "m2n2": True, "b_ovlp": True}),
    ("bs6_m2n2_ovlp_b0_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
    ("bs4_m2n2_ovlp_b0_ts4", {"b_split_cols": 4, "tail_split": 4, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_m2n2_ovlp_b0_ts1", {"b_split_cols": 6, "tail_split": 1, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_m2n2_ovlp_b0_ts2", {"b_split_cols": 6, "tail_split": 2, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_m2n2_ovlp_b0_ts3", {"b_split_cols": 6, "tail_split": 3, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
    # Bulk A, output batching, b_depth, pacing
    ("bs6_m2n2_ovlp_b0_ab_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_m2n2_ovlp_b0_ab_ob_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "out_depth": 4, "out_batch": True, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_m2n2_ovlp_b0_ad4_ob_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 4, "out_depth": 4, "out_batch": True, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_m2n2_ovlp_b0_bd3_ab_ob_ts4", {"b_split_cols": 6, "tail_split": 4, "depth": 3, "a_depth": 11, "a_bulk": True, "out_depth": 4, "out_batch": True, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_m2n2_ovlp_b0_bp16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_pace": 16, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_m2n2_ovlp_b0_bp32_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_pace": 32, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_m2n2_ovlp_b0_ab_bp16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_pace": 16, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_m2n2_ovlp_b0_ab_ap32_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "a_pace": 32, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_m2n2_ovlp_b0_ab_rr_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "row_rot": True, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
    ("bs4_m2n2_ovlp_b0_ab_ob_ts4", {"b_split_cols": 4, "tail_split": 4, "a_depth": 11, "a_bulk": True, "out_depth": 4, "out_batch": True, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_ab_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "m2n2": False, "b_ovlp": True, "b0_ovlp": True}),
    ("bs5_ovlp_b0_ab_ts4", {"b_split_cols": 5, "tail_split": 4, "a_depth": 11, "a_bulk": True, "m2n2": False, "b_ovlp": True, "b0_ovlp": True}),
]

ARMS_IN = [
    ("base", {"tail_split": 1, "a_depth": 2}),
    ("base_ts4", {"tail_split": 4, "a_depth": 2}),
    # Balanced-NOC split-B (CT=4, RT=1, TAIL_MN)
    ("bs4_ts4", {"b_split_cols": 4, "tail_split": 4, "a_depth": 2}),
    ("bs5_ts4", {"b_split_cols": 5, "tail_split": 4, "a_depth": 2}),
    ("bs6_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2}),
    # m2n2 + bulk A + ta_rows + a_first/defer_bwait/b_ovlp
    ("bs4_m2n2_ts4", {"b_split_cols": 4, "tail_split": 4, "a_depth": 2, "m2n2": True}),
    ("bs6_m2n2_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "m2n2": True}),
    ("bs6_m2n2_ab_tr4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 4, "m2n2": True}),
    ("bs6_m2n2_ab_tr6_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 6, "m2n2": True}),
    ("bs6_m2n2_ab_tr11_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "m2n2": True}),
    ("bs6_m2n2_ovlp_ab_tr11_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "m2n2": True, "b_ovlp": True}),
    ("bs6_m2n2_ovlp_ab_tr11_af_db_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs6_m2n2_ovlp_ab_tr8_af_db_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 8, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs6_m2n2_ovlp_ab_tr4_af_db_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 4, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs4_m2n2_ovlp_ab_tr11_af_db_ts4", {"b_split_cols": 4, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs8_m2n2_ovlp_ab_tr11_af_db_ts4", {"b_split_cols": 8, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs6_m2n2_ovlp_b0_ab_tr11_db_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "m2n2": True, "b_ovlp": True, "b0_ovlp": True, "defer_bwait": True}),
    ("bs6_m2n2_ovlp_ab_tr11_hb0_db_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "m2n2": True, "b_ovlp": True, "a_half_b0": True, "defer_bwait": True}),
    # out_depth=4 + out_batch, b_depth=3, pacing, tail_split=1..4
    ("bs6_m2n2_ovlp_ab_tr11_od4_ob_af_db_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "out_depth": 4, "out_batch": True, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs6_m2n2_ovlp_b0_ab_tr11_od4_ob_db_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "out_depth": 4, "out_batch": True, "m2n2": True, "b_ovlp": True, "b0_ovlp": True, "defer_bwait": True}),
    ("bs6_m2n2_ovlp_ab_tr11_bd3_od4_ob_af_db_ts4", {"b_split_cols": 6, "tail_split": 4, "depth": 3, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "out_depth": 4, "out_batch": True, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs6_m2n2_ovlp_ab_tr11_od4_ob_af_db_bp16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "out_depth": 4, "out_batch": True, "b_pace": 16, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs6_m2n2_ovlp_ab_tr11_od4_ob_af_db_bp32_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "out_depth": 4, "out_batch": True, "b_pace": 32, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs6_m2n2_ovlp_ab_tr11_od4_ob_af_db_ap32_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "out_depth": 4, "out_batch": True, "a_pace": 32, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs6_m2n2_ovlp_ab_tr11_od4_ob_af_db_ac4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "bs_a_chunk": 4, "ta_rows": 11, "out_depth": 4, "out_batch": True, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs6_m2n2_ovlp_ab_tr11_od4_ob_af_db_ts1", {"b_split_cols": 6, "tail_split": 1, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "out_depth": 4, "out_batch": True, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs6_m2n2_ovlp_ab_tr11_od4_ob_af_db_ts2", {"b_split_cols": 6, "tail_split": 2, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "out_depth": 4, "out_batch": True, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs6_m2n2_ovlp_ab_tr11_od4_ob_af_db_ts3", {"b_split_cols": 6, "tail_split": 3, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "out_depth": 4, "out_batch": True, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs6_m2n2_ovlp_ab_tr11_od4_ob_af_db_rr_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "out_depth": 4, "out_batch": True, "row_rot": True, "m2n2": True, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--best", default="")
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("")

    def emit(rec):
        line = json.dumps(rec)
        print(line, flush=True)
        with open(out_path, "a") as f:
            f.write(line + "\n")

    dev = T.get_device()
    g = dev.compute_with_storage_grid_size()
    num_banks = int(ttnn.get_memory_view(dev, ttnn.BufferType.DRAM).num_banks)
    rot_flag = BR.rot_pays(dev, 352)
    ckc = T.trunk_compute_kernel_config(compute_kernel_config())
    emit({
        "op": "meta", "arch": str(dev.arch()), "grid": [int(g.x), int(g.y)],
        "num_banks": num_banks, "rot_pays_352": bool(rot_flag),
        "fidelity": str(ckc.math_fidelity), "fp32_dest_acc_en": bool(ckc.fp32_dest_acc_en),
        "whole_ch": BR.WHOLE_CH, "ta_rb_auto": BR.TA_RB_AUTO,
    })

    B, C, n = 4, 256, 352
    calls_per_dir = 21 * 60 / B
    total_gb = 3.0 * B * C * n * n * (1088.0 / 1024.0) / 1e9
    gen = torch.Generator().manual_seed(n * 19 + B)
    a = up(torch.randn(B, C, n, n, generator=gen) * 0.2, dev)
    b = up(torch.randn(B, C, n, n, generator=gen) * 0.2, dev)

    best = {}
    for label, ta, tb, arms in (("tri_out", False, True, ARMS_OUT), ("tri_in", True, False, ARMS_IN)):
        rec = {"op": "bmm_res_wh", "dir": label, "bit_equal": {}, "max_abs": {}, "skipped": {}}
        valid, ref = [], None
        for name, cfg in arms:
            try:
                o = BR.matmul(a, b, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                              rot=rot_flag, out_dtype=ttnn.bfloat8_b, **cfg)
                if o is None:
                    rec["skipped"][name] = "declined"
                    continue
                ttnn.synchronize_device(dev)
                ht = ttnn.to_torch(o).float()
                ttnn.deallocate(o)
            except Exception as e:
                rec["skipped"][name] = f"{type(e).__name__}: {e}"
                continue
            if ref is None:
                ref = ht
                rec["bit_equal"][name] = True
                rec["max_abs"][name] = 0.0
            else:
                diff = (ref - ht).abs().max().item()
                rec["max_abs"][name] = float(diff)
                rec["bit_equal"][name] = bool(torch.equal(ref, ht))
            if rec["bit_equal"][name]:
                valid.append((name, cfg))
        ms = {name: [] for name, _ in valid}
        with clocksample.during(period=0.5) as clk:
            for r in range(args.rounds):
                for name, cfg in (valid if r % 2 == 0 else list(reversed(valid))):
                    ms[name].append(timed(
                        dev,
                        lambda cfg=cfg: BR.matmul(
                            a, b, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                            rot=rot_flag, out_dtype=ttnn.bfloat8_b, **cfg
                        ),
                        reps=args.reps,
                    ))
        med = {k: round(statistics.median(v), 4) for k, v in ms.items()}
        rec["ms"] = med
        rec["ms_rounds"] = ms
        rec["aiclk"] = clk.summary()
        rec["gb_per_s"] = {k: round(total_gb / (v / 1e3), 2) for k, v in med.items()}
        if "base" in med:
            rec["saved_s_per_design"] = {k: round((med["base"] - med[k]) * calls_per_dir / 1e3, 4) for k in med}
        emit(rec)
        cands = [(name, cfg) for name, cfg in valid if name != "base"]
        if cands:
            bname, bcfg = min(cands, key=lambda nc: med[nc[0]])
            best[label] = {
                "name": bname, "ms": med[bname], "base_ms": med.get("base"),
                "saved_s_d": round((med["base"] - med[bname]) * calls_per_dir / 1e3, 4) if "base" in med else None,
                "gb_per_s": rec["gb_per_s"][bname],
                "cfg": bcfg, "aiclk": rec["aiclk"],
            }
    if args.best:
        Path(args.best).write_text(json.dumps(best, indent=2) + "\n")
    ttnn.deallocate(a)
    ttnn.deallocate(b)
    emit({"done": True})


if __name__ == "__main__":
    main()
