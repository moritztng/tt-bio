"""Stage 4 focused Wormhole 336 b4 ([4, 256, 352, 352] bfloat8_b) bmm_res sweep.

Targets the exact peak around sweep_v3b winners:
- tri_out: bs6_ob_ab_bp16_ap16_ts4 hit 1.9439 ms (208.05 GB/s, 89.3% roof, +0.1692 s/d bit-exact)
- tri_in:  bs6_ob_bp4_ts4 hit 1.9830 ms (203.94 GB/s, 87.5% roof, +0.1670 s/d bit-exact)
Tests bs={0,5,6,7,8,9,10,11} (incl. bs11 all-b-NOC0 and bs0 all-b-NOC1), fine b_pace (1..16),
and a_bulk + a_pace (6..20, avoiding a_pace=4 which bmm_res.py treats as default/disabled).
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
    ("base_bp4", {"tail_split": 1, "a_depth": 2, "b_pace": 4}),
    ("base_bp6", {"tail_split": 1, "a_depth": 2, "b_pace": 6}),
    # Anchor winner from sweep_v3b
    ("bs6_ob_ab_bp16_ap16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 16, "a_pace": 16}),
    # a_bulk + a_pace + b_pace sweep on bs6
    ("bs6_ob_ab_bp4_ap16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4, "a_pace": 16}),
    ("bs6_ob_ab_bp6_ap16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 6, "a_pace": 16}),
    ("bs6_ob_ab_bp8_ap16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 8, "a_pace": 16}),
    ("bs6_ob_ab_bp10_ap16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 10, "a_pace": 16}),
    ("bs6_ob_ab_bp12_ap16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 12, "a_pace": 16}),
    ("bs6_ob_ab_bp8_ap8_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 8, "a_pace": 8}),
    ("bs6_ob_ab_bp10_ap10_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 10, "a_pace": 10}),
    ("bs6_ob_ab_bp12_ap12_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 12, "a_pace": 12}),
    ("bs6_ob_ab_bp16_ap12_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 16, "a_pace": 12}),
    ("bs6_ob_ab_bp16_ap20_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 16, "a_pace": 20}),
    # b_split_cols sweep with a_bulk + ap16 + bp10/bp8/bp16
    ("bs0_ob_ab_bp10_ap16_ts4", {"b_split_cols": 0, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 10, "a_pace": 16}),
    ("bs5_ob_ab_bp10_ap16_ts4", {"b_split_cols": 5, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 10, "a_pace": 16}),
    ("bs7_ob_ab_bp10_ap16_ts4", {"b_split_cols": 7, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 10, "a_pace": 16}),
    ("bs8_ob_ab_bp10_ap16_ts4", {"b_split_cols": 8, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 10, "a_pace": 16}),
    ("bs9_ob_ab_bp10_ap16_ts4", {"b_split_cols": 9, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 10, "a_pace": 16}),
    ("bs11_ob_ab_bp10_ap16_ts4", {"b_split_cols": 11, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 10, "a_pace": 16}),
    ("bs11_ob_ab_bp16_ap16_ts4", {"b_split_cols": 11, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 16, "a_pace": 16}),
    ("bs11_ob_ab_bp8_ap8_ts4", {"b_split_cols": 11, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 8, "a_pace": 8}),
    ("bs0_ob_bp4_ts4", {"b_split_cols": 0, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4}),
    ("bs11_ob_bp4_ts4", {"b_split_cols": 11, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4}),
    ("bs11_ob_bp8_ts4", {"b_split_cols": 11, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 8}),
    # Structural flags around winner
    ("bs6_ov_ab_bp16_ap16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": False, "b_pace": 16, "a_pace": 16}),
    ("bs6_b0_ab_bp16_ap16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": False, "b0_ovlp": True, "b_pace": 16, "a_pace": 16}),
    ("bs6_ob_ab_bp16_ap16_ts1", {"b_split_cols": 6, "tail_split": 1, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 16, "a_pace": 16}),
    ("bs6_ob_ab_bp16_ap16_ts2", {"b_split_cols": 6, "tail_split": 2, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 16, "a_pace": 16}),
    ("bs6_ob_ab_bp16_ap16_ts3", {"b_split_cols": 6, "tail_split": 3, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 16, "a_pace": 16}),
    ("bs6_ob_ab_bp16_ap16_bd3", {"b_split_cols": 6, "tail_split": 4, "depth": 3, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 16, "a_pace": 16}),
    ("bs6_ob_ab_bp16_ap16_od4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "out_depth": 4, "b_ovlp": True, "b0_ovlp": True, "b_pace": 16, "a_pace": 16}),
    ("bs6_ob_ab_bp16_ap16_rr", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 16, "a_pace": 16, "row_rot": True}),
]

ARMS_IN = [
    ("base", {"tail_split": 1, "a_depth": 2}),
    ("base_bp2", {"tail_split": 1, "a_depth": 2, "b_pace": 2}),
    ("base_bp4", {"tail_split": 1, "a_depth": 2, "b_pace": 4}),
    ("base_ts4_bp4", {"tail_split": 4, "a_depth": 2, "b_pace": 4}),
    # Anchor winner from sweep_v3b
    ("bs6_ob_bp4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4}),
    # Fine b_pace sweep on bs6
    ("bs6_ob_bp1_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 1}),
    ("bs6_ob_bp2_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 2}),
    ("bs6_ob_bp3_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 3}),
    ("bs6_ob_bp5_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 5}),
    ("bs6_ob_bp6_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 6}),
    # b_split_cols sweep at bp=4 and bp=2
    ("bs0_ob_bp4_ts4", {"b_split_cols": 0, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4}),
    ("bs4_ob_bp4_ts4", {"b_split_cols": 4, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4}),
    ("bs5_ob_bp4_ts4", {"b_split_cols": 5, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4}),
    ("bs7_ob_bp4_ts4", {"b_split_cols": 7, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4}),
    ("bs8_ob_bp4_ts4", {"b_split_cols": 8, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4}),
    ("bs9_ob_bp4_ts4", {"b_split_cols": 9, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4}),
    ("bs11_ob_bp4_ts4", {"b_split_cols": 11, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4}),
    ("bs8_ob_bp2_ts4", {"b_split_cols": 8, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 2}),
    ("bs11_ob_bp2_ts4", {"b_split_cols": 11, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 2}),
    ("bs11_ob_bp6_ts4", {"b_split_cols": 11, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 6}),
    # a_bulk + a_pace at low b_pace (untested in v3b!)
    ("bs6_ob_ab_bp4_ap16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4, "a_pace": 16}),
    ("bs6_ob_ab_bp8_ap16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 8, "a_pace": 16}),
    ("bs6_ob_tr4_ab_bp4_ap16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 4, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4, "a_pace": 16}),
    ("bs6_ob_tr4_ab_bp6_ap12_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 4, "b_ovlp": True, "b0_ovlp": True, "b_pace": 6, "a_pace": 12}),
    ("bs6_ob_tr4_ab_bp8_ap8_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 4, "b_ovlp": True, "b0_ovlp": True, "b_pace": 8, "a_pace": 8}),
    ("bs6_ob_tr4_ab_bp10_ap16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 4, "b_ovlp": True, "b0_ovlp": True, "b_pace": 10, "a_pace": 16}),
    ("bs11_ob_tr4_ab_bp8_ap16_ts4", {"b_split_cols": 11, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 4, "b_ovlp": True, "b0_ovlp": True, "b_pace": 8, "a_pace": 16}),
    ("bs11_ob_ab_bp8_ap16_ts4", {"b_split_cols": 11, "tail_split": 4, "a_depth": 11, "a_bulk": True, "b_ovlp": True, "b0_ovlp": True, "b_pace": 8, "a_pace": 16}),
    # Structural flags around bs6_ob_bp4_ts4
    ("bs6_ov_bp4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": False, "b_pace": 4}),
    ("bs6_b0_bp4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_ovlp": False, "b0_ovlp": True, "b_pace": 4}),
    ("bs6_ob_bp4_ts1", {"b_split_cols": 6, "tail_split": 1, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4}),
    ("bs6_ob_bp4_ts2", {"b_split_cols": 6, "tail_split": 2, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4}),
    ("bs6_ob_bp4_ts3", {"b_split_cols": 6, "tail_split": 3, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4}),
    ("bs6_ob_tr2_bp4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "ta_rows": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4}),
    ("bs6_ob_bp4_bd3_ts4", {"b_split_cols": 6, "tail_split": 4, "depth": 3, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4}),
    ("bs6_ob_bp4_od4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "out_depth": 4, "b_ovlp": True, "b0_ovlp": True, "b_pace": 4}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--best", default="")
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--only", choices=("all", "tri_out", "tri_in"), default="all")
    args = ap.parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("")

    def emit(rec):
        line = json.dumps(rec)
        print(line, flush=True)
        with open(out_path, "a") as f:
            f.write(line + "\n")

    BR.TA_RB_AUTO = False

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

    dirs = []
    if args.only in ("all", "tri_out"):
        dirs.append(("tri_out", False, True, ARMS_OUT))
    if args.only in ("all", "tri_in"):
        dirs.append(("tri_in", True, False, ARMS_IN))

    best = {}
    for label, ta, tb, arms in dirs:
        rec = {"op": "bmm_res_wh_v4", "dir": label, "bit_equal": {}, "max_abs": {}, "skipped": {}}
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
                rec["aborted_at"] = name
                emit(rec)
                raise SystemExit(2)
            if not bool(torch.isfinite(ht).all().item()):
                rec["max_abs"][name] = "nonfinite"
                rec["bit_equal"][name] = False
                if ref is None:
                    rec["aborted_at"] = f"nonfinite_ref:{name}"
                    emit(rec)
                    raise SystemExit(3)
                continue
            if ref is None:
                ref = ht
                rec["bit_equal"][name] = True
                rec["max_abs"][name] = 0.0
                rec["ref_std"] = round(float(ht.std().item()), 4)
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
