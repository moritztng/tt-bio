"""Stage 2 interleaved Wormhole 336 b4 ([4, 256, 352, 352] bfloat8_b) bmm_res sweep.

Fixes two gaps from sweep_v1:
1. Reference uses TA_RB_AUTO=False (diag_v1 confirmed a8703e610d TA_RB_AUTO=True produces Inf and
   non-determinism on WH 352 b4 tri_in) and checks ref is finite against float32 torch.matmul.
2. Thoroughly screens CT=4, RT=1 (m2n2=False) streaming split-B knobs (b_ovlp, b0_ovlp, a_depth,
   out_depth, b_depth, b_pace, a_pace, bs_a_chunk, row_rot, a_rot, tail_split 1..4) that sweep_v1
   only tested with a_bulk=True or m2n2=True, plus m2n2=True arms (timed only if bit-exact).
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
    # Core b_split_cols scan (CT=4, RT=1, streaming a_depth=2)
    ("bs4", {"b_split_cols": 4, "tail_split": 1, "a_depth": 2}),
    ("bs5", {"b_split_cols": 5, "tail_split": 1, "a_depth": 2}),
    ("bs6", {"b_split_cols": 6, "tail_split": 1, "a_depth": 2}),
    ("bs7", {"b_split_cols": 7, "tail_split": 1, "a_depth": 2}),
    ("bs8", {"b_split_cols": 8, "tail_split": 1, "a_depth": 2}),
    ("bs6_ts2", {"b_split_cols": 6, "tail_split": 2, "a_depth": 2}),
    ("bs6_ts3", {"b_split_cols": 6, "tail_split": 3, "a_depth": 2}),
    ("bs6_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2}),
    ("bs7_ts4", {"b_split_cols": 7, "tail_split": 4, "a_depth": 2}),
    # Overlap knobs on streaming bs5/bs6/bs7 (no a_bulk!)
    ("bs6_ovlp_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_ovlp": True}),
    ("bs6_b0_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b0_ovlp": True}),
    ("bs6_ovlp_b0_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_ts1", {"b_split_cols": 6, "tail_split": 1, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True}),
    ("bs5_ovlp_b0_ts4", {"b_split_cols": 5, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True}),
    ("bs7_ovlp_b0_ts4", {"b_split_cols": 7, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True}),
    ("bs8_ovlp_b0_ts4", {"b_split_cols": 8, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True}),
    # Depths + pacing + chunking + rotation on streaming bs6_ovlp_b0
    ("bs6_ovlp_b0_ad4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 4, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_ad4_ac2_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 4, "bs_a_chunk": 2, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_ad4_ac4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 4, "bs_a_chunk": 4, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_od4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "out_depth": 4, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_bd3_ts4", {"b_split_cols": 6, "tail_split": 4, "depth": 3, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_bd4_ts4", {"b_split_cols": 6, "tail_split": 4, "depth": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_bp16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_pace": 16, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_bp32_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_pace": 32, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_bp8_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_pace": 8, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_rr_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "row_rot": True, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_ar_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "a_rot": True, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_ab_ac2_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "bs_a_chunk": 2, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_ab_ac4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "bs_a_chunk": 4, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_bp16_od4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "out_depth": 4, "b_pace": 16, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_bp16_ad4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 4, "b_pace": 16, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_bp16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_pace": 16}),
    ("bs6_bp32_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_pace": 32}),
    ("bs6_bd3_ts4", {"b_split_cols": 6, "tail_split": 4, "depth": 3, "a_depth": 2}),
    ("bs6_od4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "out_depth": 4}),
    ("bs6_ad4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 4}),
    ("bs6_rr_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "row_rot": True}),
    ("bs6_ar_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "a_rot": True}),
    # res_a probe (a[c] resident, b streamed 1 col at a time)
    ("res_a_ts1", {"res_a": True, "tail_split": 1, "depth": 2, "out_depth": 2}),
    ("res_a_bd3", {"res_a": True, "tail_split": 1, "depth": 3, "out_depth": 2}),
    # m2n2 sanity check (only timed if bit-exact!)
    ("bs6_m2n2_ovlp_b0_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
]

ARMS_IN = [
    ("base", {"tail_split": 1, "a_depth": 2}),
    ("base_ab", {"tail_split": 1, "a_depth": 11, "a_bulk": True}),
    # Core b_split_cols scan (CT=4, RT=1, streaming a_depth=2)
    ("bs4_ts4", {"b_split_cols": 4, "tail_split": 4, "a_depth": 2}),
    ("bs5_ts4", {"b_split_cols": 5, "tail_split": 4, "a_depth": 2}),
    ("bs6_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2}),
    ("bs7_ts4", {"b_split_cols": 7, "tail_split": 4, "a_depth": 2}),
    ("bs8_ts4", {"b_split_cols": 8, "tail_split": 4, "a_depth": 2}),
    ("bs6_ts1", {"b_split_cols": 6, "tail_split": 1, "a_depth": 2}),
    ("bs6_ts2", {"b_split_cols": 6, "tail_split": 2, "a_depth": 2}),
    ("bs6_ts3", {"b_split_cols": 6, "tail_split": 3, "a_depth": 2}),
    # Overlap knobs on streaming bs5/bs6/bs7 (no a_bulk)
    ("bs6_ovlp_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_ovlp": True}),
    ("bs6_b0_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b0_ovlp": True}),
    ("bs6_ovlp_b0_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True}),
    ("bs5_ovlp_b0_ts4", {"b_split_cols": 5, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True}),
    ("bs7_ovlp_b0_ts4", {"b_split_cols": 7, "tail_split": 4, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True}),
    # Hoist transpose_wh across ta_rows (CT=4, RT=1, NO m2n2!)
    ("bs6_tr2_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "ta_rows": 2}),
    ("bs6_tr4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 4, "ta_rows": 4}),
    ("bs6_tr4_ac4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 4, "bs_a_chunk": 4, "ta_rows": 4}),
    ("bs6_ovlp_b0_tr4_ad4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 4, "ta_rows": 4, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_tr8_ad8_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 8, "ta_rows": 8, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_tr11_ab_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_tr4_ab_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 4, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_tr4_ab_ac4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "bs_a_chunk": 4, "ta_rows": 4, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_tr8_ab_af_db_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 8, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs6_ovlp_tr11_ab_af_db_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 11, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs6_ovlp_tr4_ab_af_db_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 4, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs6_ovlp_tr4_ab_hb0_db_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 4, "b_ovlp": True, "a_half_b0": True, "defer_bwait": True}),
    ("bs7_ovlp_tr4_ab_af_db_ts4", {"b_split_cols": 7, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 4, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs8_ovlp_tr4_ab_af_db_ts4", {"b_split_cols": 8, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 4, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    # Depths + pacing + rotation
    ("bs6_ovlp_b0_od4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "out_depth": 4, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_bd3_ts4", {"b_split_cols": 6, "tail_split": 4, "depth": 3, "a_depth": 2, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_bp16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_pace": 16, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_bp32_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_pace": 32, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_tr4_ab_af_db_bp16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 4, "b_pace": 16, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs6_ovlp_tr4_ab_af_db_ap32_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 4, "a_pace": 32, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs6_ovlp_tr4_ab_af_db_od4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 11, "a_bulk": True, "ta_rows": 4, "out_depth": 4, "b_ovlp": True, "a_first": True, "defer_bwait": True}),
    ("bs6_ovlp_b0_rr_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "row_rot": True, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_ovlp_b0_ar_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "a_rot": True, "b_ovlp": True, "b0_ovlp": True}),
    ("bs6_bp16_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "b_pace": 16}),
    ("bs6_bd3_ts4", {"b_split_cols": 6, "tail_split": 4, "depth": 3, "a_depth": 2}),
    ("bs6_od4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "out_depth": 4}),
    ("bs6_tr4_od4_ts4", {"b_split_cols": 6, "tail_split": 4, "a_depth": 4, "ta_rows": 4, "out_depth": 4}),
    # Also test TA_RB_AUTO=False vs b_pace / a_depth on standard path
    ("base_bp16", {"tail_split": 1, "a_depth": 2, "b_pace": 16}),
    ("base_ad4", {"tail_split": 1, "a_depth": 4}),
    ("base_ab_tr_na", {"tail_split": 1, "a_depth": 11, "a_bulk": True, "b_pace": 16}),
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

    # Always disable broken a8703e610d TA_RB_AUTO for clean reference and standard-path arms.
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
        rec = {"op": "bmm_res_wh_v2", "dir": label, "bit_equal": {}, "max_abs": {}, "skipped": {}}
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
            if not bool(torch.isfinite(ht).all().item()):
                rec["max_abs"][name] = "nonfinite"
                rec["bit_equal"][name] = False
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
