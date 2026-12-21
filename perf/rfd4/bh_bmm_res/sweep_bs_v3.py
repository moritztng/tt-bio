"""Interleaved BH 512 b4 bmm_res v3 sweep: tests b0_ovlp, out_batch (out_depth=4), cb_a double-buffering,
bs_a_chunk, and m2n2=False on bs6/bs8/bs10. Strictly excludes a_first without a_bulk (reader/compute deadlock).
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

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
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


def timed(dev, f, reps=15):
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
    ("base", {"tail_split": 1, "a_depth": 2, "read_rot": True}),
    ("v2", {"b_split_cols": 6, "tail_split": 2, "a_depth": 2, "b_pace": 0, "b_ovlp": True, "m2n2": True}),
    ("bs6_m2n2_ad4_ovlp", {"b_split_cols": 6, "tail_split": 2, "a_depth": 4, "b_pace": 0, "b_ovlp": True, "m2n2": True}),
    ("bs6_m2n2_ad4_b0ovlp", {"b_split_cols": 6, "tail_split": 2, "a_depth": 4, "b_pace": 0, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
    ("bs6_m2n2_ad4_od4_ob", {"b_split_cols": 6, "tail_split": 2, "a_depth": 4, "out_depth": 4, "out_batch": True, "b_pace": 0, "b_ovlp": True, "m2n2": True}),
    ("bs6_m2n2_ad4_od4_ob_b0", {"b_split_cols": 6, "tail_split": 2, "a_depth": 4, "out_depth": 4, "out_batch": True, "b_pace": 0, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
    ("bs6_m2n2_ad4_ac2_od4_ob_b0", {"b_split_cols": 6, "tail_split": 2, "a_depth": 4, "bs_a_chunk": 2, "out_depth": 4, "out_batch": True, "b_pace": 0, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
    ("bs6_m2n2_ad8_ac4_od4_ob_b0", {"b_split_cols": 6, "tail_split": 2, "a_depth": 8, "bs_a_chunk": 4, "out_depth": 4, "out_batch": True, "b_pace": 0, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
    ("bs6_m2n2_ad2_b0ovlp", {"b_split_cols": 6, "tail_split": 2, "a_depth": 2, "b_pace": 0, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
    ("bs6_m2n2_ad2_od4_ob_b0", {"b_split_cols": 6, "tail_split": 2, "a_depth": 2, "out_depth": 4, "out_batch": True, "b_pace": 0, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
    ("bs6_nom2n2_ad2_b0", {"b_split_cols": 6, "tail_split": 2, "a_depth": 2, "b_pace": 0, "b_ovlp": True, "b0_ovlp": True, "m2n2": False}),
    ("bs6_nom2n2_ad4_b0", {"b_split_cols": 6, "tail_split": 2, "a_depth": 4, "b_pace": 0, "b_ovlp": True, "b0_ovlp": True, "m2n2": False}),
    ("bs6_nom2n2_ad4_od4_b0", {"b_split_cols": 6, "tail_split": 2, "a_depth": 4, "out_depth": 4, "b_pace": 0, "b_ovlp": True, "b0_ovlp": True, "m2n2": False}),
    ("bs8_m2n2_ad4_od4_ob_b0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 4, "out_depth": 4, "out_batch": True, "b_pace": 0, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
    ("bs8_nom2n2_ad4_b0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 4, "b_pace": 0, "b_ovlp": True, "b0_ovlp": True, "m2n2": False}),
    ("bs4_m2n2_ad4_od4_ob_b0", {"b_split_cols": 4, "tail_split": 2, "a_depth": 4, "out_depth": 4, "out_batch": True, "b_pace": 0, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
    ("bs10_m2n2_ad4_od4_ob_b0", {"b_split_cols": 10, "tail_split": 2, "a_depth": 4, "out_depth": 4, "out_batch": True, "b_pace": 0, "b_ovlp": True, "b0_ovlp": True, "m2n2": True}),
]

ARMS_IN = [
    ("base", {"tail_split": 1, "a_depth": 2, "read_rot": True}),
    ("v2", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "m2n2": True, "a_first": True, "defer_bwait": True}),
    ("v2_b0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "b0_ovlp": True, "m2n2": True, "defer_bwait": True}),
    ("v2_od4_ob", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "out_depth": 4, "out_batch": True, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "m2n2": True, "a_first": True, "defer_bwait": True}),
    ("v2_od4_ob_b0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "out_depth": 4, "out_batch": True, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "b0_ovlp": True, "m2n2": True, "defer_bwait": True}),
    ("v2_od4_ob_b0_bp0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "out_depth": 4, "out_batch": True, "b_pace": 0, "a_pace": 64, "b_ovlp": True, "b0_ovlp": True, "m2n2": True, "defer_bwait": True}),
    ("v2_od4_ob_b0_ap0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "out_depth": 4, "out_batch": True, "b_pace": 32, "a_pace": 0, "b_ovlp": True, "b0_ovlp": True, "m2n2": True, "defer_bwait": True}),
    ("v2_od4_ob_b0_bp0_ap0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "out_depth": 4, "out_batch": True, "b_pace": 0, "a_pace": 0, "b_ovlp": True, "b0_ovlp": True, "m2n2": True, "defer_bwait": True}),
    ("v2_tr8_nom2n2_od4_b0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "out_depth": 4, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "b0_ovlp": True, "m2n2": False, "defer_bwait": True}),
    ("bs6_v2_od4_ob_b0", {"b_split_cols": 6, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "out_depth": 4, "out_batch": True, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "b0_ovlp": True, "m2n2": True, "defer_bwait": True}),
    ("bs10_v2_od4_ob_b0", {"b_split_cols": 10, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 8, "out_depth": 4, "out_batch": True, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "b0_ovlp": True, "m2n2": True, "defer_bwait": True}),
    ("v2_tr4_od4_ob_b0", {"b_split_cols": 8, "tail_split": 2, "a_depth": 16, "a_bulk": True, "ta_rows": 4, "out_depth": 4, "out_batch": True, "b_pace": 32, "a_pace": 64, "b_ovlp": True, "b0_ovlp": True, "m2n2": True, "defer_bwait": True}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=15)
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
    ckc_b = T.trunk_compute_kernel_config(compute_kernel_config())
    ckc = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True,
        math_approx_mode=ckc_b.math_approx_mode, packer_l1_acc=ckc_b.packer_l1_acc,
    )
    B, C, n = 4, 256, 512
    calls_per_dir = 21 * 60 / B
    total_gb = 3.0 * B * C * n * n * (1088.0 / 1024.0) / 1e9
    gen = torch.Generator().manual_seed(n * 19 + B)
    a = up(torch.randn(B, C, n, n, generator=gen) * 0.2, dev)
    b = up(torch.randn(B, C, n, n, generator=gen) * 0.2, dev)

    for label, ta, tb, arms in (("tri_out", False, True, ARMS_OUT), ("tri_in", True, False, ARMS_IN)):
        rec = {"op": "bmm_res_v3", "dir": label, "bit_equal": {}, "skipped": {}}
        valid, ref = [], None
        for name, cfg in arms:
            try:
                o = BR.matmul(a, b, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                              rot=True, out_dtype=ttnn.bfloat8_b, **cfg)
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
            else:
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
                            rot=True, out_dtype=ttnn.bfloat8_b, **cfg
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
        if "v2" in med:
            rec["delta_vs_v2_ms"] = {k: round(med[k] - med["v2"], 4) for k in med}
        emit(rec)
    ttnn.deallocate(a)
    ttnn.deallocate(b)
    emit({"done": True})


if __name__ == "__main__":
    main()
