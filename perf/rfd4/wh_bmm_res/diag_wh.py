"""Quick diagnostic for WH 336 b4 bmm_res NaN/Inf/mismatch locations."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch
import ttnn
from tt_bio import bmm_res as BR, tenstorrent as T
from tt_bio.rfd4.trunk import compute_kernel_config


def up(t, dev):
    return ttnn.from_torch(
        t.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def summarize(label, ht, ref_torch, ref_base):
    n_nan = int(torch.isnan(ht).sum().item())
    n_inf = int(torch.isinf(ht).sum().item())
    fin = ht[torch.isfinite(ht)]
    rec = {
        "name": label,
        "nan": n_nan,
        "inf": n_inf,
        "min": round(float(fin.min().item()), 4) if fin.numel() else None,
        "max": round(float(fin.max().item()), 4) if fin.numel() else None,
        "std": round(float(fin.std().item()), 4) if fin.numel() else None,
    }
    if ref_torch is not None and n_nan == 0 and n_inf == 0:
        d = (ht - ref_torch).abs()
        rec["max_vs_torch"] = round(float(d.max().item()), 5)
        rec["mean_vs_torch"] = round(float(d.mean().item()), 5)
    if ref_base is not None:
        d = (ht - ref_base).abs()
        bad = ~torch.isfinite(d) | (d > 0)
        rec["eq_base"] = bool(torch.equal(ht, ref_base))
        rec["n_diff_base"] = int(bad.sum().item())
        if n_nan == 0 and n_inf == 0 and int(torch.isnan(ref_base).sum() + torch.isinf(ref_base).sum()) == 0:
            rec["max_vs_base"] = round(float(d.max().item()), 5)
        if bad.any():
            # Summarize bad tile indices (mt, nt)
            tb = bad.view(4, 256, 11, 32, 11, 32).any(dim=(3, 5))
            rm = tb.any(dim=(0, 1, 3)).nonzero().flatten().tolist()
            cm = tb.any(dim=(0, 1, 2)).nonzero().flatten().tolist()
            bm = tb.any(dim=(1, 2, 3)).nonzero().flatten().tolist()
            rec["bad_rows"] = rm
            rec["bad_cols"] = cm
            rec["bad_batches"] = bm
    print(json.dumps(rec), flush=True)


def main():
    dev = T.get_device()
    ckc = T.trunk_compute_kernel_config(compute_kernel_config())
    rot_flag = BR.rot_pays(dev, 352)
    B, C, n = 4, 256, 352
    gen = torch.Generator().manual_seed(n * 19 + B)
    a_h = torch.randn(B, C, n, n, generator=gen) * 0.2
    b_h = torch.randn(B, C, n, n, generator=gen) * 0.2
    a = up(a_h, dev)
    b = up(b_h, dev)
    a_q = ttnn.to_torch(a).float()
    b_q = ttnn.to_torch(b).float()

    for label, ta, tb, arms in (
        ("tri_out", False, True, [
            ("base", True, {"tail_split": 1, "a_depth": 2}),
            ("bs6_ts4", True, {"b_split_cols": 6, "tail_split": 4, "a_depth": 2}),
            ("bs6_m2n2_ts1", True, {"b_split_cols": 6, "tail_split": 1, "a_depth": 2, "m2n2": True}),
            ("bs6_m2n2_ts4", True, {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "m2n2": True}),
            ("bs0_m2n2_ts1", True, {"b_split_cols": 0, "tail_split": 1, "a_depth": 2, "m2n2": True}),
            ("bs6_m2n2_ad4_ts1", True, {"b_split_cols": 6, "tail_split": 1, "a_depth": 4, "m2n2": True}),
            ("bs6_m2n2_ab_ts1", True, {"b_split_cols": 6, "tail_split": 1, "a_depth": 11, "a_bulk": True, "m2n2": True}),
            ("bs6_m2n2_ovlp_b0_ts1", True, {"b_split_cols": 6, "tail_split": 1, "a_depth": 2, "m2n2": True, "b_ovlp": True, "b0_ovlp": True}),
        ]),
        ("tri_in", True, False, [
            ("base_tarb1", True, {"tail_split": 1, "a_depth": 2}),
            ("base_tarb0", False, {"tail_split": 1, "a_depth": 2}),
            ("base_ts4_tarb1", True, {"tail_split": 4, "a_depth": 2}),
            ("base_ts4_tarb0", False, {"tail_split": 4, "a_depth": 2}),
            ("bs4_ts4", True, {"b_split_cols": 4, "tail_split": 4, "a_depth": 2}),
            ("bs6_ts1", True, {"b_split_cols": 6, "tail_split": 1, "a_depth": 2}),
            ("bs6_ts4", True, {"b_split_cols": 6, "tail_split": 4, "a_depth": 2}),
            ("bs6_m2n2_ts1", True, {"b_split_cols": 6, "tail_split": 1, "a_depth": 2, "m2n2": True}),
            ("bs6_m2n2_ts4", True, {"b_split_cols": 6, "tail_split": 4, "a_depth": 2, "m2n2": True}),
        ]),
    ):
        print(f"=== {label} ===", flush=True)
        aa = a_q.transpose(-1, -2) if ta else a_q
        bb = b_q.transpose(-1, -2) if tb else b_q
        ref_torch = torch.matmul(aa, bb)
        ref_base = None
        for name, tarb, cfg in arms:
            old_tarb = BR.TA_RB_AUTO
            BR.TA_RB_AUTO = tarb
            try:
                o = BR.matmul(a, b, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                              rot=rot_flag, out_dtype=ttnn.bfloat8_b, **cfg)
                ttnn.synchronize_device(dev)
                ht = ttnn.to_torch(o).float()
                ttnn.deallocate(o)
            finally:
                BR.TA_RB_AUTO = old_tarb
            summarize(name, ht, ref_torch, ref_base)
            if ref_base is None:
                ref_base = ht

    # Also test a 12x12 (384x384, even mt=kt=nt=12) shape? No, check 352 first.
    # Also test m2n2 with bs6 and nb0=6, nb1=5 where we check if bfp8 a_raw/cb_a or ct=1/rt=1 is the trigger.
    ttnn.deallocate(a)
    ttnn.deallocate(b)
    print("DIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
