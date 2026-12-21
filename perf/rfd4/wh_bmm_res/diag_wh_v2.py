"""Pinpoint WH m2n2 NaN and TA_RB_AUTO (a8703e610d) corruption across shapes/dtypes/tile coords."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch
import ttnn
from tt_bio import bmm_res as BR, tenstorrent as T
from tt_bio.rfd4.trunk import compute_kernel_config


def up(t, dev, dtype=ttnn.bfloat8_b):
    return ttnn.from_torch(
        t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def check_tiles(label, ht, ref_torch, B, C, mt, nt):
    n_nan = int(torch.isnan(ht).sum().item())
    n_inf = int(torch.isinf(ht).sum().item())
    d = (ht - ref_torch).abs()
    bad = ~torch.isfinite(d) | (d > 0.1)
    rec = {"name": label, "nan": n_nan, "inf": n_inf, "n_bad_0p1": int(bad.sum().item())}
    if n_nan == 0 and n_inf == 0:
        rec["max_vs_torch"] = round(float(d.max().item()), 5)
        rec["mean_vs_torch"] = round(float(d.mean().item()), 5)
    if bad.any():
        tb = bad.view(B, C, mt, 32, nt, 32).any(dim=(3, 5))
        rec["bad_ch0"] = bool(tb[0, 0].any().item())
        rec["bad_rows"] = tb.any(dim=(0, 1, 3)).nonzero().flatten().tolist()
        rec["bad_cols"] = tb.any(dim=(0, 1, 2)).nonzero().flatten().tolist()
        # Show first bad channel's (mt x nt) bad-tile mask
        nz = tb.any(dim=(2, 3)).nonzero()
        b0, c0 = int(nz[0, 0]), int(nz[0, 1])
        rec["first_bc"] = [b0, c0]
        rec["first_bc_rows"] = ["".join("#" if bool(tb[b0, c0, r, c]) else "." for c in range(nt)) for r in range(mt)]
    print(json.dumps(rec), flush=True)


def run_case(dev, ckc, B, C, n, dtype, ta, tb, label, tarb=False, ta_rb=1, ta_ri=False, out_dtype=None, **cfg):
    mt = nt = n // 32
    od = out_dtype or dtype
    gen = torch.Generator().manual_seed(n * 19 + B)
    a_h = torch.randn(B, C, n, n, generator=gen) * 0.2
    b_h = torch.randn(B, C, n, n, generator=gen) * 0.2
    a = up(a_h, dev, dtype)
    b = up(b_h, dev, dtype)
    a_q = ttnn.to_torch(a).float()
    b_q = ttnn.to_torch(b).float()
    aa = a_q.transpose(-1, -2) if ta else a_q
    bb = b_q.transpose(-1, -2) if tb else b_q
    ref_torch = torch.matmul(aa, bb)
    old = (BR.TA_RB_AUTO, BR.TA_RB, BR.TA_RINNER)
    BR.TA_RB_AUTO, BR.TA_RB, BR.TA_RINNER = tarb, ta_rb, ta_ri
    try:
        o = BR.matmul(a, b, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                      rot=False, out_dtype=od, **cfg)
        if o is None:
            print(json.dumps({"name": label, "skipped": True}), flush=True)
            return
        ttnn.synchronize_device(dev)
        ht = ttnn.to_torch(o).float()
        ttnn.deallocate(o)
    finally:
        BR.TA_RB_AUTO, BR.TA_RB, BR.TA_RINNER = old
        ttnn.deallocate(a)
        ttnn.deallocate(b)
    check_tiles(label, ht, ref_torch, B, C, mt, nt)


def main():
    dev = T.get_device()
    ckc = T.trunk_compute_kernel_config(compute_kernel_config())

    print("=== PART A: m2n2 root-cause ===", flush=True)
    # 1. Exact tile pattern on 352 bfp8 tri_out bs6 and bs0
    run_case(dev, ckc, 1, 8, 352, ttnn.bfloat8_b, False, True, "352_bfp8_bs6_m2n2", b_split_cols=6, m2n2=True)
    run_case(dev, ckc, 1, 8, 352, ttnn.bfloat8_b, False, True, "352_bfp8_bs0_m2n2", b_split_cols=0, m2n2=True)
    run_case(dev, ckc, 1, 8, 352, ttnn.bfloat8_b, False, True, "352_bfp8_bs6_m2n2_outbf16", b_split_cols=6, m2n2=True, out_dtype=ttnn.bfloat16)
    run_case(dev, ckc, 1, 8, 352, ttnn.bfloat16, False, True, "352_bf16_bs6_m2n2", b_split_cols=6, m2n2=True)
    # 2. Even 384 (mt=kt=nt=12, bs6 -> nb0=nb1=6, NO tail_mn!)
    run_case(dev, ckc, 1, 8, 384, ttnn.bfloat8_b, False, True, "384_bfp8_bs6_no_m2n2", b_split_cols=6, m2n2=False)
    run_case(dev, ckc, 1, 8, 384, ttnn.bfloat8_b, False, True, "384_bfp8_bs6_m2n2", b_split_cols=6, m2n2=True)
    run_case(dev, ckc, 1, 8, 384, ttnn.bfloat16, False, True, "384_bf16_bs6_m2n2", b_split_cols=6, m2n2=True)
    # 3. 384 bs4 (even nb0=4, nb1=8, no tail_mn) and 352 bs4 (even nb0=4, odd nb1=7)
    run_case(dev, ckc, 1, 8, 384, ttnn.bfloat8_b, False, True, "384_bfp8_bs4_m2n2", b_split_cols=4, m2n2=True)
    run_case(dev, ckc, 1, 8, 320, ttnn.bfloat8_b, False, True, "320_bfp8_bs6_m2n2", b_split_cols=6, m2n2=True)
    # 4. Also check 384 with non-transposed b (TB=False)
    run_case(dev, ckc, 1, 8, 384, ttnn.bfloat8_b, False, False, "384_bfp8_nt_bs6_m2n2", b_split_cols=6, m2n2=True)

    print("=== PART B: a8703e610d TA_RB_AUTO root-cause ===", flush=True)
    # 352 (mt=kt=nt=11)
    run_case(dev, ckc, 1, 8, 352, ttnn.bfloat8_b, True, False, "ta_352_rb1", tarb=False, ta_rb=1)
    run_case(dev, ckc, 1, 8, 352, ttnn.bfloat8_b, True, False, "ta_352_rb2_ri0", tarb=False, ta_rb=2, ta_ri=False)
    run_case(dev, ckc, 1, 8, 352, ttnn.bfloat8_b, True, False, "ta_352_rb4_ri0", tarb=False, ta_rb=4, ta_ri=False)
    run_case(dev, ckc, 1, 8, 352, ttnn.bfloat8_b, True, False, "ta_352_rb4_ri1", tarb=False, ta_rb=4, ta_ri=True)
    run_case(dev, ckc, 1, 8, 352, ttnn.bfloat8_b, True, False, "ta_352_auto", tarb=True, ta_rb=1)
    # 384 (mt=12, even)
    run_case(dev, ckc, 1, 8, 384, ttnn.bfloat8_b, True, False, "ta_384_rb1", tarb=False, ta_rb=1)
    run_case(dev, ckc, 1, 8, 384, ttnn.bfloat8_b, True, False, "ta_384_rb4_ri0", tarb=False, ta_rb=4, ta_ri=False)
    run_case(dev, ckc, 1, 8, 384, ttnn.bfloat8_b, True, False, "ta_384_auto", tarb=True, ta_rb=1)
    # 512 (mt=16, even)
    run_case(dev, ckc, 1, 8, 512, ttnn.bfloat8_b, True, False, "ta_512_rb1", tarb=False, ta_rb=1)
    run_case(dev, ckc, 1, 8, 512, ttnn.bfloat8_b, True, False, "ta_512_auto", tarb=True, ta_rb=1)

    print("DIAG_V2_DONE", flush=True)


if __name__ == "__main__":
    main()
