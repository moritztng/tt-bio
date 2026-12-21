"""Card-free unit tests for Wormhole T1OR fused outer_residual + trimul_in_t1 (`trimul_t1_or`)."""
import pathlib
import struct

import torch

from tt_bio import tenstorrent as T, trimul_tail as TT
from tt_bio.rfd4 import trunk as R


def test_t1_or_lever_is_opt_in_only():
    name = "trimul_t1_or"
    assert name in T.LEVERS
    assert name in T.UNGRADED_LEVERS
    assert name in R.TRAIN_DROPS
    # Must stay off in every default lever set on both Wormhole and Blackhole.
    assert name not in R.WH_T1_LEVERS
    assert name not in R.WH_NORMAL_LEVERS
    assert name not in R.WH_FAST_LEVERS
    assert name not in R.NORMAL_LEVERS
    assert name not in R.FAST_LEVERS
    assert name not in T.FAST_LEVERS


def test_t1_or_cb_plan_and_wh_l1_budget():
    wh_bank = 1_395_424
    wh_gate = int(0.85 * wh_bank)
    plan_kw = dict(
        nb=8, il=8, w8=True, split=True, b8=True, fg=True, plan=(1, 8),
        no_gb=1, wpair=2, pair4=True,
    )
    kw = dict(plan_kw, xn8=True, g8=True, x8=True)
    bf, f32 = TT.t1_cb_plan(12, 16, 12, "gather", stats=False, t1_lnf=0, t1_or=True, **plan_kw)
    bf_map, f32_map = dict(bf), dict(f32)
    # Dropped CBs: gamma/beta (8, 9), var (13), stats staging (22).
    for idx in (8, 9, 22):
        assert idx not in bf_map
    assert 13 not in f32_map
    # z_cb shrunk via rb=1; pi/pj/pj_r0 placed at c_29..c_31; c_24/c_25 untouched.
    assert bf_map[7] == 24
    assert bf_map[29] == 12
    assert bf_map[30] == 12
    assert bf_map[31] == 1
    assert f32_map[12] == 1 and f32_map[14] == 1 and f32_map[16] == 12 and f32_map[17] == 1
    assert max(bf_map.keys() | f32_map.keys()) == 31
    assert not (set(bf_map) & set(f32_map))

    total = TT.t1_cb_bytes(12, 16, 12, "gather", stats=False, t1_lnf=0, t1_or=True, **kw)
    assert total == 1_183_744
    assert total <= wh_gate
    # Baseline tri_out with stats=True stays unchanged.
    base = TT.t1_cb_bytes(12, 16, 12, "gather", stats=True, t1_lnf=2, **kw)
    assert base == 1_181_184


def test_t1_or_fp64_reference_two_pass_ln():
    gen = torch.Generator().manual_seed(0)
    B, S, C = 2, 64, 384
    eps = 1e-5
    # Non-zero mean triggers catastrophic cancellation in one-pass E[x^2] - E[x]^2;
    # two-pass fp32 xc = z' - mean with exact fp32 1/C stays accurate.
    z = (3.5 + 0.25 * torch.randn(B, S, S, C, generator=gen)).to(torch.bfloat16)
    pi = (0.3 * torch.randn(B, S, C, generator=gen)).to(torch.bfloat16)
    pj = (0.3 * torch.randn(B, S, C, generator=gen)).to(torch.bfloat16)

    # Exact fp64 reference.
    z_out_ref = z.double() + pj.double().unsqueeze(2) * pi.double().unsqueeze(1)
    mean_ref = z_out_ref.mean(dim=-1, keepdim=True)
    xc_ref = z_out_ref - mean_ref
    rstd_ref = torch.rsqrt(xc_ref.pow(2).mean(dim=-1, keepdim=True) + eps)
    xn_ref = xc_ref * rstd_ref

    # Simulated T1OR fp32 kernel arithmetic (exact fp32 1/C, two-pass HiFi4).
    inv_c = struct.unpack("<f", struct.pack("<f", 1.0 / C))[0]
    z_out_f32 = z.float() + pj.float().unsqueeze(2) * pi.float().unsqueeze(1)
    mean_f32 = z_out_f32.sum(dim=-1, keepdim=True) * inv_c
    xc_f32 = z_out_f32 - mean_f32
    rstd_f32 = torch.rsqrt(xc_f32.pow(2).sum(dim=-1, keepdim=True) * inv_c + eps)
    xn_f32 = xc_f32 * rstd_f32

    rel = lambda a, b: float((a.double() - b.double()).pow(2).mean().sqrt() / b.double().pow(2).mean().sqrt())
    assert rel(z_out_f32, z_out_ref) < 1e-6
    assert rel(mean_f32, mean_ref) < 1e-6
    assert rel(rstd_f32, rstd_ref) < 1e-5
    assert rel(xn_f32, xn_ref) < 1e-5


def test_t1_or_kernel_guards():
    kdir = pathlib.Path(TT.__file__).parent / "kernels" / "trimul_in_t1"
    for fn in ("reader.cpp", "compute.cpp", "writer.cpp"):
        src = (kdir / fn).read_text()
        assert "T1OR" in src
    comp = (kdir / "compute.cpp").read_text()
    assert "or_layer_norm_batch" in comp
    assert "t1or_elwmul_bcast_row_acc_init" in comp
    assert "cb_pi = tt::CBIndex::c_29" in comp
    assert "cb_pj = tt::CBIndex::c_30" in comp
    rd = (kdir / "reader.cpp").read_text()
    assert "pj_r0_cb = tt::CBIndex::c_31" in rd
    assert "backup_pj_r0" in rd and "patch_pj_row" in rd
