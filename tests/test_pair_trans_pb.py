"""Card-free unit tests for tt_bio.pair_trans_pb and Blackhole-only guards."""
from __future__ import annotations

import math
import types

import torch
import torch.nn.functional as F
import ttnn

from tt_bio import pair_trans_pb as PTPB
from tt_bio import tenstorrent as T


def test_split_rows_covers_all_rows_aligned():
    for m, ncores, step in ((8192, 120, 1), (8192, 120, 2), (8192, 120, 4), (2048, 120, 2), (18432, 110, 4)):
        splits = PTPB._split_rows(m, ncores, step)
        assert len(splits) == ncores
        assert sum(n for _, n in splits) == m
        assert all(r0 % step == 0 and n % step == 0 for r0, n in splits)
        cur = 0
        for r0, n in splits:
            assert r0 == cur
            cur += n
        assert cur == m
        ns = [n for _, n in splits]
        assert max(ns) - min(ns) <= step


def test_hm_step_l1_vs_dram(monkeypatch):
    monkeypatch.setattr(PTPB, "HM_SPLIT", None)
    l1_out = types.SimpleNamespace(memory_config=lambda: ttnn.L1_MEMORY_CONFIG)
    dr_out = types.SimpleNamespace(memory_config=lambda: ttnn.DRAM_MEMORY_CONFIG)
    assert PTPB._hm_step(l1_out, 16, 8192) == 2
    assert PTPB._hm_step(dr_out, 16, 8192) == 4
    assert PTPB._hm_step(l1_out, 0, 8192) == 1


def test_u_stride_coprime():
    for n_units in (128, 512, 1152, 2048):
        s = PTPB._u_stride(n_units, 17)
        assert math.gcd(s, n_units) == 1
    assert PTPB._u_stride(512, 1) == 1


def test_cb_bytes_within_blackhole_l1():
    # Default config: kt=4, nh=16, ct=4, bf16 weights, mb=4, j_chunk=16, rb=4, wb=4, b_mode=0, fc3_sep=1, ln1p=2, all_bf16=1, pb_fold=1
    b_to = PTPB._cb_bytes(4, 16, 4, ttnn.bfloat16, 4, 16, 0, 4, 4, 0, 1, 2, 1, 1, 0, True)
    b_pb = PTPB._cb_bytes(4, 16, 4, ttnn.bfloat16, 4, 16, 16, 4, 4, 0, 1, 2, 1, 1, 1, True)
    assert b_to < 1_100_000
    assert b_pb < 1_250_000


def test_fold_pb_weights_math_exact():
    torch.manual_seed(0)
    C, H = 128, 24
    z = torch.randn(4, C, dtype=torch.float64) * 2.0 + 0.3
    g = torch.randn(C, dtype=torch.float64) * 0.3 + 1.0
    b = torch.randn(C, dtype=torch.float64) * 0.2
    w = torch.randn(C, H, dtype=torch.float64) * 0.15

    ln_ref = F.layer_norm(z, (C,), g, b, 1e-5) @ w
    wg = g[:, None] * w
    wc = wg - wg.mean(dim=0, keepdim=True)
    bw = b @ w
    m = z.mean(dim=-1, keepdim=True)
    v = (z * z).mean(dim=-1, keepdim=True) - m * m
    rstd = torch.rsqrt(v.clamp_min(0.0) + 1e-5)
    folded = (z @ wc) * rstd + bw
    assert (ln_ref - folded).abs().max().item() < 1e-12


def test_pair_trans_pb_declines_when_taping(monkeypatch):
    from tt_bio import ops
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    monkeypatch.setattr(ops, "taping", lambda: True)
    assert PTPB.pair_trans_pb(None, None, None, None, None, (8, 9)) is None


def test_levers_registered_wh_promoted():
    import tt_bio.boltz2 as B

    for name in ("pair_trans_pb", "pair_trans_pb_lofi"):
        assert name in T.LEVERS
        assert name in T.UNGRADED_LEVERS
        assert name not in T.NORMAL_LEVERS
        assert name not in T.FAST_LEVERS
    assert "pair_trans_pb" in B.WH_LEVERS_NORMAL
    assert "pair_trans_pb" in B.WH_LEVERS_FAST
    assert "pair_trans_pb_lofi" not in B.WH_LEVERS_NORMAL
    assert "pair_trans_pb_lofi" not in B.WH_LEVERS_FAST


def test_cb_bytes_c256_bfp8_within_blackhole_l1():
    for ln1p in (1, 2):
        b = PTPB._cb_bytes(
            8, 32, 8, ttnn.bfloat8_b,
            PTPB.C256_B8_CFG["cmp_batch"], PTPB.C256_B8_CFG["j_chunk"], 0,
            PTPB.C256_B8_CFG["rb"], PTPB.C256_B8_CFG["wb"],
            PTPB.C256_B8_CFG["b_mode"], PTPB.C256_B8_CFG["fc3_sep"],
            ln1p, PTPB.C256_B8_CFG["sq_bf16"], PTPB.C256_B8_CFG["all_bf16"],
            0, True, zdtype=ttnn.bfloat8_b, act8=PTPB.C256_B8_CFG["act8"],
            inter_bf16=PTPB.C256_B8_CFG["inter_bf16"],
        )
        assert b < 1_450_000, f"ln1p={ln1p} cb_bytes={b}"


def test_t1_gath_wr_scoped_not_global():
    from tt_bio import esmfold2_runtime as ER, trimul_tail as TT

    gwr = dict(ER._BH_KNOBS) if False else next(v for m, a, v in ER._BH_KNOBS if (m, a) == ("trimul_tail", "T1_GATH_WR"))
    assert isinstance(gwr, dict), "T1_GATH_WR must be scoped dict in _BH_KNOBS, never global 2"
    assert TT._t1_knob(gwr, (8, 16, 8), 0) == 2
    assert TT._t1_knob(gwr, (12, 24, 12), 0) == 0
    assert TT._t1_knob(gwr, (16, 32, 16), 0) == 0


def test_bh_knobs_t1_ln_fused_explicit_3_and_c256_rpace2():
    from tt_bio import esmfold2_runtime as ER

    lnf = next(v for m, a, v in ER._BH_KNOBS if (m, a) == ("trimul_tail", "T1_LN_FUSED"))
    assert lnf == 3, "T1_LN_FUSED must be explicit 3 in _BH_KNOBS (None gates out B==1)"
    assert PTPB.C256_B8_CFG["r_pace"] == 2
