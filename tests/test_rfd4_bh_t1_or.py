"""Card-free unit tests for Blackhole T1OR v2 (`trimul_t1_or`)."""
import pathlib

import pytest

from tt_bio import tenstorrent as T, trimul_tail as TT
from tt_bio.rfd4 import trunk as R


BH_BANK = 1_461_760
BH_GATE = int(0.85 * BH_BANK)  # 1,242,496 B
WH_BANK = 1_395_424
WH_GATE = int(0.85 * WH_BANK)  # 1,186,110 B


def _bh_kw(**overrides):
    kw = dict(
        nb=8, il=8, w8=True, split=True, b8=True, fg=True, plan=(1, 8),
        dbl_out=True, fgd=2, zpre=2, no_gb=1, t1_lnf=0,
        xn8=True, wpair=2, g8=True, x8=True, pair4=True,
    )
    kw.update(overrides)
    return kw


def test_bh_t1_or_lever_is_bh_and_wh_default_only():
    name = "trimul_t1_or"
    assert name in T.LEVERS
    assert name in T.UNGRADED_LEVERS
    assert name in R.TRAIN_DROPS
    for s in (R.BH_NORMAL_LEVERS, R.BH_FAST_LEVERS, R.BH_T1_OR_LEVERS,
              R.WH_NORMAL_LEVERS, R.WH_FAST_LEVERS, R.WH_T1_OR_LEVERS):
        assert name in s
    for s in (R.BH_T1_LEVERS, R.WH_T1_LEVERS,
              R.NORMAL_LEVERS, R.FAST_LEVERS, T.FAST_LEVERS):
        assert name not in s


def test_bh_t1_or_v2_l1_budgets():
    pkey = (12, 16, 12)
    kw = _bh_kw()
    v1 = TT.t1_cb_bytes(*pkey, False, t1_or=True, t1_or_rb=1, t1_or_pj_dbl=0, t1_or_xc_bfp8=0, **kw)
    v2_rb2 = TT.t1_cb_bytes(*pkey, False, t1_or=True, t1_or_rb=2, t1_or_pj_dbl=0, t1_or_xc_bfp8=0, **kw)
    v2_pjdbl = TT.t1_cb_bytes(*pkey, False, t1_or=True, t1_or_rb=2, t1_or_pj_dbl=1, t1_or_xc_bfp8=0, **kw)
    v2_xcb8 = TT.t1_cb_bytes(*pkey, False, t1_or=True, t1_or_rb=2, t1_or_pj_dbl=1, t1_or_xc_bfp8=1, **kw)

    assert v1 == 1_179_648
    assert v2_rb2 == 1_205_760
    assert v2_pjdbl == 1_230_336
    assert v2_xcb8 == 1_219_584
    for b in (v1, v2_rb2, v2_pjdbl, v2_xcb8):
        assert b <= BH_GATE

    bf_b8, f32_b8 = TT.t1_cb_plan(*pkey, False, t1_or=True, t1_or_rb=2, t1_or_pj_dbl=1, t1_or_xc_bfp8=1,
                                  **{k: v for k, v in kw.items() if k not in ("xn8", "g8", "x8")})
    bf_map, f32_map = dict(bf_b8), dict(f32_b8)
    assert bf_map[7] == 48   # zpre=2 * rb=2 * kt=12
    assert bf_map[16] == 24  # Mb=2 * kt=12 bfp8
    assert bf_map[29] == 12
    assert bf_map[30] == 24  # double-buffered cb_pj
    assert bf_map[31] == 1
    assert f32_map[12] == 2 and f32_map[14] == 2 and f32_map[17] == 2
    assert 16 not in f32_map and 13 not in f32_map
    assert not (set(bf_map) & set(f32_map))


def test_t1_or_select_cfg_auto_bh_and_wh(monkeypatch):
    pkey = (12, 16, 12)
    monkeypatch.setattr(TT, "T1_OR_RB", 0)
    monkeypatch.setattr(TT, "T1_OR_PJ_DBL", -1)
    monkeypatch.setattr(TT, "T1_OR_XC_BFP8", 0)
    bh_cfg = TT._t1_or_select_cfg(
        pkey, False, nb=8, w8=True, split=True, b8=True, il=8, fg=True,
        dbl_out=True, fgd=2, zpre=2, no_gb=1, xn8=True, b8b=False, wpair=2,
        g8=True, x8=True, pair4=True, l1_gate=BH_GATE, is_wh=False,
    )
    assert bh_cfg == (2, 0, 0)

    monkeypatch.setattr(TT, "T1_OR_XC_BFP8", 1)
    bh_cfg_b8 = TT._t1_or_select_cfg(
        pkey, False, nb=8, w8=True, split=True, b8=True, il=8, fg=True,
        dbl_out=True, fgd=2, zpre=2, no_gb=1, xn8=True, b8b=False, wpair=2,
        g8=True, x8=True, pair4=True, l1_gate=BH_GATE, is_wh=False,
    )
    assert bh_cfg_b8 == (2, 0, 1)

    monkeypatch.setattr(TT, "T1_OR_PJ_DBL", 1)
    bh_cfg_dbl = TT._t1_or_select_cfg(
        pkey, False, nb=8, w8=True, split=True, b8=True, il=8, fg=True,
        dbl_out=True, fgd=2, zpre=2, no_gb=1, xn8=True, b8b=False, wpair=2,
        g8=True, x8=True, pair4=True, l1_gate=BH_GATE, is_wh=False,
    )
    assert bh_cfg_dbl == (2, 1, 1)
    monkeypatch.setattr(TT, "T1_OR_PJ_DBL", -1)

    monkeypatch.setattr(TT, "T1_OR_XC_BFP8", 0)
    monkeypatch.setattr(TT, "T1_OR_WH_V2", False)
    wh_cfg = TT._t1_or_select_cfg(
        pkey, "gather", nb=8, w8=True, split=True, b8=True, il=8, fg=True,
        dbl_out=False, fgd=2, zpre=2, no_gb=1, xn8=True, b8b=False, wpair=2,
        g8=True, x8=True, pair4=True, l1_gate=WH_GATE, is_wh=True,
    )
    assert wh_cfg == (1, 0, 0)


@pytest.mark.parametrize("shape_tag", ["512_b4", "256_b32", "128_b128"])
def test_bh_t1_or_shapes_divisible_for_pair4(shape_tag):
    n_map = {"512_b4": (512, 4), "256_b32": (256, 32), "128_b128": (128, 128)}
    S, B = n_map[shape_tag]
    St = S // 32
    nu = B * St * St * 4  # il=8 -> 32//8=4
    assert nu % 4 == 0


def test_t1_or_v2_kernel_guards():
    kdir = pathlib.Path(TT.__file__).parent / "kernels" / "trimul_in_t1"
    comp = (kdir / "compute.cpp").read_text()
    rd = (kdir / "reader.cpp").read_text()
    wr = (kdir / "writer.cpp").read_text()
    assert "or_layer_norm_batch" in comp
    assert "T1OR_LN_BATCH" in comp and "T1OR_XC_BFP8" in comp
    assert "T1OR_PFID" in comp and "T1OR_QFID" in comp
    assert "have_pj_slot" in rd and "copy_row32" in rd
    assert "T1OR_NO_PRE" in rd and "pre = 0;" in rd
    assert "T1_ZPIPE && defined(T1_GATH_WR) && !T1PRE && !T1OR" in rd
    assert "T1OR_WR_MODE" in wr and "GO_OR_PP" in wr and "T1OR_ZO_OP" in wr
