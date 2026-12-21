"""Unit checks for Wormhole default tri_in lever `t1_lut2z_ns`."""
from pathlib import Path

from tt_bio import tenstorrent as T, trimul_tail as TT
from tt_bio.rfd4 import trunk as R


def test_t1_lut2z_ns_is_wh_default_only():
    assert "t1_lut2z_ns" in T.LEVERS
    assert "t1_lut2z_ns" in T.UNGRADED_LEVERS
    assert "t1_lut2z_ns" in R.TRAIN_DROPS
    assert "t1_lut2z_ns" in R.WH_NORMAL_LEVERS
    assert "t1_lut2z_ns" in R.WH_FAST_LEVERS
    for s in (R.NORMAL_LEVERS, R.FAST_LEVERS, R.BH_NORMAL_LEVERS, R.BH_FAST_LEVERS):
        assert "t1_lut2z_ns" not in s


def test_gate_lut2z_rows_pipelined():
    src = Path(TT.__file__).resolve().parent / "kernels" / "trimul_gin_moved" / "sigmoid_lut2.hpp"
    text = src.read_text()
    start = text.index("inline void _gate_lut2z_rows_()")
    body = text[start : text.index("\n}", start)]
    assert "TTI_SFPLOAD(p_sfpu::LREG3, 0, SIG_LUT2_AMOD, GBASE);" in body
    assert body.index("TTI_SFPMUL(p_sfpu::LREG3, 14, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);") < body.index(
        "#define _GATE_LUT2Z_STEP_(D)"
    )
    assert "TTI_SFPSTORE(p_sfpu::LREG7, 0, SIG_LUT2_AMOD, 2 * (D))" in body


def test_build_t1_accepts_sigpoly_ov():
    import inspect

    sig = inspect.signature(TT._build_t1)
    assert "sigpoly_ov" in sig.parameters
    assert sig.parameters["sigpoly_ov"].default is None
