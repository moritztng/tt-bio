"""Card-free check of Wormhole default promotion for `pair_block_lofi_h2`."""
import json
import sys

import tt_bio.tenstorrent as T
from tt_bio.rfd4 import trunk as TR


def main() -> int:
    orig_wh = T.is_wormhole
    orig_fast = T._FAST_MODE
    try:
        checks = {}
        for wh in (True, False):
            T.is_wormhole = lambda w=wh: w
            for fast in (False, True):
                T._FAST_MODE = fast
                for train in (False, True):
                    s = TR.mode_levers(training=train)
                    key = f"wh={int(wh)}_fast={int(fast)}_train={int(train)}"
                    has = "pair_block_lofi_h2" in s
                    checks[key] = has
                    expected = not train
                    assert has == expected, f"{key}: pair_block_lofi_h2={has}, expected {expected}"
        assert "pair_block_lofi_h2" in TR.WH_NORMAL_LEVERS
        assert "pair_block_lofi_h2" in TR.WH_FAST_LEVERS
        assert "pair_block_lofi" in TR.WH_NORMAL_LEVERS
        assert "pair_block_lofi" in TR.WH_FAST_LEVERS
        assert TR.WH_FAST_LEVERS == TR.WH_NORMAL_LEVERS
        assert "pair_block_lofi_h2" not in TR.NORMAL_LEVERS
        assert "pair_block_lofi_h2" not in TR.FAST_LEVERS
        assert "pair_block_lofi_h2" in TR.BH_NORMAL_LEVERS
        assert "pair_block_lofi_h2" in TR.BH_FAST_LEVERS
        assert "pair_block_lofi_h2" in TR.TRAIN_DROPS
        assert "trimul_bres_bh_dram" in TR.BH_NORMAL_LEVERS
        assert "trimul_bres_bh_dram" in TR.BH_FAST_LEVERS
        assert "trimul_bres_bh_dram" not in TR.NORMAL_LEVERS
        assert "trimul_bres_bh_dram" not in TR.FAST_LEVERS
        assert "trimul_bres_bh_dram" not in TR.WH_NORMAL_LEVERS
        assert "trimul_bres_bh_dram" not in TR.WH_FAST_LEVERS
        assert "trimul_bres_bh_dram" in TR.TRAIN_DROPS
        for name in ("t2_ln_nogb", "t2_retile_batch", "t2_sbw4", "t2_sig_lut2", "t2_wh_h3_m4"):
            assert name in TR.WH_NORMAL_LEVERS
            assert name in TR.WH_FAST_LEVERS
            assert name not in TR.NORMAL_LEVERS
            assert name not in TR.FAST_LEVERS
            assert name in TR.TRAIN_DROPS
        for name in ("t2_retile_batch", "t2_sbw4", "t2_sig_lut2", "t2_wh_h3_m4", "t2_lofi"):
            assert name not in TR.BH_NORMAL_LEVERS
            assert name not in TR.BH_FAST_LEVERS
        for name in ("t2_ln_nogb", "t2_pk_mb4", "t2_rt_alias", "t2_pk_in1"):
            assert name in TR.BH_NORMAL_LEVERS
            assert name in TR.BH_FAST_LEVERS
            assert name not in TR.NORMAL_LEVERS
            assert name not in TR.FAST_LEVERS
            assert name in TR.TRAIN_DROPS
        for name in TR.BH_T2_V2_LEVERS:
            assert name in TR.BH_NORMAL_LEVERS
            assert name in TR.BH_FAST_LEVERS
            assert name not in TR.WH_NORMAL_LEVERS
            assert name not in TR.WH_FAST_LEVERS
            assert name not in TR.NORMAL_LEVERS
            assert name not in TR.FAST_LEVERS
            assert name in TR.TRAIN_DROPS
        assert "t2_lofi" not in TR.WH_NORMAL_LEVERS
        assert "t2_lofi" not in TR.WH_FAST_LEVERS
        assert "trimul_bres_wh_dram" in TR.WH_NORMAL_LEVERS
        assert "trimul_bres_wh_dram" in TR.WH_FAST_LEVERS
        assert "trimul_bres_wh_dram" not in TR.BH_NORMAL_LEVERS
        assert "trimul_bres_wh_dram" not in TR.BH_FAST_LEVERS
        assert "trimul_bres_wh_dram" not in TR.NORMAL_LEVERS
        assert "trimul_bres_wh_dram" not in TR.FAST_LEVERS
        assert "trimul_bres_wh_dram" in TR.TRAIN_DROPS
        assert "trimul_t1_or" in TR.BH_NORMAL_LEVERS
        assert "trimul_t1_or" in TR.BH_FAST_LEVERS
        assert "trimul_t1_or" in TR.WH_NORMAL_LEVERS
        assert "trimul_t1_or" in TR.WH_FAST_LEVERS
        assert "trimul_t1_or" not in TR.NORMAL_LEVERS
        assert "trimul_t1_or" not in TR.FAST_LEVERS
        assert "trimul_t1_or" in TR.TRAIN_DROPS
        assert "t1_lut2z_ns" in TR.WH_NORMAL_LEVERS
        assert "t1_lut2z_ns" in TR.WH_FAST_LEVERS
        assert "t1_lut2z_ns" not in TR.BH_NORMAL_LEVERS
        assert "t1_lut2z_ns" not in TR.BH_FAST_LEVERS
        assert "t1_lut2z_ns" not in TR.NORMAL_LEVERS
        assert "t1_lut2z_ns" not in TR.FAST_LEVERS
        assert "t1_lut2z_ns" in TR.TRAIN_DROPS
        for name in TR.BH_T1_V3_LEVERS:
            assert name in TR.BH_NORMAL_LEVERS
            assert name in TR.BH_FAST_LEVERS
            assert name not in TR.WH_NORMAL_LEVERS
            assert name not in TR.WH_FAST_LEVERS
            assert name not in TR.NORMAL_LEVERS
            assert name not in TR.FAST_LEVERS
            assert name in TR.TRAIN_DROPS
        for name in TR.BH_TOK_W8_LEVERS:
            assert name in TR.BH_NORMAL_LEVERS
            assert name in TR.BH_FAST_LEVERS
            assert name not in TR.WH_NORMAL_LEVERS
            assert name not in TR.WH_FAST_LEVERS
            assert name not in TR.NORMAL_LEVERS
            assert name not in TR.FAST_LEVERS
            assert name in TR.TRAIN_DROPS
    finally:
        T.is_wormhole = orig_wh
        T._FAST_MODE = orig_fast
    assert len(TR.WH_NORMAL_LEVERS) == 66, len(TR.WH_NORMAL_LEVERS)
    assert len(TR.WH_FAST_LEVERS) == 66, len(TR.WH_FAST_LEVERS)
    assert len(TR.BH_NORMAL_LEVERS) == 70, len(TR.BH_NORMAL_LEVERS)
    assert len(TR.BH_FAST_LEVERS) == 70, len(TR.BH_FAST_LEVERS)
    print(json.dumps({
        "ok": True,
        "wh_normal_count": len(TR.WH_NORMAL_LEVERS),
        "wh_fast_count": len(TR.WH_FAST_LEVERS),
        "bh_normal_count": len(TR.BH_NORMAL_LEVERS),
        "bh_fast_count": len(TR.BH_FAST_LEVERS),
        "checks": checks,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
