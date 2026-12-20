"""Verify Blackhole default RFD4 lever sets including BH_T1_LEVERS and print OLD_BH_NORMAL for ABBA A-arms."""
import sys

import tt_bio.tenstorrent as T
from tt_bio.rfd4 import trunk as TR


def main():
    assert not T.is_wormhole(), "check_modes.py expects a Blackhole card"
    T.set_fast_mode(False)
    normal = TR.mode_levers(training=False)
    train = TR.mode_levers(training=True)
    T.set_fast_mode(True)
    fast = TR.mode_levers(training=False)
    T.set_fast_mode(False)

    old_bh_normal = TR.NORMAL_LEVERS | TR.BH_PROMOTE_LEVERS
    expected_t1 = frozenset({"t1_ln_nogb", "trimul_t1_xn8", "trimul_t1_wpair", "trimul_t1_gwrp4"})
    assert TR.BH_T1_LEVERS == expected_t1, f"BH_T1_LEVERS mismatch: {TR.BH_T1_LEVERS ^ expected_t1}"
    assert normal == old_bh_normal | expected_t1, f"normal mismatch: {normal ^ (old_bh_normal | expected_t1)}"
    assert fast == normal, f"fast != normal on BH: {fast ^ normal}"
    forbidden = {"tok_min_mm", "trimul_t1_stats", "trimul_t1_fgmask", "mask_at_mix_z8"}
    assert not (forbidden & normal), f"forbidden levers active on BH: {forbidden & normal}"
    assert TR.BH_T1_LEVERS <= TR.TRAIN_DROPS, f"BH_T1_LEVERS missing from TRAIN_DROPS: {TR.BH_T1_LEVERS - TR.TRAIN_DROPS}"
    train_leak = (TR.BH_T1_LEVERS | (TR.BH_PROMOTE_LEVERS - TR.WH_TOKEN_LEVERS)) & train
    assert not train_leak, f"promoted levers leaked into training: {train_leak}"

    if "--print-old-bh" in sys.argv:
        print(",".join(sorted(old_bh_normal)))
        return
    if "--print-new-bh" in sys.argv:
        print(",".join(sorted(normal)))
        return

    print(
        f"CHECK_MODES OK: bh_normal={len(normal)} bh_fast={len(fast)} "
        f"old_bh_normal={len(old_bh_normal)} bh_t1={len(TR.BH_T1_LEVERS)} "
        f"train={len(train)} forbidden_off={sorted(forbidden)}"
    )


if __name__ == "__main__":
    main()
