"""Verify Blackhole default RFD4 lever sets on the target card and print OLD_NORMAL for ABBA A-arms."""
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

    assert normal == TR.BH_NORMAL_LEVERS, f"normal mismatch: {normal ^ TR.BH_NORMAL_LEVERS}"
    assert fast == normal, f"fast != normal on BH: {fast ^ normal}"
    assert len(TR.BH_PROMOTE_LEVERS) == 16, f"expected 16 promoted levers, got {len(TR.BH_PROMOTE_LEVERS)}"
    assert TR.BH_PROMOTE_LEVERS <= normal, f"missing promoted levers: {TR.BH_PROMOTE_LEVERS - normal}"
    forbidden = {"tok_min_mm", "trimul_t1_stats", "trimul_t1_fgmask", "mask_at_mix_z8"}
    assert not (forbidden & normal), f"forbidden levers active on BH: {forbidden & normal}"
    train_leak = (TR.BH_PROMOTE_LEVERS - TR.WH_TOKEN_LEVERS) & train
    assert not train_leak, f"promoted levers leaked into training: {train_leak}"

    if "--print-old" in sys.argv:
        print(",".join(sorted(TR.NORMAL_LEVERS)))
        return
    if "--print-new" in sys.argv:
        print(",".join(sorted(TR.BH_NORMAL_LEVERS)))
        return

    print(
        f"CHECK_MODES OK: bh_normal={len(normal)} bh_fast={len(fast)} "
        f"old_normal={len(TR.NORMAL_LEVERS)} promoted={len(TR.BH_PROMOTE_LEVERS)} "
        f"train={len(train)} forbidden_off={sorted(forbidden)}"
    )


if __name__ == "__main__":
    main()
