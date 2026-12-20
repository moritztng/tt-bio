"""Verify Blackhole default RFD4 lever sets including `pair_block_lofi_h2` and print base lever list for ABBA A-arms."""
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

    assert "pair_block_lofi_h2" in TR.BH_NORMAL_LEVERS
    assert "pair_block_lofi_h2" in TR.BH_FAST_LEVERS
    assert TR.BH_PAIR_WS_LEVERS == frozenset({"pair_block_lofi_h2"})
    assert normal == TR.BH_NORMAL_LEVERS, f"normal mismatch: {normal ^ TR.BH_NORMAL_LEVERS}"
    assert fast == normal, f"fast != normal on BH: {fast ^ normal}"
    assert "pair_block_lofi_h2" not in TR.WH_NORMAL_LEVERS
    assert "pair_block_lofi_h2" not in TR.WH_FAST_LEVERS
    assert "pair_block_lofi_h2" not in TR.NORMAL_LEVERS
    assert "pair_block_lofi_h2" not in TR.FAST_LEVERS
    forbidden = {"tok_min_mm", "trimul_t1_stats", "trimul_t1_fgmask", "mask_at_mix_z8"}
    assert not (forbidden & normal), f"forbidden levers active on BH: {forbidden & normal}"
    assert "pair_block_lofi_h2" in TR.TRAIN_DROPS
    assert "pair_block_lofi_h2" not in train, "pair_block_lofi_h2 leaked into training"

    old_bh = normal - TR.BH_PAIR_WS_LEVERS
    assert "pair_block_lofi" in old_bh, "expected pair_block_lofi in BH base set"

    if "--print-old-bh" in sys.argv:
        print(",".join(sorted(old_bh)))
        return
    if "--print-new-bh" in sys.argv:
        print(",".join(sorted(normal)))
        return

    print(
        f"CHECK_MODES OK: bh_normal={len(normal)} bh_fast={len(fast)} "
        f"old_bh={len(old_bh)} wh_normal={len(TR.WH_NORMAL_LEVERS)} "
        f"train={len(train)} lofi_h2_in_bh=True lofi_h2_in_train=False"
    )


if __name__ == "__main__":
    main()
