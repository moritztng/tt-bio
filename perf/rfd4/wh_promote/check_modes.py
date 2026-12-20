"""Card-free check of Wormhole default promotion (trimul_t1_gwrp4, S3 tokblock, OR_STATS=1 defaults)."""
import json
import sys

import tt_bio.outer_residual as OR
import tt_bio.tenstorrent as T
from tt_bio.rfd4 import trunk as TR


def main() -> int:
    wh_only_promoted = {"trimul_t1_gwrp4"}
    shared_promoted = {"tok_out_mm_gres", "tok_adaln_node_norm", "tok_fc_mm_gate"}
    promoted = wh_only_promoted | shared_promoted
    orig_wh = T.is_wormhole
    orig_fast = T._FAST_MODE
    try:
        results = {}
        for wh in (True, False):
            T.is_wormhole = lambda w=wh: w
            for fast in (False, True):
                T._FAST_MODE = fast
                for train in (False, True):
                    s = TR.mode_levers(training=train)
                    key = f"wh={int(wh)}_fast={int(fast)}_train={int(train)}"
                    results[key] = sorted(s & promoted)
                    if wh and not train:
                        assert promoted <= s, f"{key} missing {promoted - s}"
                    elif (not wh) and (not train):
                        assert shared_promoted <= s, f"{key} missing BH {shared_promoted - s}"
                        assert not (wh_only_promoted & s), f"{key} unexpectedly has {wh_only_promoted & s}"
                    else:
                        assert not (promoted & s), f"{key} unexpectedly has {promoted & s}"
        assert ("trimul_t1_stats" in TR.WH_NORMAL_LEVERS) and ("trimul_t1_stats" in TR.WH_FAST_LEVERS)
        assert "trimul_t1_stats" not in (TR.NORMAL_LEVERS | TR.FAST_LEVERS | TR.BH_NORMAL_LEVERS | TR.BH_FAST_LEVERS)
        assert promoted <= TR.TRAIN_DROPS
        assert OR._resolve_params(False) == {
            "gran": 4, "wfl": False, "dst2": False, "acc4": False, "fast_pj": False, "stats_fast": 0,
        }, OR._resolve_params(False)
        assert OR._resolve_params(True) == {
            "gran": 12, "wfl": True, "dst2": False, "acc4": True, "fast_pj": True, "stats_fast": 4,
        }, OR._resolve_params(True)
    finally:
        T.is_wormhole = orig_wh
        T._FAST_MODE = orig_fast
    print(json.dumps({
        "ok": True,
        "wh_normal_count": len(TR.WH_NORMAL_LEVERS),
        "wh_fast_count": len(TR.WH_FAST_LEVERS),
        "bh_normal_count": len(TR.NORMAL_LEVERS),
        "bh_fast_count": len(TR.FAST_LEVERS),
        "or_stats_off": OR._resolve_params(False),
        "or_stats_on": OR._resolve_params(True),
        "checks": results,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
