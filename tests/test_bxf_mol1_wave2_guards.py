"""Card-free unit tests for Mol-1 Blackhole Wave-2 width unlocks (pair_ln kt=10/14, T1_FG_KEYS)."""
from __future__ import annotations

import tt_bio.pair_ln as pair_ln
import tt_bio.trimul_tail as trimul_tail

BH_L1 = 1_499_136
BH_L1_CAP = int(BH_L1 * 0.85)


def test_pair_ln_cb_bytes_fit_bh_l1_at_mol1_widths():
    for kt in (10, 14):
        ln_bytes = pair_ln._cb_bytes(kt, 0, pair_ln.CMP_BATCH, 0, pair_ln.RB, pair_ln.W_BATCH)
        assert ln_bytes < BH_L1_CAP, f"pair_ln kt={kt} CB bytes {ln_bytes} exceed {BH_L1_CAP}"
        for h in (10, 14, 16):
            hm_bytes = pair_ln._cb_bytes(kt, 1, pair_ln.CMP_BATCH, h, pair_ln.RB, pair_ln.W_BATCH)
            assert hm_bytes < BH_L1_CAP, f"pair_ln_hm kt={kt} h={h} CB bytes {hm_bytes} exceed {BH_L1_CAP}"


def test_t1_fgate_keys_and_l1_budget_for_mol1():
    for key in ((10, 20, 10), (14, 28, 14)):
        assert key in trimul_tail.T1_FG_KEYS
        # Default (fg=False) stays off so main/baseline paths are unaffected.
        assert not trimul_tail.t1_fgate(key, mask=None, fg=False)
        # Armed unmasked qualifies (when packer sigmoid is active).
        if trimul_tail._t1_psig() and not (trimul_tail.RNE & 1):
            assert trimul_tail.t1_fgate(key, mask=None, fg=True)
            assert not trimul_tail.t1_fgate(key, mask=object(), fg=True, mask01=False)
            assert trimul_tail.t1_fgate(key, mask=object(), fg=True, mask01=True)

        kt, ct2, ntg = key
        for w8 in (False, True):
            for b8 in (False, True):
                cb_fg = trimul_tail.t1_cb_bytes(kt, ct2, ntg, mask=False, w8=w8, b8=b8, fg=True)
                cb_plain = trimul_tail.t1_cb_bytes(kt, ct2, ntg, mask=False, w8=w8, b8=b8, fg=False)
                assert cb_fg <= BH_L1_CAP, (
                    f"key={key} w8={w8} b8={b8} fg CB bytes {cb_fg} exceed {BH_L1_CAP}"
                )
                assert cb_fg <= cb_plain, (
                    f"expected fg=True ({cb_fg}) <= plain ({cb_plain}) for key={key} w8={w8} b8={b8}"
                )
