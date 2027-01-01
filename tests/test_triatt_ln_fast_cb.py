"""triatt_ln: the one-tile c_17 and the LN_TMP1 kernel form are switched together.

OpenDDE v2 --fast on Blackhole sets LN_FAST and LN_MMRED_FAST. The define honoured the second, the buffer size did
not, so the kernel packed Kt tiles into a one-tile buffer and the first trunk cycle hung.
"""
import inspect

import pytest

from tt_bio import triatt_ln


@pytest.mark.parametrize("fast,mmred,mb,ws,want", [
    (True, False, 1, False, True),
    (True, True, 1, False, False),
    (True, False, 4, False, False),
    (True, False, 1, True, False),
    (False, False, 1, False, False),
])
def test_ln_fast_on(monkeypatch, fast, mmred, mb, ws, want):
    monkeypatch.setattr(triatt_ln, "LN_FAST", fast)
    monkeypatch.setattr(triatt_ln, "LN_MMRED_FAST", mmred)
    assert triatt_ln._ln_fast_on(mb, ws) is want


def test_define_and_buffer_share_the_test():
    src = inspect.getsource(triatt_ln._build)
    assert src.count("_ln_fast_on(mb, ws)") == 2
    assert '("LN_TMP1", "1")] if _ln_fast_on(mb, ws)' in src
    assert "_c17 = 1 if _ln_fast_on(mb, ws) else mb * kt" in src
