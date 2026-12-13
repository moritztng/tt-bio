"""hostlane.beside: a short GIL switch interval while the wrapped call runs, the interpreter's own before and after."""
import sys

import pytest

from tt_bio import hostlane


def test_interval_is_short_inside_and_restored():
    old = sys.getswitchinterval()
    seen = hostlane.beside(lambda x: (sys.getswitchinterval(), x))(7)
    assert seen[1] == 7 and seen[0] < old / 10
    assert sys.getswitchinterval() == old


def test_interval_is_restored_when_the_call_raises():
    old = sys.getswitchinterval()

    def boom():
        raise RuntimeError("finish failed")
    with pytest.raises(RuntimeError, match="finish failed"):
        hostlane.beside(boom)()
    assert sys.getswitchinterval() == old
