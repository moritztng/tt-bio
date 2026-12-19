"""cleanup() drops every module-level cache entry that holds a device tensor.

A chip worker closes and reopens its device on a model switch. Module-level caches keyed on
``device.id()`` or ``id(device)`` outlived that and handed the next fold tensors on the closed
device; building a program on one segfaulted in TensorAccessorArgs -> AllocatorImpl::get_alignment
(191 prod worker deaths 2026-12-16..19, mostly mol1 after opendde-v2 on the same chip).
"""
import sys
import types

import pytest

pytest.importorskip("ttnn")


class _Tensor:
    def __init__(self, on_device=True):
        self.on_device = on_device

    def storage_type(self):
        return "DEVICE" if self.on_device else "HOST"


@pytest.fixture
def T(monkeypatch):
    from tt_bio import tenstorrent as T

    monkeypatch.setattr(T.ttnn, "Tensor", _Tensor)
    monkeypatch.setattr(T.ttnn, "StorageType", types.SimpleNamespace(DEVICE="DEVICE", HOST="HOST"))
    return T


def test_entries_holding_device_tensors_are_dropped_and_the_rest_kept(T, monkeypatch):
    mod = types.ModuleType("tt_bio._cache_probe")
    mod._CONST = {(0, 1.0): _Tensor()}                     # keyed on device.id(): the prod segfault
    mod._SEL = {(123, 64): (object(), _Tensor())}           # (device, tensor), keyed on id(device)
    mod._NESTED = {"k": {"w": [_Tensor()]}}
    mod._HOST = {"k": _Tensor(on_device=False)}
    mod._PROGRAMS = {("shape",): ([1, 2, 3], {"cb": 4})}    # compiled-program descriptors stay
    mod.REJECTS = {"why": 3}
    monkeypatch.setitem(sys.modules, mod.__name__, mod)

    assert T.drop_device_caches() >= 3

    assert mod._CONST == {} and mod._SEL == {} and mod._NESTED == {}
    assert list(mod._HOST) == ["k"]
    assert mod._PROGRAMS == {("shape",): ([1, 2, 3], {"cb": 4})}
    assert mod.REJECTS == {"why": 3}


def test_modules_outside_tt_bio_are_not_touched(T, monkeypatch):
    mod = types.ModuleType("someone_else")
    mod._CACHE = {"k": _Tensor()}
    monkeypatch.setitem(sys.modules, mod.__name__, mod)

    T.drop_device_caches()

    assert list(mod._CACHE) == ["k"]


def test_cleanup_drops_them_while_the_device_is_still_open(T, monkeypatch):
    mod = types.ModuleType("tt_bio._cache_probe2")
    mod._ZEROS = {("dev", 0): _Tensor()}
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    seen = []
    monkeypatch.setattr(T, "_device", object())
    monkeypatch.setattr(T, "_device_lease", None)
    monkeypatch.setattr(T, "_drain_or_raise", lambda d: None)
    monkeypatch.setattr(T, "_close_device_locked", lambda d: seen.append(dict(mod._ZEROS)))

    T.cleanup()

    assert seen == [{}]
