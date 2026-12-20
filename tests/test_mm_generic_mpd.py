"""CPU unit tests for `mm_generic.bound_mpd` / `remember_bound_mpd` and key/import cleanup."""

import ast
import collections
from pathlib import Path
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")
from tt_bio import mm_generic as MG  # noqa: E402


def _make_pd(val):
    cr = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    rt = ttnn.RuntimeArgs()
    rt[0][0] = [val]
    k = ttnn.KernelDescriptor(
        kernel_source="noop.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cr,
        compile_time_args=[],
        runtime_args=rt,
        common_runtime_args=[val],
        config=ttnn.ReaderConfigDescriptor(),
    )
    return ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])


def _reset_mpd(monkeypatch, max_entries=4096):
    monkeypatch.setattr(MG, "_BOUND_MPD", collections.OrderedDict())
    monkeypatch.setattr(MG, "_BOUND_MPD_MAX", max_entries)
    monkeypatch.setattr(MG, "BOUND_MPD_STATS", collections.Counter())
    monkeypatch.setattr(MG, "_MESH_RANGE_CACHE", {})
    monkeypatch.setattr(MG, "_HAS_MPD", None)


def test_bound_mpd_hit_miss_and_copy_isolation(monkeypatch):
    _reset_mpd(monkeypatch)
    dev = SimpleNamespace(shape=ttnn.MeshShape(1, 1))
    entry = {}
    pd = _make_pd(111)

    assert MG.bound_mpd(entry, dev, (1, 2)) is None
    mpd1 = MG.remember_bound_mpd(entry, dev, (1, 2), pd)
    assert isinstance(mpd1, ttnn.MeshProgramDescriptor)

    # Mutate `pd` in place as a rebind does; cached `mpd1` must keep 111.
    pd.kernels[0].common_runtime_args = [222]
    pd.kernels[0].runtime_args[0][0] = [222]
    mpd2 = MG.remember_bound_mpd(entry, dev, (3, 4), pd)
    assert mpd2 is not mpd1

    got1 = MG.bound_mpd(entry, dev, (1, 2))
    got2 = MG.bound_mpd(entry, dev, (3, 4))
    assert got1 is mpd1 and got2 is mpd2
    r = ttnn.MeshCoordinateRange(ttnn.MeshShape(1, 1))
    assert list(got1[r].kernels[0].common_runtime_args) == [111]
    assert list(got2[r].kernels[0].common_runtime_args) == [222]
    assert MG.BOUND_MPD_STATS == {"miss": 1, "hit": 2}


def test_bound_mpd_mesh_shape_isolation_and_lru(monkeypatch):
    _reset_mpd(monkeypatch, max_entries=2)
    dev1 = SimpleNamespace(shape=ttnn.MeshShape(1, 1))
    dev2 = SimpleNamespace(shape=ttnn.MeshShape(1, 2))
    entry = {}
    pd = _make_pd(1)

    m1 = MG.remember_bound_mpd(entry, dev1, (10,), pd)
    m2 = MG.remember_bound_mpd(entry, dev2, (10,), pd)
    assert m1 is not m2
    assert MG.bound_mpd(entry, dev1, (10,)) is m1  # promotes m1 to MRU
    MG.remember_bound_mpd(entry, dev1, (20,), pd)  # evicts m2
    assert MG.bound_mpd(entry, dev2, (10,)) is None
    assert MG.bound_mpd(entry, dev1, (10,)) is m1


def test_bound_mpd_serial_isolation_and_mock_fallback(monkeypatch):
    _reset_mpd(monkeypatch)
    dev = SimpleNamespace(shape=ttnn.MeshShape(1, 1))
    e1, e2 = {}, {}
    pd = _make_pd(7)
    MG.remember_bound_mpd(e1, dev, (5,), pd)
    assert MG.bound_mpd(e2, dev, (5,)) is None

    # Devices without a MeshShape property (unit-test mocks) fall back cleanly.
    mock_dev = SimpleNamespace()
    assert MG.bound_mpd(e1, mock_dev, (5,)) is None
    assert MG.remember_bound_mpd(e1, mock_dev, (5,), pd) is pd

    callable_dev = SimpleNamespace(shape=lambda: ttnn.MeshShape(1, 1))
    assert MG.bound_mpd(e1, callable_dev, (5,)) is None
    assert MG.remember_bound_mpd(e1, callable_dev, (5,), pd) is pd

    # Non-ProgramDescriptor mock returns original object unchanged.
    sentinel = object()
    assert MG.remember_bound_mpd(e1, dev, (9,), sentinel) is sentinel


def test_mm_generic_key_uses_fast_hashable_metadata():
    t = SimpleNamespace(
        padded_shape=ttnn.Shape([1, 32, 64]),
        dtype=ttnn.bfloat16,
        memory_config=lambda: ttnn.DRAM_MEMORY_CONFIG,
    )
    k = MG._key(t, t, [t], (1, 1), (ttnn.MathFidelity.HiFi2, True, False, False), (), "kdir")
    assert k[0][0] == str(t.padded_shape)
    assert k[0][1] is ttnn.bfloat16
    assert k[0][2] == ttnn.DRAM_MEMORY_CONFIG
    hash(k)


def test_hot_modules_avoid_in_function_relative_imports():
    allowed_loaders = {
        "trimul_tail.py": {"_tt", "_ops", "_tq", "_is_alloc_refusal"},
        "triatt_ln.py": {"_tt"},
        "triatt_qkv.py": {"_tt", "_trimul_tail"},
        "triatt_sdpa.py": {"_tt", "_ops"},
        "bmm_res.py": {"_tt", "_ops"},
        "reblock_permute.py": {"_tt_mod", "_pk_mod"},
    }
    root = Path(__file__).resolve().parent.parent / "tt_bio"
    for fname, allowed in allowed_loaders.items():
        tree = ast.parse((root / fname).read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in allowed:
                    continue
                for sub in ast.walk(node):
                    if isinstance(sub, ast.ImportFrom) and (sub.level or 0) > 0:
                        pytest.fail(f"{fname}:{sub.lineno} in {node.name}() still has relative import")
