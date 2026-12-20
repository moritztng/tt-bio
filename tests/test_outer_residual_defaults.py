"""Card-free unit tests for outer_residual OR_STATS=1 default tuning and OR_STATS=0 isolation."""
import importlib

import pytest


def _reload_or(monkeypatch, **env):
    for key in (
        "TT_BIO_OR_GRAN",
        "TT_BIO_OR_WFL",
        "TT_BIO_OR_DST2",
        "TT_BIO_OR_ACC4",
        "TT_BIO_OR_STATS_FAST",
        "TT_BIO_OR_FAST_PJ",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, val in env.items():
        monkeypatch.setenv(key, val)
    import tt_bio.outer_residual as mod
    return importlib.reload(mod)


def test_or_stats_defaults_and_stats_off_unchanged(monkeypatch):
    mod = _reload_or(monkeypatch)
    # Module-level attrs keep original OR_STATS=0 values for callers that inspect them.
    assert mod.GRAN == 4
    assert mod.WRITE_FLUSH is False
    assert mod.DST2 is False
    assert mod.ACC4 is False
    assert mod.FAST_PJ is False
    assert mod.STATS_FAST == 0

    # OR_STATS=0 (Blackhole NORMAL_LEVERS / stats=None) must stay completely untouched.
    assert mod._resolve_params(False) == {
        "gran": 4,
        "wfl": False,
        "dst2": False,
        "acc4": False,
        "fast_pj": False,
        "stats_fast": 0,
    }

    # OR_STATS=1 (Wormhole trimul_t1_stats) picks up the graded speedup defaults.
    assert mod._resolve_params(True) == {
        "gran": 12,
        "wfl": True,
        "dst2": False,
        "acc4": True,
        "fast_pj": True,
        "stats_fast": 4,
    }


def test_or_env_overrides_win_on_both_paths(monkeypatch):
    mod = _reload_or(
        monkeypatch,
        TT_BIO_OR_GRAN="4",
        TT_BIO_OR_WFL="0",
        TT_BIO_OR_ACC4="0",
        TT_BIO_OR_FAST_PJ="0",
        TT_BIO_OR_STATS_FAST="0",
        TT_BIO_OR_DST2="1",
    )
    assert mod._resolve_params(True) == {
        "gran": 4,
        "wfl": False,
        "dst2": True,
        "acc4": False,
        "fast_pj": False,
        "stats_fast": 0,
    }
    # Even when TT_BIO_OR_STATS_FAST is set, OR_STATS=0 never turns on OR_STATS_FAST.
    mod2 = _reload_or(monkeypatch, TT_BIO_OR_STATS_FAST="4", TT_BIO_OR_GRAN="8", TT_BIO_OR_WFL="1")
    assert mod2._resolve_params(False) == {
        "gran": 8,
        "wfl": True,
        "dst2": False,
        "acc4": False,
        "fast_pj": False,
        "stats_fast": 0,
    }
    assert mod2._resolve_params(True)["stats_fast"] == 4


def test_or_build_defines_match_stats_flag(monkeypatch):
    pytest.importorskip("ttnn")
    mod = _reload_or(monkeypatch)
    import ttnn

    class _FakeRange:
        def __init__(self):
            self.start = type("C", (), {"x": 0, "y": 0})()
            self.end = type("C", (), {"x": 0, "y": 0})()

    class _FakeCoreRangeSet:
        def ranges(self):
            return [_FakeRange()]

    class _FakeTensor:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.dtype = dtype

    class _FakeDevice:
        def compute_with_storage_grid_size(self):
            return type("G", (), {"x": 8, "y": 9})()

    monkeypatch.setattr(
        mod.core_split,
        "split_work_to_cores",
        lambda g, work, _: (None, _FakeCoreRangeSet(), _FakeCoreRangeSet(), _FakeCoreRangeSet(), work, 0),
    )
    monkeypatch.setattr(
        ttnn,
        "TensorAccessorArgs",
        lambda t: type("A", (), {"get_compile_time_args": lambda self: [0]})(),
    )
    monkeypatch.setattr(ttnn, "RuntimeArgs", lambda: [[[]]])

    class _FakeKD:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    monkeypatch.setattr(ttnn, "CBFormatDescriptor", lambda **kw: kw)
    monkeypatch.setattr(ttnn, "CBDescriptor", lambda **kw: kw)
    monkeypatch.setattr(ttnn, "ReaderConfigDescriptor", lambda: None)
    monkeypatch.setattr(ttnn, "WriterConfigDescriptor", lambda: None)
    monkeypatch.setattr(ttnn, "ComputeConfigDescriptor", lambda **kw: type("CC", (), kw)())
    _FakeKD.SourceType = type("ST", (), {"FILE_PATH": 0})
    monkeypatch.setattr(ttnn, "KernelDescriptor", _FakeKD)

    dev = _FakeDevice()
    z = _FakeTensor((1, 32, 32, 64), ttnn.bfloat8_b)
    pi = _FakeTensor((1, 32, 64), ttnn.bfloat16)
    pj = _FakeTensor((1, 32, 64), ttnn.bfloat16)
    st = _FakeTensor((1, 32, 1, 64), ttnn.float32)

    k_off, _ = mod._build(z, pi, pj, z, z, dev, stats=None, eps=None)
    defs_off = dict(k_off[0].defines)
    assert "OR_STATS" not in defs_off
    assert "OR_WFL" not in defs_off
    assert "OR_ACC4" not in defs_off
    assert "OR_FAST_PJ" not in defs_off
    assert "OR_STATS_FAST" not in defs_off
    assert k_off[0].compile_time_args[3] == 4
    assert k_off[1].compile_time_args[0] == 4
    assert k_off[2].compile_time_args[0] == 4

    k_on, _ = mod._build(z, pi, pj, z, z, dev, stats=st, eps=1e-5)
    defs_on = dict(k_on[0].defines)
    assert defs_on["OR_STATS"] == "1"
    assert defs_on["OR_WFL"] == "1"
    assert defs_on["OR_ACC4"] == "1"
    assert defs_on["OR_FAST_PJ"] == "1"
    assert defs_on["OR_STATS_FAST"] == "4"
    assert k_on[0].compile_time_args[3] == 12
    assert k_on[1].compile_time_args[0] == 12
    assert k_on[2].compile_time_args[0] == 12
    # kt=2 (64/32) is even and >= 2, so inv scaler must be exact 1.0f in bf16 (0x3F80).
    assert k_on[0].compile_time_args[-2] == ((0x3F80 << 16) | 0x3F80)
