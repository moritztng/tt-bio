"""The compact atom-pair path defaults on only where it is graded: --fast on Blackhole.

The A/B and the 11-set grade both ran with TT_BIO_OF3_COMPACT_APC_SINGLE=1 in the environment,
so the DEFAULT itself was never exercised on a card. These are its truth table.
"""
import pytest

tt = pytest.importorskip("tt_bio.tenstorrent", reason="ttnn is not installed on this host")
worker = pytest.importorskip("tt_bio.worker")


@pytest.fixture
def modes(monkeypatch):
    """Drive `fast_mode()` and `arch_name()` without a card."""

    def _set(fast, arch):
        monkeypatch.setattr(tt, "fast_mode", lambda: fast)
        monkeypatch.setattr(tt, "arch_name", lambda: arch)

    return _set


@pytest.mark.parametrize("fast,arch,want", [
    (True, "blackhole", True),      # graded: 11 complexes, both models, PASS
    (False, "blackhole", False),    # normal mode saves 1-2 %, below the bar
    (True, "wormhole_b0", False),   # no Wormhole grade yet
    (False, "wormhole_b0", False),
])
def test_default_is_on_only_for_fast_on_blackhole(modes, fast, arch, want):
    modes(fast, arch)
    assert worker._of3_compact_apc_default() is want


def test_module_flag_forces_it_on_everywhere(modes, monkeypatch):
    import tt_bio.openfold3_host_prep as hp

    monkeypatch.setattr(hp, "COMPACT_APC_SINGLE", True)
    modes(False, "wormhole_b0")
    assert worker._of3_compact_apc_default() is True


def test_env_flag_overrides_the_default_both_ways(modes, monkeypatch):
    from tt_bio.envflags import env_flag

    modes(True, "blackhole")
    monkeypatch.setenv("TT_BIO_OF3_COMPACT_APC_SINGLE", "0")
    assert env_flag("TT_BIO_OF3_COMPACT_APC_SINGLE", worker._of3_compact_apc_default()) is False
    modes(False, "wormhole_b0")
    monkeypatch.setenv("TT_BIO_OF3_COMPACT_APC_SINGLE", "1")
    assert env_flag("TT_BIO_OF3_COMPACT_APC_SINGLE", worker._of3_compact_apc_default()) is True
