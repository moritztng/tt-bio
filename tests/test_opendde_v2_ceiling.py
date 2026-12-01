"""opendde-v2's size ceiling on both launch arches: the measured cap admitted, one more refused before a device opens.

Blackhole: 1536, walked on an isolated p300c pair to the top of the ladder. Wormhole: 1280, walked on a Galaxy, 1344 fails on DRAM fragmentation.

opendde-v2 shares opendde's trunk, which freezes at 1536 on Blackhole and leaves the chip refusing device opens.
The row is tt_bio/size_limits.py "opendde-v2". The CLI cases go through `tt-bio predict` the way a user runs it,
in both input forms the model takes (YAML and an upstream JSON job list). The served case is the number
JapanFold's catalog reads: japanfold.catalog.engine_ceiling returns size_limits.ceiling(model, arch).residues.
Nothing here opens a device.
"""

import json

import pytest

click = pytest.importorskip("click")
from click.testing import CliRunner

from tt_bio import main, size_limits as sl

CAP = {"blackhole": (1536, None, "ladder_top"), "wormhole_b0": (1280, 1344, "memory")}
ARCHES = tuple(CAP)
UBQ = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"


class _PastTheGuard(Exception):
    pass


def _tile(n):
    return (UBQ * (n // len(UBQ) + 1))[:n]


@pytest.fixture
def no_device(monkeypatch):
    opened = []

    def boom(*a, **k):
        opened.append(1)
        raise AssertionError("a device was opened before the size guard refused")

    from tt_bio import tenstorrent
    for name in ("get_device", "open_device"):
        if hasattr(tenstorrent, name):
            monkeypatch.setattr(tenstorrent, name, boom)
    return opened


def _yaml(tmp_path, n):
    f = tmp_path / f"t{n}.yaml"
    f.write_text(f"sequences:\n  - protein:\n      id: A\n      sequence: {_tile(n)}\n")
    return f


def _json(tmp_path, n):
    f = tmp_path / f"t{n}.json"
    f.write_text(json.dumps([{"name": f"tile_{n}", "sequences": [{"proteinChain": {"sequence": _tile(n), "count": 1}}]}]))
    return f


def _predict(tmp_path, f):
    return CliRunner().invoke(main.cli, ["predict", str(f), "--model", "opendde-v2",
                                         "--out_dir", str(tmp_path / "out")])


@pytest.mark.parametrize("arch", ARCHES)
def test_the_row_is_the_measured_cap(arch):
    cap, fail, binds = CAP[arch]
    c = sl.ceiling("opendde-v2", arch)
    assert (c.residues, c.pass_at, c.fail_at, c.binds) == (cap, cap, fail, binds)
    assert c.tokens == cap


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("form", [_yaml, _json])
def test_cli_refuses_one_above_the_cap_before_a_device_opens(tmp_path, monkeypatch, no_device, arch, form):
    cap = CAP[arch][0]
    monkeypatch.setattr(sl, "current_arch", lambda: arch)
    res = _predict(tmp_path, form(tmp_path, cap + 1))
    msg = str(res.output) + str(res.exception)
    assert res.exit_code != 0 and str(cap + 1) in msg and str(cap) in msg and "opendde-v2" in msg, msg
    assert not no_device


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("form", [_yaml, _json])
def test_cli_admits_the_cap(tmp_path, monkeypatch, arch, form):
    cap = CAP[arch][0]
    monkeypatch.setattr(sl, "current_arch", lambda: arch)
    monkeypatch.setattr(main, "_resolve_recycling_steps", lambda *a, **k: (_ for _ in ()).throw(_PastTheGuard))
    res = _predict(tmp_path, form(tmp_path, cap))
    assert isinstance(res.exception, _PastTheGuard), f"{cap} was stopped: {res.output}{res.exception!r}"


@pytest.mark.parametrize("arch", ARCHES)
def test_a_ligand_on_top_of_the_cap_is_refused(arch):
    cap = CAP[arch][0]
    sl.check("opendde-v2", cap, arch=arch)
    sl.check("opendde-v2", 976, ligand_atoms=48, arch=arch)     # the measured k1024_7wux shape
    with pytest.raises(sl.SizeTooLargeError, match="tokens"):
        sl.check("opendde-v2", cap, ligand_atoms=1, arch=arch)


@pytest.mark.parametrize("arch", ARCHES)
def test_the_served_ceiling_is_the_cap(arch):
    """What japanfold.catalog.engine_ceiling publishes for this model on the serving arch."""
    c = sl.ceiling("opendde-v2", arch)
    assert c.measured and c.counts == sl.RESIDUES and c.residues == CAP[arch][0]
    with pytest.raises(sl.SizeTooLargeError):
        sl.check("opendde-v2", CAP[arch][0] + 1, arch=arch)
