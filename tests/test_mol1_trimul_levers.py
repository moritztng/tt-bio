"""Mol-1's levers reach Mol-1 alone: protenix.mode_levers adds them only at c_z 448, MOL1_BH on Blackhole and MOL1_WH
on Wormhole, its --fast is that normal set plus MOL1_BH_FAST / MOL1_WH_FAST, and every other checkpoint's set is as it was.

Run: TT_VISIBLE_DEVICES= python3 -m pytest tests/test_mol1_trimul_levers.py
"""
import pytest
import torch

from tt_bio import protenix as P
from tt_bio import tenstorrent as T


def _levers(c_z, wh, fast, monkeypatch):
    monkeypatch.setattr(T, "is_wormhole", lambda: wh)
    monkeypatch.setattr(T, "_FAST_MODE", fast)
    monkeypatch.delenv("TT_BIO_LEVERS", raising=False)
    return P.mode_levers({"layernorm_z_cycle.weight": torch.zeros(c_z)})


@pytest.mark.parametrize("wh", [False, True])
@pytest.mark.parametrize("fast", [False, True])
def test_mol1_set_only_at_448(wh, fast, monkeypatch):
    base = _levers(128, wh, False, monkeypatch) | P.WIDE_NORMAL | (P.MOL1_WH if wh else P.MOL1_BH)
    normal = base if wh else (base | P.MOL1_BH_L3) - P.MOL1_BH_L3_DROP
    got = _levers(448, wh, fast, monkeypatch)
    full = base | P.MOL1_WH_FAST if wh else (base | P.MOL1_BH_L3 | P.MOL1_BH_FAST) - (
        P.MOL1_BH_L3_DROP | P.MOL1_BH_FAST_UNGRADED)
    assert got == (full if fast else normal)
    if not wh and fast:
        assert {"trimul_t1b8_near", "opm_prologue", "opm_fused_chunked", "relp_gather",
                "trimul_t1_wstream", "ws_hsplit_wmc", "triatt_tail_pg", "triatt_stream",
                "ws_lofi", "trimul_t1_lofi", "trimul_bres_lofi", "trimul_t2_lofi"} <= got
    if not wh and not fast:
        assert "trimul_t1_wstream" not in got
    for c_z in (128, 256, 384):           # Protenix-v1, Protenix-v2, OpenDDE: no Mol-1 lever
        other = _levers(c_z, wh, fast, monkeypatch)
        assert not other & {"trimul_t1_c320", "trimul_t1_c448", "opm_fused"}
        if c_z != 256:                    # Protenix-v2 carries the OPM pair from its own trunk stack on both chips
            assert not other & {"opm_prologue", "opm_fused_chunked"}
    assert P.MOL1_BH | P.MOL1_BH_L3 | P.MOL1_WH | P.MOL1_BH_FAST | P.MOL1_WH_FAST <= set(T.LEVERS)
    assert "opm_fused" not in got         # Boltz-2's resident opm_fused stays off Protenix / Mol-1
    if not wh or fast:
        assert {"opm_prologue", "opm_fused_chunked", "relp_gather"} <= got
    else:
        assert not got & {"opm_prologue", "opm_fused_chunked", "relp_gather"}


def _size(c_z, wh, fast, monkeypatch, env=None):
    monkeypatch.setattr(T, "is_wormhole", lambda: wh)
    monkeypatch.setattr(T, "_FAST_MODE", fast)
    monkeypatch.delenv("TT_BIO_LEVERS", raising=False)
    if env:
        monkeypatch.setenv("TT_BIO_LEVERS", env)
    return P.size_levers({"layernorm_z_cycle.weight": torch.zeros(c_z)})


def test_size_set_only_mol1_bh(monkeypatch):
    assert _size(448, False, False, monkeypatch) == P.MOL1_BH_512 <= set(T.LEVERS)
    assert _size(448, False, True, monkeypatch) == P.MOL1_BH_512     # --fast is a superset of normal on BH
    assert not _size(448, True, False, monkeypatch)                  # WH normal keeps bf16/fp32 trunk precision
    assert not _size(448, True, True, monkeypatch)                   # WH --fast gets MOL1_BH_512 via MOL1_WH_FAST
    assert not _size(448, False, False, monkeypatch, env="normal")   # a harness set is exact
    for c_z in (128, 256, 384):
        assert not _size(c_z, False, False, monkeypatch)


@pytest.mark.parametrize("nt,big", [(245, False), (480, False), (481, True), (509, True), (1000, True)])
def test_fold_takes_size_set_from_512_padded_tokens(nt, big):
    class M:
        _levers, _size_levers = frozenset({"opm_jd"}), frozenset({"transition_b8"})

        @P._under_size_levers
        def fold(self, feats):
            return T._LEVERS

    feats = {"atom_to_token_idx": torch.tensor([0, nt - 1])}
    assert M().fold(feats) == (M._levers | M._size_levers if big else M._levers)
    assert M().fold([feats, feats]) == M().fold(feats)       # fold_many keys on the shared token count
