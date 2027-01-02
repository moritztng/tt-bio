"""`_single_many` decides whether one sample takes the cross-fold step at B=1.

The gate is pure host logic, and on 2027-01-02 a name that did not exist in it
(`_T._taping`) cost a whole booked card window: all four arms of the screen died on
the AttributeError before any device work. So the gate is exercised here, off a card.
"""
import types

import pytest

sd = pytest.importorskip("tt_bio.openfold3_sample_diffusion",
                         reason="ttnn is not installed on this host")


@pytest.fixture
def sampler(monkeypatch):
    """A stand-in with the attributes the gate reads, and no card behind it."""
    monkeypatch.setattr(sd, "_taping", lambda: False)
    monkeypatch.setattr(sd._T, "lever", lambda name: name == "edm_device")
    at = lambda: types.SimpleNamespace(_sdpa32=True)
    return types.SimpleNamespace(dm=types.SimpleNamespace(
        enc_at=at(), dec=types.SimpleNamespace(at=at())))


HOST = {"token_mask": None, "atom_to_token_index": None,
        "atom_to_token_mean": None, "key_block_idxs": None}


def call(sampler, S=1, many_host=HOST):
    return sd.OF3SampleDiffusion._single_many(sampler, S, many_host)


def test_off_by_default(sampler):
    assert sd.SINGLE_MANY is False
    assert call(sampler) is False


def test_on_with_the_env_flag(sampler, monkeypatch):
    monkeypatch.setenv("TT_BIO_OF3_SINGLE_MANY", "1")
    assert call(sampler) is True


@pytest.mark.parametrize("S", [0, 2, 5])
def test_only_a_one_sample_rollout(sampler, monkeypatch, S):
    monkeypatch.setenv("TT_BIO_OF3_SINGLE_MANY", "1")
    assert call(sampler, S=S) is False


def test_needs_the_host_copies(sampler, monkeypatch):
    """Callers that pass no `many_host` (openfold3 training, the tests) keep the old path."""
    monkeypatch.setenv("TT_BIO_OF3_SINGLE_MANY", "1")
    assert call(sampler, many_host=None) is False


def test_off_under_a_tape_and_without_edm_device(sampler, monkeypatch):
    monkeypatch.setenv("TT_BIO_OF3_SINGLE_MANY", "1")
    monkeypatch.setattr(sd, "_taping", lambda: True)
    assert call(sampler) is False
    monkeypatch.setattr(sd, "_taping", lambda: False)
    monkeypatch.setattr(sd._T, "lever", lambda name: False)
    assert call(sampler) is False


@pytest.mark.parametrize("which", ["enc", "dec"])
def test_needs_the_superset_key_window_in_both_atom_transformers(sampler, monkeypatch, which):
    monkeypatch.setenv("TT_BIO_OF3_SINGLE_MANY", "1")
    at = sampler.dm.enc_at if which == "enc" else sampler.dm.dec.at
    at._sdpa32 = False
    assert call(sampler) is False


def test_on_by_default_when_the_model_set_names_the_lever(sampler, monkeypatch):
    """Blackhole --fast serves it through the lever set, with no env flag set."""
    monkeypatch.setattr(sd._T, "lever", lambda name: name in ("edm_device", "of3_single_many"))
    assert call(sampler) is True


def test_the_env_flag_still_turns_the_lever_off(sampler, monkeypatch):
    monkeypatch.setattr(sd._T, "lever", lambda name: name in ("edm_device", "of3_single_many"))
    monkeypatch.setenv("TT_BIO_OF3_SINGLE_MANY", "0")
    assert call(sampler) is False


def test_the_graded_sets_are_the_ones_that_ship():
    """The Blackhole --fast sets carry exactly the arms that passed `bh_of3_many_fast_g512`."""
    fold = pytest.importorskip("tt_bio.openfold3_fold",
                               reason="ttnn is not installed on this host")
    extras = {"edm_fused", "edm_bulk", "edm_stage_dev", "edm_compact_mean"}
    for model in ("openfold3", "openbind"):
        normal, fast = fold.BH_MODEL_LEVERS[model]
        assert "of3_single_many" in fast, model
        assert "of3_single_many" not in normal, model          # normal mode is ungraded
        assert not (extras & normal), model
        wh_normal, wh_fast = fold.WH_MODEL_LEVERS[model]       # Wormhole is ungraded
        assert "of3_single_many" not in (wh_normal | wh_fast), model
        assert not (extras & (wh_normal | wh_fast)), model
    assert extras <= fold.BH_MODEL_LEVERS["openbind"][1]       # openbind graded the bundle
    assert not (extras & fold.BH_MODEL_LEVERS["openfold3"][1])  # openfold3 graded the step alone
