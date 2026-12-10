"""`openfold3_device_fold` starts each fold on a program cache filled only by its own input shapes.

ttnn 0.68.0's program cache can hand a program compiled for one shape to another (tt-metal #45821),
so Protenix and OpenDDE call `program_cache_for` per fold. OpenFold3 / OpenBind must too: two
complexes of slightly different size folded in one process otherwise share cached programs. This
runs on a box with no card: the device legs are stubbed out after the call under test.
"""
import types

import pytest
import torch

pytest.importorskip("tt_bio.tenstorrent")
worker = pytest.importorskip("tt_bio.worker")


class _Stop(Exception):
    pass


def _host(n_token):
    features = {"restype": torch.zeros(n_token, 32), "msa": torch.zeros(4, n_token, 32), "seed": 1}
    return types.SimpleNamespace(features=features, aux={})


def _run(monkeypatch, host, **kw):
    from tt_bio import openfold3_host_prep as prep, tenstorrent as T

    calls = []
    monkeypatch.setattr(T, "program_cache_for", lambda shapes, dev=None: calls.append((shapes, dev)))

    def encoder(*a, **k):
        assert calls, "the program cache must be handled before the first device op"
        raise _Stop

    monkeypatch.setattr(prep, "run_input_atom_encoder", encoder)
    model = types.SimpleNamespace(device="dev", ckc=None, sd={}, input_atom_transformer=object())
    with pytest.raises(_Stop):
        worker.openfold3_device_fold(model, host, sampling_steps=200, **kw)
    (shapes, dev), = calls
    assert dev == "dev"
    return shapes


def test_cache_key_follows_input_shape_and_sampling(monkeypatch):
    a = _run(monkeypatch, _host(301), diffusion_samples=4)
    assert a == _run(monkeypatch, _host(301), diffusion_samples=4)   # warm repeat: same key
    assert a != _run(monkeypatch, _host(305), diffusion_samples=4)   # new size: cache is cleared
    assert a != _run(monkeypatch, _host(301), diffusion_samples=2)   # new sample axis
