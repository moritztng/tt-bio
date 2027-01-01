"""A private RFD4 `.ckpt` is a pickle from outside: loading it must not run code, and the
checkpoints we do read must come out as the full unpickler read them."""
import json
import os
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from tt_bio.rfd4.network import _load_pickle, apply_training_checkpoint, load_checkpoint

CONFIG = {"config": {"nn": {"nlayers": 2},
                     "autoencoder_config": {"nn_ae": {"latent_z_dim": 4}}}}


class _Touch:
    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return os.system, (f"touch {self.marker}",)


def _bundle(tmp_path):
    (tmp_path / "flow_checkpoints").mkdir()
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    return tmp_path / "flow_checkpoints" / "rfd4_proteina_flow-ema.ckpt"


def _hparams():
    cfg = OmegaConf.create({"nn": {"nlayers": 3, "tag": "${oc.env:HOME}", "feats_seq": []},
                            "lr": 1e-4})
    # The released checkpoints carry a filled resolver cache, a `defaultdict` inside omegaconf.
    cfg._metadata.resolver_cache["oc.env"][("HOME",)] = "x"
    return {"cfg_exp": cfg}


def _weights(scale):
    return {"nn.block.weight": torch.arange(4.0).reshape(2, 2) * scale,
            "autoencoder.decoder.weight": torch.full((2, 2), scale, dtype=torch.float64)}


def _standalone_ema():
    return {"state_dict": _weights(1.0), "hyper_parameters": _hparams()}


def _full_pl():
    optimizer = {"state": {0: {"step": torch.tensor(3.0), "exp_avg": torch.ones(2)}},
                 "param_groups": [{"lr": 1e-4, "betas": (0.9, 0.999), "params": [0]}]}
    return {"epoch": 2, "global_step": 10, "pytorch-lightning_version": "2.5.0",
            "state_dict": _weights(1.0), "optimizer_states": [optimizer], "lr_schedulers": [],
            "loops": {"fit_loop": {"total": 1}}, "hyper_parameters": _hparams(),
            "callbacks": {"SimpleEMA": {"ema_state_dict": _weights(5.0)},
                          "ModelCheckpoint": {"best_model_score": torch.tensor(0.5),
                                              "best_k_models": {}}}}


def _same(a, b):
    assert type(a) is type(b)
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            _same(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _same(x, y)
    elif OmegaConf.is_config(a):
        _same(OmegaConf.to_container(a), OmegaConf.to_container(b))
    else:
        assert a == b


@pytest.mark.parametrize("make", [_standalone_ema, _full_pl])
def test_a_real_checkpoint_reads_as_the_full_unpickler_read_it(tmp_path, make, monkeypatch):
    ckpt = _bundle(tmp_path)
    torch.save(make(), ckpt)
    _same(_load_pickle(ckpt), torch.load(ckpt, map_location="cpu", weights_only=False))

    def load():
        base, config = load_checkpoint(ckpt)
        state, _ = apply_training_checkpoint(base, config, ckpt)
        return base, state, config

    new = load()
    monkeypatch.setattr("tt_bio.rfd4.network._load_pickle",
                        lambda p: torch.load(p, map_location="cpu", weights_only=False))
    _same(new, load())
    # The checkpoint's interpolation stays a string: nothing resolved it.
    assert new[2]["nn"]["tag"] == "${oc.env:HOME}"


@pytest.mark.parametrize("where", ["state_dict", "hyper_parameters", "callbacks"])
@pytest.mark.parametrize("legacy", [False, True])
def test_a_pickle_that_would_run_code_is_refused(tmp_path, where, legacy):
    ckpt, marker = _bundle(tmp_path), tmp_path / "ran"
    blob = _full_pl()
    blob[where] = {"x": _Touch(marker)}
    torch.save(blob, ckpt, _use_new_zipfile_serialization=not legacy)

    for load in (lambda: load_checkpoint(ckpt),
                 lambda: apply_training_checkpoint({}, dict(CONFIG["config"]), ckpt)):
        with pytest.raises(ValueError, match="refused to load"):
            load()
        assert not marker.exists()


def test_a_class_outside_the_allowlist_is_named_and_the_allowlist_is_scoped(tmp_path):
    ckpt = _bundle(tmp_path)
    torch.save({"state_dict": {}, "hyper_parameters": {"dir": Path("/x")}}, ckpt)
    before = set(torch.serialization.get_safe_globals())  # torch keeps a set: the list order varies
    with pytest.raises(ValueError, match="pathlib"):
        load_checkpoint(ckpt)
    assert set(torch.serialization.get_safe_globals()) == before


def test_an_omegaconf_root_is_refused_before_it_is_indexed(tmp_path):
    ckpt = _bundle(tmp_path)
    torch.save(OmegaConf.create({"state_dict": "${oc.env:HOME}"}), ckpt)
    with pytest.raises(ValueError, match="not a valid"):
        load_checkpoint(ckpt)


def test_an_old_torch_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(torch, "__version__", torch.torch_version.TorchVersion("2.9.1"))
    with pytest.raises(RuntimeError, match="torch>=2.10"):
        _load_pickle(tmp_path / "x.ckpt")
