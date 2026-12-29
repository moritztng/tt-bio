"""CPU unit tests for `--cond-spec`: ConditioningSpec, its wiring, and declared channel dims.

Before this, `tt_bio/rfd4/network.py::_declared_channel_dims` imported a `ConditioningSpec`
that did not exist, so every `--cond-spec` run on a PyTorch Lightning `.ckpt` died with an
ImportError at checkpoint load. These tests pin the spec's accepted shapes, its refusals, the
dims it hands the loader, and the fact that a fleet run ships declarations and not a local path.
"""
from __future__ import annotations

import json

import pytest

from tt_bio.conditioning import (
    ConditioningRegistry,
    ConditioningSpec,
    developability_channels,
    is_factory_spec,
    wire_conditioning,
)

CHANNELS = ("rlt_binder_pI", "rlt_res_sap", "rlt_thermostability_dg")


def test_from_dict_accepts_the_four_equivalent_shapes():
    want = {"rlt_binder_pI": 1, "rlt_res_sap": 2}
    shapes = [
        {"channels": {"rlt_binder_pI": 1, "rlt_res_sap": 2}},
        {"channels": {"rlt_binder_pI": {"in_dim": 1}, "rlt_res_sap": {"in_dim": 2}}},
        {"channels": [{"name": "rlt_binder_pI", "in_dim": 1},
                      {"name": "rlt_res_sap", "in_dim": 2}]},
        {"rlt_binder_pI": 1, "rlt_res_sap": 2},
    ]
    for shape in shapes:
        spec = ConditioningSpec.from_dict(shape)
        assert spec.dims == want, shape
        assert spec.names == ("rlt_binder_pI", "rlt_res_sap")
        assert len(spec) == 2 and bool(spec) and "rlt_res_sap" in spec


def test_defaults_and_full_channel_fields():
    spec = ConditioningSpec.from_dict({"channels": [
        {"name": "a", "in_dim": 1},
        {"name": "b", "kind": "pair", "in_dim": 4, "out_dim": 8, "target": "pair",
         "bias": False, "init": "normal", "scale": 0.5},
    ]})
    a, b = spec.channels
    assert (a.kind, a.in_dim, a.out_dim, a.target, a.bias, a.init, a.scale) == (
        "sequence", 1, None, None, True, "zero", 1.0)
    assert a.resolved_target() == "seq"
    assert (b.kind, b.out_dim, b.target, b.bias, b.init, b.scale) == (
        "pair", 8, "pair", False, "normal", 0.5)


@pytest.mark.parametrize("bad,needle", [
    ({"channels": {"a": 0}}, "must be positive"),
    ({"channels": {"a": "1"}}, "int in_dim or a mapping"),
    ({"channels": {"a": {"in_dim": "1"}}}, "must be an integer"),
    ({"channels": {"a": {"in_dim": True}}}, "must be an integer"),
    ({"channels": {"a": True}}, "got a bool"),
    ({"channels": {"a": {}}}, "missing 'in_dim'"),
    ({"channels": {"a": {"in_dim": 1, "nope": 2}}}, "unknown field"),
    ({"channels": {"a": {"in_dim": 1, "kind": "vector"}}}, "invalid kind"),
    ({"channels": {"a": {"in_dim": 1, "kind": "pair", "target": "seq"}}}, "cannot target"),
    ({"channels": {"a": {"in_dim": 1, "init": "random"}}}, "invalid init"),
    ({"channels": {"a": {"in_dim": 1, "out_dim": 0}}}, "'out_dim' must be a positive"),
    ({"channels": {"a": {"in_dim": 1, "scale": "x"}}}, "'scale' must be a number"),
    ({"channels": {"a": {"in_dim": 1, "bias": "yes"}}}, "'bias' must be true or false"),
    ({"channels": {"": 1}}, "non-empty string"),
    ({"channels": {"x" * 65: 1}}, "longer than 64"),
    ({"channels": []}, "declares no channels"),
    ({"channels": {}}, "declares no channels"),
    ({"channels": None}, "declares no channels"),
    ({"channels": "a,b"}, "must be a mapping or a list"),
    ({"channels": [{"in_dim": 1}]}, "missing 'name'"),
    ({"channels": ["a"]}, "must be a mapping with a 'name'"),
    ({"channels": {"a": 1}, "guidance_w": 2.0}, "unknown top-level key"),
])
def test_from_dict_refuses_bad_shapes_by_name(bad, needle):
    with pytest.raises(ValueError) as e:
        ConditioningSpec.from_dict(bad)
    assert needle in str(e.value)


def test_duplicate_channel_is_refused():
    with pytest.raises(ValueError, match="declared twice"):
        ConditioningSpec.from_dict({"channels": [{"name": "a", "in_dim": 1},
                                                 {"name": "a", "in_dim": 2}]})


def test_from_dict_refuses_a_non_mapping():
    for bad in (12345, ["a"], "a: 1"):
        with pytest.raises(ValueError, match="must be a mapping"):
            ConditioningSpec.from_dict(bad)


def test_from_yaml_roundtrip_and_refusals(tmp_path):
    p = tmp_path / "cond_spec.yaml"
    p.write_text("channels:\n  rlt_binder_pI: 1\n  rlt_res_sap:\n    in_dim: 2\n    kind: sequence\n")
    spec = ConditioningSpec.from_yaml(p)
    assert spec.dims == {"rlt_binder_pI": 1, "rlt_res_sap": 2}

    # JSON is a subset of YAML, so the API's JSON body is readable as written.
    j = tmp_path / "cond_spec.json"
    j.write_text(json.dumps({"channels": {"rlt_binder_pI": 1}}))
    assert ConditioningSpec.from_yaml(j).dims == {"rlt_binder_pI": 1}

    empty = tmp_path / "empty.yaml"
    empty.write_text("")
    with pytest.raises(ValueError, match="is empty"):
        ConditioningSpec.from_yaml(empty)

    broken = tmp_path / "broken.yaml"
    broken.write_text("channels: [unclosed\n")
    with pytest.raises(ValueError, match="not valid YAML/JSON"):
        ConditioningSpec.from_yaml(broken)

    with pytest.raises(FileNotFoundError):
        ConditioningSpec.from_yaml(tmp_path / "nope.yaml")

    named = tmp_path / "named.yaml"
    named.write_text("channels:\n  a: 0\n")
    with pytest.raises(ValueError, match=r"cond spec named\.yaml: channel 'a'"):
        ConditioningSpec.from_yaml(named)


def test_is_factory_spec():
    assert is_factory_spec("tt_bio.conditioning:developability_channels")
    assert not is_factory_spec("/tmp/cond_spec.yaml")
    assert not is_factory_spec("mod.path")
    assert not is_factory_spec(":fn")
    assert not is_factory_spec("mod:")
    assert not is_factory_spec({"channels": {"a": 1}})
    assert not is_factory_spec(None)


def test_is_factory_spec_prefers_an_existing_file(tmp_path):
    p = tmp_path / "weird:name.yaml"
    p.write_text("channels:\n  a: 1\n")
    assert not is_factory_spec(str(p))
    assert ConditioningSpec.from_any(str(p)).dims == {"a": 1}


def test_from_any_covers_every_caller_shape(tmp_path):
    p = tmp_path / "cond_spec.yaml"
    p.write_text("channels:\n  a: 2\n")

    assert ConditioningSpec.from_any(None) is None
    assert ConditioningSpec.from_any({"a": 2}).dims == {"a": 2}
    assert ConditioningSpec.from_any(str(p)).dims == {"a": 2}
    assert ConditioningSpec.from_any(p).dims == {"a": 2}

    spec = ConditioningSpec.from_dict({"a": 2})
    assert ConditioningSpec.from_any(spec) is spec

    reg = developability_channels()
    from_reg = ConditioningSpec.from_any(reg)
    assert from_reg.names == reg.names
    assert ConditioningSpec.from_any("tt_bio.conditioning:developability_channels").names == reg.names

    with pytest.raises(ValueError, match="neither an existing YAML/JSON file nor"):
        ConditioningSpec.from_any("/no/such/cond_spec.yaml")
    with pytest.raises(TypeError, match="cond spec must be"):
        ConditioningSpec.from_any(12345)


def test_to_registry_builds_resolvable_channels():
    spec = ConditioningSpec.from_dict({"channels": [
        {"name": "s", "in_dim": 2},
        {"name": "p", "kind": "pair", "in_dim": 3},
        {"name": "g", "kind": "global", "in_dim": 4},
    ]})
    reg = spec.to_registry()
    assert isinstance(reg, ConditioningRegistry)
    assert reg.names == ("s", "p", "g")
    assert {ch.spec.name: ch.spec.in_dim for ch in reg._channels.values()} == {"s": 2, "p": 3, "g": 4}
    reg.resolve_dims(seq_dim=16, pair_dim=8, cond_dim=12)
    assert reg.has_target("seq") and reg.has_target("pair") and reg.has_target("cond")


def test_to_dict_roundtrips_and_refuses_a_callable():
    spec = ConditioningSpec.from_dict({"channels": [
        {"name": "a", "in_dim": 1},
        {"name": "b", "kind": "pair", "in_dim": 4, "out_dim": 8, "bias": False,
         "init": "normal", "scale": 0.5},
    ]})
    assert ConditioningSpec.from_dict(spec.to_dict()).channels == spec.channels
    json.dumps(spec.to_dict())  # wire-safe

    with pytest.raises(ValueError, match="extractor callable"):
        ConditioningSpec.from_any(developability_channels()).to_dict()


def test_wire_conditioning_ships_declarations_not_a_host_path(tmp_path):
    p = tmp_path / "cond_spec.yaml"
    p.write_text("channels:\n  rlt_binder_pI: 1\n")

    wired = wire_conditioning(str(p))
    assert wired == {"channels": [{"name": "rlt_binder_pI", "kind": "sequence", "in_dim": 1}]}
    assert str(tmp_path) not in json.dumps(wired)
    # A worker reads it back with no view of this filesystem.
    assert ConditioningSpec.from_any(wired).dims == {"rlt_binder_pI": 1}

    factory = "tt_bio.conditioning:developability_channels"
    assert wire_conditioning(factory) == factory
    assert wire_conditioning(None) is None
    with pytest.raises(ValueError, match="channel 'a'"):
        wire_conditioning({"channels": {"a": -1}})


def test_declared_channel_dims_reads_every_shape(tmp_path):
    pytest.importorskip("torch")
    from tt_bio.rfd4 import network as N

    p = tmp_path / "cond_spec.yaml"
    p.write_text("channels:\n  rlt_binder_pI: 1\n  rlt_res_sap: 2\n")
    want = {"rlt_binder_pI": 1, "rlt_res_sap": 2}

    assert N._declared_channel_dims(None) == {}
    assert N._declared_channel_dims(str(p)) == want
    assert N._declared_channel_dims(p) == want
    assert N._declared_channel_dims({"channels": want}) == want
    assert N._declared_channel_dims(ConditioningSpec.from_dict(want)) == want
    assert N._declared_channel_dims(ConditioningSpec.from_dict(want).to_registry()) == want
    assert N._declared_channel_dims(developability_channels()) == {
        ch.spec.name: ch.spec.in_dim for ch in developability_channels()._channels.values()}

    with pytest.raises(ValueError, match="missing 'in_dim'"):
        N._declared_channel_dims({"channels": {"a": {}}})


def test_resolve_conditioning_accepts_a_yaml_spec(tmp_path):
    pytest.importorskip("torch")
    from tt_bio.rfd4 import network as N

    config = {"nn": {"token_dim": 16, "pair_repr_dim": 8, "dim_cond": 12}}
    p = tmp_path / "cond_spec.yaml"
    p.write_text("channels:\n  rlt_binder_pI: 1\n  rlt_res_sap:\n    in_dim: 2\n")

    for value in (str(p), {"channels": {"rlt_binder_pI": 1, "rlt_res_sap": 2}},
                  ConditioningSpec.from_dict({"rlt_binder_pI": 1, "rlt_res_sap": 2})):
        reg = N.resolve_conditioning(value, config)
        assert reg.names == ("rlt_binder_pI", "rlt_res_sap")

    # The factory path still builds its own registry, extractors and all.
    reg = N.resolve_conditioning("tt_bio.conditioning:developability_channels", config)
    assert reg.names == developability_channels().names
    assert N.resolve_conditioning(None, config) is None
    with pytest.raises(ValueError, match="neither an existing YAML/JSON file nor"):
        N.resolve_conditioning("not_a_spec", config)


def _fake_pl_checkpoint(tmp_path, cols: int = 6):
    """A minimal PL `.ckpt` with two unknown custom sequence features sharing `cols` columns."""
    import torch

    path = tmp_path / "ema_step_1.ckpt"
    torch.save({
        "state_dict": {
            "nn.init_repr_factory.linear_out.weight": torch.zeros(4, cols),
            "nn.other.weight": torch.zeros(2, 2),
        },
        "hyper_parameters": {"cfg_exp": {"nn": {"feats_seq": ["custom_a", "custom_b"]}}},
    }, str(path))
    return path


def _patched_factory(monkeypatch):
    """Every feature in the fake checkpoint is unknown to the factory, as a custom one is."""
    class _Probe:
        def __init__(self, *a, **k):
            pass

        def get_creator(self, name, **kw):
            raise OSError(name)

    monkeypatch.setattr(
        "tt_bio._vendor.rfd4_prep._cif.nn_feature_factory.FeatureFactory", _Probe)
    monkeypatch.setattr(
        "tt_bio._vendor.rfd4_prep._cif.nn_modules_norm.set_norm_type", lambda *a, **k: None)


def _base_config():
    return {"nn": {"token_dim": 16, "pair_repr_dim": 8, "dim_cond": 12},
            "autoencoder_config": {"nn_ae": {"latent_z_dim": 4}}}


def test_pl_checkpoint_uses_declared_dims_for_custom_feature_widths(tmp_path, monkeypatch):
    """The point of `--cond-spec` on a PL `.ckpt`: declared widths beat an equal split."""
    pytest.importorskip("torch")
    pytest.importorskip("tt_bio._vendor.rfd4_prep._cif.nn_feature_factory")

    from tt_bio.rfd4 import network as N

    _patched_factory(monkeypatch)
    ckpt = _fake_pl_checkpoint(tmp_path)

    # No spec: the loader can only split the 6 columns evenly, 3 and 3.
    config = _base_config()
    N._apply_pl_checkpoint({}, config, ckpt, conditioning=None)
    assert config["_custom_features"]["seq"] == {"custom_a": 3, "custom_b": 3}

    # With a spec, the checkpoint's real widths, from a YAML file and from a mapping alike.
    spec_file = tmp_path / "cond_spec.yaml"
    spec_file.write_text("channels:\n  custom_a: 4\n  custom_b: 2\n")
    for value in (str(spec_file), {"channels": {"custom_a": 4, "custom_b": 2}}):
        config = _base_config()
        N._apply_pl_checkpoint({}, config, ckpt, conditioning=value)
        assert config["_custom_features"]["seq"] == {"custom_a": 4, "custom_b": 2}


def test_pl_checkpoint_refuses_declared_dims_that_do_not_fit(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("tt_bio._vendor.rfd4_prep._cif.nn_feature_factory")

    from tt_bio.rfd4 import network as N

    _patched_factory(monkeypatch)
    ckpt = _fake_pl_checkpoint(tmp_path)

    with pytest.raises(ValueError, match="expected"):
        N._apply_pl_checkpoint({}, _base_config(), ckpt,
                               conditioning={"channels": {"custom_a": 1, "custom_b": 2}})


def test_the_spec_parser_imports_without_numpy_or_torch():
    """`tt_bio.cond_spec` is what the API ships to validate a submitted cond_spec.

    JapanFold's container carries a handful of engine files and no numpy (its
    deploy/aws/image.sh list), so an import of numpy or torch at module scope here
    would not fail a test on a developer box -- it would make the API fall back to a
    shape-only check in production and let a spec the sampler cannot build be
    accepted, billed, and die on a chip. Pinning the contract where it can be seen.
    """
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    probe = (
        "import sys; sys.path.insert(0, %r);"
        "import tt_bio.cond_spec as m;"
        "assert m.ConditioningSpec.from_dict({'c': 3}).dims == {'c': 3};"
        "print('numpy' in sys.modules, 'torch' in sys.modules)" % str(root)
    )
    # -I: no user site, no cwd on the path, so only the standard library and the
    # engine checkout can answer an import.
    r = subprocess.run([sys.executable, "-I", "-S", "-c", probe],
                       capture_output=True, text=True, cwd="/")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "False False", r.stdout


# A cond_spec.yaml that parses to something that is not a mapping used to reach
# `from_dict` unguarded: an empty or comment-only file makes `yaml.safe_load`
# return None, and a top-level list or scalar is just as wrong. Each must be
# refused by name, so the API can turn it into a 4xx that names the field.
@pytest.mark.parametrize(
    "text, want",
    [
        ("", "is empty"),
        ("# only a comment\n", "is empty"),
        ("- esm_embed\n- charge\n", "must be a mapping"),
        ("just-a-string\n", "must be a mapping"),
        ("17\n", "must be a mapping"),
    ],
    ids=["empty", "comment-only", "list", "scalar-str", "scalar-int"],
)
def test_from_yaml_refuses_a_non_mapping_document(tmp_path, text, want):
    p = tmp_path / "cond_spec.yaml"
    p.write_text(text)
    with pytest.raises(ValueError) as e:
        ConditioningSpec.from_yaml(p)
    msg = str(e.value)
    assert want in msg, msg
    # the refusal names the offending file, not just the shape
    assert "cond_spec.yaml" in msg, msg


def test_from_yaml_accepts_a_mapping(tmp_path):
    p = tmp_path / "cond_spec.yaml"
    p.write_text("esm_embed: 1280\ncharge: 1\n")
    assert ConditioningSpec.from_yaml(p).dims == {"esm_embed": 1280, "charge": 1}
