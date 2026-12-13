"""CPU unit tests for RFD4 conditioned training checkpoint -> inference round-trip."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from tt_bio.rfd4 import network as N
from tt_bio.rfd4.pair import PairConstant, PairInputs
from tt_bio.rfd4 import run as rfd4_run
from tt_bio.train.conditioning import ConditioningRegistry, developability_channels


def _tiny_config():
    return {
        "nn": {
            "token_dim": 16,
            "pair_repr_dim": 8,
            "dim_cond": 12,
        }
    }


def _tiny_base_state():
    return {
        "nn.layers.0.weight": torch.zeros(16, 16, dtype=torch.float32),
        "nn.ca_linear.1.weight": torch.zeros(3, 16, dtype=torch.float32),
        "autoencoder.decoder.weight": torch.full((4, 4), 7.0, dtype=torch.float32),
    }


def _write_train_ckpt(path: Path, masters: dict[str, np.ndarray], *, ema: dict[str, np.ndarray] | None = None):
    tensors = {f"master|{k}": np.asarray(v, dtype=np.float32) for k, v in masters.items()}
    if ema:
        for k, v in ema.items():
            tensors[f"ema_shadow|{k}"] = np.asarray(v, dtype=np.float32)
    save_file(tensors, str(path), metadata={"tt_bio_adapter": "1"})


def test_apply_training_checkpoint_overlays_nn_glue_cond_and_keeps_frozen_ae(tmp_path):
    cfg = _tiny_config()
    base = _tiny_base_state()
    reg = developability_channels(init="normal")
    reg.resolve_dims(seq_dim=16, pair_dim=8, cond_dim=12)

    masters = {
        "nn.layers.0.weight": np.full((16, 16), 2.5, dtype=np.float32),
        "glue.ca_linear.1.weight": np.full((3, 16), -1.25, dtype=np.float32),
    }
    for nm, p in reg.named_parameters("cond."):
        masters[nm] = p.detach().numpy().copy()

    ckpt = tmp_path / "adapter-00000003.safetensors"
    _write_train_ckpt(ckpt, masters)

    # Also verify directory resolution picks the latest adapter-*.safetensors
    updated, loaded_reg = N.apply_training_checkpoint(
        base, cfg, tmp_path, conditioning="tt_bio.train.conditioning:developability_channels"
    )
    assert torch.equal(updated["nn.layers.0.weight"], torch.full((16, 16), 2.5))
    assert torch.equal(updated["nn.ca_linear.1.weight"], torch.full((3, 16), -1.25))
    # Frozen AE untouched
    assert torch.equal(updated["autoencoder.decoder.weight"], torch.full((4, 4), 7.0))
    # Base dict not mutated
    assert torch.equal(base["nn.layers.0.weight"], torch.zeros(16, 16))
    # Conditioning weights match exactly and are frozen/eval
    assert loaded_reg is not None
    for (n1, p1), (n2, p2) in zip(reg.named_parameters(), loaded_reg.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1.detach(), p2.detach())
    for ch in loaded_reg._channels.values():
        assert not ch.projector.training
        assert all(not p.requires_grad for p in ch.projector.parameters())


def test_apply_training_checkpoint_ema_preference(tmp_path):
    cfg = _tiny_config()
    base = _tiny_base_state()
    masters = {"nn.layers.0.weight": np.full((16, 16), 1.0, dtype=np.float32)}
    ema = {"nn.layers.0.weight": np.full((16, 16), 3.0, dtype=np.float32)}
    ckpt = tmp_path / "adapter-00000005.safetensors"
    _write_train_ckpt(ckpt, masters, ema=ema)

    st_ema, reg_ema = N.apply_training_checkpoint(base, cfg, ckpt, use_ema=True)
    assert reg_ema is None
    assert torch.equal(st_ema["nn.layers.0.weight"], torch.full((16, 16), 3.0))

    st_raw, reg_raw = N.apply_training_checkpoint(base, cfg, ckpt, use_ema=False)
    assert reg_raw is None
    assert torch.equal(st_raw["nn.layers.0.weight"], torch.full((16, 16), 1.0))


def test_apply_training_checkpoint_validation_errors(tmp_path):
    cfg = _tiny_config()
    base = _tiny_base_state()
    reg = developability_channels(init="normal")
    reg.resolve_dims(seq_dim=16, pair_dim=8, cond_dim=12)

    # 1. Checkpoint has cond.* but caller omits conditioning
    masters = {nm: p.detach().numpy() for nm, p in reg.named_parameters("cond.")}
    ckpt_cond = tmp_path / "adapter-00000001.safetensors"
    _write_train_ckpt(ckpt_cond, masters)
    with pytest.raises(ValueError, match="custom conditioning channel"):
        N.apply_training_checkpoint(base, cfg, ckpt_cond, conditioning=None)

    # 2. Caller passes conditioning but checkpoint has no cond.*
    ckpt_plain = tmp_path / "plain.safetensors"
    _write_train_ckpt(ckpt_plain, {"nn.layers.0.weight": np.ones((16, 16), dtype=np.float32)})
    with pytest.raises(ValueError, match=r"no 'cond\.\*' weights"):
        N.apply_training_checkpoint(base, cfg, ckpt_plain, conditioning=developability_channels())

    # 3. Channel mismatch
    wrong_reg = ConditioningRegistry()
    wrong_reg.register("other_channel", "global", in_dim=2, target="cond")
    with pytest.raises(ValueError, match="conditioning channel mismatch"):
        N.apply_training_checkpoint(base, cfg, ckpt_cond, conditioning=wrong_reg)

    # 4. Shape mismatch on nn.*
    ckpt_bad_shape = tmp_path / "bad_shape.safetensors"
    _write_train_ckpt(ckpt_bad_shape, {"nn.layers.0.weight": np.ones((8, 8), dtype=np.float32)})
    with pytest.raises(ValueError, match="shape mismatch"):
        N.apply_training_checkpoint(base, cfg, ckpt_bad_shape)

    # 5. Shape mismatch on cond.*
    bad_cond = ConditioningRegistry()
    bad_cond.register("res_developability", "sequence", in_dim=5, target="seq")
    bad_cond.register("pair_developability", "pair", in_dim=2, target="pair")
    bad_cond.register("global_developability", "global", in_dim=2, target="cond")
    with pytest.raises(ValueError, match="shape mismatch"):
        N.apply_training_checkpoint(base, cfg, ckpt_cond, conditioning=bad_cond)

    # 6. Unknown prefix
    ckpt_bad_key = tmp_path / "bad_key.safetensors"
    _write_train_ckpt(ckpt_bad_key, {"mystery.weight": np.ones((2, 2), dtype=np.float32)})
    with pytest.raises(ValueError, match="unexpected parameter key"):
        N.apply_training_checkpoint(base, cfg, ckpt_bad_key)

    # 7. Not a training checkpoint (no master|* keys)
    ckpt_raw = tmp_path / "raw.safetensors"
    save_file({"nn.layers.0.weight": np.ones((16, 16), dtype=np.float32)}, str(ckpt_raw))
    with pytest.raises(ValueError, match="not a tt-bio training checkpoint"):
        N.apply_training_checkpoint(base, cfg, ckpt_raw)


def test_merge_cond_values_normalizes_and_unsqueezes():
    reg = ConditioningRegistry()
    reg.register("glob", "global", in_dim=2, out_dim=12, target="cond")
    reg.register("seqc", "sequence", in_dim=3, out_dim=16, target="seq")

    batch = {"padding_mask": torch.ones(1, 4, dtype=torch.bool)}
    merged = N.merge_cond_values(
        batch,
        {"glob": [0.5, -0.25], "seqc": np.ones((4, 3), dtype=np.float32), "global_targets": [[1.0, 2.0]]},
        conditioning=reg,
    )
    assert merged["glob"].shape == (1, 2)
    assert merged["cond"]["glob"].shape == (1, 2)
    assert merged["seqc"].shape == (1, 4, 3)
    assert merged["global_targets"].shape == (1, 2)


class _StubGlue:
    condition_on_recycle_remaining = False
    pair_split = None
    seq_split = None

    def __init__(self, s0, z0, c0):
        self._s0, self._z0, self._c0 = s0, z0, c0

    def conditioning(self, batch, recycle_remaining):
        b = batch["padding_mask"].shape[0]
        return self._c0.expand(b, -1, -1).clone()

    def initial_states(self, batch, pair_constant=None, modulation=None, seq_constant=None):
        b = batch["padding_mask"].shape[0]
        s = self._s0.expand(b, -1, -1).clone()
        if pair_constant is None:
            return s, self._z0.expand(b, -1, -1, -1).clone()
        return s, PairInputs(
            constant=pair_constant,
            bins=torch.zeros(b, s.shape[1], s.shape[1], dtype=torch.long),
            scale=torch.ones(b, s.shape[1], s.shape[1], dtype=torch.float32),
            gamma=torch.ones(b, self._z0.shape[-1], dtype=torch.float32),
            beta=torch.zeros(b, self._z0.shape[-1], dtype=torch.float32),
        )


def test_flow_network_default_invariance_and_conditioning_parity():
    torch.manual_seed(0)
    B, L, D, P, C = 2, 6, 16, 8, 12
    s0 = torch.randn(1, L, D)
    z0 = torch.randn(1, L, L, P)
    c0 = torch.randn(1, L, C)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.bool)
    rt = torch.tensor([[0, 1, 3, 5, 0, 0]], dtype=torch.long)
    batch = {"padding_mask": mask, "residue_type": rt}
    x_t = {"bb_ca": torch.randn(B, L, 3), "local_latents": torch.randn(B, L, 4)}
    t = {"bb_ca": 0.5, "local_latents": 0.5}

    glue = _StubGlue(s0, z0, c0)
    trunk = lambda s, z, cs, m: (s, z)

    # Default path (conditioning=None) vs empty registry: byte-identical
    net_none = N.FlowNetwork(glue, trunk, batch, conditioning=None)
    net_empty = N.FlowNetwork(glue, trunk, batch, conditioning=ConditioningRegistry())
    _, _, _, (s_a, z_a, c_a, m_a) = net_none.prepare(x_t, t, recycle_depth=2, step=0)
    _, _, _, (s_b, z_b, c_b, m_b) = net_empty.prepare(x_t, t, recycle_depth=2, step=0)
    assert torch.equal(s_a, s_b)
    assert torch.equal(z_a, z_b)
    assert all(torch.equal(x, y) for x, y in zip(c_a, c_b))

    # Conditioned path: exact match with training formula (host pair)
    reg = developability_channels(init="normal")
    reg.resolve_dims(seq_dim=D, pair_dim=P, cond_dim=C)
    net_cond = N.FlowNetwork(glue, trunk, batch, conditioning=reg)
    _, _, _, (s_c, z_c, c_c, _) = net_cond.prepare(x_t, t, recycle_depth=2, step=0)

    b_exp = N._broadcast_batch(batch, B)
    exp_s = reg.apply_sequence(s_a, b_exp, mask=b_exp["padding_mask"])
    exp_z = reg.apply_pair(z_a, b_exp, mask=b_exp["padding_mask"])
    exp_c = [reg.apply_cond(c, b_exp, mask=b_exp["padding_mask"]) for c in c_a]
    assert torch.equal(s_c, exp_s)
    assert torch.equal(z_c, exp_z)
    assert all(torch.equal(x, y) for x, y in zip(c_c, exp_c))
    # Conditioning must actually move all three streams
    assert not torch.equal(s_c, s_a)
    assert not torch.equal(z_c, z_a)
    assert not torch.equal(c_c[0], c_a[0])

    # Changing cond_values moves cond stream measurably
    batch_hi = N.merge_cond_values(batch, {"global_targets": torch.tensor([[5.0, -3.0]])}, reg)
    net_hi = N.FlowNetwork(glue, trunk, batch_hi, conditioning=reg)
    _, _, _, (_, _, c_hi, _) = net_hi.prepare(x_t, t, recycle_depth=2, step=0)
    assert float((c_hi[0] - c_c[0]).abs().max()) > 1e-3

    # Pair-on-card path attaches delta onto PairInputs
    class _CardStub:
        builds_pair = True
        def __call__(self, s, z, cs, m):
            return s, z

    class _CardPairSplit:
        def constant(self, b):
            return PairConstant(proj=torch.zeros(1, L, L, P), scales=torch.ones(1, L, L, 2))
        def modulation(self, b):
            return torch.ones(b["padding_mask"].shape[0], P), torch.zeros(b["padding_mask"].shape[0], P)

    glue.pair_split = _CardPairSplit()
    net_card = N.FlowNetwork(glue, _CardStub(), batch, conditioning=reg)
    _, _, _, (_, z_pi, _, _) = net_card.prepare(x_t, t, recycle_depth=1, step=0)
    assert isinstance(z_pi, PairInputs)
    assert z_pi.delta is not None
    assert torch.equal(z_pi.delta, reg.delta_pair(b_exp, mask=b_exp["padding_mask"]))


def test_design_api_and_cli_plumbing(tmp_path, monkeypatch):
    from click.testing import CliRunner
    from tt_bio.main import cli
    from tt_bio.rfd4 import engine as E
    from tt_bio.rfd4 import io as rfd4_io

    ckpt = tmp_path / "adapter-00000001.safetensors"
    _write_train_ckpt(ckpt, {"nn.layers.0.weight": np.ones((2, 2), dtype=np.float32)})
    spec = tmp_path / "spec.yaml"
    spec.write_text("dummy: {}")
    out_dir = tmp_path / "out"

    seen = {}

    class _FakeEngine:
        spec = type("S", (), {"nsteps": 1})()
        def design(self, features, **kwargs):
            seen["design_kwargs"] = kwargs
            return type("O", (), {"trajectory": []})()

    def _fake_get_engine(**kwargs):
        seen["engine_kwargs"] = kwargs
        return _FakeEngine()

    monkeypatch.setattr(E, "get_engine", _fake_get_engine)
    monkeypatch.setattr(rfd4_io, "resolve_inputs",
                        lambda *a, **k: [rfd4_io.DesignInput("ex", tmp_path / "ex.cif", "test")])
    monkeypatch.setattr(rfd4_io, "featurize",
                        lambda *a, **k: ({"padding_mask": torch.ones(1, 4, dtype=torch.bool)}, None))
    monkeypatch.setattr(rfd4_io, "start_writer", lambda *a, **k: None)
    monkeypatch.setattr(rfd4_io, "write_designs", lambda out, f, aa, paths: list(paths))

    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "design", str(spec), "--model", "rfd4", "--out_dir", str(out_dir),
            "--checkpoint", str(ckpt),
            "--cond-spec", "tt_bio.train.conditioning:developability_channels",
            "--cond-values", json.dumps({"global_targets": [[1.0, 2.0]]}),
            "--no-ema", "--nsteps", "1",
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["engine_kwargs"]["checkpoint"] == str(ckpt)
    assert seen["engine_kwargs"]["conditioning"] == "tt_bio.train.conditioning:developability_channels"
    assert seen["engine_kwargs"]["use_ema"] is False
    assert seen["design_kwargs"]["cond_values"] == {"global_targets": [[1.0, 2.0]]}

    # Controller + checkpoint forwards checkpoint through design_via_controller
    ctrl_seen = {}

    def _fake_ctrl(inputs, out_dir, **kwargs):
        ctrl_seen["kwargs"] = kwargs

    monkeypatch.setattr("tt_bio.rfd4.fleet.design_via_controller", _fake_ctrl)
    res_ctrl = runner.invoke(
        cli,
        [
            "design", str(spec), "--model", "rfd4", "--out_dir", str(tmp_path / "out2"),
            "--controller", "http://127.0.0.1:8765", "--checkpoint", str(ckpt),
        ],
    )
    assert res_ctrl.exit_code == 0, res_ctrl.output
    assert ctrl_seen["kwargs"]["checkpoint"] == str(ckpt)
