"""CPU unit tests for RFD4 Classifier-Free Guidance (CFG) with weights and channel ablations."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from tt_bio.conditioning import ConditioningRegistry, developability_channels, renal_clearance_channels
from tt_bio.rfd4 import network as N
from tt_bio.rfd4 import sampler as S
from tt_bio.rfd4.pair import PairConstant, PairInputs


class _NonlinearStubTrunk:
    """Deterministic nonlinear trunk that mixes s, z, and conds so branch differences are nontrivial."""

    def __init__(self, *, builds_pair: bool = False):
        self.builds_pair = builds_pair
        self.calls: list[int] = []

    def __call__(self, s_init, z_init, conds, mask):
        self.calls.append(int(s_init.shape[0]))
        c_sum = sum(conds) / len(conds)
        if isinstance(z_init, PairInputs):
            z_eff = z_init.constant.proj.expand(s_init.shape[0], -1, -1, -1)
            if z_init.delta is not None:
                z_eff = z_eff + z_init.delta
        else:
            z_eff = z_init
        z_pool = z_eff.mean(dim=-2)  # [B, L, P]
        # Pad/truncate z_pool and c_sum to match s_init's D
        d = s_init.shape[-1]
        z_pad = torch.nn.functional.pad(z_pool, (0, max(0, d - z_pool.shape[-1])))[..., :d]
        c_pad = torch.nn.functional.pad(c_sum, (0, max(0, d - c_sum.shape[-1])))[..., :d]
        s_out = torch.tanh(s_init + 0.7 * c_pad + 0.5 * z_pad) * mask[..., None]
        return s_out, z_eff


class _StubGlue:
    condition_on_recycle_remaining = False
    pair_split = None
    seq_split = None
    pair_init_on_card = False

    def __init__(self, s0, z0, c0, d_latent: int = 4):
        self._s0, self._z0, self._c0 = s0, z0, c0
        d = s0.shape[-1]
        torch.manual_seed(42)
        self._w_ca = torch.randn(d, 3) * 0.2
        self._w_lat = torch.randn(d, d_latent) * 0.2
        self._w_seq = torch.randn(d, 8) * 0.2

    def conditioning(self, batch, recycle_remaining):
        b = batch["padding_mask"].shape[0]
        return self._c0.expand(b, -1, -1).clone()

    def initial_states(self, batch, pair_constant=None, modulation=None, seq_constant=None):
        b = batch["padding_mask"].shape[0]
        s = self._s0.expand(b, -1, -1).clone()
        if pair_constant is None:
            return s, self._z0.expand(b, -1, -1, -1).clone()
        if self.pair_init_on_card:
            # What `PairSplit.inputs` hands back when `rfd4_pair_init` runs on the card:
            # no bins and no scale, the CA coords and the mask instead.
            return s, PairInputs(
                constant=pair_constant,
                bins=None,
                scale=None,
                gamma=torch.ones(b, self._z0.shape[-1], dtype=torch.float32),
                beta=torch.zeros(b, self._z0.shape[-1], dtype=torch.float32),
                coords=batch["x_t"]["bb_ca"],
                mask=batch["padding_mask"],
            )
        return s, PairInputs(
            constant=pair_constant,
            bins=torch.zeros(b, s.shape[1], s.shape[1], dtype=torch.long),
            scale=torch.ones(b, s.shape[1], s.shape[1], dtype=torch.float32),
            gamma=torch.ones(b, self._z0.shape[-1], dtype=torch.float32),
            beta=torch.zeros(b, self._z0.shape[-1], dtype=torch.float32),
        )

    def heads(self, s, batch, *, insertion: bool = True, sequence: bool = True, device_heads=None):
        m = batch["padding_mask"][..., None].float()
        out = {
            "bb_ca": {"x_1": (s @ self._w_ca) * m},
            "local_latents": {"x_1": (s @ self._w_lat) * m},
        }
        if sequence:
            out["sequence"] = {"logits": (s @ self._w_seq) * m}
        if insertion:
            out["insertion"] = {"logits": torch.bmm(s, s.transpose(1, 2)) * 0.1}
        return out


def _fixture(B: int = 2, L: int = 6, D: int = 16, P: int = 8, C: int = 12):
    torch.manual_seed(7)
    s0 = torch.randn(1, L, D)
    z0 = torch.randn(1, L, L, P)
    c0 = torch.randn(1, L, C)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.bool)
    rt = torch.tensor([[0, 1, 3, 5, 0, 0]], dtype=torch.long)
    batch = {"padding_mask": mask, "residue_type": rt}
    x_t = {"bb_ca": torch.randn(B, L, 3), "local_latents": torch.randn(B, L, 4)}
    t = {"bb_ca": 0.4, "local_latents": 0.35}
    reg = developability_channels(init="normal")
    reg.resolve_dims(seq_dim=D, pair_dim=P, cond_dim=C)
    return _StubGlue(s0, z0, c0), batch, x_t, t, reg


def test_cfg_spec_resolve_branches_and_validation():
    avail = ("res_renal_clearance", "pair_renal_clearance", "global_energetics")

    # Default: single conditioned pass
    b, w = S.CFGSpec.from_args().resolve_branches(avail)
    assert b == (avail,) and w == ()

    # guidance_w=0.0: single unconditional pass (no wasted cond branch)
    b, w = S.CFGSpec.from_args(guidance_w=0.0).resolve_branches(avail)
    assert b == ((),) and w == ()

    # Pure ablation at w=1.0: single pass with remaining channels
    b, w = S.CFGSpec.from_args(ablate_channels=["pair_renal_clearance"]).resolve_branches(avail)
    assert b == (("res_renal_clearance", "global_energetics"),) and w == ()

    # Scalar CFG: uncond + active
    b, w = S.CFGSpec.from_args(guidance_w=2.5, ablate_channels=["pair_renal_clearance"]).resolve_branches(avail)
    assert b == ((), ("res_renal_clearance", "global_energetics")) and w == (2.5,)

    # Multi-channel CFG with zero-weight and ablated channels skipped
    b, w = S.CFGSpec.from_args(
        guidance_w=1.0,
        cfg_weights={"res_renal_clearance": 2.0, "pair_renal_clearance": 0.0, "global_energetics": 1.5},
        ablate_channels=["global_energetics"],
    ).resolve_branches(avail)
    assert b == ((), ("res_renal_clearance",)) and w == (2.0,)

    # Unknown channel rejected
    with pytest.raises(ValueError, match="Unknown conditioning channel"):
        S.CFGSpec.from_args(cfg_weights={"nonexistent": 1.5}).resolve_branches(avail)
    with pytest.raises(ValueError, match="Unknown conditioning channel"):
        S.CFGSpec.from_args(ablate_channels=["nonexistent"]).resolve_branches(avail)

    # Non-finite weight rejected
    with pytest.raises(ValueError, match="finite"):
        S.CFGSpec.from_args(guidance_w=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        S.CFGSpec.from_args(cfg_weights={"res_renal_clearance": float("inf")})


def test_base_checkpoint_guard_still_refuses_cfg():
    glue, batch, x_t, t, _ = _fixture()
    trunk = _NonlinearStubTrunk()
    with pytest.raises(ValueError, match="requires a conditioned checkpoint"):
        N.FlowNetwork(glue, trunk, batch, conditioning=None, cfg=S.CFGSpec.from_args(guidance_w=2.0))
    with pytest.raises(ValueError, match="guidance_w=2.0"):
        S.check_guidance_w(S.replace(S.RELEASED, guidance_w=2.0), cfg_capable=False)
    # Conditioned checkpoint clears check_guidance_w
    S.check_guidance_w(S.replace(S.RELEASED, guidance_w=2.0), cfg_capable=True)


def test_scalar_cfg_exact_parity_and_single_batched_trunk_call():
    glue, batch, x_t, t, reg = _fixture(B=2)
    w = 2.5

    # Reference: separate uncond and cond evaluations
    t_u = _NonlinearStubTrunk()
    net_u = N.FlowNetwork(glue, t_u, batch, conditioning=reg, cfg=S.CFGSpec.from_args(guidance_w=0.0))
    out_u = net_u(x_t, t, recycle_depth=2, step=0)

    t_c = _NonlinearStubTrunk()
    net_c = N.FlowNetwork(glue, t_c, batch, conditioning=reg, cfg=S.CFGSpec.from_args(guidance_w=1.0))
    out_c = net_c(x_t, t, recycle_depth=2, step=0)

    # Batched CFG: 1 single trunk call with batch = 2 * B = 4
    t_cfg = _NonlinearStubTrunk()
    net_cfg = N.FlowNetwork(glue, t_cfg, batch, conditioning=reg, cfg=S.CFGSpec.from_args(guidance_w=w))
    out_cfg = net_cfg(x_t, t, recycle_depth=2, step=0)
    assert t_cfg.calls == [4], f"expected 1 batched call of size 4, got {t_cfg.calls}"

    # Verify exact formula v_guided = v_uncond + w * (v_cond - v_uncond)
    for mode in S.DATA_MODES:
        v_u = S.add_clean_prediction(dict(out_u[mode]), x_t[mode], t[mode])["v"]
        v_c = S.add_clean_prediction(dict(out_c[mode]), x_t[mode], t[mode])["v"]
        expected_v = v_u + w * (v_c - v_u)
        assert torch.isfinite(out_cfg[mode]["v"]).all()
        assert torch.allclose(out_cfg[mode]["v"], expected_v, atol=1e-6)
        assert torch.allclose(out_cfg[mode]["x_1"], x_t[mode] + (1.0 - t[mode]) * expected_v, atol=1e-6)
    for head in ("sequence", "insertion"):
        expected_logits = out_u[head]["logits"] + w * (out_c[head]["logits"] - out_u[head]["logits"])
        assert torch.allclose(out_cfg[head]["logits"], expected_logits, atol=1e-6)


def test_multichannel_cfg_exact_parity_and_subbatch_equivalence():
    glue, batch, x_t, t, reg = _fixture(B=2)
    ch_w = {"res_developability": 1.8, "pair_developability": 0.6, "global_developability": 2.2}

    # Reference: evaluate uncond + each single-channel branch individually
    out_u = N.FlowNetwork(glue, _NonlinearStubTrunk(), batch, conditioning=reg,
                          cfg=S.CFGSpec.from_args(guidance_w=0.0))(x_t, t, recycle_depth=1, step=0)
    per_ch = {}
    for ch in ch_w:
        ablate = [c for c in reg.names if c != ch]
        per_ch[ch] = N.FlowNetwork(
            glue, _NonlinearStubTrunk(), batch, conditioning=reg,
            cfg=S.CFGSpec.from_args(guidance_w=1.0, ablate_channels=ablate),
        )(x_t, t, recycle_depth=1, step=0)

    # Packed 1-call multi-channel CFG (4 branches * B=2 -> 1 call of 8)
    t_packed = _NonlinearStubTrunk()
    out_packed = N.FlowNetwork(
        glue, t_packed, batch, conditioning=reg,
        cfg=S.CFGSpec.from_args(cfg_weights=ch_w),
    )(x_t, t, recycle_depth=1, step=0)
    assert t_packed.calls == [8]

    # Sub-batched multi-channel CFG (max_branch_batch=4 -> 2 calls of 4)
    t_sub = _NonlinearStubTrunk()
    out_sub = N.FlowNetwork(
        glue, t_sub, batch, conditioning=reg,
        cfg=S.CFGSpec.from_args(cfg_weights=ch_w),
        max_branch_batch=4,
    )(x_t, t, recycle_depth=1, step=0)
    assert t_sub.calls == [4, 4]

    for mode in S.DATA_MODES:
        v_u = S.add_clean_prediction(dict(out_u[mode]), x_t[mode], t[mode])["v"]
        expected_v = v_u.clone()
        for ch, w_i in ch_w.items():
            v_i = S.add_clean_prediction(dict(per_ch[ch][mode]), x_t[mode], t[mode])["v"]
            expected_v = expected_v + w_i * (v_i - v_u)
        assert torch.allclose(out_packed[mode]["v"], expected_v, atol=1e-6)
        assert torch.allclose(out_sub[mode]["v"], expected_v, atol=1e-6)


def test_cfg_pair_on_card_and_full_trajectory_with_lanes():
    glue, batch, x_t, t, reg = _fixture(B=2, L=6, D=16, P=8, C=12)

    class _CardPairSplit:
        def constant(self, b):
            return PairConstant(proj=torch.zeros(1, 6, 6, 8), scales=torch.ones(1, 6, 6, 2))
        def modulation(self, b):
            return torch.ones(b["padding_mask"].shape[0], 8), torch.zeros(b["padding_mask"].shape[0], 8)

    glue.pair_split = _CardPairSplit()
    spec = S.replace(
        S.RELEASED,
        modalities={
            S.BB_CA: S.RELEASED.modalities[S.BB_CA],
            S.LOCAL_LATENTS: S.replace(S.RELEASED.modalities[S.LOCAL_LATENTS], dim=4),
        },
        nsteps=3,
        n_recycle_schedule=((3, 1),),
        guidance_w=2.0,
    )
    emit = {S.BB_CA: batch["padding_mask"], S.LOCAL_LATENTS: batch["padding_mask"]}
    cfg = S.CFGSpec.from_args(guidance_w=2.0)

    t1 = _NonlinearStubTrunk(builds_pair=True)
    net1 = N.FlowNetwork(glue, t1, batch, conditioning=reg, cfg=cfg)
    out_single = S.generate(spec, net1, n_designs=2, n_tokens=6, seed=0, emit_masks=emit,
                            groups={"molecule_iid": torch.zeros(1, 6, dtype=torch.long)})

    t2 = _NonlinearStubTrunk(builds_pair=True)
    net2 = N.FlowNetwork(glue, t2, batch, conditioning=reg, cfg=cfg)
    out_lanes = S.generate(spec, net2, n_designs=2, n_tokens=6, seed=0, emit_masks=emit,
                           groups={"molecule_iid": torch.zeros(1, 6, dtype=torch.long)}, lane_width=1)

    for mode in S.DATA_MODES:
        assert torch.isfinite(out_single.x[mode]).all()
        assert torch.allclose(out_single.x[mode], out_lanes.x[mode], atol=1e-5)


def test_cfg_cli_plumbing(tmp_path: Path, monkeypatch):
    from click.testing import CliRunner
    from tt_bio.main import cli
    from tt_bio.rfd4 import engine as E
    from tt_bio.rfd4 import io as rfd4_io

    ckpt = tmp_path / "adapter-00000001.safetensors"
    save_file({"master|nn.layers.0.weight": np.ones((2, 2), dtype=np.float32)}, str(ckpt),
              metadata={"tt_bio_adapter": "1"})
    spec = tmp_path / "spec.yaml"
    spec.write_text("dummy: {}")
    out_dir = tmp_path / "out"

    seen = {}

    class _FakeEngine:
        spec = type("S", (), {"nsteps": 1})()
        def design(self, features, **kwargs):
            seen["design_kwargs"] = kwargs
            return type("O", (), {"trajectory": []})()

    monkeypatch.setattr(E, "get_engine", lambda **kw: _FakeEngine())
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
            "--cond-spec", "tt_bio.conditioning:renal_clearance_channels",
            "--guidance-w", "2.5",
            "--cfg-weights", json.dumps({"res_renal_clearance": 2.0, "global_energetics": 1.5}),
            "--ablate-channels", "pair_renal_clearance",
            "--nsteps", "1",
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["design_kwargs"]["guidance_w"] == 2.5
    assert seen["design_kwargs"]["cfg_weights"] == {"res_renal_clearance": 2.0, "global_energetics": 1.5}
    assert seen["design_kwargs"]["ablate_channels"] == ["pair_renal_clearance"]

    # Controller + --guidance-w forwards CFG params through design_via_controller
    ctrl_seen = {}

    def _fake_ctrl(inputs, out_dir, **kwargs):
        ctrl_seen["kwargs"] = kwargs

    monkeypatch.setattr("tt_bio.rfd4.fleet.design_via_controller", _fake_ctrl)
    res_ctrl = runner.invoke(
        cli,
        [
            "design", str(spec), "--model", "rfd4", "--out_dir", str(tmp_path / "out2"),
            "--controller", "http://127.0.0.1:8765",
            "--guidance-w", "2.0",
            "--cfg-weights", json.dumps({"res_renal_clearance": 1.5}),
            "--ablate-channels", "pair_renal_clearance",
        ],
    )
    assert res_ctrl.exit_code == 0, res_ctrl.output
    assert ctrl_seen["kwargs"]["guidance_w"] == 2.0
    assert ctrl_seen["kwargs"]["cfg_weights"] == {"res_renal_clearance": 1.5}
    assert ctrl_seen["kwargs"]["ablate_channels"] == ["pair_renal_clearance"]


def test_pl_ckpt_generic_custom_features_and_cfg(tmp_path: Path):
    """Generic PL `.ckpt` loader reads `cfg_exp` + `SimpleEMA`, builds custom feature slots, and supports CFG."""
    from tt_bio._vendor.rfd4_prep._cif.nn_feature_factory import FeatureFactory
    from tt_bio._vendor.rfd4_prep._cif.nn_modules_norm import make_norm, set_norm_type
    from tt_bio._vendor.rfd4_prep._cif.nn_modules_pair_rep_initial import PairReprBuilder
    from tt_bio._vendor.rfd4_prep._cif.nn_modules_seq_transition_af3 import Transition

    torch.manual_seed(7)
    token_dim, dim_cond, pair_dim, latent_dim = 16, 12, 8, 4
    set_norm_type("rmsnorm_torch_fused")

    # Minimal valid nn config with 2 built-in seq feats + 2 custom seq feats, 2 built-in cond feats + 2 custom cond feats.
    nn_cfg = {
        "token_dim": token_dim,
        "dim_cond": dim_cond,
        "pair_repr_dim": pair_dim,
        "latent_dim": latent_dim,
        "nlayers": 1,
        "nheads": 2,
        "t_emb_dim": 8,
        "idx_emb_dim": 8,
        "token_type_emb_dim": 4,
        "cath_emb_dim": 4,
        "xt_pair_dist_dim": 4,
        "xt_pair_dist_min": 0.1,
        "xt_pair_dist_max": 3.0,
        "seq_sep_dim": 4,
        "update_pair_repr_every_n": 1,
        "norm_type": "rmsnorm_torch_fused",
        "output_parameterization": {"bb_ca": "x_1", "local_latents": "x_1"},
        "sequence_readout": {"enabled": False},
        "feats_seq": ["xt_bb_ca", "xt_local_latents", "custom_seq_alpha", "custom_seq_beta"],
        "feats_cond_seq": ["time_emb_bb_ca", "time_emb_local_latents", "custom_cond_x", "custom_cond_y"],
        "feats_pair_repr": ["xt_bb_ca_pair_dists"],
        "feats_pair_cond": ["time_emb_bb_ca"],
    }

    # Build matching weights: known seq dim = 3 + 4 = 7, plus 2 custom seq dims (6 + 6 = 12) -> 19.
    # Known cond dim = 8 + 8 = 16, plus 2 custom cond dims (5 + 5 = 10) -> 26.
    seq_in_dim = 3 + latent_dim + 12
    cond_in_dim = 8 + 8 + 10
    pair_in_dim = 4
    pair_cond_in_dim = 8

    base_state = {
        "autoencoder.dummy": torch.zeros(2),
        "nn.stale_unused_feature.weight": torch.ones(4, 4),
    }
    base_cfg = {
        "nn": {**nn_cfg, "feats_seq": ["xt_bb_ca", "xt_local_latents"], "feats_cond_seq": ["time_emb_bb_ca"]},
        "autoencoder_config": {"nn_ae": {"latent_z_dim": latent_dim}},
    }

    # Construct valid FlowGlue weights via temporary modules.
    t1 = Transition(dim_cond, expansion_factor=2)
    t2 = Transition(dim_cond, expansion_factor=2)
    pair_b = PairReprBuilder(
        feats_repr=nn_cfg["feats_pair_repr"],
        feats_cond=nn_cfg["feats_pair_cond"],
        dim_feats_out=pair_dim,
        dim_cond_pair=dim_cond,
        **nn_cfg,
    )
    ll_head = torch.nn.Sequential(make_norm(token_dim), torch.nn.Linear(token_dim, latent_dim, bias=False))
    ca_head = torch.nn.Sequential(make_norm(token_dim), torch.nn.Linear(token_dim, 3, bias=False))

    ema_sd = {
        "nn.init_repr_factory.linear_out.weight": torch.randn(token_dim, seq_in_dim),
        "nn.cond_factory.linear_out.weight": torch.randn(dim_cond, cond_in_dim),
        "nn.insertion_q_proj.weight": torch.randn(token_dim, token_dim),
        "nn.insertion_k_proj.weight": torch.randn(token_dim, token_dim),
        "nn.trunk.dummy.weight": torch.randn(token_dim, token_dim),
    }
    for k, v in t1.state_dict().items():
        ema_sd[f"nn.transition_c_1.{k}"] = v
    for k, v in t2.state_dict().items():
        ema_sd[f"nn.transition_c_2.{k}"] = v
    for k, v in pair_b.state_dict().items():
        ema_sd[f"nn.pair_repr_builder.{k}"] = v
    for k, v in ll_head.state_dict().items():
        ema_sd[f"nn.local_latents_linear.{k}"] = v
    for k, v in ca_head.state_dict().items():
        ema_sd[f"nn.ca_linear.{k}"] = v

    raw_sd = {k: v * 0.5 for k, v in ema_sd.items()}
    ckpt_path = tmp_path / "ema_test.ckpt"
    torch.save(
        {
            "state_dict": raw_sd,
            "callbacks": {"SimpleEMA": {"ema_state_dict": ema_sd}},
            "hyper_parameters": {"cfg_exp": {"nn": nn_cfg}},
        },
        ckpt_path,
    )

    merged, cond_reg = N.apply_training_checkpoint(base_state, base_cfg, ckpt_path, use_ema=True)
    assert cond_reg is None
    assert "nn.stale_unused_feature.weight" not in merged
    assert "autoencoder.dummy" in merged
    assert torch.allclose(merged["nn.init_repr_factory.linear_out.weight"], ema_sd["nn.init_repr_factory.linear_out.weight"])

    glue = N.FlowGlue(merged, base_cfg)
    assert glue.custom_channel_names == ("custom_seq_alpha", "custom_seq_beta", "custom_cond_x", "custom_cond_y")
    assert glue.trunk_keys == frozenset({"trunk.dummy.weight"})

    # Verify CFG parity (packed vs serial) and ablation over custom PL `.ckpt` channels.
    B, L = 2, 5
    mask = torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.bool)
    batch = {
        "padding_mask": mask,
        "residue_type": torch.zeros(1, L, dtype=torch.long),
        "is_in_context_conditioning": torch.zeros(1, L, dtype=torch.bool),
        "supports_local_latent": torch.ones(1, L, dtype=torch.bool),
        "cond": {
            "custom_seq_alpha": torch.randn(1, L, 6),
            "custom_cond_x": torch.randn(1, L, 5),
            "custom_cond_y": torch.randn(1, L, 5),
        },
    }
    x_t = {"bb_ca": torch.randn(B, L, 3), "local_latents": torch.randn(B, L, latent_dim)}
    t = {"bb_ca": 0.4, "local_latents": 0.35}

    out_u = N.FlowNetwork(glue, _NonlinearStubTrunk(), batch, cfg=S.CFGSpec.from_args(guidance_w=0.0))(
        x_t, t, recycle_depth=1, step=0
    )
    out_c = N.FlowNetwork(glue, _NonlinearStubTrunk(), batch, cfg=S.CFGSpec.from_args(guidance_w=1.0))(
        x_t, t, recycle_depth=1, step=0
    )
    assert not torch.allclose(out_u["bb_ca"]["x_1"], out_c["bb_ca"]["x_1"])

    w = 2.5
    t_packed = _NonlinearStubTrunk()
    out_packed = N.FlowNetwork(glue, t_packed, batch, cfg=S.CFGSpec.from_args(guidance_w=w))(
        x_t, t, recycle_depth=1, step=0
    )
    assert t_packed.calls == [2 * B]
    for mode in ("bb_ca", "local_latents"):
        expected = out_u[mode]["x_1"] + w * (out_c[mode]["x_1"] - out_u[mode]["x_1"])
        assert torch.allclose(out_packed[mode]["x_1"], expected, atol=1e-4)

    # Ablating all provided custom channels matches pure unconditional output exactly.
    out_abl = N.FlowNetwork(
        glue,
        _NonlinearStubTrunk(),
        batch,
        cfg=S.CFGSpec.from_args(ablate_channels=["custom_seq_alpha", "custom_cond_x", "custom_cond_y"]),
    )(x_t, t, recycle_depth=1, step=0)
    for mode in ("bb_ca", "local_latents"):
        assert torch.allclose(out_abl[mode]["x_1"], out_u[mode]["x_1"], atol=1e-5)



def test_cfg_packs_branches_when_the_card_builds_the_pair_from_coords():
    """CFG with `rfd4_pair_init` on the card: the step carries coords and mask, not bins and scale.

    The packer used to repeat `bins`/`scale` unconditionally and drop `coords`/`mask`, so every
    guided run (`guidance_w`, per-channel weights, ablations) died on `None.repeat` the moment the
    card built the pair. One branch per CFG pass has to carry whichever pair the step actually holds.
    """
    glue, batch, x_t, t, reg = _fixture(B=2, L=6, D=16, P=8, C=12)

    class _CardPairSplit:
        def constant(self, b):
            return PairConstant(proj=torch.zeros(1, 6, 6, 8), scales=torch.ones(1, 6, 6, 2))

        def modulation(self, b):
            return torch.ones(b["padding_mask"].shape[0], 8), torch.zeros(b["padding_mask"].shape[0], 8)

    glue.pair_split = _CardPairSplit()
    glue.pair_init_on_card = True

    seen: list[PairInputs] = []

    class _CapturingTrunk(_NonlinearStubTrunk):
        def __call__(self, s_init, z_init, conds, mask):
            seen.append(z_init)
            return super().__call__(s_init, z_init, conds, mask)

    cfg = S.CFGSpec.from_args(guidance_w=2.0)
    trunk = _CapturingTrunk(builds_pair=True)
    net = N.FlowNetwork(glue, trunk, batch, conditioning=reg, cfg=cfg)
    out = net(x_t, t, recycle_depth=1, step=0)

    for mode in ("bb_ca", "local_latents"):
        assert torch.isfinite(out[mode]["x_1"]).all()

    assert seen, "the trunk never ran"
    packed = seen[0]
    assert packed.bins is None and packed.scale is None
    # Two CFG branches (unconditional + conditioned) packed along the batch dim.
    assert packed.coords is not None and packed.coords.shape[0] == 2 * x_t["bb_ca"].shape[0]
    assert packed.mask is not None and packed.mask.shape[0] == 2 * x_t["bb_ca"].shape[0]
    assert torch.equal(packed.coords[: x_t["bb_ca"].shape[0]], x_t["bb_ca"])
    assert torch.equal(packed.coords[x_t["bb_ca"].shape[0] :], x_t["bb_ca"])
    assert packed.gamma.shape[0] == 2 * x_t["bb_ca"].shape[0]
