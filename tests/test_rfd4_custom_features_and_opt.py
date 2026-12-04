"""CPU unit tests for general RFD4 engine hooks: custom FeatureFactory resolvers,
non-trailing RecycleRemainingBatchFeat splitting, signed_volume_weight=0, and
independent Muon/Adam warmup & exclusion patterns.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tt_bio._vendor.rfd4_prep._cif.nn_feature_factory import (
    Feature,
    FeatureFactory,
    register_feature_resolver,
    unregister_feature_resolver,
)
from tt_bio.rfd4.network import (
    Feature as NetFeature,
    register_feature_resolver as net_register,
    unregister_feature_resolver as net_unregister,
)
from tt_bio.train import rfd4_objective as RO
from tt_bio.train.optim import make_lr_schedule
from tt_bio.train.spmd_trace import _OneFactorySplit, can_offload_cond_init


class _DummyOrdinalFeat(Feature):
    """Minimal stateless [B, N, n_bins + 1] feature with NaN-safe active mask."""

    def __init__(self, key: str, n_bins: int = 16):
        super().__init__(dim=n_bins + 1)
        self.key = key
        self.n_bins = n_bins

    def forward(self, batch: dict) -> torch.Tensor:
        mask = batch["padding_mask"]
        if self.key not in batch:
            return mask.new_zeros((*mask.shape, self.dim), dtype=torch.float32)
        raw = batch[self.key].float()
        active = torch.isfinite(raw).all(dim=-1) & mask
        probs = torch.where(active.unsqueeze(-1), raw, torch.zeros_like(raw))
        return torch.cat((probs, active.to(probs.dtype).unsqueeze(-1)), dim=-1)


def test_feature_factory_custom_resolver_and_cleanup():
    assert NetFeature is Feature
    assert net_register is register_feature_resolver
    assert net_unregister is unregister_feature_resolver

    def _resolve(name: str, **kwargs):
        if name.startswith("custom_ord_"):
            return _DummyOrdinalFeat(key=f"cond_{name}", n_bins=16)
        return None

    register_feature_resolver("seq", _resolve)
    try:
        fac = FeatureFactory(
            feats=["time_emb_bb_ca", "recycle_remaining", "custom_ord_a", "custom_ord_b"],
            dim_feats_out=64,
            use_ln_out=False,
            mode="seq",
            t_emb_dim=32,
            recycle={"enabled": True, "grad": "last", "conditioning_dim": 9},
        )
        # 32 (time_emb) + 9 (recycle_remaining) + 17 + 17 = 75
        assert fac.linear_out.weight.shape == (64, 75)
        batch = {
            "padding_mask": torch.ones((2, 8), dtype=torch.bool),
            "t": {"bb_ca": torch.tensor([0.25, 0.75])},
            "recycle_remaining": 2,
            "cond_custom_ord_a": torch.full((2, 8, 16), 1.0 / 16.0),
            # cond_custom_ord_b omitted -> exact zeros
        }
        out = fac(batch)
        assert out.shape == (2, 8, 64)
        out.sum().backward()
        g = fac.linear_out.weight.grad
        assert g is not None
        # Columns for custom_ord_a (41..58) have non-zero grad; omitted custom_ord_b (58..75) have zero grad.
        assert g[:, 41:58].abs().sum().item() > 0.0
        assert g[:, 58:75].abs().sum().item() == 0.0
    finally:
        unregister_feature_resolver("seq", _resolve)

    with pytest.raises(OSError):
        FeatureFactory(feats=["custom_ord_a"], dim_feats_out=64, use_ln_out=False, mode="seq")


def test_spmd_split_non_trailing_recycle_remaining():
    def _resolve(name: str, **kwargs):
        if name.startswith("custom_cond_"):
            return _DummyOrdinalFeat(key=name, n_bins=16)
        return None

    register_feature_resolver("seq", _resolve)
    try:
        cf = FeatureFactory(
            feats=["time_emb_bb_ca", "time_emb_local_latents", "recycle_remaining", "custom_cond_1", "custom_cond_2"],
            dim_feats_out=64,
            use_ln_out=False,
            mode="seq",
            t_emb_dim=16,
            recycle={"enabled": True, "grad": "last", "conditioning_dim": 9},
        )
        ir = FeatureFactory(
            feats=["xt_bb_ca"],
            dim_feats_out=64,
            use_ln_out=False,
            mode="seq",
        )
        from tt_bio._vendor.rfd4_prep._cif.nn_modules_seq_transition_af3 import Transition

        class _MockGlue:
            cond_factory = cf
            init_repr_factory = ir
            transition_c_1 = Transition(64, expansion_factor=2)
            transition_c_2 = Transition(64, expansion_factor=2)

        assert can_offload_cond_init(_MockGlue())

        split = _OneFactorySplit(cf, exclude_last_recycle=True)
        batch = {
            "padding_mask": torch.tensor([[True, True, True, False], [True, True, True, True]]),
            "t": {"bb_ca": torch.tensor([0.3, 0.7]), "local_latents": torch.tensor([0.4, 0.6])},
            "custom_cond_1": torch.full((2, 4, 16), 1.0 / 16.0),
            "custom_cond_2": torch.full((2, 4, 16), float("nan")),
        }
        split.ensure_probed(batch)
        # 16 + 16 = 32 before recycle_remaining (dim 9), then 17 + 17 = 34 after -> total 75
        assert split.rem_col0 == 32
        assert split.rem_dim == 9
        assert split.total_dim == 75

        buf = split.build_static_template(batch, pad_to=75)
        # Fill recycle_remaining=3 into [rem_col0 : rem_col0 + rem_dim] and compare with cf.forward
        rv = split.rem_creator({**batch, "recycle_remaining": 3}).to(torch.float32)
        rv = rv.reshape(2, 1, 9).expand(2, 4, 9)
        rv = cf.apply_padding_mask(rv, batch["padding_mask"])
        buf[:, :, split.rem_col0:split.rem_col0 + split.rem_dim] = rv
        ref_out = cf({**batch, "recycle_remaining": 3})
        got_out = cf.apply_padding_mask(cf.linear_out(buf), batch["padding_mask"])
        assert torch.allclose(got_out, ref_out, atol=1e-6)
    finally:
        unregister_feature_resolver("seq", _resolve)


def test_rfd4_loss_signed_volume_zero_skips_tetrahedral():
    b, n = 2, 8
    rng = np.random.default_rng(0)
    batch = {
        "padding_mask": np.ones((b, n), dtype=bool),
        "is_in_context_conditioning": np.zeros((b, n), dtype=bool),
        "supports_local_latent": np.ones((b, n), dtype=bool),
        "is_resolved_mask": np.ones((b, n), dtype=bool),
        "x_1": {"bb_ca": rng.normal(size=(b, n, 3)), "local_latents": rng.normal(size=(b, n, 32))},
        "x_t": {"bb_ca": rng.normal(size=(b, n, 3)), "local_latents": rng.normal(size=(b, n, 32))},
        "t": {"bb_ca": np.array([0.3, 0.6]), "local_latents": np.array([0.4, 0.7])},
        "exploration_k": 1,
        # Intentionally omit tetrahedral_vertices: must not crash when signed_volume=0.0
    }
    outputs = {
        "v_bb_ca": rng.normal(size=(b, n, 3)),
        "v_local_latents": rng.normal(size=(b, n, 32)),
    }
    w = {**RO.WEIGHTS, "signed_volume": 0.0}
    total, bd, seeds = RO.rfd4_loss(batch, outputs, w)
    assert np.isfinite(total)
    assert bd["signed_volume"]["contribution"] == 0.0
    assert "v_bb_ca" in seeds and "v_local_latents" in seeds


def test_update_rule_independent_warmup_and_muon_exclude():
    from tt_bio.train.bridge import HostParam

    p_trunk = torch.nn.Parameter(torch.randn(16, 16))
    p_seq = torch.nn.Parameter(torch.randn(147, 16))
    p_bias = torch.nn.Parameter(torch.randn(16))
    params = {
        "nn.layers.0.linear.weight": HostParam(p_trunk),
        "glue.sequence_readout.1.weight": HostParam(p_seq),
        "nn.layers.0.linear.bias": HostParam(p_bias),
    }
    adam_sched = make_lr_schedule(1e-4, schedule="constant", warmup_steps=2500)
    muon_sched = make_lr_schedule(1e-4, schedule="constant", warmup_steps=0)
    excl = RO.MUON_EXCLUDE + (r"^(nn|glue)\.sequence_readout\.",)
    opt = RO.update_rule(
        params,
        lr=1e-4,
        schedule=adam_sched,
        muon_schedule=muon_sched,
        muon_exclude=excl,
    )
    assert opt.muon is not None
    assert opt.muon.takes("nn.layers.0.linear.weight", (16, 16))
    assert not opt.muon.takes("glue.sequence_readout.1.weight", (147, 16))
    assert not opt.muon.takes("nn.layers.0.linear.bias", (16,))
    assert opt.schedule(0) == pytest.approx(1e-4 / 2500)
    assert opt.muon.schedule(0) == pytest.approx(1e-4)
