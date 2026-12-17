"""Unit test: the token DiT conditioning linears only take the fp32 fused sigmoid on an explicit core grid.

On ttnn's own program pick the matmul does not fuse its activation, and `_SIGMOID_F32` run as a separate approx pass
is a wrong transform (0.76 max error against float64), so `dit_sigf32` without `dit_cond_grid` must fall back to
"sigmoid" instead of silently corrupting the conditioning.
"""
import tt_bio.tenstorrent as tt


def test_cond_sig_needs_explicit_grid(monkeypatch):
    monkeypatch.setattr(tt, "mm_sigmoid", lambda ckc: tt._SIGMOID_F32)
    sig = tt.DiffusionTransformer._cond_sig
    assert sig(object(), {}) == "sigmoid"
    assert sig(object(), dict(core_grid=tt.CORE_GRID_MAIN)) is tt._SIGMOID_F32
