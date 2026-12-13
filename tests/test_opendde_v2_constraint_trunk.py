"""Card-free: OpenDDE v2's distance constraint reaches z_init (it was built by the worker and then dropped)."""
import pytest
import torch

from tt_bio.opendde_v2 import ConstraintEmbedder
from tt_bio.protenix import constraint_pair_term


def test_term_is_linear_padded_with_zero_and_absent_without_feature():
    torch.manual_seed(0)
    w = torch.randn(512, 5, dtype=torch.float64).to(torch.bfloat16)
    emb = ConstraintEmbedder({"distance_z_embedder.weight": w})
    d = torch.rand(7, 7, 5)
    z = constraint_pair_term(emb, {"constraint_feature.distance": d}, pad=3)
    assert z.shape == (1, 10, 10, 512)
    ref = d.double() @ w.double().T
    assert torch.allclose(z[0, :7, :7].double(), ref, rtol=1e-5, atol=1e-5)
    assert not z[0, 7:].any() and not z[0, :, 7:].any()
    assert constraint_pair_term(emb, {}, pad=3) is None


def test_feature_without_embedder_is_refused():
    with pytest.raises(RuntimeError, match="constraint embedder"):
        constraint_pair_term(None, {"constraint_feature.distance": torch.zeros(2, 2, 5)}, pad=0)
