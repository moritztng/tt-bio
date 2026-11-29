"""Card-free: the one-value-per-pair template distogram equals the (N, N, bins) comparison times the mask, bit for bit."""
import numpy as np

from tt_bio._vendor.mol1.template_utils import DistogramFeaturesConfig, TemplateFeatures

CFG = DistogramFeaturesConfig(min_bin=3.25, max_bin=50.75, num_bins=39)


def both(pos, mask_2d):
    ref = TemplateFeatures.dgram_from_positions(pos, config=CFG) * mask_2d[..., None]
    out = np.zeros(ref.shape, dtype=np.float32)
    TemplateFeatures.masked_dgram_into(out, pos, mask_2d, CFG)
    return out, ref


def test_random_structure_and_mask():
    g = np.random.default_rng(0)
    pos = (g.standard_normal((257, 3)) * 20).astype(np.float32)
    m = (g.random(257) > 0.2).astype(np.float32)
    out, ref = both(pos, m[:, None] * m[None, :])
    assert out.dtype == ref.dtype and np.array_equal(out, ref)
    assert ref.sum() > 1000  # the case is not vacuous


def test_distances_on_a_bin_edge_under_the_first_and_past_the_last():
    edges = np.linspace(3.25, 50.75, 39, dtype=np.float32)
    # points on the x axis at exactly representable distances from the origin: on an edge (no bin, both sides are
    # strict), under the first edge, inside the last bin, and past its 1e4 A upper end
    xs = [0.0, 3.25, 4.5, 5.75, 1.0, 3.0, 50.75, 60.0, 9999.0, 20000.0, float(edges[7])]
    pos = np.array([[x, 0.0, 0.0] for x in xs], dtype=np.float32)
    out, ref = both(pos, np.ones((len(xs),) * 2, dtype=np.float32))
    assert np.array_equal(out, ref)
    assert ref[0, 1].sum() == 0 and ref[0, 4].sum() == 0 and ref[0, 9].sum() == 0 and ref[0, 7, 38] == 1


def test_nan_positions_and_a_non_binary_mask():
    g = np.random.default_rng(1)
    pos = (g.standard_normal((64, 3)) * 15).astype(np.float32)
    pos[5] = np.nan
    mask = g.random((64, 64)).astype(np.float32)
    out, ref = both(pos, mask)
    assert np.array_equal(out, ref)
