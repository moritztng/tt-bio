"""Card-free unit tests for `tt_bio.opm_small` and shallow-depth OPM slicing / TrunkRecycle cycle-0."""
from __future__ import annotations

import pytest

import tt_bio.opm_small as opm_small
import tt_bio.tenstorrent as T


def test_split_units_covers_all_evenly():
    for total in (0, 1, 7, 120, 121, 512 * 16, 1024 * 32):
        for ncores in (1, 8, 120):
            sp = opm_small.split_units(total, ncores)
            assert len(sp) == ncores
            assert sum(nu for _, nu in sp) == total
            u = 0
            for u0, nu in sp:
                assert u0 == u
                u += nu
            nus = [nu for _, nu in sp]
            assert max(nus) - min(nus) <= 1


def test_cb_bytes_fits_blackhole_l1():
    # S=512 (jt=16), c_z=128 (kt=4), R=1..8 with residual must stay well under 900 KB
    for r in (1, 2, 4, 8):
        assert opm_small.cb_bytes(r, 16, 4, has_resid=True) <= opm_small._L1_BUDGET
    # S=1024 (jt=32), c_z=256 (kt=8), R=8 exceeds 900 KB -> declined cleanly to fallback
    assert opm_small.cb_bytes(8, 32, 8, has_resid=True) > opm_small._L1_BUDGET


def test_eligible_declines_on_wormhole(monkeypatch):
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    assert opm_small.eligible(None, None, None, None, 1, 512, 512, 128) == "wormhole"


def test_shallow_prefix_mask_slices_before_project(monkeypatch):
    """Bucket-padded (32, 64, 128) with n_msa=1 and (32, 1, 1) mask slices to (1, 64, 128)."""
    class _Fake:
        def __init__(self, shape, dtype="bf16"):
            self.shape = shape
            self.dtype = dtype

        def device(self):
            return None

        def __getitem__(self, sl):
            assert isinstance(sl, slice) and sl.start is None and sl.stop == 1
            return _Fake((1, *self.shape[1:]), self.dtype)

    opm = object.__new__(T.OuterProductMean)
    opm.compute_kernel_config = None
    opm.scale_bias = False
    opm.norm_weight = opm.norm_bias = None
    opm.a_weight = opm.b_weight = opm.a_bias = opm.b_bias = None
    opm.o_weight = opm.o_bias = None
    opm._o_folded = {}
    opm._o_bias_rep = None

    seen_shapes = []
    z_fresh = _Fake((1, 64, 64, 128))
    monkeypatch.setattr(opm, "_small_depth", lambda a, b, n_msa: (seen_shapes.append((a.shape, n_msa)), z_fresh)[1])
    monkeypatch.setattr(T.ttnn, "reshape", lambda x, shape: _Fake(shape, x.dtype))
    monkeypatch.setattr(T.ttnn, "layer_norm", lambda x, **_kw: x)
    monkeypatch.setattr(T.ttnn, "linear", lambda x, *_a, **_kw: _Fake((x.shape[0], x.shape[1], 32), x.dtype))
    monkeypatch.setattr(T.ttnn, "deallocate", lambda _x: None)

    x = _Fake((1, 32, 64, 128))
    mask = _Fake((32, 1, 1))
    out = opm(x, msa_mask=mask, n_msa=1)
    assert out is z_fresh
    assert seen_shapes == [((1, 64, 32), 1)]
