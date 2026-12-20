"""Card-free unit tests for `tt_bio.rfd4_pair_init` and `PairSplit.palette`."""
from __future__ import annotations

import math
import struct
from pathlib import Path

import pytest
import torch

from tt_bio.rfd4.pair import PairConstant, PairInputs, PairSplit
from tt_bio.rfd4_pair_init import edges_sq_thresholds as _edges_sq_thresholds


def _bin_from_thresh(d2: torch.Tensor, thresh_u32: torch.Tensor, nbins: int) -> torch.Tensor:
    # Exact replica of reader.cpp dist_bin() integer comparison on IEEE-754 uint32 bits.
    bits = d2.float().contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    th = thresh_u32[:nbins - 1].to(torch.int64) & 0xFFFFFFFF
    return (bits[..., None] >= th).sum(dim=-1)


def test_edges_sq_thresholds_bit_exact_boundaries():
    nb = 30
    edges = torch.linspace(0.1, 3.0, nb - 1, dtype=torch.float32)
    th = _edges_sq_thresholds(0.1, 3.0, nb)
    pts = []
    for e in edges.tolist():
        e2 = struct.unpack("<f", struct.pack("<f", e * e))[0]
        pts.extend([
            math.nextafter(math.nextafter(e2, 0.0), 0.0),
            math.nextafter(e2, 0.0),
            e2,
            math.nextafter(e2, math.inf),
            math.nextafter(math.nextafter(e2, math.inf), math.inf),
        ])
    d2 = torch.tensor(pts + [0.0, 1e-8, 0.01, 9.0, 100.0, 1e6], dtype=torch.float32)
    ref = torch.bucketize(d2.sqrt(), edges, right=False)
    got = _bin_from_thresh(d2, th, nb)
    assert torch.equal(got, ref), f"mismatch: {(got != ref).nonzero().squeeze(-1).tolist()}"


def _make_fake_builder():
    class _Creator:
        def __init__(self, dim: int):
            self._dim = dim

        def get_dim(self) -> int:
            return self._dim

        def __call__(self, batch: dict) -> torch.Tensor:
            return batch[type(self).__name__]

    def cls(name: str, dim: int):
        return type(name, (_Creator,), {})(dim)

    creators = [
        cls("XtBBCAPairwiseDistancesPairFeat", 30),
        cls("BondMaskPairFeat", 1),
        cls("BondOrderPairFeat", 5),
        cls("IsAromaticPairFeat", 1),
        cls("IndexGroupPairFeat", 1),
        cls("MoleculeIdxPairFeat", 1),
        cls("MoleculeEntityPairFeat", 1),
        cls("TokenBondPathLengthPairFeat", 64),
        cls("CanonicalPolymerOrderingPairFeat", 1),
        cls("NucleicSecondaryStructurePairFeat", 2),
    ]
    g = torch.Generator().manual_seed(42)

    class _Factory:
        ret_zero = False
        feat_creators = creators
        linear_out = torch.nn.Linear(107, 384, bias=False)
        ln_out = torch.nn.RMSNorm(384, eps=1e-5)

    with torch.no_grad():
        _Factory.linear_out.weight.copy_(torch.randn(384, 107, generator=g) * 0.1)
        _Factory.ln_out.weight.copy_(torch.randn(384, generator=g) * 0.5 + 1.0)

    class _AdaNorm:
        eps = 1e-5

    class _Ada:
        norm = _AdaNorm()

        def norm_cond(self, x):
            return x

        def to_gamma(self, x):
            return x[:, :384]

        def to_beta(self, x):
            return x[:, 384:]

    class _Builder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.init_repr_factory = _Factory()
            self.cond_factory = lambda b: torch.ones(b["padding_mask"].shape[0], 768)
            self.adaln = _Ada()
            self.w = _Factory.linear_out.weight
            self.lnw = _Factory.ln_out.weight

    return _Builder()


def _make_batch(b: int, n: int, *, na_nonzero: bool = False, unique_bond: bool = False):
    g = torch.Generator().manual_seed(7)
    path_idx = torch.randint(0, 8, (b, n, n), generator=g)
    bond_idx = torch.randint(0, 5, (b, n, n), generator=g) if unique_bond else torch.zeros(b, n, n, dtype=torch.long)
    batch = {
        "padding_mask": torch.ones(b, n, dtype=torch.bool),
        "x_t": {"bb_ca": torch.randn(b, n, 3, generator=g)},
        "BondMaskPairFeat": torch.randint(0, 2, (b, n, n, 1), generator=g).float(),
        "BondOrderPairFeat": torch.nn.functional.one_hot(bond_idx, 5).float(),
        "IsAromaticPairFeat": torch.zeros(b, n, n, 1),
        "IndexGroupPairFeat": torch.randint(0, 2, (b, n, n, 1), generator=g).float(),
        "MoleculeIdxPairFeat": torch.zeros(b, n, n, 1),
        "MoleculeEntityPairFeat": torch.zeros(b, n, n, 1),
        "TokenBondPathLengthPairFeat": torch.nn.functional.one_hot(path_idx, 64).float(),
        "CanonicalPolymerOrderingPairFeat": (torch.randint(0, 3, (b, n, n, 1), generator=g) - 1).float(),
        "NucleicSecondaryStructurePairFeat": (
            torch.ones(b, n, n, 2) if na_nonzero else torch.zeros(b, n, n, 2)
        ),
    }
    return batch


def test_pair_palette_exact_match_and_dedup():
    builder = _make_fake_builder()
    split = PairSplit(builder)
    batch = _make_batch(1, 32)
    full = split.constant(batch)
    pal = split.palette(batch)
    assert pal is not None
    assert pal.table.shape[1] == 384
    assert pal.sid.shape == (1, 32, 32)
    recon = pal.table[pal.sid.long()]
    assert float((recon - full.proj).abs().max()) == 0.0


def test_pair_palette_batch_dedup_shares_one_row():
    builder = _make_fake_builder()
    split = PairSplit(builder)
    b1 = _make_batch(1, 32)
    b4 = {
        k: ({sk: sv.expand(4, *sv.shape[1:]).clone() for sk, sv in v.items()} if isinstance(v, dict)
            else v.expand(4, *v.shape[1:]).clone())
        for k, v in b1.items()
    }
    pal = split.palette(b4)
    assert pal is not None
    assert pal.sid.shape == (1, 32, 32)


def test_pair_palette_fallbacks():
    builder = _make_fake_builder()
    split = PairSplit(builder)
    # Nonzero nucleic secondary structure falls back to None.
    assert split.palette(_make_batch(1, 32, na_nonzero=True)) is None
    # Too many unique keys falls back to None.
    assert split.palette(_make_batch(1, 32, unique_bond=True), max_palette=8) is None
    # Stale weight version still raises on constant().
    with torch.no_grad():
        builder.init_repr_factory.linear_out.weight.add_(1.0)
    with pytest.raises(RuntimeError, match="weights changed"):
        split.constant(_make_batch(1, 32))


def test_pair_split_use_rfd4_pair_init_skips_proj_and_bins():
    builder = _make_fake_builder()
    split = PairSplit(builder)
    split.step_creator.min_dist = 0.1
    split.step_creator.max_dist = 3.0
    split.step_creator.dim = 30
    split.use_rfd4_pair_init = True
    batch = _make_batch(1, 32)
    const = split.constant(batch)
    assert isinstance(const, PairConstant)
    assert const.proj is None and const.scales is None and const.palette is not None
    inp = split.inputs(batch, const)
    assert isinstance(inp, PairInputs)
    assert inp.bins is None and inp.scale is None and inp.coords is not None
    # assemble() still produces float64 reference identically.
    z_pal = split.assemble(inp)
    split.use_rfd4_pair_init = False
    const_ref = split.constant(batch)
    inp_ref = split.inputs(batch, const_ref)
    z_ref = split.assemble(inp_ref)
    assert float((z_pal - z_ref).abs().max()) < 1e-6


def test_real_pdl1_palette_exact():
    bundle = Path("/home/moritz/rfd4-bundle")
    inp_yaml = Path("/home/moritz/rfd4-inputs/pdl1-128.yaml")
    if not (bundle.exists() and inp_yaml.exists()):
        pytest.skip("rfd4 bundle or pdl1-128.yaml missing on host")
    import yaml
    from tt_bio.rfd4 import io as rfd4_io, network

    spec = next(iter(yaml.safe_load(inp_yaml.read_text()).values()))
    cif = inp_yaml.parent / spec["input"] if not Path(spec["input"]).is_absolute() else Path(spec["input"])
    state, cfg = network.load_checkpoint(bundle)
    glue = network.FlowGlue(state, cfg)
    batch = rfd4_io.featurize(cif, seed=0)[0]
    batch["x_t"] = {"bb_ca": batch["coords"][..., 1, :].float()}
    split = glue.pair_split
    pal = split.palette(batch)
    assert pal is not None
    assert 1 <= pal.table.shape[0] <= 256
    full = split.constant(batch)
    recon = pal.table[pal.sid.long()]
    assert float((recon - full.proj).abs().max()) == 0.0


def test_rfd4_pair_init_registered_in_levers():
    try:
        from tt_bio import tenstorrent

        assert "rfd4_pair_init" in tenstorrent.LEVERS
        assert "rfd4_pair_init" in tenstorrent.UNGRADED_LEVERS
        assert "rfd4_pair_init" in tenstorrent.parse_levers("+rfd4_pair_init", ())
    except ModuleNotFoundError:
        import ast

        src = Path(__file__).resolve().parents[1] / "tt_bio" / "tenstorrent.py"
        tree = ast.parse(src.read_text())
        vals = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name == "LEVERS":
                    vals[name] = ast.literal_eval(node.value)
                elif name == "UNGRADED_LEVERS" and isinstance(node.value, ast.Call):
                    vals[name] = ast.literal_eval(node.value.args[0])
        assert "rfd4_pair_init" in vals["LEVERS"]
        assert "rfd4_pair_init" in vals["UNGRADED_LEVERS"]


def test_fits_l1_guards_palette_fallback():
    from tt_bio.rfd4_pair_init import fits_l1

    assert fits_l1(512, 384, 30, 256)
    assert not fits_l1(512, 384, 30, 257)
    assert not fits_l1(512, 384, 30, 256, budget=500_000)
    builder = _make_fake_builder()
    split = PairSplit(builder)
    split.step_creator.min_dist = 0.1
    split.step_creator.max_dist = 3.0
    split.step_creator.dim = 30
    split.use_rfd4_pair_init = True
    # Force an out-of-budget width via a monkeypatch on fits_l1 -> falls back to proj/scales cleanly.
    import tt_bio.rfd4_pair_init as mod

    orig = mod.fits_l1
    mod.fits_l1 = lambda *a, **kw: False
    try:
        const = split.constant(_make_batch(1, 32))
    finally:
        mod.fits_l1 = orig
    assert const.proj is not None and const.scales is not None and const.palette is None


def test_rfd4_pair_init_disabled_under_ops_taping(monkeypatch):
    import sys
    import types

    builder = _make_fake_builder()
    split = PairSplit(builder)
    split.step_creator.min_dist = 0.1
    split.step_creator.max_dist = 3.0
    split.step_creator.dim = 30
    split.use_rfd4_pair_init = True
    fake_ops = types.SimpleNamespace(taping=lambda: True)
    monkeypatch.setitem(sys.modules, "tt_bio.ops", fake_ops)
    const = split.constant(_make_batch(1, 32))
    assert const.proj is not None and const.scales is not None and const.palette is None
    fake_ops.taping = lambda: False
    const_live = split.constant(_make_batch(1, 32))
    assert const_live.palette is not None and const_live.proj is None


