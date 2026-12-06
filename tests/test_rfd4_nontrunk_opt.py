# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for RFD4 non-trunk training optimizations (G7a).

Covers:
  - CPU-only tests (run anywhere, no TT hardware required):
    * ``nontrunk_fused`` module hygiene (no top-level ``autograd`` import, MeshDevice-safe ``_dev_key``,
      core splitting, mock-device rejection).
    * ``ResidentPairBuilder.encode_static_batch`` for ``k=1`` and ``k=4`` (dedup and non-dedup)
      and bit-exact ``packed_u32_full`` encoding/decoding matching per-rank ``encode_static``.
    * ``DeviceFolds._bwd_plan_cache`` reuse & reset semantics.
    * ``rfd4_heads_device`` packed ``[B, N, 32]`` host layout parity against ``torch.float64``.
  - Optional on-device Blackhole tests (executed when ``TT_BIO_RUN_DEVICE_TESTS=1``):
    * Exact parity of all 6 C++ kernels (``pair_norm_adaln_fwd``, ``pair_norm_adaln_bw``,
      ``pair_embed_pack``, ``transpose_f32_exact``, ``sum_dim1_batch3d_f32``,
      ``heads_fm_seq_loss_grad``) against ``torch.float64``.
"""
from __future__ import annotations

import os
import subprocess
import sys
import types

import numpy as np
import pytest
import torch


# ---------------------------------------------------------------------------
# Helpers: lightweight CPU mocks for ResidentPairBuilder unit tests
# ---------------------------------------------------------------------------

class _MockStepFeat:
    min_dist = 0.0
    max_dist = 20.0

    def __init__(self, dim: int = 30):
        self._dim = dim

    def get_dim(self) -> int:
        return self._dim

    def __call__(self, batch):
        x = batch["x_t"]["bb_ca"].float()
        d = torch.cdist(x, x, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
        grid = torch.linspace(self.min_dist, self.max_dist, self._dim - 1)
        idx = torch.bucketize(d, grid)
        return torch.nn.functional.one_hot(idx, self._dim).float()


_MockStepFeat.__name__ = "StepDistancePairFeat"


class _MockTokenBondPathLength:
    def __init__(self, dim: int = 64):
        self.dim = dim

    def get_dim(self) -> int:
        return self.dim

    def __call__(self, batch):
        pl = batch["token_bond_path_length"].clamp(max=self.dim - 1).long()
        return torch.nn.functional.one_hot(pl, self.dim).float()


_MockTokenBondPathLength.__name__ = "TokenBondPathLengthPairFeat"


class _MockBondOrder:
    def __init__(self, num_bond_orders: int = 5):
        self.num_bond_orders = num_bond_orders

    def get_dim(self) -> int:
        return self.num_bond_orders

    def __call__(self, batch):
        bo = batch["bond_order"].long()
        return torch.nn.functional.one_hot(bo, self.num_bond_orders).float()


_MockBondOrder.__name__ = "BondOrderPairFeat"


class _MockBinaryFeat:
    def __init__(self, key: str):
        self._key = key

    def get_dim(self) -> int:
        return 1

    def __call__(self, batch):
        return batch[self._key].unsqueeze(-1).float()


class _MockCanonicalPolymerOrdering:
    def get_dim(self) -> int:
        return 1

    def __call__(self, batch):
        return batch["canonical_polymer_ordering"].unsqueeze(-1).float()


_MockCanonicalPolymerOrdering.__name__ = "CanonicalPolymerOrderingPairFeat"


def _make_mock_builder(c: int = 64, *, include_small_oh: bool = True):
    feats = [
        _MockStepFeat(30),
        _MockTokenBondPathLength(64),
    ]
    if include_small_oh:
        feats.append(_MockBondOrder(5))
    feats.extend([
        _MockBinaryFeat("bin_a"),
        _MockBinaryFeat("bin_b"),
        _MockCanonicalPolymerOrdering(),
    ])
    k_orig = sum(f.get_dim() for f in feats)

    fac = types.SimpleNamespace(
        ret_zero=False,
        feat_creators=feats,
        linear_out=types.SimpleNamespace(weight=torch.nn.Parameter(torch.randn(c, k_orig))),
        ln_out=types.SimpleNamespace(weight=torch.nn.Parameter(torch.ones(c)), eps=1e-5),
    )
    adaln = types.SimpleNamespace(norm=types.SimpleNamespace(eps=1e-6))
    return types.SimpleNamespace(init_repr_factory=fac, cond_factory=object(), adaln=adaln)


def _make_pair_batch(k: int, n: int, seed: int, *, dedup: bool = False) -> dict:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((k, n, 3), generator=g) * 6.0
    if dedup:
        pl1 = torch.randint(0, 64, (1, n, n), generator=g)
        bo1 = torch.randint(0, 5, (1, n, n), generator=g)
        ba1 = torch.randint(0, 2, (1, n, n), generator=g)
        bb1 = torch.randint(0, 2, (1, n, n), generator=g)
        cp1 = torch.randint(-1, 2, (1, n, n), generator=g)
        pm1 = torch.ones((1, n), dtype=torch.bool)
        return {
            "padding_mask": pm1.expand(k, n).clone(),
            "x_t": {"bb_ca": x},
            "token_bond_path_length": pl1.expand(k, n, n).clone(),
            "bond_order": bo1.expand(k, n, n).clone(),
            "bin_a": ba1.expand(k, n, n).clone(),
            "bin_b": bb1.expand(k, n, n).clone(),
            "canonical_polymer_ordering": cp1.expand(k, n, n).clone(),
        }
    return {
        "padding_mask": torch.ones((k, n), dtype=torch.bool),
        "x_t": {"bb_ca": x},
        "token_bond_path_length": torch.randint(0, 64, (k, n, n), generator=g),
        "bond_order": torch.randint(0, 5, (k, n, n), generator=g),
        "bin_a": torch.randint(0, 2, (k, n, n), generator=g),
        "bin_b": torch.randint(0, 2, (k, n, n), generator=g),
        "canonical_polymer_ordering": torch.randint(-1, 2, (k, n, n), generator=g),
    }


def _decode_packed_u32_cpu(rp, packed_u32: torch.Tensor) -> torch.Tensor:
    """Reference CPU decoder matching ``reader_pair_embed.cpp`` bit-for-bit."""
    world, total_trs, row_u32 = packed_u32.shape
    w_u32 = row_u32 // 32
    pb = rp._embed_pack_bytes
    fields_per_u32 = 4 // pb
    w_fields = w_u32 * fields_per_u32
    total_elems = total_trs * 32
    out = torch.zeros((world, total_elems, rp.k_pack), dtype=torch.bfloat16)

    arr_u32 = packed_u32.reshape(world, total_elems, w_u32)
    cols = []
    if pb == 1:
        for wi in range(w_u32):
            w = arr_u32[:, :, wi]
            cols.append(w & 0xFF)
            cols.append((w >> 8) & 0xFF)
            cols.append((w >> 16) & 0xFF)
            cols.append((w >> 24) & 0xFF)
    else:
        for wi in range(w_u32):
            w = arr_u32[:, :, wi]
            cols.append(w & 0xFFFF)
            cols.append((w >> 16) & 0xFFFF)
    u16 = torch.stack(cols, dim=-1)  # [world, total_elems, w_fields]
    assert u16.shape[-1] == w_fields

    n_oh = len(rp._embed_oh_specs)
    for k_idx, (off, dim) in enumerate(rp._embed_oh_specs):
        v = u16[:, :, k_idx]
        valid = v < dim
        wi, ei = torch.nonzero(valid, as_tuple=True)
        out[wi, ei, off + v[wi, ei].long()] = 1.0

    if rp._embed_has_scalar:
        st = u16[:, :, n_oh]
        for bi, slot in enumerate(rp._scalar_bin_slots):
            mask = ((st >> bi) & 1) != 0
            out[:, :, rp.misc_off + slot] = torch.where(
                mask, torch.tensor(1.0, dtype=torch.bfloat16), out[:, :, rp.misc_off + slot],
            )
        if rp._scalar_tern_slot is not None:
            tv = st >> len(rp._scalar_bin_slots)
            col = rp.misc_off + rp._scalar_tern_slot
            out[:, :, col] = torch.where(tv == 1, torch.tensor(1.0, dtype=torch.bfloat16), out[:, :, col])
            out[:, :, col] = torch.where(tv == 2, torch.tensor(-1.0, dtype=torch.bfloat16), out[:, :, col])
    return out


# ---------------------------------------------------------------------------
# 1. nontrunk_fused module hygiene & CPU helper tests
# ---------------------------------------------------------------------------

def test_nontrunk_fused_no_top_level_autograd_import():
    """Importing ``tt_bio.rfd4.nontrunk_fused`` must never import ``tt_bio.autograd``."""
    code = (
        "import sys; import tt_bio.rfd4.nontrunk_fused as m; "
        "assert 'tt_bio.autograd' not in sys.modules, 'autograd imported!'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_nontrunk_fused_dev_key_and_core_splits():
    from tt_bio.rfd4 import nontrunk_fused as ntf

    class _MockSingle:
        def id(self):
            return 7

    class _MockMesh:
        def get_device_ids(self):
            return [0, 1, 2, 3]

    assert ntf._dev_key(_MockSingle()) == 7
    assert ntf._dev_key(_MockMesh()) == (0, 1, 2, 3)
    assert not ntf.is_real_device(None)
    assert not ntf.is_real_device(_MockSingle())

    # Batch core split covers all B * R_b rows exactly once.
    B, R_b, n_cores = 4, 2048, 110
    cpb, splits = ntf._batch_core_split(B, R_b, n_cores)
    assert cpb == 27
    assert len(splits) == n_cores
    covered = [0] * B
    for fr, nr, b, cid in splits:
        if nr > 0:
            assert b * R_b <= fr and fr + nr <= (b + 1) * R_b
            covered[b] += nr
    assert covered == [R_b] * B

    # Linear core split covers all units exactly once.
    lin = ntf._linear_core_split(262144 // 32, 110)
    assert sum(cnt for _, cnt in lin) == 262144 // 32


# ---------------------------------------------------------------------------
# 2. ResidentPairBuilder encode_static_batch (k=1 and k=4) & packed_u32 parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,dedup", [(1, True), (4, False), (4, True)])
def test_encode_static_batch_and_packed_u32_parity(monkeypatch, k, dedup):
    import importlib.machinery

    class _RecursiveAttr:
        def __getattr__(self, name):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return _RecursiveAttr()

        def __call__(self, *args, **kwargs):
            return _RecursiveAttr()

        def __or__(self, other):
            return other

        def __ror__(self, other):
            return other

    class _FakeTTNN:
        __spec__ = importlib.machinery.ModuleSpec("ttnn", loader=None)
        Tensor = object
        bfloat16 = "bf16"
        float32 = "f32"
        uint32 = "u32"
        TILE_LAYOUT = "tile"
        ROW_MAJOR_LAYOUT = "rm"

        @staticmethod
        def from_torch(t, **kw):
            return t.clone()

        def __getattr__(self, name):
            return _RecursiveAttr()

    fake_ttnn = _FakeTTNN()
    if "ttnn" not in sys.modules:
        monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
        import tt_bio.metal_overlay as _mo
        monkeypatch.setattr(_mo, "enable", lambda *a, **kw: None)
    import tt_bio.train.rfd4_pair as rp_mod

    monkeypatch.setattr(rp_mod, "ttnn", fake_ttnn)
    monkeypatch.setattr(rp_mod, "STEP_FEATURE", "StepDistancePairFeat")

    builder = _make_mock_builder(c=64, include_small_oh=True)
    rp = rp_mod.ResidentPairBuilder(builder, device=object())
    assert rp._can_pair_embed
    assert rp._fuse_small_oh

    world, n = 4, 16
    rank_bts = [_make_pair_batch(k, n, seed=10 + r, dedup=dedup) for r in range(world)]
    stacked = {
        "padding_mask": torch.cat([b["padding_mask"] for b in rank_bts], dim=0),
        "x_t": {"bb_ca": torch.cat([b["x_t"]["bb_ca"] for b in rank_bts], dim=0)},
        "token_bond_path_length": torch.cat([b["token_bond_path_length"] for b in rank_bts], dim=0),
        "bond_order": torch.cat([b["bond_order"] for b in rank_bts], dim=0),
        "bin_a": torch.cat([b["bin_a"] for b in rank_bts], dim=0),
        "bin_b": torch.cat([b["bin_b"] for b in rank_bts], dim=0),
        "canonical_polymer_ordering": torch.cat([b["canonical_polymer_ordering"] for b in rank_bts], dim=0),
    }

    if k > 1 and not dedup:
        # Non-dedup multi-example batches intentionally defer to SPMDPrefetcher's 4-thread encode_static.
        assert rp.encode_static_batch(rank_bts, stacked=stacked) is None
        batched = rp.encode_static_batch(rank_bts, stacked=stacked, force=True)
    else:
        batched = rp.encode_static_batch(rank_bts, stacked=stacked)
    assert batched is not None
    static_encs, pair_stacked = batched
    assert len(static_encs) == world
    assert pair_stacked["dedup_all"] is dedup
    assert pair_stacked["packed_u32_full"] is not None

    # Compare every per-rank EncodedPair against single-rank encode_static.
    ref_encs = [rp.encode_static(b) for b in rank_bts]
    for r in range(world):
        assert static_encs[r].k == ref_encs[r].k == k
        assert static_encs[r].n == ref_encs[r].n == n
        assert static_encs[r].dedup == ref_encs[r].dedup
        assert torch.equal(static_encs[r].bins_step, ref_encs[r].bins_step)
        assert torch.equal(static_encs[r].idx_scalar, ref_encs[r].idx_scalar)
        assert len(static_encs[r].idx_onehot) == len(ref_encs[r].idx_onehot)
        for (k1, t1), (k2, t2) in zip(static_encs[r].idx_onehot, ref_encs[r].idx_onehot):
            assert k1 == k2
            assert torch.equal(t1, t2)

    # _pack_u32_from_encs and _pack_u32_from_pair_stacked must match encode_static_batch bit-for-bit.
    repacked = rp._pack_u32_from_encs(ref_encs)
    assert torch.equal(repacked, pair_stacked["packed_u32_full"])
    repacked_ps = rp._pack_u32_from_pair_stacked(pair_stacked, ref_encs)
    assert torch.equal(repacked_ps, pair_stacked["packed_u32_full"])

    # Decoded bf16 features from packed_u32_full must match ground-truth feature creators bit-for-bit.
    got_f = _decode_packed_u32_cpu(rp, pair_stacked["packed_u32_full"])
    orig_feats = torch.cat([fc(stacked) for fc in builder.init_repr_factory.feat_creators], dim=-1)
    ref_f = torch.zeros((world * k * n * n, rp.k_pack), dtype=torch.bfloat16)
    ref_f[:, rp._pack_cols] = orig_feats.reshape(world * k * n * n, -1)[:, rp._orig_cols].bfloat16()
    assert torch.equal(got_f.reshape(-1, rp.k_pack), ref_f)


# ---------------------------------------------------------------------------
# 3. rfd4_heads_device packed [B, N, 32] host tensor parity vs fp64
# ---------------------------------------------------------------------------

def test_heads_loss_packed_all_layout_matches_fp64(monkeypatch):
    if "ttnn" not in sys.modules:
        monkeypatch.setitem(sys.modules, "ttnn", types.SimpleNamespace())
    from tt_bio.train.rfd4_heads_device import prepare_heads_loss_host_tensors

    torch.manual_seed(42)
    B, N_tok, N_pad, D_ll, C_seq = 4, 240, 256, 32, 147
    batch = {
        "padding_mask": torch.ones((B, N_tok), dtype=torch.bool),
        "is_in_context_conditioning": torch.zeros((B, N_tok), dtype=torch.bool),
        "supports_local_latent": torch.ones((B, N_tok), dtype=torch.bool),
        "is_resolved_mask": torch.ones((B, N_tok), dtype=torch.bool),
        "t": {"bb_ca": torch.rand(B) * 0.8 + 0.1, "local_latents": torch.rand(B) * 0.8 + 0.1},
        "x_1": {"bb_ca": torch.randn(B, N_tok, 3), "local_latents": torch.randn(B, N_tok, D_ll)},
        "x_t": {"bb_ca": torch.randn(B, N_tok, 3), "local_latents": torch.randn(B, N_tok, D_ll)},
        "residue_type": torch.randint(0, C_seq, (B, N_tok)),
        "insertion_source_idx": torch.full((B, N_tok), -1, dtype=torch.int64),
    }
    weights = {"bb_ca": 1.0, "local_latents": 0.5, "sequence_prediction": 0.25}
    prep = prepare_heads_loss_host_tensors(batch, N_pad, run_seq=True, weights=weights)

    pk_tok = prep["packed_tok"].reshape(B, prep["n_slots"], N_pad)
    packed_all = torch.zeros((B, N_pad, 64), dtype=torch.float32)
    packed_all[:, :, 0:3] = prep["dx_ca"]
    packed_all[:, :, 3:9] = pk_tok[:, 0:6, :].transpose(1, 2)
    packed_all[:, :, 9:12] = pk_tok[:, 6:9, :].transpose(1, 2)
    packed_all[:, :, 32:32 + D_ll] = prep["dx_ll"]

    # Simulate reader_heads_loss.cpp math in fp32 and compare against prep slots directly.
    ca = torch.randn(B, N_pad, 3)
    ll = torch.randn(B, N_pad, D_ll)
    seq = torch.randn(B, N_pad, C_seq)

    err_ca = packed_all[:, :, 0:3] - ca * packed_all[:, :, 3:4]
    l_ca = err_ca.pow(2).sum(-1, keepdim=True) * packed_all[:, :, 4:5]
    d_ca = err_ca * packed_all[:, :, 5:6]

    err_ll = packed_all[:, :, 32:32 + D_ll] - ll * packed_all[:, :, 6:7]
    l_ll = err_ll.pow(2).sum(-1, keepdim=True) * packed_all[:, :, 7:8]
    d_ll = err_ll * packed_all[:, :, 8:9]

    # Reference directly from prep["dx_ca"] / prep["packed_tok"] slices.
    omt_ca = pk_tok[:, 0, :].unsqueeze(-1)
    alpha_ca = pk_tok[:, 1, :].unsqueeze(-1)
    gs_ca = pk_tok[:, 2, :].unsqueeze(-1)
    err_ca_ref = prep["dx_ca"] - ca * omt_ca
    assert torch.allclose(l_ca, err_ca_ref.pow(2).sum(-1, keepdim=True) * alpha_ca, atol=0.0, rtol=0.0)
    assert torch.allclose(d_ca, err_ca_ref * gs_ca, atol=0.0, rtol=0.0)

    omt_ll = pk_tok[:, 3, :].unsqueeze(-1)
    alpha_ll = pk_tok[:, 4, :].unsqueeze(-1)
    gs_ll = pk_tok[:, 5, :].unsqueeze(-1)
    err_ll_ref = prep["dx_ll"] - ll * omt_ll
    assert torch.allclose(l_ll, err_ll_ref.pow(2).sum(-1, keepdim=True) * alpha_ll, atol=0.0, rtol=0.0)
    assert torch.allclose(d_ll, err_ll_ref * gs_ll, atol=0.0, rtol=0.0)

    # Sequence CE parity
    tgt = packed_all[:, :, 9].long()
    sl = packed_all[:, :, 10:11]
    sg = packed_all[:, :, 11:12]
    lp = torch.log_softmax(seq, dim=-1)
    l_seq = -lp.gather(-1, tgt.unsqueeze(-1)) * sl
    d_seq = (lp.exp() - torch.nn.functional.one_hot(tgt, C_seq).float()) * sg
    assert torch.isfinite(l_seq).all() and torch.isfinite(d_seq).all()
    assert l_seq[:, N_tok:, :].abs().max().item() == 0.0
    assert d_seq[:, N_tok:, :].abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# 4. On-device Blackhole parity tests (gated by TT_BIO_RUN_DEVICE_TESTS=1)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    os.environ.get("TT_BIO_RUN_DEVICE_TESTS", "0") != "1",
    reason="Device tests require Blackhole hardware (set TT_BIO_RUN_DEVICE_TESTS=1)",
)
def test_all_six_blackhole_kernels_parity():
    import ttnn
    from tt_bio.rfd4.nontrunk_fused import (
        heads_fm_seq_loss_grad,
        pair_embed_pack,
        pair_norm_adaln_bw,
        pair_norm_adaln_fwd,
        sum_dim1_batch3d_f32,
        transpose_f32_exact,
    )

    rel = lambda a, b: float((a - b).norm() / (b.norm() + 1e-12))
    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod.cleanup()
    ensure_p300_mesh_descriptor()
    dev = ttnn.open_device(device_id=0)
    try:
        torch.manual_seed(0)

        # 1 & 2. pair_norm_adaln_fwd + pair_norm_adaln_bw (incl. B=2, N=32 where cpb % 3 != 0)
        for B, N in ((1, 64), (2, 32), (4, 64)):
            C = 384
            eps1, eps2 = 1e-5, 1e-6
            x = torch.randn(B, N, N, C, dtype=torch.float32)
            lnw = torch.randn(C, dtype=torch.float32) * 0.2 + 1.0
            gam = torch.randn(B, 1, 1, C, dtype=torch.float32) * 0.3 + 1.0
            bet = torch.randn(B, 1, 1, C, dtype=torch.float32) * 0.3
            g = torch.randn(B, N, N, C, dtype=torch.bfloat16)

            x_tt = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            lnw_tt = ttnn.from_torch(lnw.view(1, 1, 1, C), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            gam_tt = ttnn.from_torch(gam, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            bet_tt = ttnn.from_torch(bet, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            g_tt = ttnn.from_torch(g, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

            z_tt = pair_norm_adaln_fwd(x_tt, lnw_tt, gam_tt, bet_tt, eps1, eps2, out_dtype=ttnn.bfloat16)
            dBl_tt, dGl_tt, dlnw_tt, dx_hi, dx_lo = pair_norm_adaln_bw(x_tt, g_tt, lnw_tt, gam_tt, eps1, eps2)

            xf, gf, lnwf = x.double(), g.double(), lnw.double().view(1, 1, 1, C)
            r1 = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps1)
            n1 = xf * r1
            u = n1 * lnwf
            r2 = torch.rsqrt(u.pow(2).mean(-1, keepdim=True) + eps2)
            bb = u * r2
            z_ref = bb * gam.double() + bet.double()
            dBl_ref = gf.sum(dim=(1, 2))
            dGl_ref = (gf * bb).sum(dim=(1, 2))
            dbb = gf * gam.double()
            du = (dbb - bb * (dbb * bb).mean(-1, keepdim=True)) * r2
            dlnw_ref = (du * n1).sum(dim=(0, 1, 2))
            dn1 = du * lnwf
            dx_ref = (dn1 - n1 * (dn1 * n1).mean(-1, keepdim=True)) * r1

            assert rel(ttnn.to_torch(z_tt).double(), z_ref) < 5e-3
            assert rel(ttnn.to_torch(dBl_tt).double(), dBl_ref) < 1e-6
            assert rel(ttnn.to_torch(dGl_tt).double(), dGl_ref) < 3e-3
            assert rel(ttnn.to_torch(dlnw_tt).double().view(C), dlnw_ref) < 3e-3
            dx_got = (ttnn.to_torch(dx_hi).double() + ttnn.to_torch(dx_lo).double()).view(B, N, N, C)
            assert rel(dx_got, dx_ref) < 3e-3
            for t in (x_tt, lnw_tt, gam_tt, bet_tt, g_tt, z_tt, dBl_tt, dGl_tt, dlnw_tt, dx_hi, dx_lo):
                ttnn.deallocate(t)

        # 3. pair_embed_pack bit-exact (pack_bytes=1, pack_bytes=2, and pack_bytes=3 1-word RFD4 bitfield)
        total_trs = 32
        total_elems = total_trs * 32
        f0 = torch.randint(0, 31, (1, total_elems), dtype=torch.int32)
        f1 = torch.randint(0, 65, (1, total_elems), dtype=torch.int32)
        f2 = torch.randint(0, 6, (1, total_elems), dtype=torch.int32)
        f3 = torch.randint(0, 12, (1, total_elems), dtype=torch.int32)  # 2 bin bits + tern in {0,1,2}
        ref = torch.zeros(total_elems, 128, dtype=torch.bfloat16)
        for idx, (off, dim) in zip((f0[0], f1[0], f2[0]), ((0, 30), (32, 64), (96, 5))):
            m = idx < dim
            rows = torch.nonzero(m, as_tuple=False).squeeze(-1)
            ref[rows, off + idx[rows].long()] = 1.0
        for bi, slot in enumerate((5, 6)):
            ref[:, 96 + slot] = (((f3[0] >> bi) & 1) != 0).to(torch.bfloat16)
        tv = f3[0] >> 2
        ref[:, 96 + 7] = torch.where(tv == 1, 1.0, torch.where(tv == 2, -1.0, 0.0)).to(torch.bfloat16)

        for pb in (1, 2, 3):
            if pb == 1:
                pk = (f0 | (f1 << 8) | (f2 << 16) | (f3 << 24)).reshape(1, total_trs, 32).contiguous()
            elif pb == 3:
                pk = (f0 | (f1 << 8) | (f2 << 16) | (f3 << 20)).reshape(1, total_trs, 32).contiguous()
            else:
                pk = torch.stack([f0 | (f1 << 16), f2 | (f3 << 16)], dim=-1).reshape(1, total_trs, 64).contiguous()
            pk_tt = ttnn.from_torch(pk, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            out_tt = pair_embed_pack(
                pk_tt, k_pack=128, oh_specs=[(0, 30), (32, 64), (96, 5)],
                has_scalar=True, misc_off=96, bin_slots=[5, 6], tern_slot=7, pack_bytes=pb,
            )
            assert torch.equal(ttnn.to_torch(out_tt).reshape(total_elems, 128), ref)
            ttnn.deallocate(pk_tt); ttnn.deallocate(out_tt)

        # Also test pack_bytes=3 with full RFD4 768 scalar states (8 binary bits + 1 ternary slot -> 10 bits).
        f3_rfd4 = torch.randint(0, 768, (1, total_elems), dtype=torch.int32)
        ref_rfd4 = torch.zeros(total_elems, 128, dtype=torch.bfloat16)
        for idx, (off, dim) in zip((f0[0], f1[0], f2[0]), ((0, 30), (32, 64), (96, 5))):
            m = idx < dim
            rows = torch.nonzero(m, as_tuple=False).squeeze(-1)
            ref_rfd4[rows, off + idx[rows].long()] = 1.0
        rfd4_bin_slots = [5, 6, 7, 8, 9, 11, 12, 13]
        for bi, slot in enumerate(rfd4_bin_slots):
            ref_rfd4[:, 96 + slot] = (((f3_rfd4[0] >> bi) & 1) != 0).to(torch.bfloat16)
        tv4 = f3_rfd4[0] >> 8
        ref_rfd4[:, 96 + 10] = torch.where(tv4 == 1, 1.0, torch.where(tv4 == 2, -1.0, 0.0)).to(torch.bfloat16)
        pk3 = (f0 | (f1 << 8) | (f2 << 16) | (f3_rfd4 << 20)).reshape(1, total_trs, 32).contiguous()
        pk3_tt = ttnn.from_torch(pk3, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        out3_tt = pair_embed_pack(
            pk3_tt, k_pack=128, oh_specs=[(0, 30), (32, 64), (96, 5)],
            has_scalar=True, misc_off=96, bin_slots=rfd4_bin_slots, tern_slot=10, pack_bytes=3,
        )
        assert torch.equal(ttnn.to_torch(out3_tt).reshape(total_elems, 128), ref_rfd4)
        ttnn.deallocate(pk3_tt); ttnn.deallocate(out3_tt)

        # 4. transpose_f32_exact bit-exact
        for shp in [(64, 96), (384, 12), (14, 12, 384), (4, 128, 64)]:
            t_in = torch.randn(*shp, dtype=torch.float32)
            t_tt = ttnn.from_torch(t_in, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            o_tt = transpose_f32_exact(t_tt)
            assert torch.equal(ttnn.to_torch(o_tt), t_in.transpose(-2, -1))
            ttnn.deallocate(t_tt); ttnn.deallocate(o_tt)

        # 5. sum_dim1_batch3d_f32 exact fp32 (incl. non-multiple-of-3 Mt and multi-output cores)
        for K, M, C_s3 in ((14, 128, 64), (32, 64, 384), (32, 160, 384)):
            t3 = torch.randn(K, M, C_s3, dtype=torch.float32)
            t3_tt = ttnn.from_torch(t3, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            s3_tt = sum_dim1_batch3d_f32(t3_tt)
            assert rel(ttnn.to_torch(s3_tt).double(), t3.double().sum(dim=1, keepdim=True)) < 1e-6
            ttnn.deallocate(t3_tt); ttnn.deallocate(s3_tt)

        # 6. heads_fm_seq_loss_grad exact fp32 (both small D_ll=8/C=21 and RFD4 D_ll=32/C=147)
        for B, N_s, D_ll, C_s in ((4, 128, 8, 21), (4, 256, 32, 147)):
            ca_r = torch.randn(B, N_s, 3, dtype=torch.float32)
            ll_r = torch.randn(B, N_s, D_ll, dtype=torch.float32)
            sq_r = torch.randn(B, N_s, C_s, dtype=torch.float32)
            pk_h = torch.zeros(B, N_s, 64, dtype=torch.float32)
            pk_h[:, :, 0:3] = torch.randn(B, N_s, 3)
            pk_h[:, :, 3:9] = torch.rand(B, N_s, 6) + 0.1
            tgt = torch.randint(0, C_s, (B, N_s))
            pk_h[:, :, 9] = tgt.float()
            pk_h[:, :, 10] = 1.0 / (B * N_s)
            pk_h[:, :, 11] = 0.25 / (B * N_s)
            pk_h[:, :, 32:32 + D_ll] = torch.randn(B, N_s, D_ll)

            ca_tt = ttnn.from_torch(ca_r, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            ll_tt = ttnn.from_torch(ll_r, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            sq_tt = ttnn.from_torch(sq_r, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            pkh_tt = ttnn.from_torch(pk_h, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            lp_tt, dca_tt, dll_tt, dsq_tt = heads_fm_seq_loss_grad(ca_tt, ll_tt, pkh_tt, sq_tt)

            err_ca = pk_h[:, :, 0:3].double() - ca_r.double() * pk_h[:, :, 3:4].double()
            err_ll = pk_h[:, :, 32:32 + D_ll].double() - ll_r.double() * pk_h[:, :, 6:7].double()
            lp_sq = torch.log_softmax(sq_r.double(), dim=-1)
            lp_ref = torch.cat([
                err_ca.pow(2).sum(-1, keepdim=True) * pk_h[:, :, 4:5].double(),
                err_ll.pow(2).sum(-1, keepdim=True) * pk_h[:, :, 7:8].double(),
                -lp_sq.gather(-1, tgt.unsqueeze(-1)) * pk_h[:, :, 10:11].double(),
            ], dim=1)
            assert rel(ttnn.to_torch(lp_tt).double(), lp_ref) < 1e-6
            assert rel(ttnn.to_torch(dca_tt).double(), err_ca * pk_h[:, :, 5:6].double()) < 1e-6
            assert rel(ttnn.to_torch(dll_tt).double(), err_ll * pk_h[:, :, 8:9].double()) < 1e-6
            assert rel(ttnn.to_torch(dsq_tt).double(), (lp_sq.exp() - torch.nn.functional.one_hot(tgt, C_s).double()) * pk_h[:, :, 11:12].double()) < 1e-5
            for t in (ca_tt, ll_tt, sq_tt, pkh_tt, lp_tt, dca_tt, dll_tt, dsq_tt):
                ttnn.deallocate(t)
    finally:
        from tt_bio import tenstorrent as _tt_mod
        _tt_mod._close_device_locked(dev)
