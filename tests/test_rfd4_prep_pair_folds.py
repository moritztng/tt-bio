"""Unit and device parity tests for Wave 11d prep/pair/folds pure-precision optimizations.

CPU tests run with zero Tenstorrent hardware (and without ``ttnn`` installed) so they execute
cleanly on CPU-only hosts. Device tests automatically run on a real Blackhole device when
``ttnn`` is importable and ``/dev/tenstorrent`` is present.
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

import numpy as np
import pytest
import torch


def _has_real_ttnn() -> bool:
    if not os.path.exists("/dev/tenstorrent"):
        return False
    try:
        import ttnn  # noqa: F401
        return True
    except Exception:
        return False


HAS_REAL_TTNN = _has_real_ttnn()


# ---------------------------------------------------------------------------
# 1. CPU tests (run anywhere, even without ttnn installed)
# ---------------------------------------------------------------------------


def _make_synthetic_heads_batch(n_ex: int = 3, n_tok: int = 40, *, with_ins: bool = True) -> dict:
    g = torch.Generator().manual_seed(42)
    pad = torch.ones((n_ex, n_tok), dtype=torch.bool)
    pad[0, -4:] = False
    in_ctx = torch.zeros((n_ex, n_tok), dtype=torch.bool)
    in_ctx[1, :5] = True
    sup_ll = torch.ones((n_ex, n_tok), dtype=torch.bool)
    sup_ll[2, 10:15] = False
    res = torch.ones((n_ex, n_tok), dtype=torch.bool)
    res[0, 3:6] = False
    ins_idx = torch.full((n_ex, n_tok), -1, dtype=torch.int64)
    if with_ins:
        ins_idx[0, 2] = 7
        ins_idx[0, 8] = 12
        ins_idx[2, 5] = 0
    return {
        "padding_mask": pad,
        "is_in_context_conditioning": in_ctx,
        "supports_local_latent": sup_ll,
        "is_resolved_mask": res,
        "loss_weight": torch.rand((n_ex, n_tok), generator=g, dtype=torch.float32) + 0.5,
        "x_1": {
            "bb_ca": torch.randn((n_ex, n_tok, 3), generator=g, dtype=torch.float32),
            "local_latents": torch.randn((n_ex, n_tok, 32), generator=g, dtype=torch.float32),
        },
        "x_t": {
            "bb_ca": torch.randn((n_ex, n_tok, 3), generator=g, dtype=torch.float32),
            "local_latents": torch.randn((n_ex, n_tok, 32), generator=g, dtype=torch.float32),
        },
        "t": {
            "bb_ca": torch.rand((n_ex,), generator=g, dtype=torch.float32) * 0.9,
            "local_latents": torch.rand((n_ex,), generator=g, dtype=torch.float32) * 0.9,
        },
        "residue_type": torch.randint(0, 147, (n_ex, n_tok), generator=g, dtype=torch.int64),
        "insertion_source_idx": ins_idx,
    }


def _import_heads_device_cpu():
    """Import ``rfd4_heads_device`` on CPU even when ``ttnn`` is not installed."""
    if "ttnn" in sys.modules:
        from tt_bio.train import rfd4_heads_device
        return rfd4_heads_device
    try:
        import ttnn  # noqa: F401
        from tt_bio.train import rfd4_heads_device
        return rfd4_heads_device
    except ModuleNotFoundError:
        stub = types.ModuleType("ttnn")
        stub.bfloat16 = "bfloat16"
        stub.float32 = "float32"
        stub.TILE_LAYOUT = "TILE"
        with mock.patch.dict(sys.modules, {"ttnn": stub}):
            from tt_bio.train import rfd4_heads_device
            return rfd4_heads_device


@pytest.mark.parametrize("run_seq", [True, False])
@pytest.mark.parametrize("with_ins", [True, False])
@pytest.mark.parametrize("n_tok,n_pad", [(32, 32), (40, 64)])
def test_heads_fused_pack_bit_exact_cpu(run_seq: bool, with_ins: bool, n_tok: int, n_pad: int):
    """``prepare_heads_loss_host_tensors(fused_pack=True)`` matches the legacy slots packing bit-for-bit."""
    hd = _import_heads_device_cpu()
    batch = _make_synthetic_heads_batch(n_ex=3, n_tok=n_tok, with_ins=with_ins)
    weights = {
        "bb_ca": 1.5,
        "local_latents": 0.75,
        "sequence_prediction": 2.0,
        "insertion_prediction": 0.5,
    }

    legacy = hd.prepare_heads_loss_host_tensors(
        batch, n_pad, run_seq=run_seq, weights=weights, fused_pack=False,
    )
    fused = hd.prepare_heads_loss_host_tensors(
        batch, n_pad, run_seq=run_seq, weights=weights, fused_pack=True, d_ca=3, d_ll=32,
    )

    # Reconstruct expected packed_all from legacy output using exact pre-optimization layout.
    n_ex = int(legacy["dx_ca"].shape[0])
    pk_tok = legacy["packed_tok"].reshape(n_ex, legacy["n_slots"], n_pad)
    expected = torch.zeros((n_ex, n_pad, 64), dtype=torch.float32)
    expected[:, :, 0:3] = legacy["dx_ca"]
    expected[:, :, 3:9] = pk_tok[:, 0:6, :].transpose(1, 2)
    next_slot = 6
    if run_seq:
        expected[:, :, 9:12] = pk_tok[:, 6:9, :].transpose(1, 2)
        next_slot = 9
    expected[:, :, 32:64] = legacy["dx_ll"]

    assert torch.equal(fused["packed_all"], expected)
    assert fused["had_ins"] == legacy["had_ins"]
    if with_ins:
        expected_ins = legacy["packed_tok"][:, next_slot * n_pad:(next_slot + 3) * n_pad, :].contiguous()
        assert torch.equal(fused["ins_packed"], expected_ins)
        assert torch.equal(fused["ins_key_ok"], legacy["ins_key_ok"])
    else:
        assert fused["ins_packed"] is None
        assert fused["ins_key_ok"] is None


def test_bridge_up_existing_cpu():
    """``Bridge.up_existing`` registers a pre-uploaded tensor without calling ``ttnn.from_torch``."""
    from tt_bio.train.bridge import Bridge

    class _FakeTensor:
        def __init__(self, v, requires_grad=False):
            self.value = v
            self.requires_grad = requires_grad
            self.grad = None

    fake_ttnn = types.SimpleNamespace(
        bfloat16="bf16",
        float32="f32",
        TILE_LAYOUT="TILE",
        from_torch=mock.MagicMock(side_effect=AssertionError("from_torch must not be called")),
    )
    fake_ag = types.SimpleNamespace(Tensor=_FakeTensor)

    with mock.patch.dict(sys.modules, {"ttnn": fake_ttnn, "tt_bio.autograd": fake_ag}):
        br = Bridge(device="fake_dev", dtype="f32")
        h_req = torch.randn(4, 8, requires_grad=True)
        h_no = torch.randn(4, 8, requires_grad=False)
        dev_a = object()
        dev_b = object()

        leaf_a = br.up_existing(h_req, dev_a)
        leaf_b = br.up_existing(h_no, dev_b)

        assert leaf_a.value is dev_a
        assert leaf_a.requires_grad is True
        assert leaf_b.value is dev_b
        assert leaf_b.requires_grad is False
        assert len(br.ups) == 1
        assert br.ups[0] == (h_req, leaf_a)
        fake_ttnn.from_torch.assert_not_called()


def test_pack_u32_from_encs_fast_path_bit_exact_cpu():
    """Pre-packed ``EncodedPair.packed_u32`` matches legacy ``_pack_u32_from_encs`` bit-for-bit."""
    stub_ttnn = types.ModuleType("ttnn")
    stub_ttnn.bfloat16 = "bf16"
    stub_ttnn.float32 = "f32"
    stub_ttnn.TILE_LAYOUT = "TILE"
    stub_ttnn.ROW_MAJOR_LAYOUT = "RM"
    stub_ttnn.uint32 = "u32"

    # Import ResidentPairBuilder._pack_u32_from_encs / _pack_u32_fields cleanly even without ttnn.
    if "ttnn" in sys.modules:
        from tt_bio.train.rfd4_pair import EncodedPair, ResidentPairBuilder
    else:
        try:
            import ttnn  # noqa: F401
            from tt_bio.train.rfd4_pair import EncodedPair, ResidentPairBuilder
        except ModuleNotFoundError:
            stub_ag = types.ModuleType("tt_bio.autograd")
            stub_pair = types.ModuleType("tt_bio.rfd4.pair")
            stub_pair.STEP_FEATURE = "step"
            stub_pair.PairInputs = object
            stub_pair.PairOnCard = object
            stub_pair.split_bf16 = lambda x: (x, x)
            with mock.patch.dict(
                sys.modules,
                {"ttnn": stub_ttnn, "tt_bio.autograd": stub_ag, "tt_bio.rfd4.pair": stub_pair},
            ):
                from tt_bio.train.rfd4_pair import EncodedPair, ResidentPairBuilder

    g = torch.Generator().manual_seed(123)
    for world in (1, 4):
        for dedup in (True, False):
            k, n = 4, 16
            nn2 = n * n
            b_c = 1 if dedup else k
            rpb = object.__new__(ResidentPairBuilder)
            rpb.misc_w = 16
            rpb._fuse_small_oh = True
            rpb._n_scalar_states = 48
            rpb.small_oh = [(None, [0, 1, 2, 3, 4], 0)]  # rad = 6
            rpb._embed_has_scalar = True
            rpb._embed_pack_bytes = 3
            rpb._embed_w_u32 = 1

            encs_legacy = []
            encs_fast = []
            for _r in range(world):
                bins = torch.randint(0, 64, (k, nn2), generator=g, dtype=torch.int32)
                large = torch.randint(0, 32, (b_c, nn2), generator=g, dtype=torch.int32)
                small = torch.randint(0, 6, (b_c, nn2), generator=g, dtype=torch.int32)
                raw_sc = torch.randint(0, 48, (b_c, nn2), generator=g, dtype=torch.int32)
                fused_sc = raw_sc + small * 48

                c_acc = (
                    large.bitwise_left_shift(8)
                    .bitwise_or(small.bitwise_left_shift(16))
                    .bitwise_or(raw_sc.bitwise_left_shift(20))
                )
                pk = bins.bitwise_or(c_acc).reshape((k * nn2) // 32, 32).contiguous()

                encs_legacy.append(EncodedPair(
                    k=k, n=n, bins_step=bins, idx_onehot=[("large", large)],
                    idx_scalar=fused_sc, dedup=dedup, gamma=None, beta=None, packed_u32=None,
                ))
                encs_fast.append(EncodedPair(
                    k=k, n=n, bins_step=bins, idx_onehot=[("large", large)],
                    idx_scalar=fused_sc, dedup=dedup, gamma=None, beta=None, packed_u32=pk,
                ))

            out_legacy = rpb._pack_u32_from_encs(encs_legacy)
            out_fast = rpb._pack_u32_from_encs(encs_fast)
            assert torch.equal(out_fast, out_legacy)


# ---------------------------------------------------------------------------
# 2. On-device Blackhole parity & DRAM-leak tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_REAL_TTNN, reason="requires Blackhole device + ttnn")
def test_device_folds_ops_parity_and_no_leak():
    """Verify exact fp32 parity for _sum_dim0_exact_f32 and _dev_batch_transpose_2d on Blackhole."""
    import ttnn
    from tt_bio.train.folds import _dev_batch_transpose_2d, _sum_dim0_exact_f32

    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        torch.manual_seed(7)
        # 1. _sum_dim0_exact_f32 for k=32 (NTF C++ kernel), k=12 (2-part bf16 HiFi4), k=64, k=1
        for k, m in ((32, 768), (32, 384), (12, 384), (64, 256), (1, 384)):
            x_h = torch.randn(k, m, dtype=torch.float32)
            x_d = ttnn.from_torch(x_h, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            s_d = _sum_dim0_exact_f32(x_d)
            s_h = ttnn.to_torch(s_d).float()
            ttnn.deallocate(x_d)
            ttnn.deallocate(s_d)
            ref = x_h.double().sum(dim=0, keepdim=True).float()
            max_err = float((s_h - ref).abs().max())
            assert max_err < 1e-4, f"k={k} m={m} max_err={max_err}"

        # 2. _dev_batch_transpose_2d(in_bf16_out_f32=True) bit-exact vs transpose(fp32(x))
        xs_h = [torch.randn(256, 768, dtype=torch.bfloat16) for _ in range(4)]
        xs_d = [ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) for x in xs_h]
        outs_d = _dev_batch_transpose_2d(xs_d, pow2=True, in_bf16_out_f32=True)
        for x_h, out_d in zip(xs_h, outs_d):
            got = ttnn.to_torch(out_d).float()
            expected = x_h.float().T.contiguous()
            assert torch.equal(got, expected)
            ttnn.deallocate(out_d)
        for x_d in xs_d:
            ttnn.deallocate(x_d)
    finally:
        ttnn.close_mesh_device(dev)


@pytest.mark.skipif(not HAS_REAL_TTNN, reason="requires Blackhole device + ttnn")
def test_device_pair_mm_and_dw_parity():
    """Verify fused minimal_matmul _mm_f_wt and gridded split-K _dw_pack_matmul match fp64 reference."""
    import ttnn
    from tt_bio import autograd as ag
    from tt_bio.train.device_optim import _core_grid, _mm_cg, _split2_bf16
    from tt_bio.train.rfd4_pair import ResidentPairBuilder

    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        torch.manual_seed(11)
        m, k_pack, c = 65536, 128, 384  # mbs=1, n=256
        F_h = torch.randint(-1, 2, (m, k_pack), dtype=torch.bfloat16)
        W_h = torch.randn(c, k_pack, dtype=torch.float32) * 0.05
        w_hi = W_h.to(torch.bfloat16)
        w_lo = (W_h - w_hi.float()).to(torch.bfloat16)

        rpb = object.__new__(ResidentPairBuilder)
        rpb.device = dev
        rpb.c = c
        rpb.k_pack = k_pack
        rpb._w_cat_t_cache = {}

        F_d = ttnn.from_torch(F_h.reshape(1, m, k_pack), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        wh_d = ttnn.from_torch(w_hi, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        wl_d = ttnn.from_torch(w_lo, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        cfg = ag.precise_config()

        out_d = rpb._mm_f_wt(F_d, (wh_d, wl_d), cfg)
        out_h = ttnn.to_torch(out_d).float().reshape(m, c)
        ref_h = (F_h.double() @ (w_hi.double() + w_lo.double()).T).float()
        cos_mm = float(
            torch.dot(out_h.double().ravel(), ref_h.double().ravel())
            / (out_h.double().norm() * ref_h.double().norm() + 1e-30)
        )
        assert cos_mm > 0.99999, f"_mm_f_wt cos={cos_mm}"
        ttnn.deallocate(out_d)
        ttnn.deallocate(wh_d)
        ttnn.deallocate(wl_d)

        # _dw_pack_matmul
        dx_h = torch.randn(m, c, dtype=torch.float32) * 0.01
        dx_d = ttnn.from_torch(dx_h, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        dx_hi, dx_lo = _split2_bf16(dx_d)
        ttnn.deallocate(dx_d)
        cg_kw = _mm_cg(_core_grid(dev))
        dw_d = rpb._dw_pack_matmul(dx_hi, dx_lo, F_d, m, cfg, cg_kw)
        dw_h = ttnn.to_torch(dw_d).float()
        ttnn.deallocate(dw_d)
        ref_dw = (dx_h.double().T @ F_h.double()).float()
        cos_dw = float(
            torch.dot(dw_h.double().ravel(), ref_dw.double().ravel())
            / (dw_h.double().norm() * ref_dw.double().norm() + 1e-30)
        )
        assert cos_dw > 0.99999, f"_dw_pack_matmul cos={cos_dw}"
    finally:
        ttnn.close_mesh_device(dev)
