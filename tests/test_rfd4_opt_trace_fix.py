"""Regression & unit tests for rlt1p-opt-trace-fix (_try_traced_opt_body, opt_s speedups)."""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tt_bio.rfd4 import opt_fused


class _FakeTensor:
    """Minimal torch-backed fake ttnn.Tensor for CPU contract tests."""

    _next_addr = 1000

    def __init__(self, data: torch.Tensor, *, dtype=None, layout="TILE", device="dev"):
        self.data = data.clone()
        self.dtype = dtype or ("f32" if data.dtype == torch.float32 else "bf16")
        self.layout = layout
        self._device = device
        self._allocated = True
        self._addr = _FakeTensor._next_addr
        _FakeTensor._next_addr += 4096

    @property
    def shape(self):
        return tuple(self.data.shape)

    @property
    def padded_shape(self):
        return self.shape

    def device(self):
        return self._device

    def is_allocated(self):
        return self._allocated

    def buffer_address(self):
        return self._addr

    def memory_config(self):
        return "INTERLEAVED"


def _make_fake_ttnn():
    mod = types.ModuleType("ttnn")
    mod.Tensor = _FakeTensor
    mod.float32 = "f32"
    mod.bfloat16 = "bf16"
    mod.TILE_LAYOUT = "TILE"
    mod.TensorMemoryLayout = SimpleNamespace(INTERLEAVED="INTERLEAVED")
    mod.Topology = SimpleNamespace(Ring="Ring", Linear="Linear")
    mod.MathFidelity = SimpleNamespace(HiFi4="HiFi4", HiFi2="HiFi2", LoFi="LoFi")

    def _td(x):
        return x.data if isinstance(x, _FakeTensor) else x

    def _out(val, out_t=None, dtype=None, device="dev"):
        if dtype == "bf16":
            val = val.to(torch.bfloat16)
        elif dtype == "f32":
            val = val.to(torch.float32)
        if out_t is not None:
            out_t.data.copy_(val)
            return out_t
        return _FakeTensor(val, dtype=dtype or ("bf16" if val.dtype == torch.bfloat16 else "f32"), device=device)

    mod.from_torch = lambda t, dtype=None, layout="TILE", device="dev", **kw: _FakeTensor(
        t.to(torch.bfloat16 if dtype == "bf16" else torch.float32),
        dtype=dtype or "f32",
        layout=layout,
        device=device,
    )
    mod.to_torch = lambda x: x.data.clone()
    mod.clone = lambda x: _FakeTensor(x.data.clone(), dtype=x.dtype, layout=x.layout, device=x._device)
    mod.copy = lambda src, dst: (dst.data.copy_(src.data), dst)[1]
    mod.deallocate = lambda x: setattr(x, "_allocated", False)
    mod.reshape = lambda x, shp: _FakeTensor(x.data.reshape(shp), dtype=x.dtype, layout=x.layout, device=x._device)
    mod.zeros = lambda shp, dtype="f32", layout="TILE", device="dev": _FakeTensor(
        torch.zeros(shp, dtype=torch.bfloat16 if dtype == "bf16" else torch.float32),
        dtype=dtype, layout=layout, device=device,
    )
    mod.concat = lambda ts, dim=0: _FakeTensor(
        torch.cat([t.data for t in ts], dim=dim), dtype=ts[0].dtype, device=ts[0]._device,
    )
    mod.slice = lambda x, beg, fin, output_tensor=None: _out(
        x.data[tuple(slice(b, f) for b, f in zip(beg, fin))], out_t=output_tensor, dtype=x.dtype, device=x._device,
    )
    mod.multiply = lambda a, b, output_tensor=None, dtype=None: _out(
        _td(a) * _td(b), out_t=output_tensor, dtype=dtype or getattr(a, "dtype", "f32"),
    )
    mod.add = lambda a, b, output_tensor=None, dtype=None: _out(
        _td(a) + _td(b), out_t=output_tensor, dtype=dtype or getattr(a, "dtype", "f32"),
    )
    mod.subtract = lambda a, b, output_tensor=None, dtype=None: _out(
        _td(a) - _td(b), out_t=output_tensor, dtype=dtype or getattr(a, "dtype", "f32"),
    )
    mod.addalpha = lambda a, b, alpha, output_tensor=None: _out(
        _td(a) + float(alpha) * _td(b), out_t=output_tensor, dtype=getattr(a, "dtype", "f32"),
    )
    mod.divide = lambda a, b, output_tensor=None: _out(
        _td(a) / _td(b), out_t=output_tensor, dtype=getattr(a, "dtype", "f32"),
    )
    mod.square = lambda a: _out(_td(a) ** 2, dtype=a.dtype, device=a._device)
    mod.sqrt = lambda a: _out(torch.sqrt(_td(a)), dtype=a.dtype, device=a._device)
    mod.clamp = lambda a, min=None, max=None: _out(torch.clamp(_td(a), min=min, max=max), dtype=a.dtype, device=a._device)
    mod.reciprocal = lambda a: _out(1.0 / _td(a), dtype=a.dtype, device=a._device)
    mod.typecast = lambda a, dt: _out(_td(a), dtype=dt, device=a._device)
    mod.sum = lambda a, dim=None, keepdim=False: _out(torch.sum(_td(a), dim=dim, keepdim=keepdim), dtype=a.dtype)
    mod.matmul = lambda a, b, transpose_a=False, transpose_b=False, dtype=None, **kw: _out(
        torch.matmul(
            _td(a).transpose(-2, -1) if transpose_a else _td(a),
            _td(b).transpose(-2, -1) if transpose_b else _td(b),
        ),
        dtype=dtype or a.dtype,
    )
    mod.get_device_tensors = lambda x: [x]
    mod.synchronize_device = lambda dev: None
    return mod


def test_is_interleaved_tile_handles_mock_without_memory_config(monkeypatch):
    fake_ttnn = _make_fake_ttnn()
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)

    class _BareMock:
        dtype = "f32"
        layout = "TILE"

    assert opt_fused._is_interleaved_tile(_BareMock(), "f32") is False
    assert opt_fused._is_interleaved_tile(_BareMock(), "bf16") is False


def test_device_ema_host_shadow_empty_when_unaveraged_and_in_place_update(monkeypatch):
    fake_ttnn = _make_fake_ttnn()
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)

    from tt_bio.train.device_optim import DeviceEMA, _Bucket

    bk = _Bucket("adam", (2, 2), ("w0", "w1"))
    bk.master_b = _FakeTensor(torch.tensor([[[2.0, 4.0], [6.0, 8.0]], [[1.0, 3.0], [5.0, 7.0]]]))
    bk.ema_b = _FakeTensor(torch.zeros_like(bk.master_b.data))
    orig_addr = bk.ema_b.buffer_address()

    ema = DeviceEMA(decay=0.9, buckets=[bk])
    assert ema.host_shadow() == {}

    # Step 1 (n_averaged == 0 -> 1): in_place copies master_b into pre-allocated ema_b.
    ema.update(in_place=True)
    assert ema.n_averaged == 1
    assert bk.ema_b.buffer_address() == orig_addr
    sh1 = ema.host_shadow()
    np.testing.assert_allclose(sh1["w0"], [[2.0, 4.0], [6.0, 8.0]])

    # Step 2 (n_averaged == 1 -> 2): in_place updates ema_b at the same buffer address.
    bk.master_b.data.fill_(10.0)
    ema.update(in_place=True)
    assert ema.n_averaged == 2
    assert bk.ema_b.buffer_address() == orig_addr
    sh2 = ema.host_shadow()
    np.testing.assert_allclose(sh2["w0"], 0.9 * np.array([[2.0, 4.0], [6.0, 8.0]]) + 0.1 * 10.0, rtol=1e-5)


def test_traced_opt_body_drops_padding_masks_stages_real_masks_and_separates_warm_sig(monkeypatch):
    fake_ttnn = _make_fake_ttnn()
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)

    from tt_bio.train.spmd_rfd4 import SPMDZero1Step

    # Build a minimal SPMDZero1Step instance with a padded sharded Muon slot (k=3, k_pad=4, k_shard=2).
    step_obj = object.__new__(SPMDZero1Step)
    step_obj.device = "dev"
    step_obj.mshape = (2, 1)
    step_obj.world = 2
    step_obj.full_shape = (2, 1)
    step_obj.replicated_names = frozenset()
    step_obj.use_zero1_muon = True
    step_obj._state_epoch = 0
    step_obj._mask_cache = {}
    step_obj._gnorm_pack_bufs = {}
    step_obj.muon_sharder = SimpleNamespace(mesh_shape=(2, 1))

    slot = SimpleNamespace(
        shape=(32, 32), k=3, k_pad=4, k_shard=2, m=32, cols=32,
        names=("p0", "p1", "p2"),
    )
    step_obj.sh_master = {(32, 32): _FakeTensor(torch.ones((2, 32, 32)))}
    step_obj.sh_mom = {(32, 32): _FakeTensor(torch.zeros((2, 32, 32)))}
    step_obj.sh_ema = {(32, 32): _FakeTensor(torch.ones((2, 32, 32)))}

    mu = SimpleNamespace(
        momentum=0.95, nesterov=True, weight_decay=0.01, ns_steps=1,
        ns_coefficients=(3.4445, -4.775, 2.0315), eps=1e-7, ratio=lambda shp: 1.0,
    )
    ema = SimpleNamespace(decay=0.99, n_averaged=1, _buckets=[])
    step_obj.base_opt = SimpleNamespace(
        muon=mu, ema=ema, ns_mode="bf16_hifi2", beta1=0.9, beta2=0.999,
        eps=1e-8, weight_decay=0.0,
    )

    # Stub _build_sh_masks so we track temporary masks without needing ShardTensor2dMesh.
    built_masks = []

    def _fake_build_sh_masks(sl, fl_pad):
        ma = _FakeTensor(torch.ones((sl.k_shard, 1, 1)))
        mi = _FakeTensor(torch.zeros((sl.k_shard, 1, 1)))
        built_masks.append((ma, mi, fl_pad))
        return (ma, mi)

    step_obj._build_sh_masks = _fake_build_sh_masks

    recorded = []

    class _FakeTracer:
        enabled = True

        def run_in_place_trace(self, tag, key, inputs, body_fn, **kw):
            recorded.append({
                "tag": tag,
                "key": key,
                "n_inputs": len(inputs),
                "warm_key": kw.get("warm_key"),
                "share_slots_key": kw.get("share_slots_key"),
            })
            return True

    tracer = _FakeTracer()
    grad_shards = {(32, 32): _FakeTensor(torch.ones((2, 32, 32)))}
    dev_grads = {nm: _FakeTensor(torch.ones((32, 32))) for nm in slot.names}

    # Case 1: All real params active even though k=3 < k_pad=4 (padding-only slot).
    # Must NOT build masks, must NOT touch _mask_cache, inputs = [scalars_dev, grad_shard].
    ok1 = step_obj._try_traced_opt_body(
        tracer, [slot], grad_shards, dev_grads, [], [], set(),
        clip_muon=1.0, lr_muon=1e-3, clip_adam=1.0, lr_now=1e-3, bc1=0.9, bc2=0.999,
        in_place_masters=True,
    )
    assert ok1 is True
    assert len(built_masks) == 0
    assert step_obj._mask_cache == {}
    assert recorded[-1]["n_inputs"] == 2  # scalars_dev + 1 grad_shard, ZERO masks
    warm_all_active = recorded[-1]["warm_key"]

    # Case 2: One real param disabled (like d=1 recycle params).
    # Must stage (ma, mi) into inputs, NOT cache them, deallocate them after trace, and
    # use a distinct warm_key so cold fallback kernels warm cleanly (refused=0).
    ok2 = step_obj._try_traced_opt_body(
        tracer, [slot], grad_shards, dev_grads, [], [], {"p0"},
        clip_muon=1.0, lr_muon=1e-3, clip_adam=1.0, lr_now=1e-3, bc1=0.9, bc2=0.999,
        in_place_masters=True,
    )
    assert ok2 is True
    assert len(built_masks) == 1
    ma_tmp, mi_tmp, fl_pad = built_masks[0]
    assert fl_pad == (False, True, True, False)
    assert not ma_tmp.is_allocated() and not mi_tmp.is_allocated()
    assert step_obj._mask_cache == {}
    assert recorded[-1]["n_inputs"] == 4  # scalars_dev + grad_shard + ma + mi
    warm_masked = recorded[-1]["warm_key"]
    assert warm_masked != warm_all_active


def test_newton_schulz_addalpha_matches_unfused_reference(monkeypatch):
    fake_ttnn = _make_fake_ttnn()
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
    from tt_bio.train import device_optim

    torch.manual_seed(0)
    x_t = torch.randn((2, 32, 32), dtype=torch.float32) * 0.5
    x_dev = _FakeTensor(x_t)

    # Bypass _sum_sq_last2_exact_f32 and _core_grid/_ckc on fake ttnn
    monkeypatch.setattr(device_optim, "_sum_sq_last2_exact_f32",
                        lambda t: _FakeTensor(torch.sum(t.data.float() ** 2, dim=(-2, -1), keepdim=True)))
    monkeypatch.setattr(device_optim, "_core_grid", lambda dev: None)
    monkeypatch.setattr(device_optim, "_ckc", lambda fid: None)

    out_addalpha = device_optim.newton_schulz_device(x_dev, steps=5, mode="bf16_hifi2")

    # Disable addalpha to compare against legacy 5-op EW path
    delattr(fake_ttnn, "addalpha")
    out_legacy = device_optim.newton_schulz_device(x_dev, steps=5, mode="bf16_hifi2")

    rel = float((out_addalpha.data - out_legacy.data).norm() / out_legacy.data.norm().clamp_min(1e-12))
    assert rel < 1e-2, f"NS addalpha vs legacy rel diff too large: {rel}"


def test_read_gnorm_vectors_all_gather_matches_read_axis0_bit_exact(monkeypatch):
    fake_ttnn = _make_fake_ttnn()
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)

    from tt_bio.train import spmd_rfd4
    from tt_bio.train.spmd_rfd4 import SPMDZero1Step

    # Simulate rm=4 rows of length 3 gathered along dim=0, plus rem_sq of length 5.
    row_data = torch.arange(4 * 3, dtype=torch.float32).reshape(4, 3, 1, 1)
    rem_data = torch.arange(100, 105, dtype=torch.float32).reshape(5, 1, 1)
    sh_sq = _FakeTensor(row_data[0])  # [3, 1, 1] per chip
    rem_sq = _FakeTensor(rem_data)

    fake_ttnn.all_gather = lambda t, dim=0, cluster_axis=0, **kw: _FakeTensor(row_data.clone())
    monkeypatch.setattr(spmd_rfd4, "read_rep0", lambda t, dev: t.data.clone())
    monkeypatch.setattr(spmd_rfd4, "read_axis0_vectors",
                        lambda t, mshape, dev: [row_data[r].numpy().reshape(-1) for r in range(4)])

    step_obj = object.__new__(SPMDZero1Step)
    step_obj.device = "dev"
    step_obj.mshape = (4, 4)
    step_obj.full_shape = (8, 4)
    step_obj.muon_sharder = SimpleNamespace(ag_ring=True, force_linear=False)

    row_vecs, rem_vals = step_obj._read_gnorm_vectors(sh_sq, rem_sq)
    assert len(row_vecs) == 4
    for r in range(4):
        np.testing.assert_array_equal(row_vecs[r], row_data[r].numpy().reshape(-1))
    np.testing.assert_array_equal(rem_vals, rem_data.numpy().reshape(-1))
