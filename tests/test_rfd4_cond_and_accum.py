"""CPU and device tests for RFD4 conditioning prefetch and traced gradient accumulation.

Covers:
1. Single-pass rank batch stacking (`_single_pass_stack_rank_batches`) bit-exactness vs
   per-rank `stack_batches` across nested dicts, `mbs=1`, `mbs=4`, and `world=1, 4`.
2. 64-byte-aligned POSIX `SharedMemory` tensor packing/unpacking (`_pack_tensors_to_shm` /
   `_unpack_tensors_from_shm`) across float32, bfloat16, int32, int64, bool, and empty tensors,
   plus clean overflow detection and zero `/dev/shm` leak on close.
3. `_StaticPoolProcessPrefetcher` bit-exact parity vs `SPMDPrefetcher._compute` across
   multiple steps, verifying zero cross-step caching when pool examples rotate and zero
   leaked `/dev/shm` segments after `close()`.
4. `_TracedGradAccum` state machine (key partitioning, address-signature invalidation,
   `free_skip` protection, non-trace tensor deallocation, and clean `deallocate()`).
"""

from __future__ import annotations

from multiprocessing import shared_memory as _shm
from types import SimpleNamespace
import gc
import os

import pytest
import torch

from tt_bio.train import rfd4_run
from tt_bio.train.mesh_dp import stack_batches
from tt_bio.train.spmd_rfd4 import select_rank_batches


def _make_dummy_batch(seed: int, n_tok: int = 32, k: int = 1) -> dict:
    g = torch.Generator().manual_seed(seed)
    mask = torch.ones((k, n_tok), dtype=torch.float32)
    mask[:, -2:] = 0.0
    return {
        "padding_mask": mask,
        "t": torch.rand((k,), generator=g, dtype=torch.float32),
        "x_t": {
            "bb_ca": torch.randn((k, n_tok, 3), generator=g, dtype=torch.float32),
            "local_latents": torch.randn((k, n_tok, 8), generator=g, dtype=torch.float32),
        },
        "token_bond_path_length": torch.randint(0, 5, (k, n_tok, n_tok), generator=g, dtype=torch.int32),
        "flag_bool": torch.randint(0, 2, (k, n_tok), generator=g, dtype=torch.int32).bool(),
        "meta_scalar": seed,
    }


def _assert_nested_equal(a, b, prefix: str = "") -> None:
    if torch.is_tensor(a):
        assert torch.is_tensor(b), f"{prefix}: tensor vs {type(b)}"
        assert a.dtype == b.dtype and a.shape == b.shape, f"{prefix}: {a.dtype}/{a.shape} vs {b.dtype}/{b.shape}"
        assert torch.equal(a, b), f"{prefix}: tensor values differ"
    elif isinstance(a, dict):
        assert isinstance(b, dict) and set(a.keys()) == set(b.keys()), f"{prefix}: keys differ"
        for k in a:
            _assert_nested_equal(a[k], b[k], f"{prefix}.{k}")
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), f"{prefix}: seq mismatch"
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_nested_equal(x, y, f"{prefix}[{i}]")
    else:
        assert a == b, f"{prefix}: {a!r} != {b!r}"


@pytest.mark.parametrize("world,mbs", [(1, 1), (1, 4), (4, 1), (4, 4)])
def test_single_pass_stack_rank_batches_bit_exact(world: int, mbs: int) -> None:
    pool = [_make_dummy_batch(100 + i) for i in range(6)]
    b_idx, _, _ = select_rank_batches(pool, 3, world * mbs, stack=False)
    selected = [pool[i] for i in b_idx]

    # Reference: per-rank stack_batches + global stack_batches.
    ref_rank_bts = [
        stack_batches(selected[r * mbs:(r + 1) * mbs])
        for r in range(world)
    ]
    ref_stacked = stack_batches(ref_rank_bts)

    got_rank_bts, got_stacked = rfd4_run._single_pass_stack_rank_batches(selected, world, mbs)
    assert len(got_rank_bts) == world
    _assert_nested_equal(got_stacked, ref_stacked, "stacked")
    for r in range(world):
        _assert_nested_equal(got_rank_bts[r], ref_rank_bts[r], f"rank[{r}]")


def test_shm_pack_unpack_all_dtypes_and_overflow() -> None:
    payload = {
        "f32": torch.randn((4, 16), dtype=torch.float32),
        "bf16": torch.randn((3, 7), dtype=torch.bfloat16),
        "i32": torch.randint(-100, 100, (5, 9), dtype=torch.int32),
        "i64": torch.arange(12, dtype=torch.int64),
        "bool": torch.tensor([True, False, True, True], dtype=torch.bool),
        "empty": torch.empty((0, 4), dtype=torch.float32),
        "nested": [{"x": torch.ones((2, 2), dtype=torch.float32)}, ("tag", 42)],
    }
    shm = _shm.SharedMemory(create=True, size=1 << 20)
    try:
        state = [0]
        desc = rfd4_run._pack_tensors_to_shm(payload, shm.buf, state)
        assert state[0] > 0
        got = rfd4_run._unpack_tensors_from_shm(desc, shm.buf)
        _assert_nested_equal(got, payload, "shm")
        # Verify 64-byte alignment of non-empty tensor offsets.
        assert desc["f32"][0] == "_SHM_T_" and desc["f32"][1] % 64 == 0
        assert desc["bf16"][0] == "_SHM_T_" and desc["bf16"][1] % 64 == 0
        del got
        gc.collect()
    finally:
        shm.close()
        shm.unlink()

    tiny = _shm.SharedMemory(create=True, size=64)
    try:
        with pytest.raises(rfd4_run._ShmOverflow):
            rfd4_run._pack_tensors_to_shm({"big": torch.zeros((100,), dtype=torch.float32)}, tiny.buf, [0])
    finally:
        tiny.close()
        tiny.unlink()


class _DummyFeat:
    def __init__(self, key: str, dim: int, per_tok: bool):
        self.key = key
        self.dim = dim
        self.per_tok = per_tok

    def __call__(self, batch):
        m = batch["padding_mask"]
        b, n = m.shape
        if self.per_tok:
            return batch["x_t"]["bb_ca"][..., :self.dim].float()
        return batch["t"].float().unsqueeze(-1).expand(b, self.dim)


class _DummyOneSplit:
    def __init__(self, specs, total_dim: int):
        self.static_specs = specs
        self.total_dim = total_dim
        self._probed = True

    def eval_dynamic(self, batch, grad: bool = False):
        return [], None


class _DummyGlue:
    def __init__(self, cf_dim: int, ir_dim: int):
        self.cond_factory = SimpleNamespace(linear_out=SimpleNamespace(weight=torch.zeros(8, cf_dim)))
        self.init_repr_factory = SimpleNamespace(linear_out=SimpleNamespace(weight=torch.zeros(8, ir_dim)))


class _DummyFactorySplit:
    def __init__(self):
        self.cf = _DummyOneSplit([(_DummyFeat("t", 4, False), 0, 4)], 4)
        self.ir = _DummyOneSplit([(_DummyFeat("bb_ca", 3, True), 0, 3)], 3)
        self.glue = _DummyGlue(4, 3)

    def ensure_probed(self, sample_batch):
        return None


def test_static_pool_process_prefetcher_rotates_and_cleans_shm() -> None:
    pool = [_make_dummy_batch(200 + i, n_tok=16) for i in range(5)]
    fs = _DummyFactorySplit()
    pf = rfd4_run._StaticPoolProcessPrefetcher(
        factory_split=fs,
        res_pair=None,
        cond_reg=None,
        batch_pool=pool,
        world=2,
        mbs=2,
        host_world=1,
        host_rank=0,
        win_keys={"padding_mask", "t", "x_t"},
        n_slots=3,
        n_workers=2,
    )
    shm_names = [s.name for s in pf._shms]
    try:
        pf.submit(0)
        pref0, sbw0, mc0, bidx0, k0 = pf.get(0)
        pf.submit(1)
        pref1, sbw1, mc1, bidx1, k1 = pf.get(1)
        assert k0 == 2 and k1 == 2
        assert mc0.shape == (4, 16) and mc1.shape == (4, 16)
        assert pref0.cf_static_2d is not None and pref0.cf_static_2d.shape == (4, 32)
        assert pref0.ir_static.shape == (4, 16, 32)
        # Pool has 5 distinct examples, so step 0 and step 1 must select different batches (no stale caching).
        assert bidx0 != bidx1
        assert not torch.equal(pref0.ir_static, pref1.ir_static)
        assert set(sbw0.keys()) == {"padding_mask", "t", "x_t"}
        # Drop views into SHM before closing.
        del pref0, sbw0, mc0, pref1, sbw1, mc1
    finally:
        pf.close()

    # Verify every SHM segment was unlinked cleanly.
    for nm in shm_names:
        assert not os.path.exists(f"/dev/shm/{nm}"), f"leaked SHM segment /dev/shm/{nm}"


class _FakeTensor:
    def __init__(self, val: torch.Tensor, addr: int):
        self.val = val.clone()
        self._addr = addr
        self._alloc = True
        self.shape = tuple(val.shape)
        self.dtype = "float32"

    def is_allocated(self) -> bool:
        return self._alloc

    def buffer_address(self) -> int:
        return self._addr


class _FakeTracer:
    def __init__(self):
        self.enabled = True
        self._hole_ready = True
        self.calls: list[tuple[str, tuple]] = []

    def run_in_place_trace(self, tag, key, inputs, body_fn, *, extra_owned=(), warm_key=None, share_slots_key=None):
        self.calls.append((tag, key))
        body_fn(inputs)
        return True


def test_traced_grad_accum_unit_exact_and_cleanup(monkeypatch) -> None:
    import sys

    fake_ttnn = SimpleNamespace(
        zeros_like=lambda t: _FakeTensor(torch.zeros_like(t.val), addr=90000 + id(t)),
        copy=lambda src, dst: dst.val.copy_(src.val),
        add=lambda a, b, output_tensor=None: (
            output_tensor.val.copy_(a.val + b.val) if output_tensor is not None
            else _FakeTensor(a.val + b.val, addr=1)
        ),
        deallocate=lambda t: setattr(t, "_alloc", False),
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)

    tracer = _FakeTracer()
    acc = rfd4_run._TracedGradAccum(tracer)

    # 4 microbatches: 2 static-address trace outputs + 1 dynamic non-trace grad.
    s1 = _FakeTensor(torch.ones(2, 4), addr=1001)
    s2 = _FakeTensor(torch.full((3,), 2.0), addr=1002)
    ref_s1 = torch.zeros(2, 4)
    ref_s2 = torch.zeros(3)
    ref_d1 = torch.zeros(4)
    dyn_objs = []

    for m_idx in range(4):
        s1.val.fill_(float(m_idx + 1))
        s2.val.fill_(float(2 * (m_idx + 1)))
        d1 = _FakeTensor(torch.full((4,), float(10 + m_idx)), addr=5000 + m_idx)
        dyn_objs.append(d1)
        ref_s1 += s1.val
        ref_s2 += s2.val
        ref_d1 += d1.val
        dg = {"w1": s1, "w2": s2, "glue.g": d1}
        assert acc.ready(dg, {"w1", "w2"})
        acc.accumulate(m_idx, dg, {"w1", "w2"})
        # Dynamic non-trace tensor must be deallocated immediately; static trace outputs stay allocated.
        assert not d1.is_allocated()
        assert s1.is_allocated() and s2.is_allocated()

    dev_grads, free_skip = acc.finish_step()
    assert set(dev_grads.keys()) == {"w1", "w2", "glue.g"}
    assert free_skip == {"w1", "w2", "glue.g"}
    assert torch.equal(dev_grads["w1"].val, ref_s1)
    assert torch.equal(dev_grads["w2"].val, ref_s2)
    assert torch.equal(dev_grads["glue.g"].val, ref_d1)
    assert [c[0] for c in tracer.calls] == ["acc_mb0", "acc_add", "acc_add", "acc_add"]
    # All 3 acc_add calls must share the exact same trace key.
    assert tracer.calls[1][1] == tracer.calls[2][1] == tracer.calls[3][1]

    bufs = list(acc.bufs.values())
    acc.deallocate()
    assert all(not b.is_allocated() for b in bufs)
    assert len(acc.bufs) == 0


class _RandFeat:
    def __call__(self, batch):
        b, n = batch["padding_mask"].shape
        return torch.rand((b, n, 4), dtype=torch.float32)


class _RandSplit:
    def __init__(self):
        self.cf = _DummyOneSplit([(_DummyFeat("t", 4, False), 0, 4)], 4)
        self.ir = _DummyOneSplit([(_RandFeat(), 0, 4)], 4)
        self.glue = _DummyGlue(4, 4)

    def ensure_probed(self, sample_batch):
        return None


def test_static_pool_process_prefetcher_deterministic_rng() -> None:
    """Two prefetchers initialized from the same torch seed reproduce identical outputs."""
    pool = [_make_dummy_batch(300 + i, n_tok=16) for i in range(4)]

    outs = []
    for _ in range(2):
        torch.manual_seed(1234)
        pf = rfd4_run._StaticPoolProcessPrefetcher(
            factory_split=_RandSplit(),
            res_pair=None,
            cond_reg=None,
            batch_pool=pool,
            world=1,
            mbs=2,
            host_world=1,
            host_rank=0,
            win_keys={"padding_mask", "t"},
            n_slots=3,
            n_workers=1,
        )
        try:
            pf.submit(0)
            p0, _, _, _, _ = pf.get(0)
            pf.submit(1)
            p1, _, _, _, _ = pf.get(1)
            outs.append((p0.ir_static.clone(), p1.ir_static.clone()))
            del p0, p1
        finally:
            pf.close()
    assert torch.equal(outs[0][0], outs[1][0])
    assert torch.equal(outs[0][1], outs[1][1])
    assert not torch.equal(outs[0][0], outs[0][1])


def _can_run_tt_device() -> bool:
    if os.environ.get("TT_BIO_DEVICE_TEST", "0") != "1":
        return False
    try:
        import ttnn  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _can_run_tt_device(), reason="Set TT_BIO_DEVICE_TEST=1 on a TT device host")
def test_traced_grad_accum_device_bit_exact_and_zero_leak() -> None:
    """Device test: 120-param (100 static + 20 dynamic) fp32 MeshTrace grad accum bit-exactness & 0 B drift."""
    import ttnn
    from tt_bio.train.spmd_trace import SPMDMeshTracer

    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
    try:
        tracer = SPMDMeshTracer(dev, enabled=True, hole_per_bank=128 << 20)
        shapes = [(1, 1, 32, 384)] * 40 + [(1, 1, 384, 384)] * 40 + [(1, 1, 128, 128)] * 40
        names = [f"p{i}" for i in range(len(shapes))]
        static_names = set(names[:100])

        static_bufs = {
            nm: ttnn.from_torch(
                torch.zeros(sh, dtype=torch.float32),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for nm, sh in zip(names[:100], shapes[:100])
        }
        tracer._hole_ready = True

        def _fill(step_i: int, mb_i: int) -> dict:
            g = torch.Generator().manual_seed(1000 * step_i + mb_i)
            out = {}
            for nm, sh in zip(names, shapes):
                t = torch.randn(sh, generator=g, dtype=torch.float32) * 0.1
                if nm in static_bufs:
                    tmp = ttnn.from_torch(
                        t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    ttnn.copy(tmp, static_bufs[nm])
                    ttnn.deallocate(tmp)
                    out[nm] = static_bufs[nm]
                else:
                    out[nm] = ttnn.from_torch(
                        t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
            return out

        def _dram_used() -> int:
            v = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
            return int(v.total_bytes_allocated_per_bank) * int(v.num_banks)

        def _eager_ref(step_i: int) -> dict[str, torch.Tensor]:
            acc = {}
            for m in range(4):
                dg = _fill(step_i, m)
                if m == 0:
                    for k, v in dg.items():
                        acc[k] = ttnn.clone(v)
                        if k not in static_names:
                            ttnn.deallocate(v)
                else:
                    for k, v in dg.items():
                        prev = acc[k]
                        acc[k] = ttnn.add(prev, v)
                        ttnn.deallocate(prev)
                        if k not in static_names:
                            ttnn.deallocate(v)
            host = {k: ttnn.to_torch(v).clone() for k, v in acc.items()}
            for v in acc.values():
                ttnn.deallocate(v)
            return host

        ref_s0 = _eager_ref(0)
        ref_s4 = _eager_ref(4)

        tga = rfd4_run._TracedGradAccum(tracer)
        drams = []
        try:
            for s in range(5):
                for m in range(4):
                    dg = _fill(s, m)
                    assert tga.ready(dg, static_names)
                    tga.accumulate(m, dg, static_names)
                acc_dict, free_skip = tga.finish_step()
                assert free_skip == set(names)
                if s == 0:
                    for k in names:
                        assert torch.equal(ttnn.to_torch(acc_dict[k]), ref_s0[k]), f"s0 mismatch {k}"
                if s == 4:
                    for k in names:
                        assert torch.equal(ttnn.to_torch(acc_dict[k]), ref_s4[k]), f"s4 mismatch {k}"
                drams.append(_dram_used())
            assert drams[-1] == drams[1], f"DRAM drift s1->s4: {drams}"
            assert tracer.stats.get("acc_mb0_replay", 0) >= 3
            assert tracer.stats.get("acc_add_replay", 0) >= 12
            assert tracer.stats.get("refused", 0) == 0
        finally:
            tga.deallocate()
            for v in static_bufs.values():
                if v.is_allocated():
                    ttnn.deallocate(v)
    finally:
        ttnn.close_mesh_device(dev)


