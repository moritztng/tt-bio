"""CPU unit & parity tests for RLT2 host/network pipeline optimizations.

Covers:
1. Streaming L2-resident TCP ring all-reduce (`xhost.py`) in fp32 & bf16 across 4 ranks
   (0.0 ULP rank agreement + float64 parity + AsyncRingReducer pipelined buckets).
2. Width-group splitting (`split_width_groups_for_xhost`) invariants: bucket preservation,
   ``TILE * cm`` row alignment, chunk cap, and smallest-first ordering.
3. 1-deep double-buffered cross-host Muon + single-buffer remaining-grad pipeline in
   `SPMDZero1Step` + async `prepare_sharded_rm` / `finish_sharded_rm` (bit-exact
   parity against float64 global sum for both non-replicated and replicated params).
4. `TT_BIO_PARTIAL_BG` (`prepare_many(partial_corrupt=True)` + `_single_pass_stack_rank_batches`
   + `SPMDPrefetcher._compute(stacked_all=...)` + `finish_many_inplace` +
   `patch_local_latents_into`) bit-exact parity vs synchronous `finish_many` + `_compute`,
   including background `packed_u32_full` generation for `mbs=4`.
5. `_freeze_steady_gc()` eliminating Gen-2 stop-the-world GC pauses on 300k immortal containers.
"""

from __future__ import annotations

import gc
import math
import socket
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch


def _free_ports(n: int) -> list[int]:
    socks = []
    ports = []
    try:
        for _ in range(n):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("127.0.0.1", 0))
            ports.append(int(s.getsockname()[1]))
            socks.append(s)
    finally:
        for s in socks:
            s.close()
    return ports


def _spawn_rings(world: int, *, streams: int):
    from tt_bio.train.xhost import TcpRingAllReduce

    ports = _free_ports(world)
    hosts = [("127.0.0.1", p) for p in ports]
    rings: list[Any] = [None] * world
    errs: list[BaseException] = []

    def _init(r: int) -> None:
        try:
            rings[r] = TcpRingAllReduce(
                rank=r,
                hosts=hosts,
                timeout=20.0,
                connect_timeout=15.0,
                streams=streams,
            )
        except BaseException as exc:
            errs.append(exc)

    ts = [threading.Thread(target=_init, args=(r,)) for r in range(world)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if errs:
        raise errs[0]
    return rings


def _run_all_ranks(rings, fn):
    outs: list[Any] = [None] * len(rings)
    errs: list[BaseException] = []

    def _work(r: int) -> None:
        try:
            outs[r] = fn(r, rings[r])
        except BaseException as exc:
            errs.append(exc)

    ts = [threading.Thread(target=_work, args=(r,)) for r in range(len(rings))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if errs:
        raise errs[0]
    return outs


def _f32_to_bf16_u16(a: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(torch.bfloat16)
    return t.view(torch.uint16).numpy().copy()


def _bf16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(u, dtype=np.uint16)).view(torch.bfloat16)
    return t.to(torch.float32).numpy()


# ---------------------------------------------------------------------------
# 1. Streaming L2-resident xhost.py (fp32 & bf16 + AsyncRingReducer)
# ---------------------------------------------------------------------------


def test_xhost_streaming_ring_fp32_multi_chunk_parity() -> None:
    """Multi-chunk (>12 MiB/rank, 8 streams, 4 ranks) streaming fp32 ring allreduce."""
    world = 4
    # Non-multiple of (world * streams * chunk_elems) to exercise tail handling + multi-chunk loop.
    n_elems = 3 * 1024 * 1024 + 137  # ~12 MiB float32 -> > 512 KiB per stripe
    rng = np.random.default_rng(20261206)
    inputs = [rng.standard_normal(n_elems).astype(np.float32) * 0.5 for _ in range(world)]
    ref_f64 = sum(x.astype(np.float64) for x in inputs)

    rings = _spawn_rings(world, streams=8)
    try:
        bufs = [x.copy() for x in inputs]
        _run_all_ranks(rings, lambda r, ring: ring.allreduce_sum(bufs[r], in_place=True))
        for r in range(1, world):
            assert np.array_equal(bufs[0].view(np.uint32), bufs[r].view(np.uint32)), (
                f"fp32 rank {r} diverged from rank 0"
            )
        max_err = float(np.max(np.abs(bufs[0].astype(np.float64) - ref_f64)))
        assert max_err < 1e-5, f"fp32 max_err={max_err:.3e}"
    finally:
        for ring in rings:
            ring.close()


def test_xhost_streaming_ring_bf16_multi_chunk_parity() -> None:
    """Multi-chunk (>12 MiB/rank, 8 streams, 4 ranks) streaming bf16 ring allreduce."""
    world = 4
    n_elems = 3 * 1024 * 1024 + 137
    rng = np.random.default_rng(20261207)
    inputs_f32 = [rng.standard_normal(n_elems).astype(np.float32) * 0.5 for _ in range(world)]
    inputs_u16 = [_f32_to_bf16_u16(x) for x in inputs_f32]
    ref_f64 = sum(_bf16_u16_to_f32(u).astype(np.float64) for u in inputs_u16)

    rings = _spawn_rings(world, streams=8)
    try:
        bufs = [u.copy() for u in inputs_u16]
        _run_all_ranks(rings, lambda r, ring: ring.allreduce_sum_bf16(bufs[r], in_place=True))
        for r in range(1, world):
            assert np.array_equal(bufs[0], bufs[r]), f"bf16 rank {r} diverged from rank 0"
        got_f64 = _bf16_u16_to_f32(bufs[0]).astype(np.float64)
        # bf16 has 7-bit mantissa (~0.78% relative quantization step)
        max_err = float(np.max(np.abs(got_f64 - ref_f64)))
        assert max_err < 0.05, f"bf16 max_err={max_err:.3e}"
        rel_l2 = float(np.linalg.norm(got_f64 - ref_f64) / np.linalg.norm(ref_f64))
        assert rel_l2 < 5e-3, f"bf16 rel_l2={rel_l2:.3e}"
    finally:
        for ring in rings:
            ring.close()


def test_xhost_async_ring_reducer_pipelined_buckets() -> None:
    """AsyncRingReducer pipelines multiple variable-size buckets cleanly with float64 parity."""
    from tt_bio.train.xhost import AsyncRingReducer

    world = 4
    sizes = [16384, 524288, 131072, 1048576 + 19, 65536, 786432]
    rng = np.random.default_rng(42)
    per_rank = [
        [rng.standard_normal(sz).astype(np.float32) for sz in sizes]
        for _ in range(world)
    ]
    refs = [
        sum(per_rank[r][i].astype(np.float64) for r in range(world))
        for i in range(len(sizes))
    ]

    rings = _spawn_rings(world, streams=4)
    reducers = [AsyncRingReducer(ring) for ring in rings]
    try:
        bufs = [[a.copy() for a in per_rank[r]] for r in range(world)]

        def _pipe(r: int, _ring) -> list[np.ndarray]:
            for i, buf in enumerate(bufs[r]):
                reducers[r].submit(f"b{i}", buf, in_place=True)
            return [reducers[r].wait(f"b{i}") for i in range(len(bufs[r]))]

        outs = _run_all_ranks(rings, _pipe)
        for i, ref in enumerate(refs):
            for r in range(1, world):
                assert np.array_equal(outs[0][i].view(np.uint32), outs[r][i].view(np.uint32))
            max_err = float(np.max(np.abs(outs[0][i].astype(np.float64) - ref)))
            assert max_err < 1e-5, f"bucket {i} max_err={max_err:.3e}"
    finally:
        for red in reducers:
            red.close()
        for ring in rings:
            ring.close()


# ---------------------------------------------------------------------------
# 2. split_width_groups_for_xhost invariants
# ---------------------------------------------------------------------------


def test_split_width_groups_for_xhost_invariants() -> None:
    """Giant cols=768 width group splits into <=96 MB TILE*cm-aligned chunks, sorted smallest-first."""
    from tt_bio.train.ccl import (
        SPMDMuonBucketSlot,
        SPMDMuonWidthGroup,
        split_width_groups_for_xhost,
    )

    rm, cm = 4, 8
    mesh_shape = (rm, cm)
    align = 32 * cm  # 256 rows

    def _mk_wg(cols: int, n_buckets: int, m_rows: int, k_shard: int) -> SPMDMuonWidthGroup:
        slots = []
        off = 0
        for b in range(n_buckets):
            slots.append(
                SPMDMuonBucketSlot(
                    shape=(m_rows, cols),
                    names=tuple(f"c{cols}_b{b}_p{j}" for j in range(k_shard * rm)),
                    k_shard=k_shard,
                    k_pad=k_shard * rm,
                    slot_off=off,
                )
            )
            off += k_shard * m_rows
        row_block_h = math.ceil(off / align) * align
        return SPMDMuonWidthGroup(
            cols=cols,
            row_block_raw=off,
            row_block_h=row_block_h,
            full_rows=rm * row_block_h,
            buckets=tuple(slots),
        )

    # cols=768 -> 40 buckets * 4*256 = 40960 rows/row-rank -> full_rows=163840 -> ~503 MB!
    wg_big = _mk_wg(768, n_buckets=40, m_rows=256, k_shard=4)
    wg_mid = _mk_wg(256, n_buckets=8, m_rows=256, k_shard=2)     # ~16 MB
    wg_small = _mk_wg(128, n_buckets=2, m_rows=128, k_shard=2)   # ~1 MB
    orig = [wg_big, wg_mid, wg_small]

    cap_bytes = 96 * 1024 * 1024
    sub = split_width_groups_for_xhost(orig, mesh_shape, max_chunk_bytes=cap_bytes)

    big_subs = [g for g in sub if g.cols == 768]
    assert len(big_subs) >= 5
    for g in sub:
        assert g.row_block_h % align == 0
        assert g.full_rows == rm * g.row_block_h
        assert len(g.buckets) >= 1
        cur = 0
        for s in g.buckets:
            assert s.slot_off == cur
            cur += s.k_shard * s.m
        assert cur == g.row_block_raw
        assert cur <= g.row_block_h
        if len(g.buckets) > 1:
            assert g.full_rows * g.cols * 4 <= cap_bytes

    orig_names = [n for wg in orig for s in wg.buckets for n in s.names]
    sub_names = [n for wg in sub for s in wg.buckets for n in s.names]
    assert sorted(sub_names) == sorted(orig_names)

    # Sorted smallest-first by full_rows * cols so first TCP transfer launches fastest.
    sizes = [g.full_rows * g.cols for g in sub]
    assert sizes == sorted(sizes)


# ---------------------------------------------------------------------------
# 3. prepare_sharded_rm / finish_sharded_rm & SPMDZero1Step xhost pipeline
# ---------------------------------------------------------------------------


class _FakeShardedTensor:
    """Minimal host-backed stand-in for a sharded TTNN mesh tensor ``[rm, cm, ...]``."""

    def __init__(self, arr: np.ndarray, layout: str = "TILE", dtype: str = "fp32"):
        self.arr = np.asarray(arr, dtype=np.float32).copy()
        self.shape = self.arr.shape
        self.layout = layout
        self.dtype = dtype
        self.deallocated = False

    def cpu(self):
        return self


class _FakeTTNN:
    ROW_MAJOR_LAYOUT = "ROW_MAJOR"
    TILE_LAYOUT = "TILE"
    float32 = "fp32"
    bfloat16 = "bf16"
    DRAM_MEMORY_CONFIG = "DRAM"

    @staticmethod
    def typecast(t: _FakeShardedTensor, dtype: str) -> _FakeShardedTensor:
        return _FakeShardedTensor(t.arr, layout=t.layout, dtype=dtype)

    @staticmethod
    def to_layout(t: _FakeShardedTensor, layout: str) -> _FakeShardedTensor:
        return _FakeShardedTensor(t.arr, layout=layout, dtype=t.dtype)

    @staticmethod
    def deallocate(t: _FakeShardedTensor) -> None:
        t.deallocated = True

    @staticmethod
    def synchronize_device(_dev) -> None:
        return None

    @staticmethod
    def get_device_tensors(t: _FakeShardedTensor):
        rm, cm = t.arr.shape[:2]
        return [t.arr[r, c] for r in range(rm) for c in range(cm)]

    @staticmethod
    def to_torch(a) -> torch.Tensor:
        if isinstance(a, _FakeShardedTensor):
            a = a.arr
        return torch.from_numpy(np.asarray(a, dtype=np.float32).copy())


def test_prepare_finish_sharded_rm_parity(monkeypatch) -> None:
    """prepare_sharded_rm + finish_sharded_rm matches read_sharded_rm bit-for-bit on multi-chip mesh."""
    from tt_bio.train import mesh_dp

    monkeypatch.setitem(sys.modules, "ttnn", _FakeTTNN)
    rng = np.random.default_rng(7)
    arr = rng.standard_normal((2, 4, 8, 16)).astype(np.float32)
    t = _FakeShardedTensor(arr, layout="TILE", dtype="bf16")
    fake_dev = SimpleNamespace(shape=(2, 4), get_num_devices=lambda: 8)

    ref = mesh_dp.read_sharded_rm(t, fake_dev)
    out_buf = torch.empty_like(ref)
    rm_t, owns_rm = mesh_dp.prepare_sharded_rm(t)
    got = mesh_dp.finish_sharded_rm(rm_t, fake_dev, out_buf=out_buf, dealloc_rm=owns_rm)
    assert got is out_buf
    assert torch.equal(got, ref)
    # Also verify split cpu() + copy_host_sharded_rm matches bit-for-bit.
    rm_t2, _ = mesh_dp.prepare_sharded_rm(t)
    out_buf2 = torch.empty_like(ref)
    got2 = mesh_dp.copy_host_sharded_rm(rm_t2.cpu(), fake_dev, out_buf=out_buf2)
    assert got2 is out_buf2
    assert torch.equal(got2, ref)


@pytest.mark.parametrize("wire_dtype,atol", [("fp32", 1e-5), ("bf16", 0.05)])
def test_spmd_xhost_double_buffered_pipeline_and_rem_in_parity(
    monkeypatch, wire_dtype: str, atol: float,
) -> None:
    """Exercise 1-deep double-buffered Muon xhost + single-buffer rem_in across 2 real TCP ranks."""
    from tt_bio.train import mesh_dp, spmd_rfd4
    from tt_bio.train.ccl import (
        SPMDMuonBucketSlot,
        SPMDMuonWidthGroup,
        split_width_groups_for_xhost,
    )
    from tt_bio.train.xhost import AsyncRingReducer

    monkeypatch.setitem(sys.modules, "ttnn", _FakeTTNN)

    def _fake_put_sharded(tensor_np_or_t, _mesh, *, dtype=None, layout=None, **_kw):
        arr = tensor_np_or_t.numpy() if isinstance(tensor_np_or_t, torch.Tensor) else np.asarray(tensor_np_or_t)
        return _FakeShardedTensor(arr, layout=layout or "TILE", dtype=dtype or "fp32")

    monkeypatch.setattr(spmd_rfd4, "put_sharded", _fake_put_sharded)

    rm, cm = 2, 2
    mesh_shape = (rm, cm)
    world = rm * cm
    host_world = 2
    scale = 1.0 / float(world)
    inv_h = 1.0 / float(host_world)

    wg0 = SPMDMuonWidthGroup(
        cols=64,
        row_block_raw=128,
        row_block_h=128,
        full_rows=rm * 128,
        buckets=(
            SPMDMuonBucketSlot(shape=(64, 64), names=("mu0_0", "mu0_1"), k_shard=1, k_pad=2, slot_off=0),
            SPMDMuonBucketSlot(shape=(64, 64), names=("mu1_0", "mu1_1"), k_shard=1, k_pad=2, slot_off=64),
        ),
    )
    wg1 = SPMDMuonWidthGroup(
        cols=32,
        row_block_raw=64,
        row_block_h=64,
        full_rows=rm * 64,
        buckets=(
            SPMDMuonBucketSlot(shape=(64, 32), names=("mu2_0", "mu2_1"), k_shard=1, k_pad=2, slot_off=0),
        ),
    )
    xhost_wgs = split_width_groups_for_xhost([wg0, wg1], mesh_shape, max_chunk_bytes=rm * 64 * 64 * 4)
    assert len(xhost_wgs) == 3  # 1 small (cols=32) + 2 split chunks (cols=64)

    # Per-host raw gradients [rm, cm, rows, cols]
    rng = np.random.default_rng(1234)
    all_muon_names = ("mu0_0", "mu0_1", "mu1_0", "mu1_1", "mu2_0", "mu2_1")
    host_muon_raw = []
    for _ in range(host_world):
        d = {}
        for nm in all_muon_names:
            cols = 32 if nm.startswith("mu2") else 64
            d[nm] = rng.standard_normal((rm, cm, 64, cols)).astype(np.float32) * 0.5
        host_muon_raw.append(d)

    host_rem_raw = [
        {
            "nr_0": rng.standard_normal((rm, cm, 32, 32)).astype(np.float32) * 0.5,
            "dead_1": None,
            "rep_2": rng.standard_normal((rm, cm, 32, 32)).astype(np.float32) * 0.5,
        }
        for _ in range(host_world)
    ]

    # Exact float64 reference after intra-host reduce + inter-host mean:
    ref_muon = {
        nm: sum(host_muon_raw[h][nm].astype(np.float64).sum(axis=(0, 1)) * scale for h in range(host_world)) * inv_h
        for nm in all_muon_names
    }
    ref_rem = {
        "nr_0": sum(host_rem_raw[h]["nr_0"].astype(np.float64).sum(axis=(0, 1)) * scale for h in range(host_world)) * inv_h,
        "dead_1": np.zeros((32, 32), dtype=np.float64),
        "rep_2": sum(host_rem_raw[h]["rep_2"].astype(np.float64).sum(axis=(0, 1)) for h in range(host_world)) * inv_h,
    }

    rings = _spawn_rings(host_world, streams=4)
    reducers = [AsyncRingReducer(ring) for ring in rings]

    try:
        def _run_host(h: int, _ring):
            grads = {k: _FakeShardedTensor(v) for k, v in host_muon_raw[h].items()}
            rem_in = {k: (None if v is None else _FakeShardedTensor(v)) for k, v in host_rem_raw[h].items()}
            async_ring = reducers[h]

            def _rs_one(wg: SPMDMuonWidthGroup) -> _FakeShardedTensor:
                # Each row r owns bucket names[r::rm] (k_shard=1 -> names[r]); columns sharded along cm.
                rs_rows = wg.row_block_h // cm
                sharded = np.zeros((rm, cm, rs_rows, wg.cols), dtype=np.float32)
                for r in range(rm):
                    block = np.zeros((wg.row_block_h, wg.cols), dtype=np.float32)
                    for slot in wg.buckets:
                        nm = slot.names[r]
                        g = grads[nm].arr.astype(np.float64).sum(axis=(0, 1)) * scale
                        block[slot.slot_off:slot.slot_off + slot.m] = g.astype(np.float32)
                    for c in range(cm):
                        sharded[r, c] = block[c * rs_rows:(c + 1) * rs_rows]
                return _FakeShardedTensor(sharded, layout="TILE", dtype="fp32")

            def _submit_buf(key: str, arr: np.ndarray) -> np.ndarray:
                if wire_dtype == "bf16":
                    u16 = _f32_to_bf16_u16(arr)
                    async_ring.submit_bf16(key, u16, in_place=True)
                    return u16
                async_ring.submit(key, arr, in_place=True)
                return arr

            def _wait_scaled(key: str) -> np.ndarray:
                res = async_ring.wait(key)
                if wire_dtype == "bf16":
                    return _bf16_u16_to_f32(res) * inv_h
                return (res * inv_h).astype(np.float32)

            # 1-deep double-buffered Muon RS || D2H || TCP submission
            fake_dev = SimpleNamespace(shape=mesh_shape)
            d2h_entries = []
            prev_wg = None
            prev_red_t = None
            prev_prep = None
            for idx, wg in enumerate(xhost_wgs):
                red_t = _rs_one(wg)
                prep = mesh_dp.prepare_sharded_rm(red_t)
                if prev_wg is not None:
                    buf = mesh_dp.finish_sharded_rm(prev_prep[0], fake_dev, dealloc_rm=prev_prep[1])
                    _FakeTTNN.deallocate(prev_red_t)
                    k = f"wg_{idx - 1}"
                    _submit_buf(k, buf.reshape(-1))
                    d2h_entries.append((prev_wg, buf.shape, k))
                prev_wg, prev_red_t, prev_prep = wg, red_t, prep

            # Enqueue single-buffer remaining grads BEFORE finishing last Muon D2H
            rem_flat = np.zeros(3 * 1024, dtype=np.float32)
            for off_i, (nm, is_rep) in enumerate((("nr_0", False), ("dead_1", False), ("rep_2", True))):
                g = rem_in[nm]
                if g is not None:
                    s = g.arr.astype(np.float64).sum(axis=(0, 1)).reshape(-1)
                    if not is_rep:
                        s = s * scale
                    rem_flat[off_i * 1024:(off_i + 1) * 1024] = s.astype(np.float32)
            rem_t = _FakeShardedTensor(rem_flat.reshape(rm, cm, 1, 3 * 1024 // world), layout="ROW_MAJOR")
            rem_prep = mesh_dp.prepare_sharded_rm(rem_t)

            if prev_wg is not None:
                buf = mesh_dp.finish_sharded_rm(prev_prep[0], fake_dev, dealloc_rm=prev_prep[1])
                _FakeTTNN.deallocate(prev_red_t)
                k = f"wg_{len(xhost_wgs) - 1}"
                _submit_buf(k, buf.reshape(-1))
                d2h_entries.append((prev_wg, buf.shape, k))

            rem_buf = mesh_dp.finish_sharded_rm(rem_prep[0], fake_dev, dealloc_rm=rem_prep[1])
            _submit_buf("rem", rem_buf.reshape(-1))

            # Pipelined TCP wait -> H2D -> AG_axis1 per sub-group
            grad_out: dict[str, np.ndarray] = {}
            for wg, shp, k in d2h_entries:
                arr = _wait_scaled(k).reshape(shp)
                t_h2d = _fake_put_sharded(arr, None)
                # AG along axis 1 (cm) per row r
                for r in range(rm):
                    full_r = np.concatenate([t_h2d.arr[r, c] for c in range(cm)], axis=0)
                    for slot in wg.buckets:
                        grad_out[slot.names[r]] = full_r[slot.slot_off:slot.slot_off + slot.m].copy()
                _FakeTTNN.deallocate(t_h2d)

            rem_reduced = _wait_scaled("rem").reshape(-1)
            rem_out = {
                "nr_0": rem_reduced[0:1024].reshape(32, 32).copy(),
                "dead_1": rem_reduced[1024:2048].reshape(32, 32).copy(),
                "rep_2": rem_reduced[2048:3072].reshape(32, 32).copy(),
            }
            return grad_out, rem_out

        outs = _run_all_ranks(rings, _run_host)
        for nm, ref in ref_muon.items():
            assert np.array_equal(outs[0][0][nm].view(np.uint32), outs[1][0][nm].view(np.uint32))
            err = float(np.max(np.abs(outs[0][0][nm].astype(np.float64) - ref)))
            assert err < atol, f"{wire_dtype} muon {nm} err={err:.3e} >= {atol}"

        for nm, ref in ref_rem.items():
            assert np.array_equal(outs[0][1][nm].view(np.uint32), outs[1][1][nm].view(np.uint32))
            err = float(np.max(np.abs(outs[0][1][nm].astype(np.float64) - ref)))
            assert err < atol, f"{wire_dtype} rem {nm} err={err:.3e} >= {atol}"
        assert float(np.max(np.abs(outs[0][1]["dead_1"]))) == 0.0
    finally:
        for red in reducers:
            red.close()
        for ring in rings:
            ring.close()


# ---------------------------------------------------------------------------
# 4. TT_BIO_PARTIAL_BG + packed_u32_full bit-exact parity (mbs=4, K=1)
# ---------------------------------------------------------------------------


def test_partial_bg_and_packed_u32_bit_exact() -> None:
    """Partial-BG prepare + single-pass stack + finish_many_inplace + patch_local_latents_into is bit-exact."""
    from tt_bio.train.mesh_dp import stack_batches
    from tt_bio.train.rfd4_data import RFD4BatchBridge
    from tt_bio.train.rfd4_run import _single_pass_stack_rank_batches
    from tt_bio.train.spmd_trace import FactoryStaticSplit, SPMDPrefetcher

    world = 4
    mbs = 4
    n_tok = 32
    latent_dim = 8
    total_ex = world * mbs

    class _StubAE:
        def __call__(self, batch, noise=None):
            coords = batch["coords"]
            base = coords[:, :, 0, 0:1].expand(-1, -1, latent_dim) * 0.25
            if noise is not None:
                base = base + noise.to(torch.float32) * 0.1
            return {"z_latent": base}

    class XtLocalLatentsSeqFeat(torch.nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.d = d

        def get_dim(self) -> int:
            return self.d

        def forward(self, batch):
            return batch["x_t"]["local_latents"]

    class _MaskFeat(torch.nn.Module):
        def get_dim(self) -> int:
            return 4

        def forward(self, batch):
            m = batch["padding_mask"].to(torch.float32)
            return m.unsqueeze(-1).expand(-1, -1, 4)

    class _TimeFeat(torch.nn.Module):
        def get_dim(self) -> int:
            return 4

        def forward(self, batch):
            t = batch["t"]["bb_ca"].to(torch.float32)
            return t.unsqueeze(-1).unsqueeze(-1).expand(-1, int(batch["padding_mask"].shape[1]), 4)

    class _DummyFactory:
        def __init__(self, creators):
            self.feat_creators = creators
            tot = sum(c.get_dim() for c in creators)
            self.linear_out = SimpleNamespace(weight=torch.zeros((16, tot)))

        def apply_padding_mask(self, x, mask):
            return x * mask.to(x.dtype).unsqueeze(-1)

    glue = SimpleNamespace(
        cond_factory=_DummyFactory([_TimeFeat()]),
        init_repr_factory=_DummyFactory([_MaskFeat(), XtLocalLatentsSeqFeat(latent_dim)]),
    )
    fs = FactoryStaticSplit(glue)

    class _StubRP:
        misc_w = 0
        _can_pair_embed = True

        def encode_static_batch(self, _rank_bts, stacked=None):
            return None  # mirrors mbs=4 real behavior

        def encode_static(self, bt):
            k = int(bt["padding_mask"].shape[0])
            n = int(bt["padding_mask"].shape[1])
            bins = (bt["x_t"]["bb_ca"][:, :, 0].abs() * 10.0).to(torch.int32).clamp(0, 63)
            bins2d = bins.unsqueeze(2).expand(k, n, n).reshape(k, n * n)
            oh = torch.arange(n * n, dtype=torch.int32).remainder(16).unsqueeze(0).expand(k, n * n).contiguous()
            return SimpleNamespace(
                k=k, n=n, dedup=False, fallback_const=None,
                idx_onehot=[("large", oh)], idx_scalar=None, bins_step=bins2d.contiguous(),
                packed_u32=None,
            )

        def extract_pair_cond_feats(self, _stacked):
            return None

        def _pack_u32_from_pair_stacked(self, ps, encs):
            w = len(encs)
            k, n = encs[0].k, encs[0].n
            total = k * n * n
            bins = ps["bins"].reshape(w, total)
            oh = ps["onehot"][0][1].reshape(w, total)
            return bins.bitwise_or(oh.bitwise_left_shift(8)).reshape(w, total // 32, 32).contiguous()

    rng = np.random.default_rng(999)
    raw_examples = []
    for i in range(total_ex):
        n_valid = 20 + (i % 12)
        mask = torch.zeros((1, n_tok), dtype=torch.bool)
        mask[0, :n_valid] = True
        coords = torch.from_numpy(rng.standard_normal((1, n_tok, 37, 3)).astype(np.float32) * 5.0)
        raw_examples.append({
            "padding_mask": mask,
            "is_in_context_conditioning": torch.zeros((1, n_tok), dtype=torch.bool),
            "supports_local_latent": mask.clone(),
            "is_resolved_mask": mask.clone(),
            "coord_cond_mask": torch.zeros((1, n_tok), dtype=torch.bool),
            "molecule_iid": torch.ones((1, n_tok), dtype=torch.int16),
            "chain_iid": torch.ones((1, n_tok), dtype=torch.int16),
            "residue_type": torch.from_numpy(rng.integers(0, 20, size=(1, n_tok), dtype=np.int64)),
            "token_type": torch.zeros((1, n_tok), dtype=torch.int32),
            "tetrahedral_vertices": torch.full((1, n_tok, 4), -1, dtype=torch.int64),
            "coords": coords,
            "atom37_mask": torch.ones((1, n_tok, 37), dtype=torch.bool),
            "incident_bond_type_counts": torch.zeros((1, n_tok, 37, 10), dtype=torch.int16),
            "ground_truth_element": torch.ones((1, n_tok, 37), dtype=torch.int16) * 6,
            "charge": torch.zeros((1, n_tok, 37), dtype=torch.int16),
            "name": f"ex_{i}",
        })

    def _make_bridge():
        return RFD4BatchBridge(
            dataloader=list(raw_examples),
            ae_encoder=_StubAE(),
            exploration_k=1,
            seed=2026,
            latent_dim=latent_dim,
            sample_ae_noise=True,
        )

    bridge_a = _make_bridge()
    raws_a = [bridge_a.next_raw(step=0, example_idx=i) for i in range(total_ex)]
    prepped_a = bridge_a.prepare_many(raws_a, partial_corrupt=False)
    items_a, _ = bridge_a.finish_many(prepped_a)
    r_bts_a = [
        stack_batches([items_a[r * mbs + m][1] for m in range(mbs)])
        for r in range(world)
    ]
    pf_a = SPMDPrefetcher(fs, res_pair=_StubRP())
    pref_a = pf_a._compute(0, r_bts_a, skip_cand_meta=True)

    bridge_b = _make_bridge()
    raws_b = [bridge_b.next_raw(step=0, example_idx=i) for i in range(total_ex)]
    prepped_b = bridge_b.prepare_many(raws_b, partial_corrupt=True)
    raw_items_b = [e["result"] for e in prepped_b["entries"]]
    r_bts_b, st_all_b = _single_pass_stack_rank_batches([it[1] for it in raw_items_b], world, mbs)
    pf_b = SPMDPrefetcher(fs, res_pair=_StubRP())
    pref_b = pf_b._compute(0, r_bts_b, skip_cand_meta=True, use_inner=False, stacked_all=st_all_b)
    xt_ll_all, _ = bridge_b.finish_many_inplace(prepped_b, r_bts_b, world=world, mbs=mbs)
    assert fs.ir.can_patch_local_latents()
    mask_all = torch.cat([b["padding_mask"] for b in r_bts_b], dim=0)
    fs.ir.patch_local_latents_into(pref_b.ir_static, xt_ll_all, mask_all)

    for r in range(world):
        assert torch.equal(r_bts_a[r]["x_1"]["local_latents"], r_bts_b[r]["x_1"]["local_latents"])
        assert torch.equal(r_bts_a[r]["x_t"]["local_latents"], r_bts_b[r]["x_t"]["local_latents"])
        assert torch.equal(r_bts_a[r]["x_t"]["bb_ca"], r_bts_b[r]["x_t"]["bb_ca"])
    assert torch.equal(pref_a.ir_static, pref_b.ir_static)
    assert torch.equal(pref_a.cf_static_2d, pref_b.cf_static_2d)
    assert pref_b.pair_stacked is not None and pref_b.pair_stacked.get("packed_u32_full") is not None
    assert torch.equal(pref_a.pair_stacked["packed_u32_full"], pref_b.pair_stacked["packed_u32_full"])

    pf_a.close()
    pf_b.close()


# ---------------------------------------------------------------------------
# 5. _freeze_steady_gc eliminates Gen-2 stop-the-world GC pauses
# ---------------------------------------------------------------------------


def test_freeze_steady_gc_eliminates_gen2_pause() -> None:
    """Freezing 300k immortal containers drops Gen-2 gc.collect(2) from >10 ms to <5 ms."""
    from tt_bio.train.rfd4_run import _freeze_steady_gc

    orig_thresh = gc.get_threshold()
    immortal = [[i, {"k": i}] for i in range(150_000)]  # 300k container objects
    try:
        gc.collect()
        t0 = time.perf_counter()
        gc.collect(2)
        before_ms = (time.perf_counter() - t0) * 1e3

        frozen = _freeze_steady_gc(gen0=2000, gen1=25, gen2=25)
        assert frozen >= 300_000
        assert gc.get_threshold() == (2000, 25, 25)

        t1 = time.perf_counter()
        gc.collect(2)
        after_ms = (time.perf_counter() - t1) * 1e3
        assert after_ms < 5.0, f"post-freeze gc.collect(2) took {after_ms:.2f} ms (before={before_ms:.2f} ms)"
        assert after_ms < before_ms * 0.25
    finally:
        if hasattr(gc, "unfreeze"):
            gc.unfreeze()
        gc.set_threshold(*orig_thresh)
        del immortal
        gc.collect()


# ---------------------------------------------------------------------------
# 6. Sharded single-buffer rem xhost (RS/AG axis order) + win_pair headroom
# ---------------------------------------------------------------------------


def test_sharded_rem_single_buffer_xhost_rs_ag_axis_parity(monkeypatch) -> None:
    """Verify sharded nr (RS ax1->ax0, AG ax0->ax1) and rep (AG ax1->ax0) on non-square 4x2 mesh."""
    from tt_bio.rfd4 import opt_fused
    from tt_bio.train import spmd_rfd4
    from tt_bio.train.xhost import AsyncRingReducer

    rm, cm = 4, 2
    world = rm * cm
    host_world = 2
    scale = 1.0 / float(world)

    class _MeshArr:
        """Fake MeshDevice tensor holding [rm, cm, 1, 1, R, C] per-chip arrays."""

        def __init__(self, data: np.ndarray, layout: str = "TILE") -> None:
            self.data = np.asarray(data, dtype=np.float32)
            self.shape = tuple(int(d) for d in self.data.shape[2:])
            self.padded_shape = self.shape
            self.layout = layout
            self._alive = True

        def is_allocated(self) -> bool:
            return self._alive

        def cpu(self):
            return self

    class _ShardArr:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)
            self.shape = tuple(int(d) for d in self._arr.shape)
            self.padded_shape = self.shape

        def to_torch_with_padded_shape(self) -> torch.Tensor:
            return torch.from_numpy(self._arr.copy())

    class _FakeTT:
        float32 = "fp32"
        TILE_LAYOUT = "TILE"
        ROW_MAJOR_LAYOUT = "RM"
        DRAM_MEMORY_CONFIG = "DRAM"

        @staticmethod
        def Shape(dims):
            return tuple(int(d) for d in dims)

        @staticmethod
        def allocate_tensor_on_device(shp, _dtype, layout, _dev, _mc):
            return _MeshArr(np.zeros((rm, cm) + tuple(shp), dtype=np.float32), layout=layout)

        @staticmethod
        def to_layout(t, layout):
            return _MeshArr(t.data.copy(), layout=layout)

        @staticmethod
        def deallocate(t):
            t._alive = False

        @staticmethod
        def get_device_tensors(t):
            return [_ShardArr(t.data[r, c]) for r in range(rm) for c in range(cm)]

        @staticmethod
        def to_torch(s):
            return torch.from_numpy(s._arr.copy())

    def _fake_gather(entries, dst: _MeshArr):
        # Pack tile-major [rm, cm, total_tiles, 1024] into dst.data
        flat = dst.data.reshape(rm, cm, -1, 1024)
        for src, t_off, n_t in entries:
            if src is None:
                flat[:, :, t_off:t_off + n_t, :] = 0.0
            else:
                flat[:, :, t_off:t_off + n_t, :] = src.data.reshape(rm, cm, n_t, 1024)

    def _fake_scatter(src: _MeshArr, targets):
        flat = src.data.reshape(rm, cm, -1, 1024)
        for dst, t_off, n_t in targets:
            dst.data.reshape(rm, cm, n_t, 1024)[:] = flat[:, :, t_off:t_off + n_t, :]

    def _fake_put_sharded(tensor: torch.Tensor, _dev, **_kw):
        arr = tensor.detach().to(torch.float32).contiguous().numpy()
        return _MeshArr(arr.reshape(rm, cm, 1, 1, arr.shape[-2], arr.shape[-1]), layout="TILE")

    monkeypatch.setitem(sys.modules, "ttnn", _FakeTT)
    monkeypatch.setattr(opt_fused, "tile_pack_unpack_eligible", lambda *_a, **_kw: True)
    monkeypatch.setattr(opt_fused, "gather_pack_tiles_f32", _fake_gather)
    monkeypatch.setattr(opt_fused, "scatter_unpack_tiles_f32", _fake_scatter)
    monkeypatch.setattr(opt_fused, "_tile_count", lambda t: int(np.prod(t.shape)) // 1024)
    monkeypatch.setattr(spmd_rfd4, "put_sharded", _fake_put_sharded)

    class _Harness(spmd_rfd4.SPMDZero1Step):
        def __init__(self, m_bks, a_bks, rep_names):
            self.device = SimpleNamespace(shape=(rm, cm), get_num_devices=lambda: world)
            self.mshape = (rm, cm)
            self.world = world
            self.full_shape = (rm, cm)
            self.replicated_names = frozenset(rep_names)
            self.muon_sharder = None
            self.reducer = SimpleNamespace(scale=scale, num_links=2, force_linear=False)
            self.base_opt = SimpleNamespace(_muon_buckets=m_bks, _adam_buckets=a_bks)
            self._rem_grad_bufs = {}
            self._xh_rem_nr_buf = None

        def _rs_axis_fast(self, cur, axis, n_axis, _ring, _nl, *, scale=1.0):
            # Sum along axis and split dim=2 (rows) across n_axis ranks on that axis.
            s = cur.data.sum(axis=axis, keepdims=True) * float(scale)
            R = s.shape[4]
            part = R // n_axis
            out = np.empty((rm, cm, 1, 1, part, s.shape[5]), dtype=np.float32)
            for idx in range(n_axis):
                if axis == 1:
                    out[:, idx, :, :, :, :] = s[:, 0, :, :, idx * part:(idx + 1) * part, :]
                else:
                    out[idx, :, :, :, :, :] = s[0, :, :, :, idx * part:(idx + 1) * part, :]
            return _MeshArr(out, layout="TILE")

        def _ag_axis_fast(self, cur, axis, *, deallocate_input=True):
            n_axis = cm if axis == 1 else rm
            if axis == 1:
                gathered = np.concatenate([cur.data[:, c] for c in range(n_axis)], axis=3)
                out = np.broadcast_to(gathered[:, None], (rm, cm) + gathered.shape[1:]).copy()
            else:
                gathered = np.concatenate([cur.data[r, :] for r in range(n_axis)], axis=3)
                out = np.broadcast_to(gathered[None, :], (rm, cm) + gathered.shape[1:]).copy()
            if deallocate_input:
                cur._alive = False
            return _MeshArr(out, layout="TILE")

    bk_nr = SimpleNamespace(names=("nr_w0", "nr_w1"), canon=(1, 64, 64), k=2)
    bk_rep = SimpleNamespace(names=("rep_w0",), canon=(1, 64, 64), k=1)

    rng = np.random.default_rng(20261206)
    # Non-replicated differs across every chip; replicated is identical across chips on each host.
    host_nr0 = [rng.standard_normal((rm, cm, 1, 64, 64)).astype(np.float32) for _ in range(host_world)]
    host_nr1 = [rng.standard_normal((rm, cm, 1, 64, 64)).astype(np.float32) for _ in range(host_world)]
    host_rep0 = [
        np.broadcast_to(rng.standard_normal((1, 1, 1, 64, 64)).astype(np.float32), (rm, cm, 1, 64, 64)).copy()
        for _ in range(host_world)
    ]

    ref_nr0 = sum(x.sum(axis=(0, 1)) * scale for x in host_nr0).astype(np.float32)
    ref_nr1 = sum(x.sum(axis=(0, 1)) * scale for x in host_nr1).astype(np.float32)
    ref_rep0 = sum(x[0, 0] for x in host_rep0).astype(np.float32)

    rings = _spawn_rings(host_world, streams=4)
    reducers = [AsyncRingReducer(r) for r in rings]
    try:
        def _run_host(h: int, _ring):
            step = _Harness([], [bk_nr, bk_rep], rep_names=("rep_w0",))
            rem_in = {
                "nr_w0": _MeshArr(host_nr0[h]),
                "nr_w1": _MeshArr(host_nr1[h]),
                "rep_w0": _MeshArr(host_rep0[h]),
            }
            prep = step._reduce_remaining_single_buffer_xhost_enqueue(rem_in, set(), frozenset())
            assert prep is not None and prep["nr_sharded"] and prep["rep_sharded"]
            st = step._reduce_remaining_single_buffer_xhost_submit(prep, reducers[h])
            (_m_out, a_out), _ws, _hs = step._reduce_remaining_single_buffer_xhost_finish(st, reducers[h])
            return a_out[0][1].data, a_out[1][1].data

        outs = _run_all_ranks(rings, _run_host)
        for h in range(host_world):
            nr_out, rep_out = outs[h]
            # Every chip must hold identical reconstructed gradients matching the exact reference.
            for r in range(rm):
                for c in range(cm):
                    np.testing.assert_allclose(nr_out[r, c, 0:1], ref_nr0, rtol=1e-5, atol=1e-5)
                    np.testing.assert_allclose(nr_out[r, c, 1:2], ref_nr1, rtol=1e-5, atol=1e-5)
                    np.testing.assert_allclose(rep_out[r, c, 0:1], ref_rep0, rtol=1e-5, atol=1e-5)
            # Bit-exact across hosts.
            assert np.array_equal(outs[0][0].view(np.uint32), outs[1][0].view(np.uint32))
            assert np.array_equal(outs[0][1].view(np.uint32), outs[1][1].view(np.uint32))
    finally:
        for red in reducers:
            red.close()
        for r in rings:
            r.close()


def test_win_pair_hole_tuner_keeps_xhost_headroom(monkeypatch) -> None:
    """mbs=4 trace-hole auto-tuner clears win_pair (refused=0) on both dev-AE and no-AE runs."""
    from tt_bio.train.spmd_trace import SPMDMeshTracer

    for free_mib, want_hole in ((2574, 2416), (2576, 2416), (2586, 2432), (2588, 2432), (2607, 2432), (2619, 2432)):
        class _FakeTT:
            class BufferType:
                DRAM = "DRAM"

            @staticmethod
            def get_memory_view(_dev, _bt, _free=free_mib):
                return SimpleNamespace(
                    total_bytes_free_per_bank=_free << 20,
                    largest_contiguous_bytes_free_per_bank=_free << 20,
                )

        monkeypatch.setitem(sys.modules, "ttnn", _FakeTT)
        tracer = SPMDMeshTracer(SimpleNamespace(shape=(8, 4)), enabled=True, hole_per_bank=1850 << 20)
        tracer._tune_hole_for_win_pair(SimpleNamespace(shape=(4, 1, 256, 256)))
        assert tracer.hole_per_bank == (want_hole << 20)
        assert (free_mib - (tracer.hole_per_bank >> 20)) >= 152


def test_chunked_ag_unpack_bit_exact_and_bounded_dram() -> None:
    """_build_ag_chunks splits even single large buckets along k_shard with 0.0-ULP tile mapping."""
    from tt_bio.train.ccl import SPMDMuonBucketSlot
    from tt_bio.train.spmd_rfd4 import SPMDZero1Step

    rm, cm = 8, 4
    c_tiles = 8  # cols=256
    # Slot 0: giant (3072, 768) bucket with k_shard=6 (48 layers -> 453 MiB unsplit!)
    s_big = SPMDMuonBucketSlot(
        shape=(3072, 768),
        names=tuple(f"big_{i}" for i in range(48)),
        k_shard=6,
        k_pad=48,
        slot_off=0,
    )
    # Slot 1: partial bucket where len(names) < rm * k_shard (padded tail)
    s_part = SPMDMuonBucketSlot(
        shape=(768, 768),
        names=tuple(f"part_{i}" for i in range(13)),
        k_shard=2,
        k_pad=16,
        slot_off=0,
    )
    nt_big = (3072 // 32) * (768 // 32)
    nt_part = (768 // 32) * (768 // 32)
    meta = {
        "c_tiles": c_tiles,
        "cols": c_tiles * 32,
        "slot_layout": [
            (s_big, 0, nt_big, 6 * nt_big),
            (s_part, 6 * nt_big, nt_part, 2 * nt_part),
        ],
    }

    dummy = SimpleNamespace(mshape=(rm, cm))
    max_b = 160 * 1024 * 1024
    chunks = SPMDZero1Step._build_ag_chunks(dummy, meta, max_b)
    assert len(chunks) >= 3  # 453 MiB big bucket must be split into <= 160 MiB chunks

    # Simulate rank-r sh_master tiles with unique tile IDs and verify exact 1-to-1 reconstruction.
    sh_data = {}
    for slot, _, nt_p, nt_sh in meta["slot_layout"]:
        arr = np.empty((rm, nt_sh), dtype=np.int64)
        for r in range(rm):
            for j in range(slot.k_shard):
                base = (hash(slot.shape) & 0xFFFF) * 10_000_000 + (r * slot.k_shard + j) * 100_000
                arr[r, j * nt_p:(j + 1) * nt_p] = base + np.arange(nt_p, dtype=np.int64)
        sh_data[slot.shape] = arr

    reconstructed = {}
    for ch in chunks:
        assert rm * ch["c_blk"] * 4096 <= max_b
        assert ch["c_rows"] % (32 * cm) == 0
        # Pack per-rank local_blk
        local_blk = np.full((rm, ch["c_blk"]), -1, dtype=np.int64)
        for slot, j0, j1, nt_p, dst_off in ch["items"]:
            n_t = (j1 - j0) * nt_p
            local_blk[:, dst_off:dst_off + n_t] = sh_data[slot.shape][:, j0 * nt_p:j0 * nt_p + n_t]
        if ch["c_blk"] > ch["c_raw"]:
            local_blk[:, ch["c_raw"]:ch["c_blk"]] = 0
        # AG_axis0 concatenates along axis 0 -> 1D tile stream of length rm * c_blk
        full = local_blk.reshape(-1)
        # Scatter unpack
        for slot, j0, j1, nt_p, dst_off in ch["items"]:
            for r in range(rm):
                for j in range(j0, j1):
                    i = r * slot.k_shard + j
                    if i < len(slot.names):
                        nm = slot.names[i]
                        assert nm not in reconstructed, f"duplicate unpack for {nm}"
                        off = r * ch["c_blk"] + dst_off + (j - j0) * nt_p
                        reconstructed[nm] = full[off:off + nt_p].copy()

    # Every parameter reconstructed with exact bit-identical tiles!
    assert len(reconstructed) == len(s_big.names) + len(s_part.names)
    for slot, _, nt_p, _ in meta["slot_layout"]:
        for i, nm in enumerate(slot.names):
            r = i // slot.k_shard
            j = i % slot.k_shard
            expected = sh_data[slot.shape][r, j * nt_p:(j + 1) * nt_p]
            np.testing.assert_array_equal(reconstructed[nm], expected)


def test_shm_pack_unpack_torch_and_numpy_writable() -> None:
    """_pack_tensors_to_shm/_unpack_tensors_from_shm round-trips torch + numpy arrays as writable views."""
    from multiprocessing import shared_memory
    from tt_bio.train.rfd4_run import _pack_tensors_to_shm, _unpack_tensors_from_shm

    shm = shared_memory.SharedMemory(create=True, size=4 << 20)
    try:
        t_f32 = torch.randn(4, 16, 32, dtype=torch.float32)
        t_bf16 = torch.randn(4, 16, 32, dtype=torch.bfloat16)
        t_empty = torch.empty((0, 4), dtype=torch.float32)
        a_f64 = np.random.default_rng(7).standard_normal((4, 1, 16, 32)).astype(np.float64)
        a_empty = np.empty((0, 3), dtype=np.float32)
        obj = {"t": [t_f32, t_bf16, t_empty], "np": (a_f64, a_empty), "meta": {"step": 3}}
        state = [0]
        desc = _pack_tensors_to_shm(obj, shm.buf, state)
        out = _unpack_tensors_from_shm(desc, shm.buf)
        assert torch.equal(out["t"][0], t_f32)
        assert torch.equal(out["t"][1], t_bf16)
        assert out["t"][2].shape == (0, 4)
        assert np.array_equal(out["np"][0], a_f64)
        assert out["np"][1].shape == (0, 3)
        assert out["meta"] == {"step": 3}
        # Writable in-place copy (required by finish_many_inplace)
        out["t"][0].zero_()
        assert float(out["t"][0].abs().max()) == 0.0
        del out
    finally:
        shm.close()
        shm.unlink()


def test_finish_many_inplace_bit_exact_with_numpy() -> None:
    """Vectorized PyTorch float64 corruption in finish_many_inplace matches NumPy bit-for-bit."""
    from tt_bio.train.rfd4_data import RFD4BatchBridge

    world, mbs, K, N, D = 4, 2, 1, 16, 8
    M = world * mbs
    rng = np.random.default_rng(123)
    z_np = rng.standard_normal((M, N, D)).astype(np.float32)
    emit_ll = (rng.random((M, K, N)) > 0.15).astype(np.float64)
    t_ll = rng.random((M, K)).astype(np.float64)
    x0_ll = rng.standard_normal((M, K, N, D)).astype(np.float64)

    class _FakeAE:
        def encode_prepared(self, _prepped, noise=None):
            return {"z_latent": torch.from_numpy(z_np.copy())}

    bridge = object.__new__(RFD4BatchBridge)
    bridge.ae_encoder = _FakeAE()
    bridge.latent_dim = D
    bridge.exploration_k = K

    rank_bts = [
        {
            "x_1": {"local_latents": torch.zeros((mbs * K, N, D), dtype=torch.float32)},
            "x_t": {"local_latents": torch.zeros((mbs * K, N, D), dtype=torch.float32)},
        }
        for _ in range(world)
    ]
    prepped = {
        "entries": [],
        "batched_ae": {
            "indices": list(range(M)),
            "N": N,
            "noise": None,
            "prepped": object(),
            "ll_stacked": {"emit_ll": emit_ll, "t_ll": t_ll, "x0_ll": x0_ll},
        },
    }
    xt_all, _ = bridge.finish_many_inplace(prepped, rank_bts, world=world, mbs=mbs)

    z_f64 = z_np.astype(np.float64)[:, None, :, :]
    emit_e = emit_ll[..., None]
    t_e = t_ll[:, :, None, None]
    ref_x1 = torch.from_numpy((z_f64 * emit_e).astype(np.float32)).reshape(world, mbs * K, N, D)
    ref_xt = torch.from_numpy((((1.0 - t_e) * x0_ll + t_e * (z_f64 * emit_e)) * emit_e).astype(np.float32))
    assert torch.equal(xt_all, ref_xt.reshape(world * mbs * K, N, D))
    for r in range(world):
        assert torch.equal(rank_bts[r]["x_1"]["local_latents"], ref_x1[r])
        assert torch.equal(rank_bts[r]["x_t"]["local_latents"], ref_xt.reshape(world, mbs * K, N, D)[r])


def test_unified_xhost_chunks_bit_exact_and_balanced() -> None:
    """Balanced unified-chunked RS_2D + 7-host xhost + AG1 + scatter_unpack matches exact global sum."""
    from tt_bio.train.ccl import SPMDMuonBucketSlot
    from tt_bio.train.spmd_rfd4 import SPMDZero1Step

    rm, cm = 8, 4
    world = rm * cm
    H = 7  # 7-Galaxy production ring (non-power-of-two scale = 1 / 224)
    c_tiles = 8
    s_big = SPMDMuonBucketSlot(
        shape=(3072, 768),
        names=tuple(f"big_{i}" for i in range(48)),
        k_shard=6,
        k_pad=48,
        slot_off=0,
    )
    s_part = SPMDMuonBucketSlot(
        shape=(768, 768),
        names=tuple(f"part_{i}" for i in range(13)),
        k_shard=2,
        k_pad=16,
        slot_off=0,
    )
    # Use small tile payloads (4 floats/tile) to test exact tile index mapping + 7-host sum fast.
    nt_big = 12   # 12 tiles per param (total 72 local tiles)
    nt_part = 5   # 5 tiles per param (total 10 local tiles)
    meta = {
        "c_tiles": c_tiles,
        "cols": c_tiles * 32,
        "slot_layout": [
            (s_big, 0, nt_big, 6 * nt_big),
            (s_part, 6 * nt_big, nt_part, 2 * nt_part),
        ],
    }
    dummy = SimpleNamespace(mshape=(rm, cm))
    # Cap at 32 local tiles per chunk -> forces splitting s_big across multiple chunks AND packing s_part!
    max_b = rm * 32 * 4096
    chunks = SPMDZero1Step._build_ag_chunks(dummy, meta, max_b)
    assert len(chunks) >= 3
    for ch in chunks:
        assert ch["c_blk"] <= 32
        assert ch["c_blk"] % (cm * c_tiles) == 0

    rng = np.random.default_rng(2026)
    disabled = {"big_5", "part_3"}
    # Per-host, per-(r_chip, c_chip) gradients: [H, rm, cm, nt]
    grads_by_name = {}
    for slot, _, nt_p, _ in meta["slot_layout"]:
        for nm in slot.names:
            grads_by_name[nm] = rng.standard_normal((H, rm, cm, nt_p)).astype(np.float32)

    scale = np.float32(1.0 / (world * H))
    sh_bufs_f32 = {
        slot.shape: np.full((H, rm, cm, nt_sh), np.nan, dtype=np.float32)
        for slot, _, _, nt_sh in meta["slot_layout"]
    }
    sh_bufs_bf16 = {
        slot.shape: np.full((H, rm, cm, nt_sh), np.nan, dtype=np.float32)
        for slot, _, _, nt_sh in meta["slot_layout"]
    }

    for ch in chunks:
        c_raw = int(ch["c_raw"])
        c_blk = int(ch["c_blk"])
        q_tiles = c_blk // cm
        # Pack per host & per chip: [H, rm_chip, cm_chip, cm * rm * q_tiles]
        packed = np.zeros((H, rm, cm, cm * rm * q_tiles), dtype=np.float32)
        for r in range(rm):
            for slot, j0, j1, nt_p, dst_t_off in ch["items"]:
                for j in range(j0, j1):
                    idx = r * slot.k_shard + j
                    if idx >= slot.k:
                        continue
                    nm = slot.names[idx]
                    if nm in disabled:
                        continue
                    g = grads_by_name[nm]
                    cur = dst_t_off + (j - j0) * nt_p
                    rem = nt_p
                    t_off = 0
                    while rem > 0:
                        q = cur // q_tiles
                        q_off = cur - q * q_tiles
                        piece = min(rem, q_tiles - q_off)
                        poff = (q * rm + r) * q_tiles + q_off
                        packed[:, :, :, poff:poff + piece] = g[:, :, :, t_off:t_off + piece]
                        cur += piece
                        t_off += piece
                        rem -= piece
        # RS(ax1, cm): split along cm chunks of (rm * q_tiles), sum over cm_chip
        s1 = packed.reshape(H, rm, cm, cm, rm * q_tiles).sum(axis=2)  # [H, rm_chip, c_chip=q, rm*q_tiles]
        # RS(ax0, rm): split along rm chunks of q_tiles, sum over rm_chip
        s0 = s1.reshape(H, rm, cm, rm, q_tiles).sum(axis=1)  # [H, c_chip, r_chip, q_tiles]
        s0 = np.transpose(s0, (0, 2, 1, 3))  # [H, r_chip, c_chip, q_tiles]

        # xhost fp32 sum across H hosts + AG(ax1) + scale
        s0_f32_sum = np.broadcast_to(s0.sum(axis=0, keepdims=True), s0.shape)
        rb_f32 = np.broadcast_to(
            s0_f32_sum.reshape(H, rm, 1, cm * q_tiles), (H, rm, cm, cm * q_tiles)
        ) * scale

        # xhost bf16 sum across H hosts (sequential ring sum) + AG(ax1) + scale
        s0_bf16 = torch.from_numpy(s0.copy()).to(torch.bfloat16)
        acc_bf16 = s0_bf16[0].clone()
        for h in range(1, H):
            acc_bf16.add_(s0_bf16[h])
        s0_bf16_sum = np.broadcast_to(acc_bf16.to(torch.float32).numpy()[None], s0.shape)
        rb_bf16 = np.broadcast_to(
            s0_bf16_sum.reshape(H, rm, 1, cm * q_tiles), (H, rm, cm, cm * q_tiles)
        ) * scale

        # Scatter unpack into persistent _sh_grad_bufs at dst_tile_off = j0 * nt_p
        for slot, j0, j1, nt_p, dst_t_off in ch["items"]:
            n_t = (j1 - j0) * nt_p
            sh_bufs_f32[slot.shape][:, :, :, j0 * nt_p:j0 * nt_p + n_t] = rb_f32[:, :, :, dst_t_off:dst_t_off + n_t]
            sh_bufs_bf16[slot.shape][:, :, :, j0 * nt_p:j0 * nt_p + n_t] = rb_bf16[:, :, :, dst_t_off:dst_t_off + n_t]

    # Verify every shard slot matches exact global sum across all 7 * 32 = 224 chips!
    for slot, _, nt_p, _ in meta["slot_layout"]:
        for r in range(rm):
            for j in range(slot.k_shard):
                idx = r * slot.k_shard + j
                got_f32 = sh_bufs_f32[slot.shape][:, r, :, j * nt_p:(j + 1) * nt_p]
                got_bf16 = sh_bufs_bf16[slot.shape][:, r, :, j * nt_p:(j + 1) * nt_p]
                if idx >= slot.k or slot.names[idx] in disabled:
                    np.testing.assert_array_equal(got_f32, 0.0)
                    np.testing.assert_array_equal(got_bf16, 0.0)
                else:
                    ref = grads_by_name[slot.names[idx]].astype(np.float64).sum(axis=(0, 1, 2)) / (world * H)
                    np.testing.assert_allclose(got_f32, np.broadcast_to(ref, got_f32.shape), rtol=1e-5, atol=1e-6)
                    np.testing.assert_allclose(got_bf16, np.broadcast_to(ref, got_bf16.shape), rtol=2e-2, atol=2e-2)
                    # Bit-identical across all 7 hosts and all 4 columns!
                    for h in range(1, H):
                        np.testing.assert_array_equal(got_f32[h], got_f32[0])
                        np.testing.assert_array_equal(got_bf16[h], got_bf16[0])
                    for c in range(1, cm):
                        np.testing.assert_array_equal(got_f32[:, c], got_f32[:, 0])
                        np.testing.assert_array_equal(got_bf16[:, c], got_bf16[:, 0])


def test_device_winner_glue_row_const_cf_exact_fwd_bwd() -> None:
    """2D row-constant cf MLP + final mask broadcast matches full 3D [B, N, D] fwd & bwd exactly."""
    torch.manual_seed(42)
    B, N, D_in, D, H = 4, 64, 48, 32, 64
    # Variable padding masks including an all-zero padded row to verify edge case.
    mask = torch.zeros(B, N, 1)
    mask[0, :40] = 1.0
    mask[1, 5:55] = 1.0
    mask[2, :64] = 1.0
    # mask[3] is all zeros!
    ones_m = (mask[:, :, 0] > 0.5).any(dim=-1, keepdim=True).float()  # [B, 1]

    # Dynamic global embedding broadcast to [B, N, 8] + static row-constant features
    emb_w = torch.randn(10, 8, requires_grad=True)
    idx = torch.tensor([1, 4, 7, 2])
    cf_dyn_ref = emb_w[idx].unsqueeze(1).expand(B, N, 8) * mask
    cf_dyn_ref.retain_grad()
    cf_static_2d = torch.randn(B, D_in) * ones_m
    cf_3d = cf_static_2d.unsqueeze(1).expand(B, N, D_in).clone() * mask
    cf_3d[:, :, :8] = cf_dyn_ref.detach()
    cf_2d = cf_static_2d.clone()
    cf_2d[:, :8] = emb_w[idx].detach() * ones_m

    w_cf = (torch.randn(D, D_in, dtype=torch.float64) / math.sqrt(D_in)).requires_grad_(True)
    w_t1_1 = (torch.randn(2 * H, D, dtype=torch.float64) / math.sqrt(D)).requires_grad_(True)
    w_t1_2 = (torch.randn(D, H, dtype=torch.float64) / math.sqrt(H)).requires_grad_(True)
    w_t2_1 = (torch.randn(2 * H, D, dtype=torch.float64) / math.sqrt(D)).requires_grad_(True)
    w_t2_2 = (torch.randn(D, H, dtype=torch.float64) / math.sqrt(H)).requires_grad_(True)
    dc_out = torch.randn(B, N, D, dtype=torch.float64)
    mask = mask.double()
    ones_m = ones_m.double()
    emb_w = emb_w.detach().double().requires_grad_(True)
    cf_dyn_ref = emb_w[idx].unsqueeze(1).expand(B, N, 8) * mask
    cf_dyn_ref.retain_grad()
    cf_static_2d = cf_static_2d.double()
    cf_3d = cf_static_2d.unsqueeze(1).expand(B, N, D_in).clone() * mask
    cf_3d[:, :, :8] = cf_dyn_ref.detach()
    cf_2d = cf_static_2d.clone()
    cf_2d[:, :8] = emb_w[idx].detach() * ones_m

    def _swiglu_tr(x, w1, w2, m=None):
        h = x @ w1.t()
        a, g = h[..., :H], h[..., H:]
        out = (g * torch.sigmoid(g) * a) @ w2.t()
        return out * m if m is not None else out

    # Reference 3D path (expand before linear_out + transition_c_1 + transition_c_2)
    c0_r = (cf_3d @ w_cf.t()) * mask
    c1_r = _swiglu_tr(c0_r, w_t1_1, w_t1_2, mask)
    c2_r = _swiglu_tr(c1_r, w_t2_1, w_t2_2, mask)
    c0_r_in = cf_3d.clone().requires_grad_(True)
    c2_r2 = _swiglu_tr(_swiglu_tr((c0_r_in @ w_cf.t()) * mask, w_t1_1, w_t1_2, mask), w_t2_1, w_t2_2, mask)
    (c2_r2 * dc_out).sum().backward()
    ref_grads = [w.grad.clone() for w in (w_cf, w_t1_1, w_t1_2, w_t2_1, w_t2_2)]
    d_cf_3d = c0_r_in.grad[:, :, :8].clone()
    torch.autograd.backward([cf_dyn_ref], [d_cf_3d])
    ref_emb_g = emb_w.grad.clone()

    for w in (w_cf, w_t1_1, w_t1_2, w_t2_1, w_t2_2, emb_w):
        w.grad = None

    # Fast 2D row-constant path (compute at [B, 1, D], broadcast+mask once at end; sum dc_out in bwd)
    cf_1 = cf_2d.unsqueeze(1).clone().requires_grad_(True)
    c0_f = cf_1 @ w_cf.t()
    c1_f = _swiglu_tr(c0_f, w_t1_1, w_t1_2, None)
    c2_1 = _swiglu_tr(c1_f, w_t2_1, w_t2_2, None)
    c2_f = c2_1 * mask
    torch.testing.assert_close(c2_f, c2_r, rtol=1e-12, atol=1e-12)

    dc_red = (dc_out * mask).sum(dim=1, keepdim=True)
    (c2_1 * dc_red).sum().backward()
    fast_grads = [w.grad.clone() for w in (w_cf, w_t1_1, w_t1_2, w_t2_1, w_t2_2)]
    for fg, rg in zip(fast_grads, ref_grads):
        torch.testing.assert_close(fg, rg, rtol=1e-12, atol=1e-12)

    # Scatter [B, 1, 8] grad to first valid token for dynamic embedding backprop
    cf_dyn_f = emb_w[idx].unsqueeze(1).expand(B, N, 8) * mask
    m_bool = mask[:, :, 0] > 0.5
    has_v = m_bool.any(dim=-1)
    first_i = m_bool.to(torch.int64).argmax(dim=-1)
    g_cf = torch.zeros((B, N, 8), dtype=cf_dyn_f.dtype)
    ex_v = torch.arange(B)[has_v]
    g_cf[ex_v, first_i[has_v]] = cf_1.grad[ex_v, 0, :8]
    torch.autograd.backward([cf_dyn_f], [g_cf])
    torch.testing.assert_close(emb_w.grad, ref_emb_g, rtol=1e-12, atol=1e-12)


def test_subprocess_ring_reducer_zero_copy_parity() -> None:
    """SubprocessRingReducer matches AsyncRingReducer bit-for-bit on SHM zero-copy + scratch fp32/bf16."""
    import concurrent.futures
    import socket
    from tt_bio.train.xhost import AsyncRingReducer, SubprocessRingReducer, sync_step_finite

    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    hosts = [("127.0.0.1", _free_port()), ("127.0.0.1", _free_port())]
    rng = np.random.default_rng(1234)
    f0 = rng.standard_normal(4096).astype(np.float32)
    f1 = rng.standard_normal(4096).astype(np.float32)
    b0 = torch.from_numpy(rng.standard_normal((8, 64)).astype(np.float32)).to(torch.bfloat16)
    b1 = torch.from_numpy(rng.standard_normal((8, 64)).astype(np.float32)).to(torch.bfloat16)
    s0 = rng.standard_normal(512).astype(np.float32)
    s1 = rng.standard_normal(512).astype(np.float32)

    def _run_rank(rank: int):
        ring = SubprocessRingReducer(rank, hosts, timeout=30.0, streams=2, shm_mib=16, torch_threads=1)
        try:
            assert isinstance(ring, AsyncRingReducer)
            # 1) Zero-copy SHM fp32 in-place
            tf = ring.alloc_shared_tensor("f32", (4096,), torch.float32)
            tf.copy_(torch.from_numpy(f0 if rank == 0 else f1))
            ring.submit("k_f32", tf.numpy(), in_place=True)
            # 2) Zero-copy SHM bf16 in-place
            tb = ring.alloc_shared_tensor("bf16", (8, 64), torch.bfloat16)
            tb.copy_(b0 if rank == 0 else b1)
            ring.submit_bf16("k_bf16", tb.view(torch.uint16).numpy(), in_place=True)
            # 3) Non-SHM scratch fallback (out-of-place & in-place)
            sc = (s0 if rank == 0 else s1).copy()
            ring.submit("k_sc", sc, in_place=True)
            out_f = ring.wait("k_f32")
            out_b = ring.wait("k_bf16")
            out_s = ring.wait("k_sc")
            ring.check_equal(b"\x01\x23\x45\x67\x89\xab\xcd\xef")
            # Verify worker error propagation (6-tuple unpack) on digest mismatch
            try:
                ring.check_equal(b"\x00\x00\x00\x00\x00\x00\x00\x00" if rank == 0 else b"\xff\xff\xff\xff\xff\xff\xff\xff")
                assert False, "expected RuntimeError on digest mismatch"
            except RuntimeError as exc:
                assert "diverged" in str(exc).lower()
            ok = sync_step_finite(True, ring)
            assert ok is True
            assert ring.bytes_sent > 0 and ring.bytes_recv > 0
            return out_f.copy(), out_b.copy(), out_s.copy(), tf.clone(), tb.clone()
        finally:
            ring.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fut0 = ex.submit(_run_rank, 0)
        fut1 = ex.submit(_run_rank, 1)
        r0 = fut0.result(timeout=30.0)
        r1 = fut1.result(timeout=30.0)

    # Bit-identical across ranks & exact mathematical match
    assert np.array_equal(r0[0], r1[0])
    assert np.array_equal(r0[1], r1[1])
    assert np.array_equal(r0[2], r1[2])
    assert np.array_equal(r0[0], f0 + f1)
    assert np.array_equal(r0[2], s0 + s1)
    exp_bf16 = (b0.float() + b1.float()).to(torch.bfloat16).view(torch.uint16).numpy()
    assert np.array_equal(r0[1], exp_bf16)
    assert torch.equal(r0[3], torch.from_numpy(f0 + f1))
    assert torch.equal(r0[4].view(torch.uint16), torch.from_numpy(exp_bf16))


def test_encoder_features_into_bit_exact() -> None:
    """``encoder_features_into`` matches ``encoder_features`` bit-for-bit across bf16/fp32 and bool/float masks."""
    from tt_bio.rfd4 import ae_fold as AF

    torch.manual_seed(7)
    B, N = 8, 32
    emb = {
        "0.embedding.weight": torch.randn(64, 32),
        "5.element_embedding.weight": torch.randn(120, 16),
        "5.charge_embedding.weight": torch.randn(11, 16),
    }
    for pad_dtype in (torch.bool, torch.float32):
        pad = (torch.rand(B, N) > 0.25)
        if pad_dtype == torch.float32:
            pad = pad.float() * 0.5
        batch = {
            "atom37_mask": (torch.rand(B, N, 37) > 0.6),
            "coords_nm": torch.randn(B, N, 37, 3),
            "chain_iid": torch.randint(0, 4, (B, N)),
            "incident_bond_type_counts": torch.randint(0, 4, (B, N, 37, 2)).float(),
            "ground_truth_element": torch.randint(0, 120, (B, N, 37)),
            "charge": torch.randint(-8, 12, (B, N, 37)),
            "token_type": torch.randint(0, 64, (B, N)),
            "padding_mask": pad,
        }
        ref = AF.encoder_features(batch, emb)
        F_tot = ref.shape[-1]
        for out_dt in (torch.float32, torch.bfloat16):
            out = torch.empty((B, N, F_tot + 13), dtype=out_dt)
            AF.encoder_features_into(batch, emb, out[:, :, :F_tot])
            assert torch.equal(out[:, :, :F_tot], ref.to(out_dt)), f"mismatch for pad={pad_dtype}, out={out_dt}"


def test_static_snapshot_build_into_bit_exact() -> None:
    """``_StaticOneFactorySnapshot.build_static_template_into`` matches per-feature masking bit-for-bit."""
    from tt_bio.train.spmd_trace import _StaticOneFactorySnapshot

    class _FakeFC:
        def __init__(self, key: str, scale: float):
            self.key = key
            self.scale = scale

        def __call__(self, batch):
            return batch[self.key] * self.scale

    class _FakeOne:
        def __init__(self):
            self.static_specs = [(_FakeFC("a", 1.5), 0, 4), (_FakeFC("b", -0.25), 6, 10)]
            self.total_dim = 12
            self._probed = True

    torch.manual_seed(11)
    B, N = 4, 16
    mask = (torch.rand(B, N) > 0.3)
    batch = {
        "padding_mask": mask,
        "a": torch.randn(B, N, 4, dtype=torch.bfloat16),
        "b": torch.randn(B, N, 4, dtype=torch.float32),
    }
    snap = _StaticOneFactorySnapshot(_FakeOne())
    got = snap.build_static_template(batch, pad_to=16)
    ref = torch.zeros((B, N, 16), dtype=torch.float32)
    m_f = mask.to(torch.float32).unsqueeze(-1)
    ref[:, :, 0:4] = (batch["a"] * 1.5).float() * m_f
    ref[:, :, 6:10] = (batch["b"] * (-0.25)).float() * m_f
    assert torch.equal(got, ref)


def test_tcp_ring_6rank_adaptive_l2_bf16_parity() -> None:
    """6-rank TcpRingAllReduce with adaptive L2-resident acc_chunk_bytes is bit-identical across all 6 ranks."""
    import concurrent.futures
    import socket
    from tt_bio.train.xhost import TcpRingAllReduce

    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    H = 6
    hosts = [("127.0.0.1", _free_port()) for _ in range(H)]
    rng = np.random.default_rng(2026)
    # Large enough (>3 MiB bf16 across 6 ranks * 2 streams -> >256 KiB/slice) to exercise L2 sub-chunking
    n_elems = 1_572_864
    inputs = [
        torch.from_numpy(rng.standard_normal(n_elems).astype(np.float32)).to(torch.bfloat16).view(torch.uint16).numpy()
        for _ in range(H)
    ]

    def _run_rank(r: int):
        ring = TcpRingAllReduce(r, hosts, timeout=30.0, streams=2)
        try:
            buf = inputs[r].copy()
            ring.allreduce_sum_bf16(buf, in_place=True)
            return buf
        finally:
            ring.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=H) as ex:
        res = [f.result(timeout=60.0) for f in [ex.submit(_run_rank, r) for r in range(H)]]
    for r in range(1, H):
        assert np.array_equal(res[0], res[r]), f"rank {r} diverged from rank 0"
    # Verify numerical accuracy against fp32 reference sum
    ref_f32 = sum(torch.from_numpy(a).view(torch.bfloat16).float() for a in inputs)
    got_f32 = torch.from_numpy(res[0]).view(torch.bfloat16).float()
    assert float((got_f32 - ref_f32).abs().max().item()) <= 0.15






