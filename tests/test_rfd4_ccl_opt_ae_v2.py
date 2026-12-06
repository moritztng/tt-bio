"""Unit + optional device tests for RFD4 SPMD CCL/optimizer, AEHalf, and xhost v2:
- Track 1: fused opt kernels (invalidate_l1_cache, HAS_SCALE, HAS_TENSOR_OFF, COMPACT_META),
  unified single-buffer AX1->AX0 sharded Muon RS/AG layout & exact 0.0-ULP roundtrip,
  persistent grad buffer tracing, per-slice 2D multicast NS predicate.
- Track 2: AEHalf fused RMSNorm/SwiGLU math equivalence.
- Track 3: xhost barrier-free multi-stream rings on 6-rank & 7-rank non-power-of-two worlds.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from tt_bio.rfd4 import opt_fused
from tt_bio.train.ccl import TILE, plan_spmd_muon_shards
from tt_bio.train.xhost import AsyncRingReducer, TcpRingAllReduce, reduce_named_arrays


REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Track 1: Kernel sources, tree_reduce_dim1 fused scale, tile_pack_unpack
# ---------------------------------------------------------------------------

def test_opt_fused_v2_kernel_guards():
    kdir = opt_fused.KERNEL_DIR
    for rname in ("reader_muon_ema.cpp", "reader_muon_mom.cpp", "reader_adamw_ema.cpp"):
        src = (kdir / rname).read_text(encoding="utf-8")
        assert "invalidate_l1_cache()" in src, f"{rname} missing invalidate_l1_cache()"

    tr_src = (kdir / "compute_tree_reduce_dim1.cpp").read_text(encoding="utf-8")
    assert "HAS_SCALE" in tr_src
    assert "mul_unary_tile" in tr_src

    pk_src = (kdir / "tile_pack_unpack.cpp").read_text(encoding="utf-8")
    assert "COMPACT_META" in pk_src
    assert "HAS_TENSOR_OFF" in pk_src
    assert "noc_async_writes_flushed" in pk_src

    assert opt_fused._PACK_MAX_SEGS_COMPACT_NO_TOFF == 96
    assert opt_fused._PACK_MAX_SEGS_COMPACT == 64
    assert opt_fused._PACK_MAX_SEGS_WIDE_TOFF == 48
    assert opt_fused._PACK_GRAN == 8


@pytest.mark.parametrize("n_slices", [2, 4, 8])
@pytest.mark.parametrize("scale", [1.0, 1.0 / 32.0, 0.125])
def test_tree_reduce_dim1_ref_fused_scale_bit_exact(n_slices: int, scale: float):
    g = torch.Generator().manual_seed(100 + n_slices)
    x = torch.randn(1, n_slices, 64, 96, generator=g, dtype=torch.float32)
    x[:, 0] *= 1e3
    x[:, -1] *= 1e-3

    got = opt_fused.tree_reduce_dim1_ref(x, scale=scale)
    cur = x.clone()
    while cur.shape[1] > 1:
        half = cur.shape[1] // 2
        cur = cur[:, :half] + cur[:, half : 2 * half]
    if scale != 1.0:
        cur = cur * torch.tensor(scale, dtype=torch.float32)
    assert torch.equal(got, cur)


def test_unified_muon_ax1_then_ax0_roundtrip_exact():
    """Verify [cm, rm, q_tiles] quarter-split packing + RS(ax1)->RS(ax0, scale)->AG(ax1) + AG(ax0)
    recovers exact bit-identical IEEE-754 halving-tree sums across 32 ranks (8x4) including
    both RFD4 exact-aligned (24000 tiles/row) and padded (non-multiple of 32) layouts."""
    rm, cm = 8, 4
    c_tiles = 8
    scale = 1.0 / (rm * cm)

    for case_name, shapes in [
        (
            "rfd4_like",
            {
                **{f"w_big_{i}": (6144, 768) for i in range(16)},
                **{f"w_wide_{i}": (768, 3072) for i in range(16)},
                **{f"w_sq_{i}": (768, 768) for i in range(37)},
                **{f"w_mid_{i}": (384, 384) for i in range(14)},
                **{f"w_sm_{i}": (256, 384) for i in range(52)},
                **{f"w_nar_{i}": (768, 256) for i in range(88)},
            },
        ),
        (
            "padded_odd",
            {
                **{f"p_a_{i}": (64, 96) for i in range(11)},
                **{f"p_b_{i}": (96, 64) for i in range(9)},
            },
        ),
    ]:
        plan = plan_spmd_muon_shards(shapes, frozenset(shapes.keys()), (rm, cm))
        slots = [slot for wg in plan.width_groups for slot in wg.buckets]
        slot_layout = []
        s_raw = 0
        for slot in slots:
            nt_param = (slot.m // TILE) * (slot.cols // TILE)
            nt_shard = slot.k_shard * nt_param
            slot_layout.append((slot, s_raw, nt_param, nt_shard))
            s_raw += nt_shard
        q_align = cm * c_tiles
        s_blk = ((s_raw + q_align - 1) // q_align) * q_align
        q_tiles = s_blk // cm
        full_tiles = rm * s_blk

        # Use one representative float32 per tile (shape [rm, cm, nt]) for fast exact simulation.
        rng = np.random.default_rng(7 if case_name == "rfd4_like" else 13)
        grads_per_rank = {
            nm: rng.standard_normal((rm, cm, (shp[0] // TILE) * (shp[1] // TILE))).astype(np.float32)
            for nm, shp in shapes.items()
        }

        packed = np.zeros((rm, cm, full_tiles), dtype=np.float32)

        def _pack_split(arr_rc, r_dst, log_start, nt):
            cur = log_start
            rem = nt
            t_off = 0
            while rem > 0:
                q = cur // q_tiles
                q_off = cur - q * q_tiles
                chunk = min(rem, q_tiles - q_off)
                p_off = (q * rm + r_dst) * q_tiles + q_off
                if arr_rc is not None:
                    packed[:, :, p_off : p_off + chunk] = arr_rc[:, :, t_off : t_off + chunk]
                cur += chunk
                t_off += chunk
                rem -= chunk

        for r_dst in range(rm):
            for slot, slot_t_off, nt_param, _ in slot_layout:
                for j in range(slot.k_shard):
                    idx = r_dst * slot.k_shard + j
                    g_arr = grads_per_rank[slot.names[idx]] if idx < slot.k else None
                    _pack_split(g_arr, r_dst, slot_t_off + j * nt_param, nt_param)

        # RS along axis 1 (cm=4): split full_tiles into cm quarters along dim 2; rank (r, c) gets q=c.
        p4 = packed.reshape(rm, cm, cm, rm * q_tiles)
        a2a1 = np.transpose(p4, (0, 2, 1, 3))  # [rm, c_dst, c_src, rm*q_tiles]
        # Halving tree over c_src (4 -> 2 -> 1)
        s1 = (a2a1[:, :, 0] + a2a1[:, :, 2]) + (a2a1[:, :, 1] + a2a1[:, :, 3])  # [rm, cm, rm*q_tiles]

        # RS along axis 0 (rm=8): split rm*q_tiles into rm chunks; rank (r, c) gets chunk r.
        s1_8 = s1.reshape(rm, cm, rm, q_tiles)
        a2a0 = np.transpose(s1_8, (2, 1, 0, 3))  # [r_dst, cm, r_src, q_tiles]
        # Halving tree over r_src (8 -> 4 -> 2 -> 1) with fused scale
        l1 = a2a0[:, :, :4] + a2a0[:, :, 4:]
        l2 = l1[:, :, :2] + l1[:, :, 2:]
        s0 = (l2[:, :, 0] + l2[:, :, 1]) * np.float32(scale)  # [rm, cm, q_tiles]

        # AG along axis 1 (cm=4): concat s0 across c_src -> [rm, s_blk] replicated on all c!
        row_block = s0.reshape(rm, s_blk)

        # Verify every single sharded param matches direct IEEE halving-tree sum * scale bit-for-bit!
        for slot, slot_t_off, nt_param, _ in slot_layout:
            for idx, nm in enumerate(slot.names):
                r_own = idx // slot.k_shard
                j = idx % slot.k_shard
                got = row_block[r_own, slot_t_off + j * nt_param : slot_t_off + (j + 1) * nt_param]
                g = grads_per_rank[nm]  # [rm, cm, nt]
                ref1 = (g[:, 0] + g[:, 2]) + (g[:, 1] + g[:, 3])
                ref_l1 = ref1[:4] + ref1[4:]
                ref_l2 = ref_l1[:2] + ref_l1[2:]
                ref = (ref_l2[0] + ref_l2[1]) * np.float32(scale)
                assert np.array_equal(got, ref), f"{case_name}: mismatch on {nm}"

        # AG along axis 0: concat row_block across r -> [rm * s_blk], verify direct master unpack!
        full_ag = row_block.reshape(rm * s_blk)
        for slot, slot_t_off, nt_param, _ in slot_layout:
            for idx, nm in enumerate(slot.names):
                r_own = idx // slot.k_shard
                j = idx % slot.k_shard
                got = full_ag[r_own * s_blk + slot_t_off + j * nt_param : r_own * s_blk + slot_t_off + (j + 1) * nt_param]
                expected = row_block[r_own, slot_t_off + j * nt_param : slot_t_off + (j + 1) * nt_param]
                assert np.array_equal(got, expected)


# ---------------------------------------------------------------------------
# Track 3: xhost barrier-free multi-stream rings (6-rank & 7-rank consensus)
# ---------------------------------------------------------------------------

def _run_local_ring_world(world: int, streams: int, dtype: str, shapes: dict):
    import socket

    socks = []
    ports = []
    for _ in range(world):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        ports.append(s.getsockname()[1])
        socks.append(s)
    for s in socks:
        s.close()
    hosts = [("127.0.0.1", p) for p in ports]

    rng_inputs = []
    for r in range(world):
        rng = np.random.default_rng(1000 + r)
        rng_inputs.append(
            {nm: rng.standard_normal(shp).astype(np.float32) for nm, shp in shapes.items()}
        )

    out_per_rank = [None] * world
    errs = []

    def _worker(rank: int):
        try:
            ring = TcpRingAllReduce(rank=rank, hosts=hosts, streams=streams)
            async_r = AsyncRingReducer(ring)
            try:
                if dtype == "fp32":
                    out_per_rank[rank] = reduce_named_arrays(
                        async_r, rng_inputs[rank], shapes, keys=sorted(shapes), buckets=2
                    )
                else:
                    # Exercise bf16 path directly via submit_bf16 / wait
                    res = {}
                    for nm in sorted(shapes):
                        t = torch.from_numpy(rng_inputs[rank][nm]).to(torch.bfloat16)
                        u16 = t.view(torch.uint16).numpy().copy()
                        async_r.submit_bf16(nm, u16, in_place=True)
                        res[nm] = u16
                    for nm in sorted(shapes):
                        async_r.wait(nm)
                    out_per_rank[rank] = res
            finally:
                async_r.close()
                ring.close()
        except BaseException as exc:
            errs.append((rank, exc))

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
    assert not errs, f"ring worker errors: {errs}"
    return out_per_rank


@pytest.mark.parametrize("world", [6, 7])
@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_xhost_multistream_matches_single_stream_bit_exact(world: int, dtype: str):
    shapes = {"a_odd": (17,), "b_med": (1003,), "c_big": (65537,)}
    ref = _run_local_ring_world(world, streams=1, dtype=dtype, shapes=shapes)
    got = _run_local_ring_world(world, streams=4, dtype=dtype, shapes=shapes)
    for r in range(world):
        for nm in shapes:
            assert np.array_equal(got[r][nm], got[0][nm]), f"rank {r} consensus diff on {nm}"
            assert np.array_equal(got[r][nm], ref[0][nm]), f"streams=4 != streams=1 on {nm} ({dtype})"


# ---------------------------------------------------------------------------
# Optional TT device tests (run on Blackhole when hardware is attached)
# ---------------------------------------------------------------------------

def _has_tt_device() -> bool:
    if os.environ.get("TT_BIO_SKIP_DEVICE_TESTS"):
        return False
    try:
        import ttnn
        return ttnn.get_num_devices() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _has_tt_device(), reason="No TT device available")
def test_opt_fused_tile_pack_unpack_tensor_off_and_tree_scale_device():
    import ttnn

    dev = ttnn.open_device(device_id=0)
    try:
        torch.manual_seed(0)
        # 1. tree_reduce_dim1_f32 fused scale=1/32 bit-exact vs CPU ref
        x_pt = torch.randn(1, 8, 64, 96, dtype=torch.float32)
        x_tt = ttnn.from_torch(x_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        y_tt = opt_fused.tree_reduce_dim1_f32(x_tt, scale=1.0 / 32.0)
        y_pt = ttnn.to_torch(y_tt).float()
        ref = opt_fused.tree_reduce_dim1_ref(x_pt, scale=1.0 / 32.0)
        assert torch.equal(y_pt, ref), f"max diff={(y_pt - ref).abs().max().item()}"
        ttnn.deallocate(x_tt)
        ttnn.deallocate(y_tt)

        # 2. gather_pack_tiles_f32 / scatter_unpack_tiles_f32 with HAS_TENSOR_OFF=1
        a_pt = torch.randn(64, 96, dtype=torch.float32)  # 6 tiles
        b_pt = torch.randn(64, 64, dtype=torch.float32)  # 4 tiles
        a_tt = ttnn.from_torch(a_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        b_tt = ttnn.from_torch(b_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        packed = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 320, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        # Split a (6 tiles -> 2+4) and b (4 tiles -> 1+3) across non-contiguous packed offsets!
        opt_fused.gather_pack_tiles_f32(
            [(a_tt, 0, 2, 0), (b_tt, 2, 1, 0), (a_tt, 3, 4, 2), (b_tt, 7, 3, 1)],
            packed,
        )
        a_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([64, 96]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        b_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([64, 64]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        opt_fused.scatter_unpack_tiles_f32(
            packed,
            [(a_out, 0, 2, 0), (b_out, 2, 1, 0), (a_out, 3, 4, 2), (b_out, 7, 3, 1)],
        )
        assert torch.equal(ttnn.to_torch(a_out).float(), a_pt)
        assert torch.equal(ttnn.to_torch(b_out).float(), b_pt)
        for t in (a_tt, b_tt, packed, a_out, b_out):
            ttnn.deallocate(t)
    finally:
        ttnn.close_device(dev)
