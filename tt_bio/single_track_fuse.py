"""Zero-RTA 96-core (8x12) Blackhole fused single-track kernels for [1, 512, 384]:

- `apb_single_qkvg_384`: LN(s) -> (qkv [1, 512, 1536], g [1, 512, 512]) in 1 dispatch.
- `apb_single_gres_384`: (o * sigmoid(g)) @ W_o (+ optional resid) in 1 dispatch.
- `trans_single_swiglu_384`: LN(s) -> (silu(fc1) * fc2) @ fc3 (+ optional resid) in 1 dispatch.

Serves OpenFold3 (196 calls/fold: 48x4 trunk + 4 confidence), Boltz-2, ESMFold2, and Mol-1.
Cleanly declines (returns None) for any other shape, dtype, layout, or grid.
"""
from __future__ import annotations

import struct
from pathlib import Path

import torch
import ttnn

from tt_bio.dit_mcast import _cb, _evict_stale, _grid_96
from tt_bio.mm_generic import ckc_args, tile_bytes

ST_LOFI = False
KDIR = Path(__file__).resolve().parent / "kernels" / "single_track"
K_QKVG_R = str(KDIR / "qkvg_384_reader.cpp")
K_QKVG_W = str(KDIR / "qkvg_384_writer.cpp")
K_QKVG_C = str(KDIR / "qkvg_384_compute.cpp")
K_GRES_R = str(KDIR / "gres_384_reader.cpp")
K_GRES_W = str(KDIR / "gres_384_writer.cpp")
K_GRES_C = str(KDIR / "gres_384_compute.cpp")
K_SWIG_R = str(KDIR / "swiglu_384_reader.cpp")
K_SWIG_W = str(KDIR / "swiglu_384_writer.cpp")
K_SWIG_C = str(KDIR / "swiglu_384_compute.cpp")

TILE_HW = 32
_SCALER_384_BF16 = torch.tensor([1.0 / 384.0], dtype=torch.bfloat16).view(torch.uint16).item()
_SCALER_384_BITS = (_SCALER_384_BF16 << 16) | _SCALER_384_BF16
_EPS_1E5_BITS = struct.unpack("<I", struct.pack("<f", 1e-5))[0]

STATS_QKVG = [0, 0]   # served, declined
STATS_GRES = [0, 0]   # served, declined
STATS_SWIG = [0, 0]   # served, declined

_QKVG_CACHE: dict = {}
_GRES_CACHE: dict = {}
_SWIG_CACHE: dict = {}


def _is_interleaved(t: ttnn.Tensor) -> bool:
    return t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def _shape_flat_2d(t: ttnn.Tensor) -> tuple[int, int]:
    ps = [int(d) for d in t.padded_shape]
    m = 1
    for d in ps[:-1]:
        m *= d
    return m, ps[-1]


def interleave_w12_384(w_fc1: torch.Tensor, w_fc2: torch.Tensor) -> torch.Tensor:
    """Interleave [384, 1536] weights (fc1, fc2) into [384, 3072] for 8x12 trans_single_swiglu_384.

    Per core col c=0..11 (4 hidden tile-cols = 128 elems = 2 sub-cols of 64 elems):
      [fc1(c, sc0) | fc2(c, sc0) | fc1(c, sc1) | fc2(c, sc1)].
    """
    K, N = w_fc1.shape
    assert K == 384 and N == 1536 and w_fc2.shape == (K, N)
    a = w_fc1.reshape(K, 12, 2, 64)
    b = w_fc2.reshape(K, 12, 2, 64)
    return torch.stack([a, b], dim=3).reshape(K, 2 * N).contiguous()


def _ln_row_1d_ok(t: ttnn.Tensor) -> bool:
    return (
        t.dtype == ttnn.bfloat16
        and t.layout == ttnn.TILE_LAYOUT
        and _is_interleaved(t)
        and int(t.padded_shape[-1]) == 384
    )


def apb_single_qkvg_384(
    s: ttnn.Tensor,
    ln_w: ttnn.Tensor,
    ln_b: ttnn.Tensor,
    w_qkv: ttnn.Tensor,
    b_qkv: ttnn.Tensor,
    w_g: ttnn.Tensor,
    ckc,
    *,
    memory_config=None,
):
    """Fused LayerNorm(s) -> (qkv [1,512,1536], g [1,512,512]) on 8x12=96 cores."""
    dev = s.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    m_tot, k_tot = _shape_flat_2d(s)
    if (
        gx < 11 or gy < 9
        or m_tot != 512 or k_tot != 384
        or tuple(int(d) for d in w_qkv.shape) != (384, 1536)
        or tuple(int(d) for d in w_g.shape) != (384, 512)
        or int(b_qkv.shape[-1]) != 1536
        or s.dtype != ttnn.bfloat16 or s.layout != ttnn.TILE_LAYOUT
        or w_qkv.dtype != w_g.dtype or w_qkv.dtype not in (ttnn.bfloat8_b, ttnn.bfloat16)
        or b_qkv.dtype != w_qkv.dtype
        or any(t.layout != ttnn.TILE_LAYOUT or not _is_interleaved(t) for t in (s, ln_w, ln_b, w_qkv, b_qkv, w_g))
        or not _ln_row_1d_ok(ln_w) or not _ln_row_1d_ok(ln_b)
    ):
        STATS_QKVG[1] += 1
        return None
    fid, approx, fp32, dst_full = ckc_args(ckc)
    if not fp32:
        STATS_QKVG[1] += 1
        return None

    mc_out = ttnn.L1_MEMORY_CONFIG if memory_config is None else memory_config
    if mc_out.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        STATS_QKVG[1] += 1
        return None

    s_sh = list(int(d) for d in s.shape)
    oq = ttnn.allocate_tensor_on_device(ttnn.Shape(s_sh[:-1] + [1536]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc_out)
    og = ttnn.allocate_tensor_on_device(ttnn.Shape(s_sh[:-1] + [512]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc_out)

    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    key = (
        gen, id(dev), gx, gy,
        s.memory_config().buffer_type, ln_w.memory_config().buffer_type, ln_b.memory_config().buffer_type,
        w_qkv.memory_config().buffer_type, b_qkv.memory_config().buffer_type, w_g.memory_config().buffer_type,
        mc_out.buffer_type, w_qkv.dtype, fid, approx, fp32, dst_full,
    )
    prog = _QKVG_CACHE.get(key)
    if prog is None:
        _evict_stale(_QKVG_CACHE, gen)
        w_band, phys_x, phys_y, all_crs = _grid_96(dev, gx)
        bf16_ts = tile_bytes(ttnn.bfloat16)
        f32_ts = tile_bytes(ttnn.float32)
        w_ts = tile_bytes(w_qkv.dtype)
        cbs = [
            _cb(0, all_crs, ttnn.bfloat16, bf16_ts, 24 * bf16_ts),
            _cb(1, all_crs, w_qkv.dtype, w_ts, 36 * w_ts),
            _cb(2, all_crs, b_qkv.dtype, w_ts, 6 * w_ts),
            _cb(3, all_crs, w_qkv.dtype, w_ts, 36 * w_ts),
            _cb(4, all_crs, ttnn.bfloat16, bf16_ts, 2 * bf16_ts),
            _cb(5, all_crs, ttnn.bfloat16, bf16_ts, 12 * bf16_ts),
            _cb(6, all_crs, ttnn.bfloat16, bf16_ts, 12 * bf16_ts),
            _cb(7, all_crs, ttnn.bfloat16, bf16_ts, 12 * bf16_ts),
            _cb(8, all_crs, ttnn.bfloat16, bf16_ts, bf16_ts),
            _cb(9, all_crs, ttnn.float32, f32_ts, f32_ts),
            _cb(10, all_crs, ttnn.float32, f32_ts, f32_ts),
            _cb(11, all_crs, ttnn.float32, f32_ts, f32_ts),
            _cb(12, all_crs, ttnn.float32, f32_ts, f32_ts),
            _cb(13, all_crs, ttnn.float32, f32_ts, 12 * f32_ts),
            _cb(14, all_crs, ttnn.bfloat16, bf16_ts, 12 * bf16_ts),
            _cb(15, all_crs, ttnn.float32, f32_ts, 12 * f32_ts),
            _cb(16, all_crs, ttnn.bfloat16, bf16_ts, 4 * bf16_ts),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(9)]

        def _crs_cols(c0: int, c1: int):
            rs = []
            x_hi = min(c1, w_band - 1)
            if c0 <= x_hi:
                rs.append(ttnn.CoreRange(ttnn.CoreCoord(c0, 0), ttnn.CoreCoord(x_hi, 7)))
            if w_band == 11 and c1 >= 11:
                rs.append(ttnn.CoreRange(ttnn.CoreCoord(0, 8), ttnn.CoreCoord(7, 8)))
            return ttnn.CoreRangeSet(rs)

        ta_s = list(ttnn.TensorAccessorArgs(s).get_compile_time_args())
        ta_lw = list(ttnn.TensorAccessorArgs(ln_w).get_compile_time_args())
        ta_lb = list(ttnn.TensorAccessorArgs(ln_b).get_compile_time_args())
        ta_bq = list(ttnn.TensorAccessorArgs(b_qkv).get_compile_time_args())
        ta_wq = list(ttnn.TensorAccessorArgs(w_qkv).get_compile_time_args())
        ta_wg = list(ttnn.TensorAccessorArgs(w_g).get_compile_time_args())
        ta_oq = list(ttnn.TensorAccessorArgs(oq).get_compile_time_args())
        ta_og = list(ttnn.TensorAccessorArgs(og).get_compile_time_args())

        r_ct = [12, 48, w_band, _SCALER_384_BITS, _EPS_1E5_BITS] + phys_x + phys_y + ta_s + ta_lw + ta_lb + ta_bq
        w_ct = [12, 48, 16, w_band] + phys_x + phys_y + ta_wq + ta_wg + ta_oq + ta_og

        k_r = ttnn.KernelDescriptor(
            kernel_source=K_QKVG_R, core_ranges=all_crs, compile_time_args=r_ct,
            common_runtime_args=[s.buffer_address(), ln_w.buffer_address(), ln_b.buffer_address(), b_qkv.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_QKVG_W, core_ranges=all_crs, compile_time_args=w_ct,
            common_runtime_args=[w_qkv.buffer_address(), w_g.buffer_address(), oq.buffer_address(), og.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        c_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
        )
        c_groups = [
            (_crs_cols(0, 1), 1, 0, 2),
            (_crs_cols(2, 3), 0, 0, 2),
            (_crs_cols(4, 11), 0, 1, 3),
        ]
        k_cs = [
            ttnn.KernelDescriptor(
                kernel_source=K_QKVG_C, core_ranges=crs,
                compile_time_args=[12, is_ln, is_q, n_sub], config=c_cfg,
            )
            for crs, is_ln, is_q, n_sub in c_groups
        ]
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w] + k_cs, cbs=cbs, semaphores=sems)
        _QKVG_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [
            s.buffer_address(), ln_w.buffer_address(), ln_b.buffer_address(), b_qkv.buffer_address()
        ]
        prog.kernels[1].common_runtime_args = [
            w_qkv.buffer_address(), w_g.buffer_address(), oq.buffer_address(), og.buffer_address()
        ]

    STATS_QKVG[0] += 1
    ttnn.generic_op([s, ln_w, ln_b, w_qkv, b_qkv, w_g, oq, og], prog)
    return oq, og


def apb_single_gres_384(
    o: ttnn.Tensor,
    g: ttnn.Tensor,
    w_o: ttnn.Tensor,
    resid: ttnn.Tensor | None,
    ckc,
    *,
    memory_config=None,
    sig_bf16: bool = False,
):
    """Fused (o * sigmoid(g)) @ W_o (+ optional resid) on 8x12=96 cores."""
    dev = o.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    m_tot, k_tot = _shape_flat_2d(o)
    has_r = resid is not None
    if (
        gx < 11 or gy < 9
        or m_tot != 512 or k_tot != 512
        or _shape_flat_2d(g) != (512, 512)
        or tuple(int(d) for d in w_o.shape) != (512, 384)
        or o.dtype != ttnn.bfloat16 or g.dtype != ttnn.bfloat16
        or w_o.dtype not in (ttnn.bfloat8_b, ttnn.bfloat16)
        or any(t.layout != ttnn.TILE_LAYOUT or not _is_interleaved(t) for t in (o, g, w_o))
        or (has_r and (resid.dtype != ttnn.bfloat16 or resid.layout != ttnn.TILE_LAYOUT
                       or not _is_interleaved(resid) or _shape_flat_2d(resid) != (512, 384)))
    ):
        STATS_GRES[1] += 1
        return None
    fid, approx, fp32, dst_full = ckc_args(ckc)
    if not fp32:
        STATS_GRES[1] += 1
        return None

    mc_out = ttnn.L1_MEMORY_CONFIG if memory_config is None else memory_config
    if mc_out.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        STATS_GRES[1] += 1
        return None
    out_sh = list(int(d) for d in resid.shape) if has_r else list(int(d) for d in o.shape)[:-1]
    if not has_r:
        out_sh = out_sh + [384]
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(out_sh), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc_out)

    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    key = (
        gen, id(dev), gx, gy, has_r, bool(sig_bf16),
        o.memory_config().buffer_type, g.memory_config().buffer_type,
        w_o.memory_config().buffer_type,
        (resid.memory_config().buffer_type if has_r else None),
        mc_out.buffer_type, w_o.dtype, fid, approx, fp32, dst_full,
    )
    prog = _GRES_CACHE.get(key)
    if prog is None:
        _evict_stale(_GRES_CACHE, gen)
        w_band, phys_x, phys_y, all_crs = _grid_96(dev, gx)
        bf16_ts = tile_bytes(ttnn.bfloat16)
        w_ts = tile_bytes(w_o.dtype)
        cbs = [
            _cb(0, all_crs, ttnn.bfloat16, bf16_ts, 32 * bf16_ts),
            _cb(1, all_crs, w_o.dtype, w_ts, 16 * w_ts),
            _cb(2, all_crs, ttnn.bfloat16, bf16_ts, 4 * bf16_ts),
            _cb(3, all_crs, ttnn.bfloat16, bf16_ts, 4 * bf16_ts),
            _cb(4, all_crs, ttnn.bfloat16, bf16_ts, 4 * bf16_ts),
            _cb(5, all_crs, ttnn.bfloat16, bf16_ts, 2 * bf16_ts),
            _cb(6, all_crs, ttnn.bfloat16, bf16_ts, 2 * bf16_ts),
            _cb(7, all_crs, ttnn.uint32, 1024, 1024),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(5)]

        def _crs_cols(c0: int, c1: int):
            rs = []
            x_hi = min(c1, w_band - 1)
            if c0 <= x_hi:
                rs.append(ttnn.CoreRange(ttnn.CoreCoord(c0, 0), ttnn.CoreCoord(x_hi, 7)))
            if w_band == 11 and c1 >= 11:
                rs.append(ttnn.CoreRange(ttnn.CoreCoord(0, 8), ttnn.CoreCoord(7, 8)))
            return ttnn.CoreRangeSet(rs)

        ta_o = list(ttnn.TensorAccessorArgs(o).get_compile_time_args())
        ta_g = list(ttnn.TensorAccessorArgs(g).get_compile_time_args())
        ta_r = list(ttnn.TensorAccessorArgs(resid).get_compile_time_args()) if has_r else []
        ta_w = list(ttnn.TensorAccessorArgs(w_o).get_compile_time_args())
        ta_out = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        r_ct = [16, 12, w_band] + phys_x + phys_y + ta_o + ta_g + ta_r
        w_ct = [16, 12, w_band] + phys_x + phys_y + ta_w + ta_out
        r_defs = [("HAS_RESID", "1")] if has_r else []
        c_defs = r_defs + ([("SIG_BF16", "1")] if sig_bf16 else [])

        k_r = ttnn.KernelDescriptor(
            kernel_source=K_GRES_R, core_ranges=all_crs, compile_time_args=r_ct, defines=r_defs,
            common_runtime_args=([o.buffer_address(), g.buffer_address(), resid.buffer_address()]
                                 if has_r else [o.buffer_address(), g.buffer_address()]),
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_GRES_W, core_ranges=all_crs, compile_time_args=w_ct,
            common_runtime_args=[w_o.buffer_address(), out.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        c_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
        )
        k_cs = [
            ttnn.KernelDescriptor(
                kernel_source=K_GRES_C, core_ranges=_crs_cols(0, 7),
                compile_time_args=[16, 1], defines=c_defs, config=c_cfg,
            ),
            ttnn.KernelDescriptor(
                kernel_source=K_GRES_C, core_ranges=_crs_cols(8, 11),
                compile_time_args=[16, 0], defines=c_defs, config=c_cfg,
            ),
        ]
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w] + k_cs, cbs=cbs, semaphores=sems)
        _GRES_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = (
            [o.buffer_address(), g.buffer_address(), resid.buffer_address()]
            if has_r else [o.buffer_address(), g.buffer_address()]
        )
        prog.kernels[1].common_runtime_args = [w_o.buffer_address(), out.buffer_address()]

    STATS_GRES[0] += 1
    tensors = [o, g, w_o, resid, out] if has_r else [o, g, w_o, out]
    return ttnn.generic_op(tensors, prog)


def trans_single_swiglu_384(
    s: ttnn.Tensor,
    ln_w: ttnn.Tensor,
    ln_b: ttnn.Tensor,
    w12: ttnn.Tensor,
    w3: ttnn.Tensor,
    resid: ttnn.Tensor | None,
    ckc,
    *,
    memory_config=None,
):
    """Fused LayerNorm(s) -> (silu(fc1) * fc2) @ fc3 (+ optional resid) on 8x12=96 cores."""
    dev = s.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    m_tot, k_tot = _shape_flat_2d(s)
    has_r = resid is not None
    if (
        gx < 11 or gy < 9
        or m_tot != 512 or k_tot != 384
        or tuple(int(d) for d in w12.shape) != (384, 3072)
        or tuple(int(d) for d in w3.shape) != (1536, 384)
        or s.dtype != ttnn.bfloat16 or s.layout != ttnn.TILE_LAYOUT
        or w12.dtype != w3.dtype or w12.dtype not in (ttnn.bfloat8_b, ttnn.bfloat16)
        or any(t.layout != ttnn.TILE_LAYOUT or not _is_interleaved(t) for t in (s, ln_w, ln_b, w12, w3))
        or not _ln_row_1d_ok(ln_w) or not _ln_row_1d_ok(ln_b)
        or (has_r and (resid.dtype != ttnn.bfloat16 or resid.layout != ttnn.TILE_LAYOUT
                       or not _is_interleaved(resid) or _shape_flat_2d(resid) != (512, 384)))
    ):
        STATS_SWIG[1] += 1
        return None
    fid, approx, fp32, dst_full = ckc_args(ckc)
    if not fp32:
        STATS_SWIG[1] += 1
        return None

    mc_out = ttnn.L1_MEMORY_CONFIG if memory_config is None else memory_config
    if mc_out.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        STATS_SWIG[1] += 1
        return None
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(int(d) for d in s.shape)), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc_out)

    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    key = (
        gen, id(dev), gx, gy, has_r,
        s.memory_config().buffer_type, ln_w.memory_config().buffer_type, ln_b.memory_config().buffer_type,
        w12.memory_config().buffer_type, w3.memory_config().buffer_type,
        (resid.memory_config().buffer_type if has_r else None),
        mc_out.buffer_type, w12.dtype, fid, approx, fp32, dst_full,
    )
    prog = _SWIG_CACHE.get(key)
    if prog is None:
        _evict_stale(_SWIG_CACHE, gen)
        w_band, phys_x, phys_y, all_crs = _grid_96(dev, gx)
        bf16_ts = tile_bytes(ttnn.bfloat16)
        f32_ts = tile_bytes(ttnn.float32)
        w_ts = tile_bytes(w12.dtype)
        cbs = [
            _cb(0, all_crs, ttnn.bfloat16, bf16_ts, 24 * bf16_ts),
            _cb(1, all_crs, w12.dtype, w_ts, 96 * w_ts),
            _cb(2, all_crs, ttnn.bfloat16, bf16_ts, 4 * bf16_ts),
            _cb(3, all_crs, ttnn.bfloat16, bf16_ts, 8 * bf16_ts),
            _cb(4, all_crs, ttnn.bfloat16, bf16_ts, 96 * bf16_ts),
            _cb(5, all_crs, w3.dtype, w_ts, 48 * w_ts),
            _cb(6, all_crs, ttnn.bfloat16, bf16_ts, 2 * bf16_ts),
            _cb(7, all_crs, ttnn.bfloat16, bf16_ts, 2 * bf16_ts),
            _cb(8, all_crs, ttnn.uint32, 1024, 1024),
            _cb(9, all_crs, ttnn.bfloat16, bf16_ts, 12 * bf16_ts),
            _cb(10, all_crs, ttnn.bfloat16, bf16_ts, 12 * bf16_ts),
            _cb(11, all_crs, ttnn.bfloat16, bf16_ts, 12 * bf16_ts),
            _cb(12, all_crs, ttnn.bfloat16, bf16_ts, bf16_ts),
            _cb(13, all_crs, ttnn.float32, f32_ts, f32_ts),
            _cb(14, all_crs, ttnn.float32, f32_ts, f32_ts),
            _cb(15, all_crs, ttnn.float32, f32_ts, f32_ts),
            _cb(16, all_crs, ttnn.float32, f32_ts, f32_ts),
            _cb(17, all_crs, ttnn.float32, f32_ts, 12 * f32_ts),
            _cb(18, all_crs, ttnn.float32, f32_ts, 12 * f32_ts),
            _cb(19, all_crs, ttnn.bfloat16, bf16_ts, 12 * bf16_ts),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(9)]

        def _crs_cols(c0: int, c1: int):
            rs = []
            x_hi = min(c1, w_band - 1)
            if c0 <= x_hi:
                rs.append(ttnn.CoreRange(ttnn.CoreCoord(c0, 0), ttnn.CoreCoord(x_hi, 7)))
            if w_band == 11 and c1 >= 11:
                rs.append(ttnn.CoreRange(ttnn.CoreCoord(0, 8), ttnn.CoreCoord(7, 8)))
            return ttnn.CoreRangeSet(rs)

        ta_s = list(ttnn.TensorAccessorArgs(s).get_compile_time_args())
        ta_lw = list(ttnn.TensorAccessorArgs(ln_w).get_compile_time_args())
        ta_lb = list(ttnn.TensorAccessorArgs(ln_b).get_compile_time_args())
        ta_r = list(ttnn.TensorAccessorArgs(resid).get_compile_time_args()) if has_r else []
        ta_w1 = list(ttnn.TensorAccessorArgs(w12).get_compile_time_args())
        ta_w2 = list(ttnn.TensorAccessorArgs(w3).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        r_ct = [12, 12, w_band, _SCALER_384_BITS, _EPS_1E5_BITS] + phys_x + phys_y + ta_s + ta_lw + ta_lb + ta_r
        w_ct = [12, 96, 48, 12, w_band] + phys_x + phys_y + ta_w1 + ta_w2 + ta_o
        defs = [("HAS_RESID", "1")] if has_r else []

        k_r = ttnn.KernelDescriptor(
            kernel_source=K_SWIG_R, core_ranges=all_crs, compile_time_args=r_ct, defines=defs,
            common_runtime_args=([s.buffer_address(), ln_w.buffer_address(), ln_b.buffer_address(), resid.buffer_address()]
                                 if has_r else [s.buffer_address(), ln_w.buffer_address(), ln_b.buffer_address()]),
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_SWIG_W, core_ranges=all_crs, compile_time_args=w_ct,
            common_runtime_args=[w12.buffer_address(), w3.buffer_address(), out.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        c_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
        )
        k_cs = [
            ttnn.KernelDescriptor(
                kernel_source=K_SWIG_C, core_ranges=_crs_cols(0, 1),
                compile_time_args=[12, 1], defines=defs, config=c_cfg,
            ),
            ttnn.KernelDescriptor(
                kernel_source=K_SWIG_C, core_ranges=_crs_cols(2, 11),
                compile_time_args=[12, 0], defines=defs, config=c_cfg,
            ),
        ]
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w] + k_cs, cbs=cbs, semaphores=sems)
        _SWIG_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = (
            [s.buffer_address(), ln_w.buffer_address(), ln_b.buffer_address(), resid.buffer_address()]
            if has_r else [s.buffer_address(), ln_w.buffer_address(), ln_b.buffer_address()]
        )
        prog.kernels[1].common_runtime_args = [w12.buffer_address(), w3.buffer_address(), out.buffer_address()]

    STATS_SWIG[0] += 1
    tensors = [s, ln_w, ln_b, w12, w3, resid, out] if has_r else [s, ln_w, ln_b, w12, w3, out]
    return ttnn.generic_op(tensors, prog)
