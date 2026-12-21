"""Fused 120-core Atom SWA QK-RMSNorm + 3D RoPE + head-split (+ optional zero-row KV frame pad).

Replaces:
  _split_heads(qkv) -> _rms_norm(q), _rms_norm(k) -> _rope_mm(q), _rope_mm(k) -> SWAWindow concat([zero, k/v, zero])
with a single `ttnn.generic_op` reading qkv [B, N, 3*H*32], cos/sin [B, 1, N, 32] once and writing:
  q [B, H, N, 32], k [B, H, N + 2*lead, 32], v [B, H, N + 2*lead, 32].

Math: RMSNorm and RoPE commute because rstd is constant over each 32-element head row:
  rope(x * rstd) = (x * cos + rotate_half(x) * sin) * rstd.
All reductions and RoPE products accumulate in fp32 dest/CBs.
"""
from __future__ import annotations

import struct
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "atom_qknorm_rope"
TILE = 32
_CACHE: dict = {}
STATS = [0, 0]


def _tile_bytes(dt) -> int:
    if dt == ttnn.float32:
        return 4096
    return 2048


def _cb(idx: int, crs, dt, tiles: int):
    ps = _tile_bytes(dt)
    return ttnn.CBDescriptor(
        total_size=tiles * ps,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=ps)],
    )


def _split_range(total: int, ncores: int):
    q, rem = divmod(total, ncores)
    out = []
    cur = 0
    for i in range(ncores):
        cnt = q + (1 if i < rem else 0)
        out.append((cur, cnt))
        cur += cnt
    return out


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _bf16_bcast_bits(x: float) -> int:
    # generate_reduce_scaler takes packed uint32 containing two identical bf16 values.
    hi = (_f32_bits(x) >> 16) & 0xFFFF
    return hi | (hi << 16)


def atom_qknorm_rope(
    qkv: ttnn.Tensor,
    cos: ttnn.Tensor,
    sin: ttnn.Tensor,
    heads: int = 4,
    *,
    lead_rows: int = 0,
    eps: float = 1e-6,
    memory_config=None,
):
    """Return `(q, k, v)` from fused `qkv [B, N, 3*H*32]`, `cos/sin [B, 1, N, 32]`.
    Returns None if shape/layout/dtype is ineligible."""
    if (
        qkv.dtype != ttnn.bfloat16
        or cos.dtype != ttnn.bfloat16
        or sin.dtype != ttnn.bfloat16
        or qkv.layout != ttnn.TILE_LAYOUT
        or cos.layout != ttnn.TILE_LAYOUT
        or sin.layout != ttnn.TILE_LAYOUT
        or qkv.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
        or cos.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
        or sin.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
    ):
        STATS[1] += 1
        return None
    q_sh = [int(d) for d in qkv.shape]
    q_pad = [int(d) for d in qkv.padded_shape]
    if len(q_sh) != 3 or q_sh != q_pad or q_sh[1] % TILE != 0 or q_sh[2] != 3 * heads * TILE:
        STATS[1] += 1
        return None
    if lead_rows % TILE != 0:
        STATS[1] += 1
        return None
    B, N, _ = q_sh
    if [int(d) for d in cos.padded_shape] != [B, 1, N, TILE] or [int(d) for d in sin.padded_shape] != [B, 1, N, TILE]:
        STATS[1] += 1
        return None
    LT = N // TILE
    lead = lead_rows // TILE
    R = B * LT
    dev = qkv.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    ncores = min(R, gx * gy)
    out_mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    N_kv = N + 2 * lead_rows
    q_out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, heads, N, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, out_mc)
    k_out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, heads, N_kv, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, out_mc)
    v_out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, heads, N_kv, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, out_mc)

    from .tenstorrent import device_generation
    gen = device_generation()
    key = (gen, id(dev), gx, gy, B, N, heads, lead, eps,
           qkv.memory_config().buffer_type, cos.memory_config().buffer_type, sin.memory_config().buffer_type, out_mc.buffer_type)
    prog = _CACHE.get(key)
    if prog is None:
        for k in [k for k in _CACHE if k[0] != gen]:
            del _CACHE[k]
        coords = [ttnn.CoreCoord(i % gx, i // gx) for i in range(ncores)]
        all_crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        # Coalesce full rows for clean range descriptor if possible.
        if ncores == gx * gy:
            all_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        ranges = _split_range(R, ncores)
        scaler_bits = _bf16_bcast_bits(1.0 / 32.0)
        eps_bits = _f32_bits(eps)

        qk = 2 * heads
        cbs = [
            _cb(0, all_crs, ttnn.bfloat16, 2 * qk),     # cb_x (double-buffered row block)
            _cb(1, all_crs, ttnn.bfloat16, 2 * qk),     # cb_rot
            _cb(2, all_crs, ttnn.bfloat16, 2),          # cb_cos
            _cb(3, all_crs, ttnn.bfloat16, 2),          # cb_sin
            _cb(4, all_crs, ttnn.bfloat16, 2 * heads),  # cb_v
            _cb(5, all_crs, ttnn.bfloat16, 1),          # cb_scaler
            _cb(6, all_crs, ttnn.float32, 1),           # cb_eps
            _cb(16, all_crs, ttnn.bfloat16, 2 * qk),    # cb_out
            _cb(17, all_crs, ttnn.float32, qk),         # cb_tmp
            _cb(18, all_crs, ttnn.float32, qk),         # cb_var
            _cb(19, all_crs, ttnn.float32, qk),         # cb_rstd
            _cb(20, all_crs, ttnn.float32, qk),         # cb_x2
        ]
        if lead > 0:
            cbs.append(_cb(7, all_crs, ttnn.bfloat16, 1))  # cb_z

        ta_qkv = list(ttnn.TensorAccessorArgs(qkv).get_compile_time_args())
        ta_cos = list(ttnn.TensorAccessorArgs(cos).get_compile_time_args())
        ta_sin = list(ttnn.TensorAccessorArgs(sin).get_compile_time_args())
        ta_q = list(ttnn.TensorAccessorArgs(q_out).get_compile_time_args())
        ta_k = list(ttnn.TensorAccessorArgs(k_out).get_compile_time_args())
        ta_v = list(ttnn.TensorAccessorArgs(v_out).get_compile_time_args())

        r_rt = [(c, [rf, rc]) for c, (rf, rc) in zip(coords, ranges)]
        c_rt = [(c, [rc]) for c, (_, rc) in zip(coords, ranges)]

        k_r = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_crs,
            compile_time_args=[heads, scaler_bits, eps_bits] + ta_qkv + ta_cos + ta_sin,
            runtime_args=r_rt,
            common_runtime_args=[qkv.buffer_address(), cos.buffer_address(), sin.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_crs,
            compile_time_args=[heads, LT, lead] + ta_q + ta_k + ta_v,
            runtime_args=r_rt,
            common_runtime_args=[q_out.buffer_address(), k_out.buffer_address(), v_out.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_crs,
            compile_time_args=[heads],
            runtime_args=c_rt,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                fp32_dest_acc_en=True,
                math_approx_mode=False,
                dst_full_sync_en=False,
            ),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w, k_c], cbs=cbs)
        _CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [qkv.buffer_address(), cos.buffer_address(), sin.buffer_address()]
        prog.kernels[1].common_runtime_args = [q_out.buffer_address(), k_out.buffer_address(), v_out.buffer_address()]

    STATS[0] += 1
    ttnn.generic_op([qkv, cos, sin, q_out, k_out, v_out], prog)
    return q_out, k_out, v_out
