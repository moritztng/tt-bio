"""Fused 120-core Atom SWA RMS-AdaLN + QKV matmul + QK-RMSNorm + 3D RoPE (+ KV frame pad).

Replaces:
  attn_in = rms_adaln(x, ca, sa, pre_sigmoid=True)     # eps_adaln=1e-5
  qkv = attn_in @ w_qkv                                 # [B, N, 128] @ [128, 384]
  q, kf, vf = atom_qknorm_rope(qkv, cos, sin, ...)      # eps_qk=1e-6

with one row-independent 120-core `ttnn.generic_op` keeping `w_qkv [4, 12]` resident in L1
(52 KB bfp8 / 96 KB bf16) and emitting `(attn_in, q, kf, vf)` directly with zero DRAM
round-trip for `qkv`. `attn_in` is returned so `atom_out_res` can still consume it directly.
"""
from __future__ import annotations

import struct
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "atom_adaln_qkv_rope"
TILE = 32
_CACHE: dict = {}
STATS = [0, 0]


def _tile_bytes(dt) -> int:
    if dt == ttnn.float32:
        return 4096
    if dt == ttnn.bfloat8_b:
        return 1088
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
    hi = (_f32_bits(x) >> 16) & 0xFFFF
    return hi | (hi << 16)


def atom_adaln_qkv_rope(
    x: ttnn.Tensor,
    ca: ttnn.Tensor,
    sa: ttnn.Tensor,
    w_qkv: ttnn.Tensor,
    cos: ttnn.Tensor,
    sin: ttnn.Tensor,
    heads: int = 4,
    *,
    lead_rows: int = 0,
    eps_adaln: float = 1e-5,
    eps_qk: float = 1e-6,
    ckc=None,
    memory_config=None,
):
    """Return `(attn_in, q, k, v)` or `None` if ineligible."""
    if heads != 4 or lead_rows % TILE != 0:
        STATS[1] += 1
        return None
    for t in (x, ca, sa, cos, sin):
        if (
            t.dtype != ttnn.bfloat16
            or t.layout != ttnn.TILE_LAYOUT
            or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
        ):
            STATS[1] += 1
            return None
    if (
        w_qkv.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b)
        or w_qkv.layout != ttnn.TILE_LAYOUT
        or w_qkv.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
    ):
        STATS[1] += 1
        return None
    sh = [int(d) for d in x.shape]
    pad = [int(d) for d in x.padded_shape]
    d_dim = heads * TILE
    if len(sh) != 3 or sh != pad or sh[1] % TILE != 0 or sh[2] != d_dim:
        STATS[1] += 1
        return None
    B, N, _ = sh
    if (
        [int(d) for d in ca.padded_shape] != sh
        or [int(d) for d in sa.padded_shape] != sh
        or [int(d) for d in w_qkv.padded_shape] != [d_dim, 3 * d_dim]
        or [int(d) for d in cos.padded_shape] != [B, 1, N, TILE]
        or [int(d) for d in sin.padded_shape] != [B, 1, N, TILE]
    ):
        STATS[1] += 1
        return None

    LT = N // TILE
    lead = lead_rows // TILE
    R = B * LT
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    ncores = min(R, gx * gy)
    out_mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    N_kv = N + 2 * lead_rows

    attn_in = ttnn.allocate_tensor_on_device(ttnn.Shape(sh), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, out_mc)
    q_out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, heads, N, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, out_mc)
    k_out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, heads, N_kv, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, out_mc)
    v_out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, heads, N_kv, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, out_mc)

    fid = ttnn.MathFidelity.HiFi2
    approx = False
    if ckc is not None:
        fid = getattr(ckc, "math_fidelity", fid)
        approx = bool(getattr(ckc, "math_approx_mode", False))

    from .tenstorrent import device_generation
    gen = device_generation()
    key = (
        gen, id(dev), gx, gy, B, N, heads, lead, eps_adaln, eps_qk, fid, approx,
        w_qkv.dtype,
        x.memory_config().buffer_type, ca.memory_config().buffer_type, sa.memory_config().buffer_type,
        w_qkv.memory_config().buffer_type, cos.memory_config().buffer_type, sin.memory_config().buffer_type,
        out_mc.buffer_type,
    )
    prog = _CACHE.get(key)
    if prog is None:
        for k in [k for k in _CACHE if k[0] != gen]:
            del _CACHE[k]
        coords = [ttnn.CoreCoord(i % gx, i // gx) for i in range(ncores)]
        if ncores == gx * gy:
            all_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        else:
            all_crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        ranges = _split_range(R, ncores)
        scaler_a = _bf16_bcast_bits(1.0 / float(d_dim))
        eps_a = _f32_bits(eps_adaln)
        scaler_q = _bf16_bcast_bits(1.0 / float(TILE))
        eps_q = _f32_bits(eps_qk)

        bf16, f32 = ttnn.bfloat16, ttnn.float32
        qk = 2 * heads
        wt = heads * (3 * heads)
        cbs = [
            _cb(0, all_crs, w_qkv.dtype, wt),       # cb_w (resident)
            _cb(1, all_crs, bf16, 2 * heads),       # cb_x
            _cb(2, all_crs, bf16, 2 * heads),       # cb_ca
            _cb(3, all_crs, bf16, 2 * heads),       # cb_sa
            _cb(4, all_crs, bf16, 2),               # cb_cos
            _cb(5, all_crs, bf16, 2),               # cb_sin
            _cb(6, all_crs, bf16, 1),               # cb_scaler_a
            _cb(7, all_crs, f32, 1),                # cb_eps_a
            _cb(8, all_crs, bf16, 1),               # cb_scaler_q
            _cb(9, all_crs, f32, 1),                # cb_eps_q
            _cb(16, all_crs, bf16, 2 * heads),      # cb_attn_out
            _cb(17, all_crs, bf16, 2 * heads),      # cb_v
            _cb(18, all_crs, bf16, 2 * qk),         # cb_out (q, k)
            _cb(19, all_crs, bf16, qk),             # cb_qk_raw
            _cb(20, all_crs, bf16, qk),             # cb_rot
            _cb(21, all_crs, bf16, qk),             # cb_x_qk
            _cb(22, all_crs, bf16, heads),          # cb_h
            _cb(23, all_crs, f32, qk),              # cb_x2
            _cb(24, all_crs, f32, qk),              # cb_var
            _cb(25, all_crs, f32, qk),              # cb_rstd
            _cb(26, all_crs, f32, qk),              # cb_tmp
        ]
        if lead > 0:
            cbs.append(_cb(10, all_crs, bf16, 1))   # cb_z

        ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        r_cta = [heads, scaler_a, eps_a, scaler_q, eps_q] + ta(x) + ta(ca) + ta(sa) + ta(w_qkv) + ta(cos) + ta(sin)
        w_cta = [heads, LT, lead] + ta(attn_in) + ta(q_out) + ta(k_out) + ta(v_out)
        r_rt = [(c, [rf, rc]) for c, (rf, rc) in zip(coords, ranges)]
        c_rt = [(c, [rc]) for c, (_, rc) in zip(coords, ranges)]

        k_r = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_crs,
            compile_time_args=r_cta,
            runtime_args=r_rt,
            common_runtime_args=[
                x.buffer_address(), ca.buffer_address(), sa.buffer_address(),
                w_qkv.buffer_address(), cos.buffer_address(), sin.buffer_address(),
            ],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_crs,
            compile_time_args=w_cta,
            runtime_args=r_rt,
            common_runtime_args=[
                attn_in.buffer_address(), q_out.buffer_address(), k_out.buffer_address(), v_out.buffer_address(),
            ],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_crs,
            compile_time_args=[heads],
            runtime_args=c_rt,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=fid,
                fp32_dest_acc_en=True,
                math_approx_mode=approx,
                dst_full_sync_en=False,
            ),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w, k_c], cbs=cbs)
        _CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [
            x.buffer_address(), ca.buffer_address(), sa.buffer_address(),
            w_qkv.buffer_address(), cos.buffer_address(), sin.buffer_address(),
        ]
        prog.kernels[1].common_runtime_args = [
            attn_in.buffer_address(), q_out.buffer_address(), k_out.buffer_address(), v_out.buffer_address(),
        ]

    STATS[0] += 1
    ttnn.generic_op([x, ca, sa, w_qkv, cos, sin, attn_in, q_out, k_out, v_out], prog)
    return attn_in, q_out, k_out, v_out
