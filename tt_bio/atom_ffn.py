"""Fused 120-core Atom SWA FFN + RMS-AdaLN + gated residual for ESMFold2.

Replaces the entire second half of `SWAAtomBlock` (7 ops, 24/120 cores in `mm_gate`):
  ffn_in = rms_norm(x, eps) * cf + sf       (cf already has +1.0 folded in)
  g      = silu(ffn_in @ w1) * (ffn_in @ w2)
  y      = g @ w_down
  out    = x + gf * y

All 3 weights (`w1 [128,256]`, `w2 [128,256]`, `w_down [256,128]`) total 192 KB in bf16
(102 KB in bfp8) and stay resident in L1 on every active core. Work is 100% row-independent
across `B * (N // 32)` row tiles: zero multicasts, zero barriers, zero DRAM spills of `ffn_in`,
`g`, or `y`.
"""
from __future__ import annotations

import struct
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "atom_ffn"
TILE = 32
DT = 4   # d_atom = 128
HT = 8   # ffn_hidden = 256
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


def atom_ffn_blk(
    x: ttnn.Tensor,
    cf: ttnn.Tensor,
    sf: ttnn.Tensor,
    gf: ttnn.Tensor,
    w1: ttnn.Tensor,
    w2: ttnn.Tensor,
    w_down: ttnn.Tensor,
    *,
    ckc=None,
    eps: float = 1e-6,
    memory_config=None,
):
    """Return `x + gf * ((silu(h @ w1) * (h @ w2)) @ w_down)` with `h = rms_norm(x, eps) * cf + sf`.
    Returns None if shape/layout/dtype is ineligible."""
    for t in (x, cf, sf, gf):
        if (
            t.dtype != ttnn.bfloat16
            or t.layout != ttnn.TILE_LAYOUT
            or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
        ):
            STATS[1] += 1
            return None
    for w in (w1, w2, w_down):
        if (
            w.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b)
            or w.layout != ttnn.TILE_LAYOUT
            or w.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
        ):
            STATS[1] += 1
            return None
    sh = [int(d) for d in x.shape]
    pad = [int(d) for d in x.padded_shape]
    if len(sh) != 3 or sh != pad or sh[1] % TILE != 0 or sh[2] != DT * TILE:
        STATS[1] += 1
        return None
    for t in (cf, sf, gf):
        if [int(d) for d in t.padded_shape] != sh:
            STATS[1] += 1
            return None
    if (
        [int(d) for d in w1.padded_shape] != [DT * TILE, HT * TILE]
        or [int(d) for d in w2.padded_shape] != [DT * TILE, HT * TILE]
        or [int(d) for d in w_down.padded_shape] != [HT * TILE, DT * TILE]
    ):
        STATS[1] += 1
        return None

    B, N, _ = sh
    LT = N // TILE
    R = B * LT
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    ncores = min(R, gx * gy)
    out_mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(sh), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, out_mc
    )

    fid = ttnn.MathFidelity.HiFi2
    approx = False
    if ckc is not None:
        fid = getattr(ckc, "math_fidelity", fid)
        approx = bool(getattr(ckc, "math_approx_mode", False))

    from .tenstorrent import device_generation
    gen = device_generation()
    key = (
        gen, id(dev), gx, gy, B, N, eps, fid, approx,
        w1.dtype, w2.dtype, w_down.dtype,
        x.memory_config().buffer_type, cf.memory_config().buffer_type,
        sf.memory_config().buffer_type, gf.memory_config().buffer_type,
        w1.memory_config().buffer_type, w2.memory_config().buffer_type,
        w_down.memory_config().buffer_type, out_mc.buffer_type,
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
        scaler_bits = _bf16_bcast_bits(1.0 / float(DT * TILE))
        eps_bits = _f32_bits(eps)

        bf16, f32 = ttnn.bfloat16, ttnn.float32
        cbs = [
            _cb(0, all_crs, w1.dtype, DT * HT),      # cb_w1 (resident)
            _cb(1, all_crs, w2.dtype, DT * HT),      # cb_w2 (resident)
            _cb(2, all_crs, w_down.dtype, HT * DT),  # cb_wd (resident)
            _cb(3, all_crs, bf16, 2 * DT),           # cb_x (double-buf)
            _cb(4, all_crs, bf16, 2 * DT),           # cb_cf (double-buf)
            _cb(5, all_crs, bf16, 2 * DT),           # cb_sf (double-buf)
            _cb(6, all_crs, bf16, 2 * DT),           # cb_gf (double-buf)
            _cb(7, all_crs, bf16, 1),                # cb_scaler (1/128)
            _cb(8, all_crs, f32, 1),                 # cb_eps
            _cb(16, all_crs, bf16, 2 * DT),          # cb_out (double-buf)
            _cb(17, all_crs, f32, DT),               # cb_x2 / scratch fp32
            _cb(18, all_crs, f32, 1),                # cb_sum
            _cb(19, all_crs, f32, 1),                # cb_rstd
            _cb(20, all_crs, bf16, DT),              # cb_h
            _cb(21, all_crs, f32, 4),                # cb_u1 (half of HT)
            _cb(22, all_crs, bf16, HT),              # cb_g
            _cb(23, all_crs, bf16, DT),              # cb_y
        ]

        ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        r_cta = [scaler_bits, eps_bits] + ta(x) + ta(cf) + ta(sf) + ta(gf) + ta(w1) + ta(w2) + ta(w_down)
        w_cta = ta(out)
        r_rt = [(c, [rf, rc]) for c, (rf, rc) in zip(coords, ranges)]
        c_rt = [(c, [rc]) for c, (_, rc) in zip(coords, ranges)]

        k_r = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_crs,
            compile_time_args=r_cta,
            runtime_args=r_rt,
            common_runtime_args=[
                x.buffer_address(), cf.buffer_address(), sf.buffer_address(), gf.buffer_address(),
                w1.buffer_address(), w2.buffer_address(), w_down.buffer_address(),
            ],
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
            ),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_crs,
            compile_time_args=w_cta,
            runtime_args=r_rt,
            common_runtime_args=[out.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
            ),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_crs,
            compile_time_args=[],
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
            x.buffer_address(), cf.buffer_address(), sf.buffer_address(), gf.buffer_address(),
            w1.buffer_address(), w2.buffer_address(), w_down.buffer_address(),
        ]
        prog.kernels[1].common_runtime_args = [out.buffer_address()]

    STATS[0] += 1
    ttnn.generic_op([x, cf, sf, gf, w1, w2, w_down, out], prog)
    return out
