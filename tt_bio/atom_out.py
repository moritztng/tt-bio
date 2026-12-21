"""Fused 120-core Atom SWA gated output projection + residual kernel.

Computes:
    out = x + ga * (((merge_heads(ctx) * valid) * sigmoid(attn_in @ w_g)) @ w_o)

for B * NP x 128 Atom SWA blocks (H=4 heads, head_dim=32) with w_g[4,4] and w_o[4,4]
kept resident in L1 on every core. Eliminates merge_heads, valid mul, gate linear,
gate sigmoid, gate mul, out_proj linear, and residual addcmul (6 separate DRAM ops -> 1).
"""
from __future__ import annotations

from pathlib import Path
import ttnn

_KDIR = Path(__file__).resolve().parent / "kernels" / "atom_out"
_DT = 4
_WT = _DT * _DT  # 16 tiles (32 KB bf16 / 17 KB bfp8)
_CACHE: dict = {}
STATS = [0, 0]


def _tile_bytes(dt) -> int:
    if dt == ttnn.bfloat16:
        return 2048
    if dt == ttnn.bfloat8_b:
        return 1088
    if dt == ttnn.float32:
        return 4096
    raise ValueError(f"unsupported dtype for atom_out_res: {dt}")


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


def atom_out_res(x, attn_in, ga, valid, ctx, w_g, w_o, ckc=None, memory_config=None):
    """Return x + ga * (((merge(ctx) * valid) * sigmoid(attn_in @ w_g)) @ w_o), or None."""
    for t in (x, attn_in, ga, valid, ctx):
        if (
            t is None
            or t.layout != ttnn.TILE_LAYOUT
            or t.dtype != ttnn.bfloat16
            or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
        ):
            STATS[1] += 1
            return None
    for w in (w_g, w_o):
        if (
            w.layout != ttnn.TILE_LAYOUT
            or w.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b)
            or w.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
        ):
            STATS[1] += 1
            return None
    sh = [int(s) for s in x.shape]
    pad = [int(s) for s in x.padded_shape]
    if len(sh) != 3 or sh != pad or sh[1] % 32 != 0 or sh[2] != 128:
        STATS[1] += 1
        return None
    B, N, _ = sh
    for t in (attn_in, ga):
        if [int(s) for s in t.padded_shape] != sh:
            STATS[1] += 1
            return None
    if [int(s) for s in ctx.shape] != [B, 4, N, 32] or [int(s) for s in ctx.padded_shape] != [B, 4, N, 32]:
        STATS[1] += 1
        return None
    if [int(s) for s in valid.padded_shape] != [B, N, 32] or int(valid.shape[0]) != B or int(valid.shape[1]) != N:
        STATS[1] += 1
        return None
    if [int(s) for s in w_g.padded_shape] != [128, 128] or [int(s) for s in w_o.padded_shape] != [128, 128]:
        STATS[1] += 1
        return None

    dev = x.device()
    nt = N // 32
    total_rows = B * nt
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    n_cores = min(gx * gy, total_rows)
    if n_cores <= 0:
        STATS[1] += 1
        return None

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
        gen, id(dev), gx, gy, B, N, fid, approx, w_g.dtype, w_o.dtype,
        x.memory_config().buffer_type, attn_in.memory_config().buffer_type,
        ga.memory_config().buffer_type, valid.memory_config().buffer_type,
        ctx.memory_config().buffer_type, w_g.memory_config().buffer_type,
        w_o.memory_config().buffer_type, out_mc.buffer_type,
    )
    prog = _CACHE.get(key)
    if prog is None:
        for k in [k for k in _CACHE if k[0] != gen]:
            del _CACHE[k]
        coords = [ttnn.CoreCoord(i % gx, i // gx) for i in range(n_cores)]
        if n_cores == gx * gy:
            grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        else:
            grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        ranges = _split_range(total_rows, n_cores)
        r_args = [(c, [rf, rc]) for c, (rf, rc) in zip(coords, ranges)]
        c_args = [(c, [rc]) for c, (_, rc) in zip(coords, ranges)]

        bf16 = ttnn.bfloat16
        cbs = [
            _cb(0, grid, w_g.dtype, _WT),
            _cb(1, grid, w_o.dtype, _WT),
            _cb(2, grid, bf16, 2 * _DT),
            _cb(3, grid, bf16, 2 * _DT),
            _cb(4, grid, bf16, 2 * _DT),
            _cb(5, grid, bf16, 2),
            _cb(6, grid, bf16, 2 * _DT),
            _cb(16, grid, bf16, 2 * _DT),
            _cb(17, grid, bf16, _DT),
            _cb(18, grid, bf16, _DT),
            _cb(19, grid, bf16, _DT),
            _cb(20, grid, bf16, _DT),
            _cb(21, grid, bf16, _DT),
        ]

        ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        r_cta = [nt] + ta(x) + ta(attn_in) + ta(ga) + ta(valid) + ta(ctx) + ta(w_g) + ta(w_o)
        w_cta = ta(out)

        r_k = ttnn.KernelDescriptor(
            kernel_source=str(_KDIR / "reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=r_cta,
            runtime_args=r_args,
            common_runtime_args=[t.buffer_address() for t in (x, attn_in, ga, valid, ctx, w_g, w_o)],
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
            ),
        )
        w_k = ttnn.KernelDescriptor(
            kernel_source=str(_KDIR / "writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=w_cta,
            runtime_args=r_args,
            common_runtime_args=[out.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
            ),
        )
        c_k = ttnn.KernelDescriptor(
            kernel_source=str(_KDIR / "compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=[],
            runtime_args=c_args,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=fid,
                fp32_dest_acc_en=True,
                bfp8_pack_precise=False,
                math_approx_mode=approx,
                dst_full_sync_en=False,
            ),
        )
        prog = ttnn.ProgramDescriptor(kernels=[r_k, w_k, c_k], semaphores=[], cbs=cbs)
        _CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [
            t.buffer_address() for t in (x, attn_in, ga, valid, ctx, w_g, w_o)
        ]
        prog.kernels[1].common_runtime_args = [out.buffer_address()]

    STATS[0] += 1
    ttnn.generic_op([x, attn_in, ga, valid, ctx, w_g, w_o, out], prog)
    return out
