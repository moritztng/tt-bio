"""Single-pass on-card RFD4 initial pair kernel (`rfd4_pair_init`).

Replaces host `norm` + `bucketize` + `take_along_dim(constant.scales, bins)`, the fp32 `constant.proj` DRAM read,
the fp32 `z_init` write, and the trunk entry `typecast(fp32 -> bfloat8_b)` + padded `multiply` with one Tensix
program that:
  1. holds `w_dist` [NB, C] and deduplicated static `palette` [UP, C] in core L1,
  2. computes exact IEEE fp32 squared CA distance (axis order 0, 2, 1) and bin index via exact uint32 thresholds
     on BRISC (zero `sqrtf`),
  3. accumulates `sum(x^2)` and `sum(x^2 * w^2)` in exact 32-bit DEST (no TF32 truncation), applies both RMSNorms
     and AdaLN, masks padding rows/cols to 0, and packs straight to `out_dtype` (`bfloat8_b` / `bfloat16` / `fp32`).
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import torch

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "rfd4_pair_init"
D_CB, P_CB, X_CB, WG_CB, BETA_CB, W2_CB, SCALE_CB, KEEP_CB = 0, 1, 2, 3, 4, 5, 6, 7
OUT_CB = 16
TAB_D_CB, TAB_P_CB, SID_CB, COORDS_CB, EDGES_CB, MASK_CB = 24, 25, 26, 27, 28, 29
_NUM_CBS = 64
_TILE_F32 = 32 * 32 * 4
_DEFAULT_CB_BUDGET = 1395424  # matches sdpa_generic.WH_CB_BUDGET (stricter than BH 1463808)
_CACHE: dict = {}


def _tile_bytes(dtype) -> int | None:
    import ttnn

    return {
        ttnn.float32: 32 * 32 * 4,
        ttnn.bfloat16: 32 * 32 * 2,
        ttnn.bfloat8_b: 32 * 32 + 64,
    }.get(dtype)


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _bits_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _sqrt_f32(bits: int) -> float:
    return _bits_f32(_f32_bits(math.sqrt(_bits_f32(bits))))


def edges_sq_thresholds(min_dist: float, max_dist: float, nbins: int) -> torch.Tensor:
    """`[32]` int32 tensor holding exact uint32 IEEE-754 float bits `thresh[k]` such that for finite fp32 `d2 >= 0`,
    `d2_bits >= thresh[k]` iff `sqrt_rn(d2) > edges[k]` (matching `torch.bucketize(d, edges, right=False)`)."""
    edges = torch.linspace(float(min_dist), float(max_dist), nbins - 1, dtype=torch.float32).tolist()
    out = [0x7F800000] * 32  # +inf sentinel past nb - 1
    for k, e in enumerate(edges):
        e32 = _bits_f32(_f32_bits(e))
        bits = _f32_bits(e32 * e32)
        while bits > 0 and _sqrt_f32(bits - 1) > e32:
            bits -= 1
        while _sqrt_f32(bits) <= e32:
            bits += 1
        out[k] = bits
    return torch.tensor(out, dtype=torch.int32)


def _l1_bytes(n: int, c: int, nb: int, up: int, out_dtype, has_mask: bool) -> int:
    return _l1_bytes_for_tile(n, c, nb, up, _tile_bytes(out_dtype), has_mask)


def _l1_bytes_for_tile(n: int, c: int, nb: int, up: int, out_tile_bytes: int, has_mask: bool) -> int:
    kt = c // 32
    return (
        2 * kt * _TILE_F32     # cb_d
        + 2 * kt * _TILE_F32   # cb_p
        + kt * _TILE_F32       # cb_x
        + kt * _TILE_F32       # cb_wg
        + kt * _TILE_F32       # cb_beta
        + kt * _TILE_F32       # cb_w2
        + _TILE_F32            # cb_scale
        + (_TILE_F32 if has_mask else 0)  # cb_keep
        + 2 * kt * out_tile_bytes  # cb_out
        + nb * c * 4           # cb_tab_d
        + up * c * 4           # cb_tab_p
        + n * 4                # cb_sid
        + n * 16               # cb_coords
        + 32 * 4               # cb_edges
        + (n * 4 if has_mask else 0)  # cb_mask
    )


def fits_l1(n: int, c: int, nb: int, up: int, *, out_tile_bytes: int = _TILE_F32, budget: int | None = None) -> bool:
    """Card-free shape and L1-budget check matching `eligible`, without importing `ttnn`."""
    if (n % 32 != 0 or c % 32 != 0 or nb < 2 or nb > 32 or up < 1 or up > 256):
        return False
    if budget is None:
        budget = _DEFAULT_CB_BUDGET
    return _l1_bytes_for_tile(n, c, nb, up, out_tile_bytes, True) <= budget


def eligible(w_dist, palette, sid, coords, edges, ln_w2, wg, beta, mask, out_dtype) -> bool:
    import ttnn

    if _tile_bytes(out_dtype) is None:
        return False
    ts = [w_dist, palette, sid, coords, edges, ln_w2, wg, beta, mask]
    want_dt = [
        ttnn.float32, ttnn.float32, ttnn.uint32, ttnn.float32, ttnn.uint32,
        ttnn.float32, ttnn.float32, ttnn.float32, ttnn.uint32,
    ]
    want_ly = [
        ttnn.ROW_MAJOR_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.ROW_MAJOR_LAYOUT,
        ttnn.ROW_MAJOR_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT,
        ttnn.TILE_LAYOUT, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT,
    ]
    if [t.dtype for t in ts] != want_dt or [t.layout for t in ts] != want_ly:
        return False
    if any(t.memory_config().buffer_type != ttnn.BufferType.DRAM for t in ts):
        return False
    nb, c = int(w_dist.shape[0]), int(w_dist.shape[1])
    up = int(palette.shape[0])
    B = int(wg.shape[0])
    n = int(sid.shape[1])
    su = int(sid.shape[0])
    if (n % 32 != 0 or c % 32 != 0 or nb < 2 or nb > 32 or up < 1 or up > 256
            or int(palette.shape[1]) != c or su not in (n, B * n)
            or [int(d) for d in coords.shape] != [B, n * 4]
            or [int(d) for d in edges.shape] != [1, 32]
            or [int(d) for d in ln_w2.shape] != [1, 32, c]
            or [int(d) for d in wg.shape] != [B, 32, c]
            or [int(d) for d in beta.shape] != [B, 32, c]
            or [int(d) for d in mask.shape] != [B, n]):
        return False
    # Check L1 budget against the arch's usable CB region (already excludes program reserve).
    from .sdpa_generic import cb_budget

    l1 = _l1_bytes(n, c, nb, up, out_dtype, True)
    return l1 <= cb_budget(w_dist.device().arch() == ttnn.Arch.WORMHOLE_B0)


def _build(w_dist, palette, sid, coords, edges, ln_w2, wg, beta, mask, out,
           out_dtype, has_mask: bool, eps1: float, eps2: float, device):
    import ttnn

    from . import core_split

    nb, c = int(w_dist.shape[0]), int(w_dist.shape[1])
    up = int(palette.shape[0])
    su = int(sid.shape[0])
    B = int(wg.shape[0])
    n = int(sid.shape[1])
    nt, kt = n // 32, c // 32
    units = B * n * nt
    g = device.compute_with_storage_grid_size()
    _, grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(g, units, 0)

    def cb(idx, fmt, page, depth):
        fd = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)
        return ttnn.CBDescriptor(total_size=depth * page, core_ranges=grid, format_descriptors=[fd])

    ot = _tile_bytes(out_dtype)
    hm = 1 if has_mask else 0
    cbs = [
        cb(D_CB, ttnn.float32, _TILE_F32, 2 * kt),
        cb(P_CB, ttnn.float32, _TILE_F32, 2 * kt),
        cb(X_CB, ttnn.float32, _TILE_F32, kt),
        cb(WG_CB, ttnn.float32, _TILE_F32, kt),
        cb(BETA_CB, ttnn.float32, _TILE_F32, kt),
        cb(W2_CB, ttnn.float32, _TILE_F32, kt),
        cb(SCALE_CB, ttnn.float32, _TILE_F32, 1),
        cb(OUT_CB, out_dtype, ot, 2 * kt),
        cb(TAB_D_CB, ttnn.float32, nb * c * 4, 1),
        cb(TAB_P_CB, ttnn.float32, up * c * 4, 1),
        cb(SID_CB, ttnn.uint32, n * 4, 1),
        cb(COORDS_CB, ttnn.float32, n * 16, 1),
        cb(EDGES_CB, ttnn.uint32, 32 * 4, 1),
    ]
    if has_mask:
        cbs.append(cb(KEEP_CB, ttnn.float32, _TILE_F32, 1))
        cbs.append(cb(MASK_CB, ttnn.uint32, n * 4, 1))

    rt = ttnn.RuntimeArgs()
    first = 0
    for group, per in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    rt[cx][cy] = [first, per]
                    first += per
    assert first == units, (first, units)

    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = lambda name: str(KERNEL_DIR / name)  # noqa: E731
    path = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=src("reader.cpp"),
        source_type=path,
        core_ranges=grid,
        compile_time_args=[n, nt, kt, nb, hm]
        + acc(w_dist) + acc(coords) + acc(edges)
        + acc(ln_w2) + acc(wg) + acc(beta) + acc(mask),
        runtime_args=rt,
        common_runtime_args=[0] * 7,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=src("writer.cpp"),
        source_type=path,
        core_ranges=grid,
        compile_time_args=[n, nt, kt, up, su] + acc(out) + acc(palette) + acc(sid),
        runtime_args=rt,
        common_runtime_args=[0] * 3,
        config=ttnn.WriterConfigDescriptor(),
    )
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
    for i in (D_CB, P_CB, X_CB, WG_CB, BETA_CB, W2_CB, SCALE_CB):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if has_mask:
        modes[KEEP_CB] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=src("compute.cpp"),
        source_type=path,
        core_ranges=grid,
        compile_time_args=[n, nt, kt, hm, _f32_bits(1.0 / c), _f32_bits(eps1), _f32_bits(eps2)],
        runtime_args=rt,
        config=cfg,
    )
    return [reader, writer, compute], cbs


def rfd4_pair_init(
    w_dist,
    palette,
    sid,
    coords,
    edges,
    ln_w2,
    wg,
    beta,
    mask,
    *,
    out_dtype=None,
    has_mask: bool = True,
    eps1: float = 1e-5,
    eps2: float = 1e-5,
):
    """Build masked `z_init [B, N, N, C]` directly in `out_dtype`, or return None when `eligible` declines."""
    import ttnn

    if out_dtype is None:
        out_dtype = ttnn.float32
    if not eligible(w_dist, palette, sid, coords, edges, ln_w2, wg, beta, mask, out_dtype):
        return None
    device = w_dist.device()
    B, n, c = int(wg.shape[0]), int(sid.shape[1]), int(w_dist.shape[1])
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, n, n, c]), out_dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    hm = 1 if has_mask else 0
    key = (
        device.id(), B, n, c, int(w_dist.shape[0]), int(palette.shape[0]),
        int(sid.shape[0]), out_dtype, hm, _f32_bits(eps1), _f32_bits(eps2),
    )
    if key not in _CACHE:
        _CACHE[key] = _build(
            w_dist, palette, sid, coords, edges, ln_w2, wg, beta, mask, out,
            out_dtype, has_mask, eps1, eps2, device,
        )
    kernels, cbs = _CACHE[key]
    kernels[0].common_runtime_args = [
        t.buffer_address() for t in (w_dist, coords, edges, ln_w2, wg, beta, mask)
    ]
    kernels[1].common_runtime_args = [
        t.buffer_address() for t in (out, palette, sid)
    ]
    ttnn.generic_op(
        [w_dist, palette, sid, coords, edges, ln_w2, wg, beta, mask, out],
        ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs),
    )
    return out
