"""Fused Blackhole C++ forward and backward kernels for RFD4 `PairUpdate` outer-write + residual.

Replaces the unfused sequence-to-pair broadcast write (`reshape` + `multiply`/`add` writing a full
`[B, N, N, C]` intermediate to DRAM) + `rne_add.residual_dual` in forward, and replaces the 7-op
unfused backward (`residual_dual_bw` + `multiply` + `sum(dim=2)` + `multiply` + `sum(dim=1)` with
its expensive dim=1 4D permute) with:
  1. Single-pass sequential-DRAM forward (`pair_opm_fwd_raw`):
       z_out[b, i, j, c] = z[b, i, j, c] + (pj[b, i, c] * pi[b, j, c]  or  pj[b, i, c] + pi[b, j, c])
       zb[b, i, j, c]    = rne_bf16(z_out[b, i, j, c])   (when z is float32)
  2. Single-pass sequential-DRAM backward Stage 1 + tiny Stage 2 reduction (`pair_opm_bwd_raw`):
       d[b, i, j, c]     = g_out[b, i, j, c] + f32(g_lo[b, i, j, c])
       dz[b, i, j, c]    = d[b, i, j, c]                 (zero-copy passthrough if only 1 grad matches z.dtype)
       dpi[b, j, c]      = sum_i d[b, i, j, c] * pj[b, i, c]   (or sum_i d for add mode)
       dpj[b, i, c]      = sum_j d[b, i, j, c] * pi[b, j, c]   (or sum_j d for add mode)

All accumulations run in exact fp32 DEST (`fp32_dest_acc_en=True`, `UnpackToDestFp32`).
Uses single-FIFO L1 ring accumulators (`ROW_TILES + GRAN` instead of ping-pong `2 * ROW_TILES`),
row-major merged `CoreRangeSet`, 8/8 GDDR6 channel bank staggering, and batched DEST compute.
Works identically on single-chip Blackhole, 32-chip `8x4` MeshDevice SPMD, MeshTrace, taped,
untaped, checkpointed (`ckpt=pair`/`on`), and masked/padded proteins.
"""

from __future__ import annotations

import math
from pathlib import Path

try:
    import ttnn
    from .. import ops as _ops
except ImportError:  # pragma: no cover - CPU-only test environments without ttnn
    ttnn = None  # type: ignore[assignment]
    _ops = None  # type: ignore[assignment]

from ..envflags import env_flag
from .opt_fused import _dev_key

KERNEL_DIR = Path(__file__).resolve().parent.parent / "kernels" / "rfd4_pair_opm"

TILE = 32
_NUM_CBS = 64
#: Max `NT * KT` tiles of `pi` (and fp32 `dpi` single-FIFO accumulator) held in L1 per core.
#: Single FIFO (`ROW_TILES + GRAN`) uses ~938 KB at 96 tiles (`N=256, C=384`) and ~1.24 MB at
#: 160 tiles (< Blackhole 1.5 MB L1). Exact L1 budget is also checked in `_fits_l1`.
MAX_PI_TILES = 160
_MAX_L1_BYTES = 1_320_000

#: Master switch for fused PairUpdate outer-write + residual (fwd + bwd).
PAIR_OPM_FUSED = env_flag("TT_BIO_PAIR_OPM_FUSED", True)

STATS = {
    "fwd_served": 0,
    "fwd_declined": 0,
    "bwd_served": 0,
    "bwd_declined": 0,
}

_FWD_CACHE: dict = {}
_BWD_CACHE: dict = {}
_RED_CACHE: dict = {}
ADDR_WRITE_MODE: str | None = None

_ELEM_BYTES = {} if ttnn is None else {ttnn.bfloat16: 2, ttnn.float32: 4}


def _tile_bytes(dtype) -> int:
    return TILE * TILE * _ELEM_BYTES[dtype]


def _cb(idx: int, grid, tiles: int, dtype, page_size: int | None = None):
    ps = _tile_bytes(dtype) if page_size is None else page_size
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=ps)
    return ttnn.CBDescriptor(total_size=tiles * ps, core_ranges=grid, format_descriptors=[fmt])


def _row_major_ranges(n: int, gx: int):
    """Cover the first `n` cores in row-major order `(i % gx, i // gx)` with <= 2 CoreRanges."""
    full_rows, rem = divmod(n, gx)
    ranges = []
    if full_rows:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full_rows - 1)))
    if rem:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
    return ttnn.CoreRangeSet(ranges)


def _fits_l1(nt: int, kt: int, *, is_bwd: bool = True) -> bool:
    row_tiles = nt * kt
    if row_tiles > MAX_PI_TILES:
        return False
    if not is_bwd:
        gran = 16 if (row_tiles % 16 == 0) else math.gcd(8, row_tiles)
        # cb_z(2*gran fp32) + cb_pi(row_tiles bf16) + cb_pj(2*kt bf16) + cb_pjt(kt bf16)
        # + cb_out(2*gran fp32) + cb_lo(2*gran bf16)
        l1 = (4 * gran) * 4096 + (row_tiles + 3 * kt + 2 * gran) * 2048
        return l1 <= _MAX_L1_BYTES
    gran = math.gcd(4, kt)
    # Worst-case bwd: gout(2g f32) + glo(2g f32) + pi(rt bf16) + pj(2kt bf16) + pjt(kt bf16)
    # + dz(2g f32) + dpi_final(2g f32) + dpi_ring(rt+g f32) + dpj_out(2kt f32) + dpj_ring(kt+g f32)
    # + stage(kt*128)
    f32_tiles = 8 * gran + (row_tiles + gran) + 2 * kt + (kt + gran)
    bf16_tiles = row_tiles + 3 * kt
    l1 = f32_tiles * 4096 + bf16_tiles * 2048 + kt * 128
    return l1 <= _MAX_L1_BYTES


def _bwd_bank_shifts(cid: int, nt: int, kt: int) -> tuple[int, int]:
    """Pick `(jt_shift, ct_shift)` so `(jt_shift * kt + ct_shift) % 8` spreads across all 8 GDDR6 banks."""
    target = cid & 7
    g = math.gcd(kt, 8)
    # Every multiple of `g` is reachable via `jt_shift * kt (mod 8)`, and `ct_shift` covers `0..g-1`.
    ct_shift = (target % g) % kt
    rem_bank = (target - ct_shift) & 7
    jt_shift = 0
    if nt > 1 and rem_bank != 0:
        for j in range(min(nt, 8)):
            if (j * kt) & 7 == rem_bank:
                jt_shift = j
                break
        else:
            jt_shift = (cid // g) % nt
    elif nt > 1:
        jt_shift = ((cid >> 3) % nt)
    return jt_shift, ct_shift


def _set_addr_mode(pd) -> None:
    global ADDR_WRITE_MODE
    if ADDR_WRITE_MODE is None:
        probe = 0xABCD1234
        n = len(pd.kernels[0].common_runtime_args)
        pd.kernels[0].common_runtime_args = [probe] + [0] * (n - 1)
        ADDR_WRITE_MODE = (
            "in_place" if list(pd.kernels[0].common_runtime_args)[0] == probe else "rebuild_pd"
        )


def _apply_common_args(entry: dict, common_r: list[int], common_w: list[int]):
    if ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
        return pd
    reader, writer, _ = entry["kernels"]
    reader.common_runtime_args = common_r
    writer.common_runtime_args = common_w
    pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=[], cbs=entry["cbs"])
    return pd


def _is_interleaved_tile(t) -> bool:
    return (
        t.layout == ttnn.TILE_LAYOUT
        and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and not t.is_sharded()
    )


def can_fuse(z, rd, low_dtype, pair_write: str, mask, *, taping: bool) -> bool:
    """Fast pre-check before `PairUpdate._factors` so we never duplicate `_factors` on decline."""
    if not PAIR_OPM_FUSED:
        return False
    if not taping and mask is None:
        # Leave untaped unmasked inference to `outer_residual` (which supports `stats_eps` and `pair_bfp8z`).
        return False
    if pair_write not in ("hadamard", "add"):
        return False
    if pair_write == "add" and mask is not None:
        return False
    zv = getattr(z, "value", z)
    if rd != zv.dtype or low_dtype != ttnn.bfloat16:
        return False
    if zv.dtype not in (ttnn.float32, ttnn.bfloat16) or not _is_interleaved_tile(zv):
        return False
    zs = [int(d) for d in zv.shape]
    if len(zs) != 4:
        return False
    B, N, M, C = zs
    if B < 1 or N != M or N < TILE or C < TILE or N % TILE or C % TILE:
        return False
    return _fits_l1(N // TILE, C // TILE, is_bwd=taping)


def eligible_fwd(z, pi, pj, *, mode: str = "hadamard") -> bool:
    if not PAIR_OPM_FUSED or mode not in ("hadamard", "add"):
        return False
    if z.dtype not in (ttnn.float32, ttnn.bfloat16):
        return False
    if pi.dtype != ttnn.bfloat16 or pj.dtype != ttnn.bfloat16:
        return False
    if not all(_is_interleaved_tile(t) for t in (z, pi, pj)):
        return False
    zs = [int(d) for d in z.shape]
    pis = [int(d) for d in pi.shape]
    pjs = [int(d) for d in pj.shape]
    if len(zs) != 4:
        return False
    B, N, M, C = zs
    if B < 1 or N != M or N < TILE or C < TILE or N % TILE or C % TILE:
        return False
    if pis != [B, N, C] or pjs != [B, N, C]:
        return False
    return _fits_l1(N // TILE, C // TILE, is_bwd=False)


def eligible_bwd(g_out, g_lo, pi, pj, *, mode: str = "hadamard", z_dtype=None) -> bool:
    if not PAIR_OPM_FUSED or mode not in ("hadamard", "add"):
        return False
    if g_out is None and g_lo is None:
        return False
    g_ref = g_out if g_out is not None else g_lo
    for g in (g_out, g_lo):
        if g is not None:
            if g.dtype not in (ttnn.float32, ttnn.bfloat16) or not _is_interleaved_tile(g):
                return False
            if [int(d) for d in g.shape] != [int(d) for d in g_ref.shape]:
                return False
    if pi.dtype not in (ttnn.bfloat16, ttnn.float32) or pj.dtype not in (ttnn.bfloat16, ttnn.float32):
        return False
    if mode == "hadamard" and (pi.dtype != ttnn.bfloat16 or pj.dtype != ttnn.bfloat16):
        return False
    if not (_is_interleaved_tile(pi) and _is_interleaved_tile(pj)):
        return False
    gs = [int(d) for d in g_ref.shape]
    if len(gs) != 4:
        return False
    B, N, M, C = gs
    if B < 1 or N != M or N < TILE or C < TILE or N % TILE or C % TILE:
        return False
    if [int(d) for d in pi.shape] != [B, N, C] or [int(d) for d in pj.shape] != [B, N, C]:
        return False
    if z_dtype is not None and z_dtype not in (ttnn.float32, ttnn.bfloat16):
        return False
    # `compute_bwd.cpp` static_asserts !(WRITE_DZ && DZ_BF16 && OPM_ADD)
    if mode == "add" and z_dtype == ttnn.bfloat16 and g_out is not None and g_lo is not None:
        return False
    return _fits_l1(N // TILE, C // TILE, is_bwd=True)


# ---------------------------------------------------------------------------
# Forward kernel builder & dispatcher
# ---------------------------------------------------------------------------

def _build_fwd(z, pi, pj, out, lo, *, mode: str):
    dev = z.device()
    B, N, _, C = (int(d) for d in z.shape)
    nt, kt = N // TILE, C // TILE
    row_tiles = nt * kt
    gran = 16 if (row_tiles % 16 == 0) else math.gcd(8, row_tiles)
    nchunks = row_tiles // gran
    bf16z = z.dtype == ttnn.bfloat16
    is_add = mode == "add"
    ch = 2 if (not is_add and gran % 2 == 0) else 1

    # Split across (bi, chunk) = B * N * nchunks for GRAN=16 in-flight reads AND <2% tail on mbs=4 & mbs=1.
    total_chunks = B * N * nchunks
    gs = dev.compute_with_storage_grid_size()
    gx, gy = gs.x, gs.y
    ncores = min(total_chunks, gx * gy)
    cores = [ttnn.CoreCoord(i % gx, i // gx) for i in range(ncores)]
    grid = _row_major_ranges(ncores, gx)

    base, extra = divmod(total_chunks, ncores)
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    c0 = 0
    for i, c in enumerate(cores):
        nc = base + (1 if i < extra else 0)
        bshift = (i & 7) % gran
        args = [c0, nc, bshift]
        rd[c.x][c.y] = args
        cp[c.x][c.y] = args
        wr[c.x][c.y] = args
        c0 += nc
    assert c0 == total_chunks

    cbs = [
        _cb(0, grid, 2 * gran, z.dtype),         # cb_z
        _cb(1, grid, row_tiles, ttnn.bfloat16),  # cb_pi
        _cb(2, grid, 2 * kt, ttnn.bfloat16),     # cb_pj
        _cb(3, grid, kt, ttnn.bfloat16),         # cb_pjt (reader scratch)
        _cb(16, grid, 2 * gran, z.dtype),        # cb_out
    ]
    if not bf16z:
        cbs.append(_cb(17, grid, 2 * gran, ttnn.bfloat16))  # cb_lo

    defines = [
        ("OPM_BF16", "1" if bf16z else "0"),
        ("OPM_ADD", "1" if is_add else "0"),
        ("OPM_CH", str(ch)),
    ]
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_fwd.cpp"),
        source_type=src,
        core_ranges=grid,
        compile_time_args=[kt, nt, N, gran] + acc(z) + acc(pi) + acc(pj),
        runtime_args=rd,
        common_runtime_args=[0, 0, 0],
        defines=defines,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_fwd.cpp"),
        source_type=src,
        core_ranges=grid,
        compile_time_args=[kt, nt, N, gran] + acc(out) + ([] if bf16z else acc(lo)),
        runtime_args=wr,
        common_runtime_args=[0] if bf16z else [0, 0],
        defines=defines,
        config=ttnn.WriterConfigDescriptor(),
    )
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    if not bf16z or is_add:
        modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
        if not bf16z:
            modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if is_add:
            modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
            modes[2] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_fwd.cpp"),
        source_type=src,
        core_ranges=grid,
        compile_time_args=[kt, nt, N, gran],
        runtime_args=cp,
        defines=defines,
        config=cfg,
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _set_addr_mode(pd)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs}


def pair_opm_fwd_raw(z, pi, pj, *, mode: str = "hadamard"):
    """Raw device forward: returns `(z_out, zb)` (`(z_out, z_out)` when `z.dtype == bfloat16`)."""
    dev = z.device()
    bf16z = z.dtype == ttnn.bfloat16
    out = ttnn.allocate_tensor_on_device(z.shape, z.dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    lo = out if bf16z else ttnn.allocate_tensor_on_device(
        z.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    key = (
        _dev_key(dev),
        tuple(int(d) for d in z.shape),
        z.dtype,
        mode,
        z.memory_config().buffer_type,
        pi.memory_config().buffer_type,
        pj.memory_config().buffer_type,
    )
    entry = _FWD_CACHE.get(key)
    if entry is None:
        entry = _build_fwd(z, pi, pj, out, lo, mode=mode)
        _FWD_CACHE[key] = entry
    common_r = [z.buffer_address(), pi.buffer_address(), pj.buffer_address()]
    common_w = [out.buffer_address()] if bf16z else [out.buffer_address(), lo.buffer_address()]
    pd = _apply_common_args(entry, common_r, common_w)
    io = [z, pi, pj, out] if bf16z else [z, pi, pj, out, lo]
    ttnn.generic_op(io, pd)
    STATS["fwd_served"] += 1
    return out, lo


# ---------------------------------------------------------------------------
# Backward Stage 1 + Stage 2 builders & dispatcher
# ---------------------------------------------------------------------------

def _plan_bwd_cores(dev, B: int, N: int):
    """Assign each batch `b` a disjoint set of cores so NO core crosses a batch boundary.

    Returns `(cores, assignments, batch_ranges)` where:
      - `cores`: list of active `CoreCoord`
      - `assignments`: list of `(b, row0, nrows, cid)` per core
      - `batch_ranges`: list of `(c_start, c_count)` for each batch `b in 0..B-1`
    """
    gs = dev.compute_with_storage_grid_size()
    gx, gy = gs.x, gs.y
    max_cores = gx * gy
    base_c, extra_c = divmod(max_cores, B)
    cores: list = []
    assignments: list[tuple[int, int, int, int]] = []
    batch_ranges: list[tuple[int, int]] = []
    cid = 0
    for b in range(B):
        cb_avail = base_c + (1 if b < extra_c else 0)
        cb_use = min(N, cb_avail)
        c_start = cid
        base_r, extra_r = divmod(N, cb_use)
        r0 = 0
        for local_c in range(cb_use):
            nr = base_r + (1 if local_c < extra_r else 0)
            cores.append(ttnn.CoreCoord(cid % gx, cid // gx) if ttnn is not None else (cid % gx, cid // gx))
            assignments.append((b, r0, nr, cid))
            r0 += nr
            cid += 1
        assert r0 == N
        batch_ranges.append((c_start, cb_use))
    return cores, assignments, batch_ranges


def _build_bwd_stage1(
    g_out, g_lo, pi, pj, dz, dpi_part, dpj_rm,
    *, B: int, N: int, C: int, mode: str,
    has_gout: bool, has_glo: bool, write_dz: bool, dz_dtype, do_pi: bool, do_pj: bool,
):
    dev = (g_out if g_out is not None else g_lo).device()
    nt, kt = N // TILE, C // TILE
    row_tiles = nt * kt
    gran = math.gcd(4, kt)
    is_add = mode == "add"

    gs = dev.compute_with_storage_grid_size()
    cores, assignments, batch_ranges = _plan_bwd_cores(dev, B, N)
    grid = _row_major_ranges(len(cores), gs.x)

    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, (b, row0, nr, cid) in zip(cores, assignments):
        jt_shift, ct_shift = _bwd_bank_shifts(cid, nt, kt)
        args = [b, row0, nr, cid, jt_shift, ct_shift]
        rd[c.x][c.y] = args
        cp[c.x][c.y] = args
        wr[c.x][c.y] = args

    f32, bf16 = ttnn.float32, ttnn.bfloat16
    gout_dt = g_out.dtype if has_gout else f32
    glo_dt = g_lo.dtype if has_glo else bf16
    dz_dt = dz_dtype if write_dz else f32

    cbs = []
    modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
    if has_gout:
        cbs.append(_cb(0, grid, 2 * gran, gout_dt))
        if gout_dt == f32:
            modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if has_glo:
        cbs.append(_cb(1, grid, 2 * gran, glo_dt))
        if glo_dt == f32:
            modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if do_pj and not is_add:
        cbs.append(_cb(2, grid, row_tiles, bf16))       # cb_pi
    if do_pi and not is_add:
        cbs.append(_cb(3, grid, 2 * kt, bf16))          # cb_pj (full 32x32 broadcast)
        cbs.append(_cb(4, grid, kt, bf16))              # cb_pjt (reader scratch)
    if write_dz:
        cbs.append(_cb(16, grid, 2 * gran, dz_dt))      # cb_dz
    if do_pi:
        cbs.append(_cb(17, grid, 2 * gran, f32))        # cb_dpi_final
        cbs.append(_cb(24, grid, row_tiles + gran, f32))  # cb_dpi (single FIFO ring)
        modes[24] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if do_pj:
        cbs.append(_cb(18, grid, 2 * kt, f32))          # cb_dpj_out (exact fp32 sfpu_reduce output)
        cbs.append(_cb(26, grid, kt + gran, f32))       # cb_dpj (single FIFO ring)
        cbs.append(_cb(30, grid, 1, f32, page_size=C * 4))  # cb_dpj_stage (writer staging row)
        modes[26] = ttnn.UnpackToDestMode.UnpackToDestFp32

    defines = [
        ("HAS_GOUT", "1" if has_gout else "0"),
        ("HAS_GLO", "1" if has_glo else "0"),
        ("GOUT_F32", "1" if (has_gout and gout_dt == f32) else "0"),
        ("GLO_F32", "1" if (has_glo and glo_dt == f32) else "0"),
        ("WRITE_DZ", "1" if write_dz else "0"),
        ("DZ_BF16", "1" if (write_dz and dz_dt == bf16) else "0"),
        ("DO_PI", "1" if do_pi else "0"),
        ("DO_PJ", "1" if do_pj else "0"),
        ("OPM_ADD", "1" if is_add else "0"),
    ]
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    g_dummy = g_out if has_gout else g_lo
    t0 = g_out if has_gout else g_dummy
    t1 = g_lo if has_glo else g_dummy
    w_dummy = dz if write_dz else (dpi_part if do_pi else dpj_rm)
    w0 = dz if write_dz else w_dummy
    w1 = dpi_part if do_pi else w_dummy
    w2 = dpj_rm if do_pj else w_dummy

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_bwd.cpp"),
        source_type=src,
        core_ranges=grid,
        compile_time_args=[kt, nt, N, gran] + acc(t0) + acc(t1) + acc(pi) + acc(pj),
        runtime_args=rd,
        common_runtime_args=[0, 0, 0, 0],
        defines=defines,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_bwd.cpp"),
        source_type=src,
        core_ranges=grid,
        compile_time_args=[kt, nt, N, gran] + acc(w0) + acc(w1) + acc(w2),
        runtime_args=wr,
        common_runtime_args=[0, 0, 0],
        defines=defines,
        config=ttnn.WriterConfigDescriptor(),
    )
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_bwd.cpp"),
        source_type=src,
        core_ranges=grid,
        compile_time_args=[kt, nt, N, gran],
        runtime_args=cp,
        defines=defines,
        config=cfg,
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _set_addr_mode(pd)
    return {
        "pd": pd,
        "kernels": [reader, writer, compute],
        "cbs": cbs,
        "num_cores": len(cores),
        "batch_ranges": batch_ranges,
    }


def _build_bwd_stage2(
    dpi_part, dpj_rm, dpi, dpj,
    *, B: int, N: int, C: int, batch_ranges: list[tuple[int, int]],
    do_pi: bool, do_pj: bool, pi_dtype, pj_dtype,
):
    dev = (dpi if do_pi else dpj).device()
    nt, kt = N // TILE, C // TILE
    row_tiles = nt * kt
    total_tiles = B * row_tiles

    gs = dev.compute_with_storage_grid_size()
    gx, gy = gs.x, gs.y
    ncores = min(total_tiles, gx * gy)
    cores = [ttnn.CoreCoord(i % gx, i // gx) for i in range(ncores)]
    grid = _row_major_ranges(ncores, gx)

    base, extra = divmod(total_tiles, ncores)
    max_nt_c = base + (1 if extra else 0)
    max_arg_len = 2 + 3 * max_nt_c
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    t0 = 0
    for i, c in enumerate(cores):
        nt_c = base + (1 if i < extra else 0)
        args = [i, nt_c]
        for k in range(nt_c):
            tid = t0 + k
            b = tid // row_tiles
            c_start, c_count = batch_ranges[b]
            args.extend([tid, c_start, c_count])
        if len(args) < max_arg_len:
            args.extend([0] * (max_arg_len - len(args)))
        rd[c.x][c.y] = args
        cp[c.x][c.y] = args
        wr[c.x][c.y] = args
        t0 += nt_c
    assert t0 == total_tiles

    f32, bf16 = ttnn.float32, ttnn.bfloat16
    cbs = []
    modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
    if do_pi:
        cbs.append(_cb(0, grid, 6, f32))       # cb_dpi_in (double-buffered RED_BATCH=3)
        cbs.append(_cb(16, grid, 2, pi_dtype)) # cb_dpi_out
        modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if do_pj:
        cbs.append(_cb(1, grid, 2, f32))       # cb_dpj_in
        cbs.append(_cb(2, grid, 1, f32))       # cb_rm_scratch (4 KB = 32x32 fp32)
        cbs.append(_cb(17, grid, 2, pj_dtype)) # cb_dpj_out
        modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32

    defines = [
        ("DO_PI", "1" if do_pi else "0"),
        ("DO_PJ", "1" if do_pj else "0"),
        ("PI_BF16", "1" if (do_pi and pi_dtype == bf16) else "0"),
        ("PJ_BF16", "1" if (do_pj and pj_dtype == bf16) else "0"),
        ("MAX_ARG_LEN", str(max_arg_len)),
    ]
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    in_dummy = dpi_part if do_pi else dpj_rm
    out_dummy = dpi if do_pi else dpj
    r0_t = dpi_part if do_pi else in_dummy
    r1_t = dpj_rm if do_pj else in_dummy
    w0_t = dpi if do_pi else out_dummy
    w1_t = dpj if do_pj else out_dummy

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_bwd_reduce.cpp"),
        source_type=src,
        core_ranges=grid,
        compile_time_args=[kt, nt, N] + acc(r0_t) + acc(r1_t),
        runtime_args=rd,
        common_runtime_args=[0, 0],
        defines=defines,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_bwd_reduce.cpp"),
        source_type=src,
        core_ranges=grid,
        compile_time_args=acc(w0_t) + acc(w1_t),
        runtime_args=wr,
        common_runtime_args=[0, 0],
        defines=defines,
        config=ttnn.WriterConfigDescriptor(),
    )
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_bwd_reduce.cpp"),
        source_type=src,
        core_ranges=grid,
        compile_time_args=[],
        runtime_args=cp,
        defines=defines,
        config=cfg,
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _set_addr_mode(pd)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs}


def pair_opm_bwd_raw(
    g_out, g_lo, pi, pj,
    *, mode: str = "hadamard", z_dtype=None,
    need_dz: bool = True, need_pi: bool = True, need_pj: bool = True,
):
    """Raw device backward: returns `(dz, dpi, dpj)` with exact fp32 accumulation."""
    if g_out is None and g_lo is None:
        return None, None, None
    g_ref = g_out if g_out is not None else g_lo
    dev = g_ref.device()
    B, N, _, C = (int(d) for d in g_ref.shape)
    if z_dtype is None:
        z_dtype = g_ref.dtype

    has_gout = g_out is not None
    has_glo = g_lo is not None
    dz_pass = None
    if not need_dz:
        write_dz = False
    elif has_gout and not has_glo and g_out.dtype == z_dtype:
        write_dz = False
        dz_pass = g_out
    elif has_glo and not has_gout and g_lo.dtype == z_dtype:
        write_dz = False
        dz_pass = g_lo
    else:
        write_dz = True

    if not write_dz and not need_pi and not need_pj:
        return dz_pass, None, None

    _, _, batch_ranges = _plan_bwd_cores(dev, B, N)
    total_active = sum(cnt for _, cnt in batch_ranges)

    dz = (
        ttnn.allocate_tensor_on_device(g_ref.shape, z_dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
        if write_dz else None
    )
    dpi_part = (
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([total_active, N, C]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        if need_pi else None
    )
    dpj_rm = (
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([B * N, C]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        if need_pj else None
    )

    k1 = (
        _dev_key(dev), B, N, C, mode,
        has_gout, g_out.dtype if has_gout else None,
        has_glo, g_lo.dtype if has_glo else None,
        write_dz, z_dtype if write_dz else None,
        need_pi, need_pj,
    )
    e1 = _BWD_CACHE.get(k1)
    if e1 is None:
        e1 = _build_bwd_stage1(
            g_out, g_lo, pi, pj, dz, dpi_part, dpj_rm,
            B=B, N=N, C=C, mode=mode,
            has_gout=has_gout, has_glo=has_glo,
            write_dz=write_dz, dz_dtype=z_dtype,
            do_pi=need_pi, do_pj=need_pj,
        )
        _BWD_CACHE[k1] = e1

    common_r1 = [
        g_out.buffer_address() if has_gout else 0,
        g_lo.buffer_address() if has_glo else 0,
        pi.buffer_address() if (need_pj and mode != "add") else 0,
        pj.buffer_address() if (need_pi and mode != "add") else 0,
    ]
    common_w1 = [
        dz.buffer_address() if write_dz else 0,
        dpi_part.buffer_address() if need_pi else 0,
        dpj_rm.buffer_address() if need_pj else 0,
    ]
    pd1 = _apply_common_args(e1, common_r1, common_w1)
    io1 = [t for t in (g_out, g_lo, pi, pj, dz, dpi_part, dpj_rm) if t is not None]
    ttnn.generic_op(io1, pd1)

    dpi = None
    dpj = None
    if need_pi or need_pj:
        if need_pi:
            dpi = ttnn.allocate_tensor_on_device(
                pi.shape, pi.dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
            )
        if need_pj:
            dpj = ttnn.allocate_tensor_on_device(
                pj.shape, pj.dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
            )
        k2 = (
            _dev_key(dev), B, N, C, tuple(e1["batch_ranges"]),
            need_pi, pi.dtype if need_pi else None,
            need_pj, pj.dtype if need_pj else None,
        )
        e2 = _RED_CACHE.get(k2)
        if e2 is None:
            e2 = _build_bwd_stage2(
                dpi_part, dpj_rm, dpi, dpj,
                B=B, N=N, C=C, batch_ranges=e1["batch_ranges"],
                do_pi=need_pi, do_pj=need_pj,
                pi_dtype=pi.dtype, pj_dtype=pj.dtype,
            )
            _RED_CACHE[k2] = e2
        common_r2 = [
            dpi_part.buffer_address() if need_pi else 0,
            dpj_rm.buffer_address() if need_pj else 0,
        ]
        common_w2 = [
            dpi.buffer_address() if need_pi else 0,
            dpj.buffer_address() if need_pj else 0,
        ]
        pd2 = _apply_common_args(e2, common_r2, common_w2)
        io2 = [t for t in (dpi_part, dpj_rm, dpi, dpj) if t is not None]
        ttnn.generic_op(io2, pd2)
        if dpi_part is not None:
            ttnn.deallocate(dpi_part)
        if dpj_rm is not None:
            ttnn.deallocate(dpj_rm)

    STATS["bwd_served"] += 1
    return (dz if write_dz else dz_pass), dpi, dpj


# ---------------------------------------------------------------------------
# Unified taped + untaped entrypoint for `PairUpdate.run`
# ---------------------------------------------------------------------------

def pair_opm_residual(z, pi, pj, *, mode: str = "hadamard"):
    """Fused `(z_out, zb)` for `z + pj[:, :, None, :] (* or +) pi[:, None, :, :]`.

    Works both untaped and under `tt_bio.taped_ttnn.tape()`. Returns `None` on decline so the
    caller falls through cleanly to the composed path.
    """
    if not PAIR_OPM_FUSED:
        STATS["fwd_declined"] += 1
        return None

    if not _ops.taping():
        if not eligible_fwd(z, pi, pj, mode=mode):
            STATS["fwd_declined"] += 1
            return None
        return pair_opm_fwd_raw(z, pi, pj, mode=mode)

    import sys as _sys
    ag = _sys.modules["tt_bio.autograd"]
    tt = _sys.modules["tt_bio.taped_ttnn"]

    tz, tpi, tpj = tt._wrap(z), tt._wrap(pi), tt._wrap(pj)
    zv, piv, pjv = tz.value, tpi.value, tpj.value
    if not eligible_fwd(zv, piv, pjv, mode=mode):
        STATS["fwd_declined"] += 1
        return None

    with _ops.suspend_tape():
        out_v, lo_v = pair_opm_fwd_raw(zv, piv, pjv, mode=mode)

    if not ag.is_grad_enabled() or not (tz.requires_grad or tpi.requires_grad or tpj.requires_grad):
        out = ag.Tensor(out_v)
        return (out, out) if lo_v is out_v else (out, ag.Tensor(lo_v))

    z_dtype = zv.dtype
    reads = (1, 2) if mode == "hadamard" else ()
    parents = [tz, tpi, tpj]

    def _run_bwd(g_out, g_lo):
        if g_out is None and g_lo is None:
            return
        cur_pi, cur_pj = tpi.value, tpj.value
        if eligible_bwd(g_out, g_lo, cur_pi, cur_pj, mode=mode, z_dtype=z_dtype):
            dz, dpi, dpj = pair_opm_bwd_raw(
                g_out, g_lo, cur_pi, cur_pj,
                mode=mode, z_dtype=z_dtype,
                need_dz=tz.requires_grad,
                need_pi=tpi.requires_grad,
                need_pj=tpj.requires_grad,
            )
            if tz.requires_grad and dz is not None:
                tz.add_grad(dz)
            if tpi.requires_grad and dpi is not None:
                tpi.add_grad(dpi)
            if tpj.requires_grad and dpj is not None:
                tpj.add_grad(dpj)
            return
        # Fallback (should not happen for eligible forward shapes, kept for safety)
        STATS["bwd_declined"] += 1
        if g_out is not None and g_lo is not None:
            g_lo_32 = g_lo if g_lo.dtype == ttnn.float32 else ttnn.typecast(g_lo, ttnn.float32)
            g_out_32 = g_out if g_out.dtype == ttnn.float32 else ttnn.typecast(g_out, ttnn.float32)
            d = ttnn.add(g_out_32, g_lo_32)
            if g_lo_32 is not g_lo:
                ttnn.deallocate(g_lo_32)
            if g_out_32 is not g_out:
                ttnn.deallocate(g_out_32)
            own_d = True
        else:
            d = g_out if g_out is not None else g_lo
            own_d = False
        if tz.requires_grad:
            tz.add_grad(d if d.dtype == z_dtype else ttnn.typecast(d, z_dtype))
        d_low = d if d.dtype == cur_pi.dtype else ttnn.typecast(d, cur_pi.dtype)
        B_, N_, C_ = (int(v) for v in cur_pi.shape)
        if tpi.requires_grad:
            if mode == "hadamard":
                pj4 = ttnn.reshape(cur_pj, (B_, N_, 1, C_))
                prod = ttnn.multiply(d_low, pj4)
                dpi_f = ag._reduce_to(prod, (B_, 1, N_, C_))
                ttnn.deallocate(prod)
            else:
                dpi_f = ag._reduce_to(d_low, (B_, 1, N_, C_))
            tpi.add_grad(ttnn.reshape(dpi_f, (B_, N_, C_)))
        if tpj.requires_grad:
            if mode == "hadamard":
                pi4 = ttnn.reshape(cur_pi, (B_, 1, N_, C_))
                prod = ttnn.multiply(d_low, pi4)
                dpj_f = ag._reduce_to(prod, (B_, N_, 1, C_))
                ttnn.deallocate(prod)
            else:
                dpj_f = ag._reduce_to(d_low, (B_, N_, 1, C_))
            tpj.add_grad(ttnn.reshape(dpj_f, (B_, N_, C_)))
        if d_low is not d:
            ttnn.deallocate(d_low)
        if own_d and (not tz.requires_grad or d.dtype != z_dtype):
            ttnn.deallocate(d)

    if lo_v is out_v:
        out = ag._tape(out_v, parents, lambda: (lambda g: _run_bwd(g, None)), reads=reads)
        return out, out

    seeds: list = [None, None]

    def fire():
        g_out, g_lo = seeds[0], seeds[1]
        seeds[0] = seeds[1] = None
        _run_bwd(g_out, g_lo)

    out = ag._tape(out_v, parents, lambda: (lambda g: seeds.__setitem__(0, g)), reads=reads)
    lo = ag._tape(lo_v, parents, lambda: (lambda g: seeds.__setitem__(1, g)), reads=reads)
    if out.node is not None:
        out.node.group = fire
    if lo.node is not None:
        lo.node.group = fire
    return out, lo
