"""Fused PairBiasAttention forward and backward kernels for RFD4 trunk blocks.

Replaces `concat -> split_heads -> fused_sdpa -> merge_heads -> typecast` (forward) and the
chunked-recompute score/softmax backward (backward) with two custom Tensix programs that read
`q, k, v` directly in `[B, N, H*D]` (or `[B, H, N, D]`) layout and keep all `[B, H, N, N]`
float32 attention scores, probabilities, and score gradients strictly in L1 SRAM.

Convention (matches `tt_bio.tenstorrent.fused_sdpa` and `tt_bio.taped_ttnn._v_sdpa`):
    S = (Q @ K^T + bias) * scale
    P = softmax(S, dim=-1)
    O = P @ V
where `bias` arrives pre-scaled by `1 / scale` (`sqrt(head_dim)`), so `d_bias = dS * scale` is
already in the caller's unscaled bias convention with zero extra scale or clone passes.
"""

from __future__ import annotations

import struct
from pathlib import Path

try:
    import ttnn
except ImportError:  # CPU-only installs without Tenstorrent runtime
    ttnn = None  # type: ignore[assignment]

from ..envflags import env_flag


def _ag():
    from .. import autograd as ag
    return ag


def _sg():
    from .. import sdpa_generic as SG
    return SG

KERNEL_DIR = Path(__file__).resolve().parent.parent / "kernels" / "rfd4_attn"
TILE = 32
DST_TILES_FP32_ACC = 4

#: Enable fused `PairBiasAttention` forward + backward kernels.
ATTN_FUSED = env_flag("TT_BIO_RFD4_ATTN_FUSED", True)

#: `[fwd_served, fwd_declined, bw_served, bw_declined]`
STATS = [0, 0, 0, 0]

_FWD_CACHE: dict = {}
_BW_CACHE: dict = {}
_ADDR_WRITE_MODE: str | None = None


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _tile_bytes(dtype) -> int:
    if dtype == ttnn.float32:
        return 4096
    if dtype == ttnn.bfloat16:
        return 2048
    raise ValueError(f"unsupported dtype for rfd4_attn: {dtype}")


def _blk_for(nt: int, max_blk: int = DST_TILES_FP32_ACC) -> int:
    for b in range(min(nt, max_blk), 0, -1):
        if nt % b == 0:
            return b
    return 1


def _largest_subblock(m: int, n: int, dst: int = DST_TILES_FP32_ACC) -> tuple[int, int]:
    best = (1, 1)
    best_area = 1
    for h in range(1, min(m, dst) + 1):
        if m % h:
            continue
        for w in range(1, min(n, dst // h) + 1):
            if n % w:
                continue
            area = h * w
            if area > best_area or (area == best_area and w > best[1]):
                best = (h, w)
                best_area = area
    return best


def _cb_budget(dev) -> int:
    try:
        return int(_sg().cb_budget(dev))
    except Exception:
        return 1_300_000


def _fwd_cb_bytes(nt: int, dt: int, qt: int, qkv_tb: int, bias_tb: int, out_tb: int) -> int:
    f32 = 4096
    return (
        qt * dt * qkv_tb        # cb_q
        + nt * dt * qkv_tb      # cb_k
        + nt * dt * qkv_tb      # cb_v
        + 2 * nt * bias_tb      # cb_bias (double-buffered rows)
        + 2048                  # cb_scaler
        + qt * nt * f32         # cb_s
        + qt * nt * f32         # cb_p
        + nt * f32              # cb_row
        + nt * f32              # cb_exp
        + 2 * f32               # cb_max, cb_sum
        + qt * dt * out_tb      # cb_o
    )


def _bw_cb_bytes(nt: int, dt: int, qkv_tb: int, do_tb: int, bias_tb: int) -> int:
    f32 = 4096
    return (
        3 * nt * dt * qkv_tb    # cb_q, cb_k, cb_v
        + nt * dt * do_tb       # cb_do
        + 2 * nt * bias_tb      # cb_bias
        + 2048                  # cb_scaler
        + 2 * nt * nt * f32     # cb_p, cb_dp
        + 2 * nt * dt * f32     # cb_tr, cb_tmp
        + 2 * nt * f32          # cb_row, cb_exp
        + 3 * f32               # cb_max, cb_sum, cb_dot
        + nt * dt * qkv_tb      # cb_out_qkv
        + 2 * nt * bias_tb      # cb_dbias
    )


def choose_fwd_qt(B: int, H: int, nt: int, dt: int, ncores: int, budget: int,
                  qkv_tb: int, bias_tb: int, out_tb: int) -> int | None:
    """Pick the query chunk `Qt` dividing `nt` that minimizes max query tile-rows per core
    while fitting L1, breaking ties toward larger `Qt` (fewer K/V re-reads)."""
    best_qt = None
    best_key = None
    for qt in range(1, nt + 1):
        if nt % qt:
            continue
        if _fwd_cb_bytes(nt, dt, qt, qkv_tb, bias_tb, out_tb) > budget:
            continue
        units = B * H * (nt // qt)
        rounds = (units + ncores - 1) // ncores
        key = (rounds * (qt + 1), -qt)
        if best_key is None or key < best_key:
            best_key = key
            best_qt = qt
    return best_qt


def _cb(idx: int, grid, tiles: int, dtype):
    tb = _tile_bytes(dtype)
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=tb)
    return ttnn.CBDescriptor(total_size=tiles * tb, core_ranges=grid, format_descriptors=[fmt])


def _set_addr_mode(pd, probe_len: int):
    global _ADDR_WRITE_MODE
    if _ADDR_WRITE_MODE is None:
        probe = [0xABCD1234] + [0] * (probe_len - 1)
        pd.kernels[0].common_runtime_args = probe
        _ADDR_WRITE_MODE = (
            "in_place" if list(pd.kernels[0].common_runtime_args)[0] == 0xABCD1234 else "rebuild_pd"
        )
        pd.kernels[0].common_runtime_args = [0] * probe_len


def _core_plan(dev, total_units: int):
    gs = dev.compute_with_storage_grid_size()
    gx, gy = gs.x, gs.y
    ncores = min(total_units, gx * gy)
    cores = [ttnn.CoreCoord(i % gx, i // gx) for i in range(ncores)]
    full, rem = divmod(ncores, gx)
    ranges = []
    if full:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full - 1)))
    if rem:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rem - 1, full)))
    grid = ttnn.CoreRangeSet(ranges)
    base, extra = divmod(total_units, ncores)
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    u0 = 0
    for i, c in enumerate(cores):
        nu = base + (i < extra)
        rd[c.x][c.y] = [u0, nu]
        cp[c.x][c.y] = [nu]
        wr[c.x][c.y] = [u0, nu]
        u0 += nu
    return grid, rd, cp, wr


def _parse_shape(q, k, v, bias, n_heads: int):
    """Validate and decode `(B, H, N, D, layout_bnhd)` or return `None` if unsupported."""
    if bias is None:
        return None
    qs = [int(d) for d in q.shape]
    ks = [int(d) for d in k.shape]
    vs = [int(d) for d in v.shape]
    bs = [int(d) for d in bias.shape]
    if qs != ks or qs != vs or len(bs) != 4:
        return None
    if len(qs) == 3:
        B, N, HD = qs
        if n_heads <= 0 or HD % n_heads:
            return None
        H = n_heads
        D = HD // H
        layout_bnhd = 1
    elif len(qs) == 4:
        B, H, N, D = qs
        if H != n_heads:
            return None
        layout_bnhd = 0
    else:
        return None
    if bs != [B, H, N, N]:
        return None
    if N == 0 or D == 0 or N % TILE or D % TILE:
        return None
    for t in (q, k, v, bias):
        if list(t.shape) != list(t.padded_shape):
            return None
    return B, H, N, D, layout_bnhd


def _check_tensors(tensors) -> bool:
    allowed = (ttnn.float32, ttnn.bfloat16)
    for t in tensors:
        if t.dtype not in allowed or t.layout != ttnn.TILE_LAYOUT or t.is_sharded():
            return False
    return True


def _dev_key(dev):
    """Hashable cache key for both single `Device` and `MeshDevice`."""
    get_ids = getattr(dev, "get_device_ids", None)
    if callable(get_ids):
        return ("mesh", tuple(int(i) for i in get_ids()))
    did = getattr(dev, "id", None)
    return ("dev", int(did())) if callable(did) else ("id", id(dev))


def _exact_fp32_active() -> bool:
    if ttnn is None:
        return False
    fn = getattr(getattr(ttnn, "transformer", None), "scaled_dot_product_attention", None)
    return getattr(fn, "__module__", "").startswith("tt_bio.train.exact_fp32")


def eligible_fwd(q, k, v, bias, *, n_heads: int, out_dtype=None) -> bool:
    if not ATTN_FUSED or _exact_fp32_active():
        return False
    parsed = _parse_shape(q, k, v, bias, n_heads)
    if parsed is None:
        return False
    if not _check_tensors((q, k, v, bias)):
        return False
    if q.dtype != k.dtype or q.dtype != v.dtype:
        return False
    od = out_dtype or q.dtype
    if od not in (ttnn.float32, ttnn.bfloat16):
        return False
    B, H, N, D, _ = parsed
    dev = q.device()
    gs = dev.compute_with_storage_grid_size()
    qt = choose_fwd_qt(
        B, H, N // TILE, D // TILE, gs.x * gs.y, _cb_budget(dev),
        _tile_bytes(q.dtype), _tile_bytes(bias.dtype), _tile_bytes(od),
    )
    return qt is not None


def eligible_bw(q, k, v, bias, do=None, *, n_heads: int) -> bool:
    if not ATTN_FUSED or _exact_fp32_active():
        return False
    parsed = _parse_shape(q, k, v, bias, n_heads)
    if parsed is None:
        return False
    ts = (q, k, v, bias) if do is None else (q, k, v, bias, do)
    if not _check_tensors(ts):
        return False
    if q.dtype != k.dtype or q.dtype != v.dtype:
        return False
    if do is not None and (list(do.shape) != list(q.shape) or list(do.shape) != list(do.padded_shape)):
        return False
    B, H, N, D, _ = parsed
    do_tb = _tile_bytes(do.dtype) if do is not None else 4096
    return _bw_cb_bytes(N // TILE, D // TILE, _tile_bytes(q.dtype), do_tb, _tile_bytes(bias.dtype)) <= _cb_budget(q.device())


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _build_fwd(q, k, v, bias, out, B: int, H: int, nt: int, dt: int, qt: int,
               layout_bnhd: int, scale: float):
    dev = q.device()
    units = B * H * (nt // qt)
    grid, rd, cp, wr = _core_plan(dev, units)
    sq_sbh, sq_sbw = _blk_for(qt), 1
    o_sbh, o_sbw = _largest_subblock(qt, dt, DST_TILES_FP32_ACC)
    blk_nt = _blk_for(nt)

    reader_ct = [H, nt, dt, qt, layout_bnhd] + _acc(q) + _acc(k) + _acc(v) + _acc(bias)
    writer_ct = [H, nt, dt, qt, layout_bnhd] + _acc(out)
    compute_ct = [nt, dt, qt, _f32_bits(scale), sq_sbh, sq_sbw, o_sbh, o_sbw, blk_nt]

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_fwd.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=reader_ct,
        runtime_args=rd,
        common_runtime_args=[0, 0, 0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_fwd.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=writer_ct,
        runtime_args=wr,
        common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_fwd.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=compute_ct,
        runtime_args=cp,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        ),
    )

    f32 = ttnn.float32
    bf16 = ttnn.bfloat16
    cbs = [
        _cb(0, grid, qt * dt, q.dtype),     # cb_q
        _cb(1, grid, nt * dt, k.dtype),     # cb_k
        _cb(2, grid, nt * dt, v.dtype),     # cb_v
        _cb(3, grid, 2 * nt, bias.dtype),   # cb_bias
        _cb(4, grid, 1, bf16),              # cb_scaler
        _cb(5, grid, qt * nt, f32),         # cb_s
        _cb(6, grid, qt * nt, f32),         # cb_p
        _cb(7, grid, nt, f32),              # cb_row
        _cb(8, grid, nt, f32),              # cb_exp
        _cb(9, grid, 1, f32),               # cb_max
        _cb(10, grid, 1, f32),              # cb_sum
        _cb(16, grid, qt * dt, out.dtype),  # cb_o
    ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _set_addr_mode(pd, 4)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs}


def _build_bw(q, k, v, do, bias, dq, dk, dv, dbias, B: int, H: int, nt: int, dt: int,
              layout_bnhd: int, scale: float):
    dev = q.device()
    units = B * H
    grid, rd, cp, wr = _core_plan(dev, units)
    sq_sbh, sq_sbw = _blk_for(nt), 1
    col_sbh, col_sbw = _largest_subblock(nt, dt, DST_TILES_FP32_ACC)
    row_sbh, row_sbw = _largest_subblock(dt, nt, DST_TILES_FP32_ACC)
    blk_nt = _blk_for(nt)

    reader_ct = [H, nt, dt, layout_bnhd] + _acc(q) + _acc(k) + _acc(v) + _acc(do) + _acc(bias)
    writer_ct = [H, nt, dt, layout_bnhd] + _acc(dq) + _acc(dk) + _acc(dv) + _acc(dbias)
    compute_ct = [
        nt, dt, _f32_bits(scale),
        sq_sbh, sq_sbw, col_sbh, col_sbw, row_sbh, row_sbw, blk_nt,
    ]

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=reader_ct,
        runtime_args=rd,
        common_runtime_args=[0, 0, 0, 0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=writer_ct,
        runtime_args=wr,
        common_runtime_args=[0, 0, 0, 0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=compute_ct,
        runtime_args=cp,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        ),
    )

    f32 = ttnn.float32
    bf16 = ttnn.bfloat16
    cbs = [
        _cb(0, grid, nt * dt, q.dtype),      # cb_q
        _cb(1, grid, nt * dt, k.dtype),      # cb_k
        _cb(2, grid, nt * dt, v.dtype),      # cb_v
        _cb(3, grid, nt * dt, do.dtype),     # cb_do
        _cb(4, grid, 2 * nt, bias.dtype),    # cb_bias
        _cb(5, grid, 1, bf16),               # cb_scaler
        _cb(6, grid, nt * nt, f32),          # cb_p
        _cb(7, grid, nt * nt, f32),          # cb_dp
        _cb(8, grid, nt * dt, f32),          # cb_tr
        _cb(9, grid, nt * dt, f32),          # cb_tmp
        _cb(10, grid, nt, f32),              # cb_row
        _cb(11, grid, nt, f32),              # cb_exp
        _cb(12, grid, 1, f32),               # cb_max
        _cb(13, grid, 1, f32),               # cb_sum
        _cb(14, grid, 1, f32),               # cb_dot
        _cb(16, grid, nt * dt, dq.dtype),    # cb_out_qkv
        _cb(17, grid, 2 * nt, dbias.dtype),  # cb_dbias
    ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _set_addr_mode(pd, 5)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs}


def pair_bias_attn_fwd(q, k, v, bias, *, n_heads: int, scale: float, out_dtype=None):
    """Raw fused forward: `O = softmax((Q @ K^T + bias) * scale) @ V`, or `None` on decline."""
    if not eligible_fwd(q, k, v, bias, n_heads=n_heads, out_dtype=out_dtype):
        STATS[1] += 1
        return None
    B, H, N, D, layout_bnhd = _parse_shape(q, k, v, bias, n_heads)
    nt, dt = N // TILE, D // TILE
    od = out_dtype or q.dtype
    dev = q.device()
    gs = dev.compute_with_storage_grid_size()
    qt = choose_fwd_qt(
        B, H, nt, dt, gs.x * gs.y, _cb_budget(dev),
        _tile_bytes(q.dtype), _tile_bytes(bias.dtype), _tile_bytes(od),
    )
    out = ttnn.allocate_tensor_on_device(q.shape, od, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    key = (
        _dev_key(dev), B, H, nt, dt, qt, layout_bnhd,
        q.dtype, bias.dtype, od, _f32_bits(scale),
        q.memory_config().buffer_type, k.memory_config().buffer_type,
        v.memory_config().buffer_type, bias.memory_config().buffer_type,
    )
    entry = _FWD_CACHE.get(key)
    if entry is None:
        entry = _build_fwd(q, k, v, bias, out, B, H, nt, dt, qt, layout_bnhd, scale)
        _FWD_CACHE[key] = entry
    common_r = [q.buffer_address(), k.buffer_address(), v.buffer_address(), bias.buffer_address()]
    common_w = [out.buffer_address()]
    if _ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
    else:
        reader, writer, _ = entry["kernels"]
        reader.common_runtime_args = common_r
        writer.common_runtime_args = common_w
        pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=[], cbs=entry["cbs"])
    ttnn.generic_op([q, k, v, bias, out], pd)
    STATS[0] += 1
    return out


def pair_bias_attn_bw(q, k, v, bias, do, *, n_heads: int, scale: float):
    """Raw fused backward: returns `(dq, dk, dv, dbias)` or `None` on decline."""
    if not eligible_bw(q, k, v, bias, do, n_heads=n_heads):
        STATS[3] += 1
        return None
    B, H, N, D, layout_bnhd = _parse_shape(q, k, v, bias, n_heads)
    nt, dt = N // TILE, D // TILE
    dev = q.device()
    dq = ttnn.allocate_tensor_on_device(q.shape, q.dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    dk = ttnn.allocate_tensor_on_device(k.shape, k.dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    dv = ttnn.allocate_tensor_on_device(v.shape, v.dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    dbias = ttnn.allocate_tensor_on_device(bias.shape, bias.dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    key = (
        _dev_key(dev), B, H, nt, dt, layout_bnhd,
        q.dtype, do.dtype, bias.dtype, _f32_bits(scale),
        q.memory_config().buffer_type, k.memory_config().buffer_type,
        v.memory_config().buffer_type, do.memory_config().buffer_type,
        bias.memory_config().buffer_type,
    )
    entry = _BW_CACHE.get(key)
    if entry is None:
        entry = _build_bw(q, k, v, do, bias, dq, dk, dv, dbias, B, H, nt, dt, layout_bnhd, scale)
        _BW_CACHE[key] = entry
    common_r = [
        q.buffer_address(), k.buffer_address(), v.buffer_address(),
        do.buffer_address(), bias.buffer_address(),
    ]
    common_w = [dq.buffer_address(), dk.buffer_address(), dv.buffer_address(), dbias.buffer_address()]
    if _ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
    else:
        reader, writer, _ = entry["kernels"]
        reader.common_runtime_args = common_r
        writer.common_runtime_args = common_w
        pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=[], cbs=entry["cbs"])
    ttnn.generic_op([q, k, v, do, bias, dq, dk, dv, dbias], pd)
    STATS[2] += 1
    return dq, dk, dv, dbias


def pair_bias_attn(q, k, v, bias, *, n_heads: int, scale: float, out_dtype=None):
    """Taped-or-untaped fused PairBiasAttention; returns `None` if ineligible so caller falls back."""
    if not ATTN_FUSED or ttnn is None:
        return None
    ag = _ag()
    taped = ag._on_tape((q, k, v, bias), {})
    if not taped:
        return pair_bias_attn_fwd(
            ag._unwrap(q), ag._unwrap(k), ag._unwrap(v), ag._unwrap(bias),
            n_heads=n_heads, scale=scale, out_dtype=out_dtype,
        )

    tq, tk, tv, tb = ag._wrap(q), ag._wrap(k), ag._wrap(v), ag._wrap(bias)
    rq, rk, rv, rb = tq.value, tk.value, tv.value, tb.value
    needs_bw = ag.is_grad_enabled() and any(p.requires_grad for p in (tq, tk, tv, tb))
    if not eligible_fwd(rq, rk, rv, rb, n_heads=n_heads, out_dtype=out_dtype):
        STATS[1] += 1
        return None
    if needs_bw and not eligible_bw(rq, rk, rv, rb, n_heads=n_heads):
        STATS[3] += 1
        return None

    out_v = pair_bias_attn_fwd(rq, rk, rv, rb, n_heads=n_heads, scale=scale, out_dtype=out_dtype)
    if out_v is None:
        return None

    def _make_bw():
        def _bw(g):
            res = pair_bias_attn_bw(tq.value, tk.value, tv.value, tb.value, g,
                                    n_heads=n_heads, scale=scale)
            if res is None:
                raise RuntimeError("pair_bias_attn_bw declined after forward accepted")
            dq, dk, dv, db = res
            for p, gr in zip((tq, tk, tv, tb), (dq, dk, dv, db)):
                if p.requires_grad:
                    p.add_grad(gr)
                else:
                    ttnn.deallocate(gr)
        return _bw

    return ag._tape(out_v, (tq, tk, tv, tb), _make_bw, reads=(0, 1, 2, 3))
