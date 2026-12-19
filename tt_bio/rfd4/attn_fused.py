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
import sys
from pathlib import Path

try:
    import ttnn
except ImportError:  # CPU-only installs without Tenstorrent runtime
    ttnn = None  # type: ignore[assignment]

from ..envflags import env_flag


def _ag():
    # Taping is only active when tt_bio.autograd is already imported by the caller.
    return sys.modules["tt_bio.autograd"]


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


def _bf16_bits(v: float) -> int:
    u = _f32_bits(v)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def _mask_mode(attn_mask) -> tuple[int, int]:
    """Return `(has_mask, tail_valid)`: 0=none, 1=4D tensor [B,1,N,N], 2=1-tile tail (1..31 valid cols)."""
    if attn_mask is None:
        return 0, 0
    if isinstance(attn_mask, int):
        return (2, attn_mask) if 1 <= attn_mask < TILE else (-1, 0)
    return 1, 0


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


def _fwd_cb_bytes(nt: int, dt: int, qt: int, qkv_tb: int, bias_tb: int, out_tb: int,
                  mask_tb: int = 0, tail_mask: bool = False) -> int:
    f32 = 4096
    mask_bytes = (4096 if tail_mask else 3 * nt * mask_tb)
    return (
        qt * dt * qkv_tb        # cb_q
        + nt * dt * qkv_tb      # cb_k
        + nt * dt * qkv_tb      # cb_v
        + 2 * nt * bias_tb      # cb_bias (double-buffered rows)
        + mask_bytes            # cb_mask + cb_bm when optional mask is fused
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
                  qkv_tb: int, bias_tb: int, out_tb: int, mask_tb: int = 0,
                  tail_mask: bool = False) -> int | None:
    """Pick the query chunk `Qt` (1..nt, not required to divide `nt`) that minimizes max query
    tile-rows per core while fitting L1, breaking ties toward exact divisors, clean subblocks,
    and larger `Qt` (fewer K/V re-reads)."""
    best_qt = None
    best_key = None
    for qt in range(1, nt + 1):
        if _fwd_cb_bytes(nt, dt, qt, qkv_tb, bias_tb, out_tb, mask_tb=mask_tb, tail_mask=tail_mask) > budget:
            continue
        nq_chunks = (nt + qt - 1) // qt
        units = B * H * nq_chunks
        rounds = (units + ncores - 1) // ncores
        key = (rounds * (qt + 1), int(nt % qt != 0), -_blk_for(qt), -qt)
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


_NUM_CBS = 64


def _bw_split_cb_bytes(nt: int, dt: int, qt: int, p_ways: int, qkv_tb: int, do_tb: int, bias_tb: int) -> int:
    f32 = 4096
    col = nt * dt
    qcol = qt * dt
    base = (
        qcol * qkv_tb           # cb_q
        + col * qkv_tb          # cb_k
        + col * qkv_tb          # cb_v
        + qcol * do_tb          # cb_do
        + 2 * nt * bias_tb      # cb_bias
        + 2048                  # cb_scaler
        + 2 * qt * nt * f32     # cb_p, cb_dp
        + 2 * col * f32         # cb_tr, cb_tmp
        + 2 * nt * f32          # cb_row, cb_exp
        + 2 * f32               # cb_max, cb_sum
        + col * qkv_tb          # cb_out_qkv
        + 2 * nt * bias_tb      # cb_dbias
    )
    if p_ways > 1:
        base += (2 * (p_ways - 1) + 1) * col * f32  # cb_peer_dv, cb_peer_dk, cb_send_part
    return base


def _choose_bw_split(B: int, H: int, nt: int, dt: int, total_cores: int, budget: int,
                     qkv_tb: int, do_tb: int, bias_tb: int) -> tuple[int, int]:
    """Pick largest P_WAYS in {4, 2, 1} dividing nt with B*H*P <= total_cores and L1 <= budget."""
    bh = B * H
    if bh < total_cores and nt >= 2:
        max_p = min(4, total_cores // bh)
        for p in range(max_p, 1, -1):
            if nt % p == 0:
                qt = nt // p
                if _bw_split_cb_bytes(nt, dt, qt, p, qkv_tb, do_tb, bias_tb) <= budget:
                    return p, qt
    return 1, nt


def _core_plan(dev, total_units: int, nt: int = 8):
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
        bshift = (i & 7) % nt
        rd[c.x][c.y] = [u0, nu, bshift]
        cp[c.x][c.y] = [nu]
        wr[c.x][c.y] = [u0, nu]
        u0 += nu
    return grid, rd, cp, wr


def _fwd_stream_cb_bytes(nt: int, dt: int, qkv_tb: int, bias_tb: int, out_tb: int,
                         mask_tb: int = 0, tail_mask: bool = False) -> int:
    f32 = 4096
    mask_bytes = (2048 if tail_mask else 2 * nt * mask_tb)
    return (
        2 * dt * qkv_tb         # cb_q (double-buffered single row)
        + nt * dt * qkv_tb      # cb_k
        + nt * dt * qkv_tb      # cb_v
        + 2 * nt * bias_tb      # cb_bias (double-buffered rows)
        + mask_bytes            # cb_mask
        + 2048                  # cb_scaler
        + nt * f32              # cb_row
        + nt * f32              # cb_exp
        + 2 * f32               # cb_max, cb_sum
        + 2 * dt * out_tb       # cb_o (double-buffered single row)
    )


def choose_fwd_stream_qt(B: int, H: int, nt: int, ncores: int) -> int:
    """Pick `Qt` for row-streamed forward (L1 is independent of `Qt`): full head (`Qt=nt`) when
    `B*H` already saturates most of the grid, else split into up to `ncores // (B*H)` KV-shared chunks."""
    bh = B * H
    if bh <= 0:
        return nt
    p = min(nt, max(1, ncores // bh))
    return (nt + p - 1) // p


def _fwd_core_plan(dev, bh: int, nt: int, qt: int, *, compute_u_start: bool = False):
    gs = dev.compute_with_storage_grid_size()
    gx, gy = gs.x, gs.y
    nq_chunks = (nt + qt - 1) // qt
    total_units = bh * nq_chunks
    ncores = min(total_units, gx * gy)
    kv_share = int(nq_chunks > 1 and total_units <= gx * gy)
    cores = [ttnn.CoreCoord(i % gx, i // gx) for i in range(ncores)]
    full, rem = divmod(ncores, gx)
    ranges = []
    if full:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full - 1)))
    if rem:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rem - 1, full)))
    grid = ttnn.CoreRangeSet(ranges)
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()

    if not kv_share:
        base, extra = divmod(total_units, ncores)
        u0 = 0
        for i, c in enumerate(cores):
            nu = base + (i < extra)
            bshift = (i & 7) % nt
            rd[c.x][c.y] = [u0, nu, bshift]
            cp[c.x][c.y] = [u0, nu] if compute_u_start else [nu]
            wr[c.x][c.y] = [u0, nu]
            u0 += nu
        return grid, rd, cp, wr, 0

    phys = [dev.worker_core_from_logical_core(c) for c in cores]
    pad_zeros = [0] * (2 * (nq_chunks - 1))
    for h_idx in range(bh):
        lead_i = h_idx * nq_chunks
        peers = []
        for q in range(1, nq_chunks):
            p = phys[lead_i + q]
            peers.extend([int(p.x), int(p.y)])
        for qc in range(nq_chunks):
            i = lead_i + qc
            c = cores[i]
            bshift = (i & 7) % nt
            rd[c.x][c.y] = [i, 1, bshift] + (peers if qc == 0 else pad_zeros)
            cp[c.x][c.y] = [i, 1] if compute_u_start else [1]
            wr[c.x][c.y] = [i, 1]
    return grid, rd, cp, wr, 1


def _bw_core_plan(dev, bh: int, nt: int, p_ways: int):
    gs = dev.compute_with_storage_grid_size()
    gx, gy = gs.x, gs.y
    ncores = bh * p_ways if p_ways > 1 else min(bh, gx * gy)
    cores = [ttnn.CoreCoord(i % gx, i // gx) for i in range(ncores)]
    full, rem = divmod(ncores, gx)
    ranges = []
    if full:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full - 1)))
    if rem:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rem - 1, full)))
    grid = ttnn.CoreRangeSet(ranges)
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()

    if p_ways == 1:
        base, extra = divmod(bh, ncores)
        u0 = 0
        for i, c in enumerate(cores):
            nu = base + (i < extra)
            bshift = (i & 7) % nt
            rd[c.x][c.y] = [u0, nu, 0, bshift]
            cp[c.x][c.y] = [nu, 0]
            wr[c.x][c.y] = [u0, nu, 0, bshift]
            u0 += nu
        return grid, rd, cp, wr

    phys = [dev.worker_core_from_logical_core(c) for c in cores]
    for u in range(bh):
        lead_i = u * p_ways
        lead_p = phys[lead_i]
        worker_coords = []
        for q in range(1, p_ways):
            wp = phys[lead_i + q]
            worker_coords.extend([int(wp.x), int(wp.y)])
        pad = [0] * (len(worker_coords) - 2)
        for p in range(p_ways):
            i = lead_i + p
            c = cores[i]
            bshift = (i & 7) % nt
            if p == 0:
                rd[c.x][c.y] = [u, 1, 0, bshift] + worker_coords
            else:
                rd[c.x][c.y] = [u, 1, p, bshift, int(lead_p.x), int(lead_p.y)] + pad
            cp[c.x][c.y] = [1, p]
            wr[c.x][c.y] = [u, 1, p, bshift]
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
    fn = getattr(ttnn, "matmul", None)
    return getattr(fn, "__module__", "").startswith("tt_bio.train.exact_fp32")


def eligible_fwd(q, k, v, bias, *, n_heads: int, out_dtype=None, attn_mask=None, stream_v2: bool = False) -> bool:
    if not ATTN_FUSED or _exact_fp32_active():
        return False
    parsed = _parse_shape(q, k, v, bias, n_heads)
    if parsed is None:
        return False
    has_mask, _tail_valid = _mask_mode(attn_mask)
    if has_mask < 0:
        return False
    ts = (q, k, v, bias, attn_mask) if has_mask == 1 else (q, k, v, bias)
    if not _check_tensors(ts):
        return False
    if q.dtype != k.dtype or q.dtype != v.dtype:
        return False
    od = out_dtype or q.dtype
    if od not in (ttnn.float32, ttnn.bfloat16):
        return False
    B, H, N, D, _ = parsed
    mask_tb = 0
    if has_mask == 1:
        if (attn_mask.dtype != ttnn.bfloat16
                or [int(d) for d in attn_mask.shape] != [B, 1, N, N]
                or list(attn_mask.shape) != list(attn_mask.padded_shape)):
            return False
        mask_tb = _tile_bytes(attn_mask.dtype)
    dev = q.device()
    if stream_v2:
        return _fwd_stream_cb_bytes(
            N // TILE, D // TILE, _tile_bytes(q.dtype), _tile_bytes(bias.dtype), _tile_bytes(od),
            mask_tb=mask_tb, tail_mask=(has_mask == 2),
        ) <= _cb_budget(dev)
    gs = dev.compute_with_storage_grid_size()
    qt = choose_fwd_qt(
        B, H, N // TILE, D // TILE, gs.x * gs.y, _cb_budget(dev),
        _tile_bytes(q.dtype), _tile_bytes(bias.dtype), _tile_bytes(od),
        mask_tb=mask_tb, tail_mask=(has_mask == 2),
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
               layout_bnhd: int, scale: float, attn_mask=None):
    dev = q.device()
    grid, rd, cp, wr, kv_share = _fwd_core_plan(dev, B * H, nt, qt)
    has_mask, tail_valid = _mask_mode(attn_mask)
    mask_tb = _tile_bytes(attn_mask.dtype) if has_mask == 1 else 0
    mask_val_bf16 = _bf16_bits(-1e4 / scale) if has_mask == 2 else 0
    sq_sbh, sq_sbw = _blk_for(qt), 1
    o_sbh, o_sbw = _largest_subblock(qt, dt, DST_TILES_FP32_ACC)
    blk_nt = min(nt, DST_TILES_FP32_ACC)
    extra_bias = max(0, qt - 2) * nt * _tile_bytes(bias.dtype)
    bias_all = (
        _fwd_cb_bytes(nt, dt, qt, _tile_bytes(q.dtype), _tile_bytes(bias.dtype), _tile_bytes(out.dtype),
                      mask_tb=mask_tb, tail_mask=(has_mask == 2))
        + extra_bias <= _cb_budget(dev)
    )
    bias_cb_tiles = qt * nt if bias_all else 2 * nt

    reader_ct = (
        [H, nt, dt, qt, layout_bnhd, kv_share, has_mask, tail_valid, mask_val_bf16]
        + _acc(q) + _acc(k) + _acc(v) + _acc(bias) + _acc(attn_mask if has_mask == 1 else bias)
    )
    writer_ct = [H, nt, dt, qt, layout_bnhd] + _acc(out)
    compute_ct = [nt, dt, qt, _f32_bits(scale), sq_sbh, sq_sbw, o_sbh, o_sbw, blk_nt, has_mask]

    n_common_r = 5 if has_mask == 1 else 4
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_fwd.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=reader_ct,
        runtime_args=rd,
        common_runtime_args=[0] * n_common_r,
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
        _cb(0, grid, qt * dt, q.dtype),       # cb_q
        _cb(1, grid, nt * dt, k.dtype),       # cb_k
        _cb(2, grid, nt * dt, v.dtype),       # cb_v
        _cb(3, grid, bias_cb_tiles, bias.dtype),  # cb_bias
        _cb(4, grid, 1, bf16),              # cb_scaler
        _cb(5, grid, qt * nt, f32),         # cb_s
        _cb(6, grid, qt * nt, f32),         # cb_p
        _cb(7, grid, nt, f32),              # cb_row
        _cb(8, grid, nt, f32),              # cb_exp
        _cb(9, grid, 1, f32),               # cb_max
        _cb(10, grid, 1, f32),              # cb_sum
        _cb(16, grid, qt * dt, out.dtype),  # cb_o
    ]
    if has_mask == 1:
        cbs.append(_cb(11, grid, 2 * nt, attn_mask.dtype))  # cb_mask
        cbs.append(_cb(12, grid, nt, bias.dtype))           # cb_bm (bias + mask, bf16)
    elif has_mask == 2:
        cbs.append(_cb(11, grid, 1, bf16))                  # cb_mask (1-tile zero-DRAM tail mask)
        cbs.append(_cb(12, grid, 1, bias.dtype))            # cb_bm (1-tile tail bias + mask)
    sems = (
        [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=grid, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=grid, initial_value=0),
        ]
        if kv_share else []
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
    _set_addr_mode(pd, n_common_r)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs, "sems": sems}


def _build_bw(q, k, v, do, bias, dq, dk, dv, dbias, B: int, H: int, nt: int, dt: int,
              layout_bnhd: int, scale: float):
    dev = q.device()
    gs = dev.compute_with_storage_grid_size()
    p_ways, qt = _choose_bw_split(
        B, H, nt, dt, gs.x * gs.y, _cb_budget(dev),
        _tile_bytes(q.dtype), _tile_bytes(do.dtype), _tile_bytes(bias.dtype),
    )
    grid, rd, cp, wr = _bw_core_plan(dev, B * H, nt, p_ways)
    sq_sbh, sq_sbw = _blk_for(qt), 1
    col_sbh, col_sbw = _largest_subblock(qt, dt, DST_TILES_FP32_ACC)
    row_sbh, row_sbw = _largest_subblock(dt, nt, DST_TILES_FP32_ACC)
    blk_nt = _blk_for(nt)
    bias_is_bf16 = int(bias.dtype == ttnn.bfloat16)

    reader_ct = [H, nt, dt, qt, p_ways, layout_bnhd] + _acc(q) + _acc(k) + _acc(v) + _acc(do) + _acc(bias)
    writer_ct = [H, nt, dt, qt, p_ways, layout_bnhd] + _acc(dq) + _acc(dk) + _acc(dv) + _acc(dbias)
    compute_ct = [
        nt, dt, qt, p_ways, _f32_bits(scale),
        sq_sbh, sq_sbw, col_sbh, col_sbw, row_sbh, row_sbw, blk_nt, bias_is_bf16,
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
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    if p_ways > 1:
        modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
        modes[9] = ttnn.UnpackToDestMode.UnpackToDestFp32   # cb_tmp
        modes[18] = ttnn.UnpackToDestMode.UnpackToDestFp32  # cb_peer_dv
        modes[19] = ttnn.UnpackToDestMode.UnpackToDestFp32  # cb_peer_dk
        cfg.unpack_to_dest_mode = modes

    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=compute_ct,
        runtime_args=cp,
        config=cfg,
    )

    f32 = ttnn.float32
    bf16 = ttnn.bfloat16
    col_tiles = nt * dt
    qcol_tiles = qt * dt
    extra_bw_bias = max(0, qt - 2) * nt * _tile_bytes(bias.dtype)
    bw_bias_tiles = (
        qt * nt
        if _bw_split_cb_bytes(nt, dt, qt, p_ways, _tile_bytes(q.dtype), _tile_bytes(do.dtype), _tile_bytes(bias.dtype))
        + extra_bw_bias <= _cb_budget(dev)
        else 2 * nt
    )
    cbs = [
        _cb(0, grid, qcol_tiles, q.dtype),       # cb_q
        _cb(1, grid, col_tiles, k.dtype),        # cb_k
        _cb(2, grid, col_tiles, v.dtype),        # cb_v
        _cb(3, grid, qcol_tiles, do.dtype),      # cb_do
        _cb(4, grid, bw_bias_tiles, bias.dtype), # cb_bias
        _cb(5, grid, 1, bf16),               # cb_scaler
        _cb(6, grid, qt * nt, f32),          # cb_p
        _cb(7, grid, qt * nt, f32),          # cb_dp
        _cb(8, grid, col_tiles, f32),        # cb_tr
        _cb(9, grid, col_tiles, f32),        # cb_tmp
        _cb(10, grid, nt, f32),              # cb_row
        _cb(11, grid, nt, f32),              # cb_exp
        _cb(12, grid, 1, f32),               # cb_max
        _cb(13, grid, 1, f32),               # cb_sum
        _cb(16, grid, col_tiles, dq.dtype),  # cb_out_qkv
        _cb(17, grid, 2 * nt, dbias.dtype),  # cb_dbias
    ]
    sems = []
    if p_ways > 1:
        cbs += [
            _cb(18, grid, (p_ways - 1) * col_tiles, f32),  # cb_peer_dv
            _cb(19, grid, (p_ways - 1) * col_tiles, f32),  # cb_peer_dk
            _cb(20, grid, col_tiles, f32),                 # cb_send_part
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=grid, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=grid, initial_value=0),
            ttnn.SemaphoreDescriptor(id=2, core_ranges=grid, initial_value=0),
            ttnn.SemaphoreDescriptor(id=3, core_ranges=grid, initial_value=0),
        ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
    _set_addr_mode(pd, 5)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs, "sems": sems}


def _build_fwd_stream(q, k, v, bias, out, B: int, H: int, nt: int, dt: int, qt: int,
                      layout_bnhd: int, scale: float, attn_mask=None, *, hifi2: bool = False):
    dev = q.device()
    grid, rd, cp, wr, kv_share = _fwd_core_plan(dev, B * H, nt, qt, compute_u_start=True)
    has_mask, tail_valid = _mask_mode(attn_mask)
    mask_val_bf16 = _bf16_bits(-1e4 / scale) if has_mask == 2 else 0
    blk_nt = min(nt, DST_TILES_FP32_ACC)

    reader_ct = (
        [H, nt, dt, qt, layout_bnhd, kv_share, has_mask, tail_valid, mask_val_bf16]
        + _acc(q) + _acc(k) + _acc(v) + _acc(bias) + _acc(attn_mask if has_mask == 1 else bias)
    )
    writer_ct = [H, nt, dt, qt, layout_bnhd] + _acc(out)
    compute_ct = [nt, dt, qt, _f32_bits(scale), blk_nt, has_mask]

    n_common_r = 5 if has_mask == 1 else 4
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_fwd_stream.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=reader_ct,
        runtime_args=rd,
        common_runtime_args=[0] * n_common_r,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_fwd_stream.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=writer_ct,
        runtime_args=wr,
        common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_fwd_stream.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=compute_ct,
        runtime_args=cp,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2 if hifi2 else ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        ),
    )

    f32 = ttnn.float32
    bf16 = ttnn.bfloat16
    cbs = [
        _cb(0, grid, 2 * dt, q.dtype),      # cb_q (double-buffered single row)
        _cb(1, grid, nt * dt, k.dtype),     # cb_k
        _cb(2, grid, nt * dt, v.dtype),     # cb_v
        _cb(3, grid, 2 * nt, bias.dtype),   # cb_bias (double-buffered single row)
        _cb(4, grid, 1, bf16),              # cb_scaler
        _cb(7, grid, nt, f32),              # cb_row
        _cb(8, grid, nt, f32),              # cb_exp
        _cb(9, grid, 1, f32),               # cb_max
        _cb(10, grid, 1, f32),              # cb_sum
        _cb(16, grid, 2 * dt, out.dtype),   # cb_o (double-buffered single row)
    ]
    if has_mask == 1:
        cbs.append(_cb(11, grid, 2 * nt, attn_mask.dtype))
    elif has_mask == 2:
        cbs.append(_cb(11, grid, 1, bf16))
    sems = (
        [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=grid, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=grid, initial_value=0),
        ]
        if kv_share else []
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
    _set_addr_mode(pd, n_common_r)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs, "sems": sems}


def pair_bias_attn_fwd(q, k, v, bias, *, n_heads: int, scale: float, out_dtype=None, attn_mask=None,
                       stream_v2: bool = False, hifi2: bool = False):
    """Raw fused forward: `O = softmax((Q @ K^T + bias) * scale [+ attn_mask]) @ V`, or `None` on decline."""
    if not eligible_fwd(q, k, v, bias, n_heads=n_heads, out_dtype=out_dtype, attn_mask=attn_mask,
                        stream_v2=stream_v2):
        STATS[1] += 1
        return None
    B, H, N, D, layout_bnhd = _parse_shape(q, k, v, bias, n_heads)
    nt, dt = N // TILE, D // TILE
    od = out_dtype or q.dtype
    dev = q.device()
    gs = dev.compute_with_storage_grid_size()
    has_mask, tail_valid = _mask_mode(attn_mask)
    mask_tb = _tile_bytes(attn_mask.dtype) if has_mask == 1 else 0
    if stream_v2:
        qt = choose_fwd_stream_qt(B, H, nt, gs.x * gs.y)
    else:
        qt = choose_fwd_qt(
            B, H, nt, dt, gs.x * gs.y, _cb_budget(dev),
            _tile_bytes(q.dtype), _tile_bytes(bias.dtype), _tile_bytes(od),
            mask_tb=mask_tb, tail_mask=(has_mask == 2),
        )
    out = ttnn.allocate_tensor_on_device(q.shape, od, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    key = (
        _dev_key(dev), B, H, nt, dt, qt, layout_bnhd,
        q.dtype, bias.dtype, od, _f32_bits(scale),
        q.memory_config().buffer_type, k.memory_config().buffer_type,
        v.memory_config().buffer_type, bias.memory_config().buffer_type,
        has_mask, tail_valid,
        attn_mask.dtype if has_mask == 1 else None,
        attn_mask.memory_config().buffer_type if has_mask == 1 else None,
        bool(stream_v2), bool(hifi2),
    )
    entry = _FWD_CACHE.get(key)
    if entry is None:
        if stream_v2:
            entry = _build_fwd_stream(q, k, v, bias, out, B, H, nt, dt, qt, layout_bnhd, scale,
                                      attn_mask=attn_mask, hifi2=hifi2)
        else:
            entry = _build_fwd(q, k, v, bias, out, B, H, nt, dt, qt, layout_bnhd, scale, attn_mask=attn_mask)
        _FWD_CACHE[key] = entry
    common_r = [q.buffer_address(), k.buffer_address(), v.buffer_address(), bias.buffer_address()]
    if has_mask == 1:
        common_r.append(attn_mask.buffer_address())
    common_w = [out.buffer_address()]
    if _ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
    else:
        reader, writer, _ = entry["kernels"]
        reader.common_runtime_args = common_r
        writer.common_runtime_args = common_w
        pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
    tensors = [q, k, v, bias, attn_mask, out] if has_mask == 1 else [q, k, v, bias, out]
    ttnn.generic_op(tensors, pd)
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
        pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
    ttnn.generic_op([q, k, v, do, bias, dq, dk, dv, dbias], pd)
    STATS[2] += 1
    return dq, dk, dv, dbias


def pair_bias_attn(q, k, v, bias, *, n_heads: int, scale: float, out_dtype=None, attn_mask=None,
                   stream_v2: bool = False, hifi2: bool = False):
    """Taped-or-untaped fused PairBiasAttention; returns `None` if ineligible so caller falls back."""
    if not ATTN_FUSED or ttnn is None:
        return None
    ag = sys.modules.get("tt_bio.autograd")
    if ag is None:
        return pair_bias_attn_fwd(
            q, k, v, bias, n_heads=n_heads, scale=scale, out_dtype=out_dtype, attn_mask=attn_mask,
            stream_v2=stream_v2, hifi2=hifi2,
        )
    taped = ag._on_tape((q, k, v, bias), {})
    if not taped:
        return pair_bias_attn_fwd(
            ag._unwrap(q), ag._unwrap(k), ag._unwrap(v), ag._unwrap(bias),
            n_heads=n_heads, scale=scale, out_dtype=out_dtype,
            attn_mask=None if attn_mask is None else ag._unwrap(attn_mask),
            stream_v2=stream_v2, hifi2=hifi2,
        )
    if attn_mask is not None:
        return None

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
