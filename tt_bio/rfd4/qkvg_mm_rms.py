"""Weight-pinned fused Q/K/V/G projection + QK-RMSNorm + head-split kernel for RFD4.

Replaces `qkvg (minimal_matmul) + qkv_qk_rms_heads_packed` with a single `generic_op`:
  - Each core holds one role (0=Q, 1=K, 2=V, 3=G) and pins its entire [C, C] bfp8 weight
    chunk (612 KB for RFD4 C=768) plus bias (and Q/K norm gamma) in L1 once at launch.
  - Q/K/V write head-split `[B, H, N, D]` bf16 directly; G writes compact `[B, N, C]` bf16
    (saving 3/4 of G's DRAM write and removing the 4x stride on `merge_heads_gate`).
  - Opt-in behind `tok_qkvg_mm_rms` (not wired to default).
"""

from __future__ import annotations

import struct
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).resolve().parent.parent / "kernels" / "rfd4_rope_qkv"
TILE = 32
_B16 = 2048
_BFP8 = 1088
_L1_BUDGET = 1_300_000

STATS = [0, 0]
_CACHE: dict = {}
ADDR_WRITE_MODE: str | None = None


def _bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _scaler_and_fix(k_dim: int) -> tuple[int, int]:
    p2 = 1 << (k_dim.bit_length() - 1)
    inv = struct.unpack("<I", struct.pack("<f", 1.0 / p2))[0] >> 16
    scaler = (inv << 16) | inv
    mean_fix = 0 if p2 == k_dim else _bits(p2 / k_dim)
    return scaler, mean_fix


def _cb(idx: int, grid, tiles: int, dtype):
    tb = _BFP8 if dtype == ttnn.bfloat8_b else _B16
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=tb)
    return ttnn.CBDescriptor(total_size=tiles * tb, core_ranges=grid, format_descriptors=[fmt])


def _dev_key(device):
    get_ids = getattr(device, "get_device_ids", None)
    if callable(get_ids):
        return tuple(int(i) for i in get_ids())
    did = getattr(device, "id", None)
    return int(did()) if callable(did) else id(device)


def _apply_addrs(entry: dict, cr: list[int], cw: list[int]):
    global ADDR_WRITE_MODE
    pd = entry["pd"]
    if ADDR_WRITE_MODE is None:
        probe = 0xABCD1234
        pd.kernels[0].common_runtime_args = [probe] + [0] * (len(cr) - 1)
        ADDR_WRITE_MODE = "in_place" if list(pd.kernels[0].common_runtime_args)[0] == probe else "rebuild_pd"
    if ADDR_WRITE_MODE == "in_place":
        pd.kernels[0].common_runtime_args = cr
        pd.kernels[1].common_runtime_args = cw
        return pd
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = cr
    writer.common_runtime_args = cw
    pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=entry["sems"], cbs=entry["cbs"])
    return pd


def _row_rects(noc_coords: list[tuple[int, int]]) -> list[int]:
    """Pack non-sender (noc_x, noc_y) coords into maximal contiguous same-y runs: [nrect, x0,y,x1,y,nd, ...]."""
    by_y: dict[int, list[int]] = {}
    for x, y in noc_coords:
        by_y.setdefault(y, []).append(x)
    rects: list[tuple[int, int, int, int, int]] = []
    for y in sorted(by_y):
        xs = sorted(by_y[y])
        x0 = x1 = xs[0]
        for x in xs[1:]:
            if x == x1 + 1:
                x1 = x
            else:
                rects.append((x0, y, x1, y, x1 - x0 + 1))
                x0 = x1 = x
        rects.append((x0, y, x1, y, x1 - x0 + 1))
    out = [len(rects)]
    for r in rects:
        out.extend(r)
    return out


def _plan_roles(dev, rows: int):
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    total = gx * gy
    if total >= 100:
        # Q/K run RMSNorm (~15% extra work): 30/30/25/25 on 11x10 = 110 cores (100% fill).
        mv = mg = max(1, min(rows, (total * 5) // 22))
        rem = total - mv - mg
        mq = min(rows, (rem + 1) // 2)
        mk = min(rows, rem - mq)
    else:
        mv = mg = max(1, min(rows, total // 4))
        rem = total - mv - mg
        mq = min(rows, (rem + 1) // 2)
        mk = min(rows, rem - mq)
    counts = (mq, mk, mv, mg)
    cores = [ttnn.CoreCoord(i % gx, i // gx) for i in range(sum(counts))]
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    rd_rt, cp_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    rd_rows: list[tuple[object, list[int]]] = []
    idx = 0
    for role, nc in enumerate(counts):
        role_cores = cores[idx:idx + nc]
        idx += nc
        sender_noc = dev.worker_core_from_logical_core(role_cores[0])
        sender_xy = (int(sender_noc.x) << 16) | int(sender_noc.y)
        peer_nocs = []
        for pc in role_cores[1:]:
            pn = dev.worker_core_from_logical_core(pc)
            peer_nocs.append((int(pn.x), int(pn.y)))
        rect_args = _row_rects(peer_nocs)
        base, extra = divmod(rows, nc)
        r0 = 0
        for local, c in enumerate(role_cores):
            nr = base + (1 if local < extra else 0)
            cw_args = [role, r0, nr, local]
            rd_args = (cw_args + [sender_xy] + rect_args) if local == 0 else (cw_args + [sender_xy, 0])
            rd_rows.append((c, rd_args))
            cp_rt[c.x][c.y] = cw_args
            wr_rt[c.x][c.y] = cw_args
            r0 += nr
        assert r0 == rows
    # GenericOp program cache requires identical runtime-arg lengths across every core in a kernel.
    max_rd = max(len(a) for _, a in rd_rows)
    for c, rd_args in rd_rows:
        rd_rt[c.x][c.y] = rd_args + [0] * (max_rd - len(rd_args))
    return grid, rd_rt, cp_rt, wr_rt, counts


def _x_bufs(kt: int, mb: int) -> int:
    base = (kt * kt) * _BFP8 + ((4 + mb) * kt + 10) * _B16
    return 2 if base + 2 * mb * kt * _B16 <= _L1_BUDGET else 1


def eligible(x, w, b, q_gamma=None, k_gamma=None, *, n_heads: int, mb: int = 2) -> bool:
    if (x.dtype != ttnn.bfloat16 or w.dtype != ttnn.bfloat8_b or b.dtype != ttnn.bfloat16
            or any(t.layout != ttnn.TILE_LAYOUT
                   or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
                   for t in (x, w, b))):
        return False
    sx = [int(d) for d in x.shape]
    if len(sx) != 3 or sx != [int(d) for d in x.padded_shape]:
        return False
    B, N, C = sx
    if B < 1 or N % TILE != 0 or C % TILE != 0 or n_heads < 1 or C % n_heads != 0:
        return False
    D = C // n_heads
    if D % TILE != 0:
        return False
    sw = [int(d) for d in w.shape]
    if sw != [C, 4 * C] or sw != [int(d) for d in w.padded_shape]:
        return False
    sb = [int(d) for d in b.shape]
    if sb[-1] != 4 * C or any(d != 1 for d in sb[:-1]):
        return False
    do_rms = q_gamma is not None or k_gamma is not None
    if do_rms:
        if q_gamma is None or k_gamma is None:
            return False
        for g in (q_gamma, k_gamma):
            sg = [int(d) for d in g.shape]
            if (g.dtype != ttnn.bfloat16 or g.layout != ttnn.TILE_LAYOUT
                    or g.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
                    or sg[-1] != C or any(d != 1 for d in sg[:-1])):
                return False
    kt = C // TILE
    if kt % 4 != 0:
        return False
    # cb_x(x_buf*mb*kt) + cb_w(kt^2 bfp8) + cb_b(kt) + cb_gamma(kt) + cb_scaler(1)
    # + cb_mm(mb*kt) + cb_sq(kt) + cb_rstd(1) + cb_raw(kt) + cb_out(2*4)
    # Require at least single-buffered cb_x (x_buf=1).
    l1_min = (kt * kt) * _BFP8 + ((4 + 2 * mb) * kt + 10) * _B16
    l1_single = (kt * kt) * _BFP8 + ((4 + mb) * kt + 10) * _B16 + mb * kt * _B16
    return min(l1_min, l1_single) <= _L1_BUDGET


def qkvg_mm_rms_fwd(
    x, w, b, q_gamma=None, k_gamma=None, *, n_heads: int, eps: float = 1e-5,
    nb: int = 2, mb: int = 2, fp32_acc: bool = True,
):
    """Return (q, k, v, g) where q/k/v are [B, H, N, D] bf16 and g is compact [B, N, C] bf16, or None."""
    dst_cap = 4 if fp32_acc else 8
    if (mb not in (1, 2, 4) or nb not in (1, 2, 4) or mb * nb > dst_cap
            or not eligible(x, w, b, q_gamma, k_gamma, n_heads=n_heads, mb=mb)):
        STATS[1] += 1
        return None
    B, N, C = (int(d) for d in x.shape)
    D = C // n_heads
    kt = C // TILE
    lt = N // TILE
    dt = D // TILE
    rows = B * lt
    do_rms = 1 if q_gamma is not None else 0
    if kt % nb != 0:
        STATS[1] += 1
        return None
    out_chunk = 4 if kt % 4 == 0 else (2 if kt % 2 == 0 else 1)
    x_bufs = _x_bufs(kt, mb)

    dev = x.device()
    q = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n_heads, N, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    k = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n_heads, N, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    v = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n_heads, N, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    g = ttnn.allocate_tensor_on_device(ttnn.Shape([B, N, C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)

    gq = q_gamma if do_rms else b
    gk = k_gamma if do_rms else b
    gs = dev.compute_with_storage_grid_size()
    key = (_dev_key(dev), B, N, C, n_heads, do_rms, _bits(eps), nb, mb, int(fp32_acc), out_chunk, int(gs.x), int(gs.y))
    entry = _CACHE.get(key)
    cr = [x.buffer_address(), w.buffer_address(), b.buffer_address(), gq.buffer_address(), gk.buffer_address()]
    cw = [q.buffer_address(), k.buffer_address(), v.buffer_address(), g.buffer_address()]
    if entry is None:
        grid, rd_rt, cp_rt, wr_rt, _counts = _plan_roles(dev, rows)
        scaler, mean_fix = _scaler_and_fix(C)
        cbs = [
            _cb(0, grid, x_bufs * mb * kt, ttnn.bfloat16),  # cb_x (double-buffered when L1 permits)
            _cb(1, grid, kt * kt, ttnn.bfloat8_b),          # cb_w (pinned chunk)
            _cb(2, grid, kt, ttnn.bfloat16),                # cb_b (pinned chunk)
            _cb(3, grid, kt, ttnn.bfloat16),                # cb_gamma (pinned Q/K)
            _cb(4, grid, 1, ttnn.bfloat16),                 # cb_scaler
            _cb(7, grid, mb * kt, ttnn.bfloat16),           # cb_mm
            _cb(8, grid, kt, ttnn.bfloat16),                # cb_sq
            _cb(9, grid, 1, ttnn.bfloat16),                 # cb_rstd
            _cb(10, grid, kt, ttnn.bfloat16),               # cb_raw
            _cb(16, grid, 2 * out_chunk, ttnn.bfloat16),    # cb_out
        ]
        rd_ct = [kt, 4 * kt, do_rms, scaler, mb]
        for t in (x, w, b, gq, gk):
            rd_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        wr_ct = [kt, lt, dt, out_chunk]
        for t in (q, k, v, g):
            wr_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        cp_ct = [kt, do_rms, mean_fix, _bits(eps), out_chunk, nb, mb]
        reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "reader_qkvg_mm_rms.cpp"),
            core_ranges=grid,
            compile_time_args=rd_ct,
            runtime_args=rd_rt,
            common_runtime_args=cr,
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "writer_qkvg_mm_rms.cpp"),
            core_ranges=grid,
            compile_time_args=wr_ct,
            runtime_args=wr_rt,
            common_runtime_args=cw,
            config=ttnn.WriterConfigDescriptor(),
        )
        compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "compute_qkvg_mm_rms.cpp"),
            core_ranges=grid,
            compile_time_args=cp_ct,
            runtime_args=cp_rt,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi2,
                math_approx_mode=False,
                fp32_dest_acc_en=bool(fp32_acc),
                dst_full_sync_en=False,
            ),
        )
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=grid, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=grid, initial_value=0),
        ]
        pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
        entry = {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs, "sems": sems}
        _CACHE[key] = entry
    else:
        pd = _apply_addrs(entry, cr, cw)

    io = [x, w, b, gq, gk, q, k, v, g]
    ttnn.generic_op(io, pd)
    STATS[0] += 1
    return q, k, v, g
