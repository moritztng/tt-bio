"""Fused Blackhole C++ kernels for RFD4 PairBiasAttention QKV/RoPE Head-Split and Output Head-Merge.

Eliminates DRAM round-trips and layout/shape/norm/gate ops around SDPA in `PairBiasAttention`:

1. Pre-SDPA forward (`qkv_qk_rms_heads` / `rope_qkv_fwd_packed`):
   Single Tensix program fusing optional QK RMSNorm + optional NeoX RoPE + QKV Head-Split
   (`[B, N, H*D]` x3 or `[B, N, 3*H*D]` -> three `[B, H, N, D]`), replacing
   `rms_norm(q) + rms_norm(k) + concat + unsqueeze + nlp_create_qkv_heads` (and optional RoPE).
   Disjoint Q/K/V core roles run all three in parallel with zero compute on V.

2. Pre-SDPA backward (`qkv_heads_bw_raw`, wired via `autograd` multi-output `node.group`):
   Single Tensix program fusing Head-Merge + optional inverse NeoX RoPE + optional QK RMSNorm
   backward (`(dQ_h, dK_h, dV_h)` -> `(dq, dk, dv)` + per-core fp32 `dq_gamma`/`dk_gamma`
   partials reduced via `lead_sum`), replacing `3x nlp_concat_heads + concat + 3x slice + 2x lnbw`.

3. Post-SDPA forward + backward (`merge_heads_gate`):
   Single Tensix program fusing `[B, H, N, D] -> [B, N, H*D]` head-merge + fp32->bf16 cast +
   sigmoid gate multiply in forward, and fused gate-bw + cast + `[B, N, H*D] -> [B, H, N, D]`
   head-split in backward (saving `o` already pinned by SDPA instead of a separate `om` copy).
"""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import ttnn

from .. import core_split
from .. import ops
from ..envflags import env_flag

KERNEL_DIR = Path(__file__).resolve().parent.parent / "kernels" / "rfd4_rope_qkv"
TILE = 32
GRAN = 4
_NUM_CBS = 64
_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088}
_BW_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096}
_L1_BUDGET = 1_300_000

#: Master switch for fused RFD4 QKV/RoPE head-split + output head-merge kernels.
ROPE_QKV_FUSED = env_flag("TT_BIO_RFD4_ROPE_QKV_FUSED", True)

#: [qkv_fwd_ok, qkv_fwd_declined, qkv_bw_ok, qkv_bw_declined,
#:  mg_fwd_ok, mg_fwd_declined, mg_bw_ok, mg_bw_declined]
STATS = [0, 0, 0, 0, 0, 0, 0, 0]

_QKV_FWD_CACHE: dict = {}
_QKV_BW_CACHE: dict = {}
_DUAL_SUM_CACHE: dict = {}
_MG_FWD_CACHE: dict = {}
_MG_BW_CACHE: dict = {}
ADDR_WRITE_MODE: str | None = None


def _dev_key(device):
    """Hashable key for both single `Device` and `MeshDevice`."""
    get_ids = getattr(device, "get_device_ids", None)
    if callable(get_ids):
        return tuple(int(i) for i in get_ids())
    did = getattr(device, "id", None)
    return int(did()) if callable(did) else id(device)


def _get_ag():
    # Taping is only active when tt_bio.autograd is already imported by the caller;
    # look it up via sys.modules so importing this module never pulls the training stack.
    return sys.modules["tt_bio.autograd"]


def _exact_fp32_active() -> bool:
    return getattr(ttnn.rms_norm, "__module__", "").startswith("tt_bio.train.exact_fp32")


def _bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _scaler_and_fix(k_dim: int) -> tuple[int, int, int]:
    """Exact bf16 power-of-two scaler (1/p2), fp32 mean_fix (p2/K or 0), and fp32 p2 bits."""
    p2 = 1 << (k_dim.bit_length() - 1)
    inv = struct.unpack("<I", struct.pack("<f", 1.0 / p2))[0] >> 16
    scaler = (inv << 16) | inv
    mean_fix = 0 if p2 == k_dim else _bits(p2 / k_dim)
    p2_bits = _bits(float(p2))
    return scaler, mean_fix, p2_bits


def _cb(idx: int, grid, tiles: int, dtype):
    tb = _BYTES[dtype]
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=tb)
    return ttnn.CBDescriptor(total_size=tiles * tb, core_ranges=grid, format_descriptors=[fmt])


def _set_addr_mode(pd, n_common_r: int):
    global ADDR_WRITE_MODE
    if ADDR_WRITE_MODE is None:
        probe = 0xABCD1234
        pd.kernels[0].common_runtime_args = [probe] + [0] * (n_common_r - 1)
        ADDR_WRITE_MODE = (
            "in_place" if list(pd.kernels[0].common_runtime_args)[0] == probe else "rebuild_pd"
        )


def _apply_addrs(entry: dict, common_r: list[int], common_w: list[int]):
    if ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
        return pd
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = common_r
    writer.common_runtime_args = common_w
    pd = entry["pd"] = ttnn.ProgramDescriptor(
        kernels=[reader, writer, compute], semaphores=entry.get("sems", []), cbs=entry["cbs"]
    )
    return pd


def _vc(kt: int) -> int:
    return next(c for c in (8, 4, 2, 1) if kt % c == 0)


def _disjoint_qkv_plan(dev, rows: int, *, compute_heavy_qk: bool, include_peers: bool = False):
    """Partition grid into disjoint Q, K, and V core groups.

    Returns (grid, rd_rt, cp_rt, wr_rt, mq, mk, max_qk_rows).
    When include_peers=True, appends uniform-length (group_size, peer_words...) for
    in-kernel L1 reduce-scatter of dq_gamma / dk_gamma.
    """
    gs = dev.compute_with_storage_grid_size()
    gx, gy = gs.x, gs.y
    total_cores = gx * gy
    if 3 * rows <= total_cores:
        mq = mk = mv = rows
    elif compute_heavy_qk:
        if 2 * rows < total_cores:
            # Every Q/K core handles 1 row; V is a zero-compute DRAM copy and finishes easily on the rest.
            mq = mk = rows
            mv = total_cores - 2 * rows
        else:
            # V is a zero-compute copy (~3x faster per row than Q/K RMSNorm); give Q/K ~42% each.
            mv = max(1, min(rows, total_cores // 6))
            rem = total_cores - mv
            mq = min(rows, rem // 2)
            mk = min(rows, rem - mq)
    else:
        mv = min(rows, total_cores // 3)
        rem = total_cores - mv
        mq = min(rows, rem // 2)
        mk = min(rows, rem - mq)
    used = mq + mk + mv
    cores = [ttnn.CoreCoord(i % gx, i // gx) for i in range(used)]
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    rd_rt, cp_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()

    role_entries: list[tuple[int, int, int, int, ttnn.CoreCoord]] = []
    idx = 0
    max_qk_rows = 0
    for role, nc in ((0, mq), (1, mk), (2, mv)):
        base, extra = divmod(rows, nc)
        r0 = 0
        for local in range(nc):
            nr = base + (1 if local < extra else 0)
            c = cores[idx]
            idx += 1
            role_entries.append((role, r0, nr, local, c))
            r0 += nr
            if role < 2 and nr > max_qk_rows:
                max_qk_rows = nr
        assert r0 == rows, (role, r0, rows)

    if include_peers:
        double_acc = max_qk_rows > 1
        peers_by_role: dict[int, list[int]] = {0: [], 1: [], 2: []}
        for role, _r0, nr, _local, c in role_entries:
            if role < 2:
                noc = dev.worker_core_from_logical_core(c)
                final_half = ((nr - 1) & 1) if double_acc else 0
                peers_by_role[role].append((int(noc.x) << 17) | (int(noc.y) << 1) | final_half)
        max_g = max(mq, mk)
        for role, r0, nr, local, c in role_entries:
            peers = peers_by_role[role]
            gsz = len(peers)
            pad = [0] * (max_g - gsz)
            rw_args = [role, r0, nr, local, gsz] + peers + pad
            rd_rt[c.x][c.y] = rw_args
            wr_rt[c.x][c.y] = rw_args
            cp_rt[c.x][c.y] = [role, r0, nr, local, gsz]
    else:
        for role, r0, nr, local, c in role_entries:
            args = [role, r0, nr, local]
            rd_rt[c.x][c.y] = args
            cp_rt[c.x][c.y] = args
            wr_rt[c.x][c.y] = args
    return grid, rd_rt, cp_rt, wr_rt, mq, mk, max_qk_rows


def _tile_plan(dev, total_tiles: int):
    gs = dev.compute_with_storage_grid_size()
    num_cores, grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(gs, total_tiles, 0)
    rd_rt, cp_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    first = 0
    for group, per in ((cg1, work1), (cg2, work2)):
        for rng in group.ranges():
            for cx in range(rng.start.x, rng.end.x + 1):
                for cy in range(rng.start.y, rng.end.y + 1):
                    rd_rt[cx][cy] = [first, per]
                    cp_rt[cx][cy] = [per]
                    wr_rt[cx][cy] = [first, per]
                    first += per
    assert first == total_tiles, (first, total_tiles)
    return grid, rd_rt, cp_rt, wr_rt


# --------------------------------------------------------------------------- Pre-SDPA QKV Forward

def eligible_qkv_fwd(
    q, k, v, q_gamma=None, k_gamma=None, cos=None, sin=None, *, n_heads: int, packed: bool = False,
    packed_chunks: int = 3,
) -> bool:
    if not ROPE_QKV_FUSED or _exact_fp32_active():
        return False
    tensors = (q,) if packed else (q, k, v)
    allowed_q = _BYTES if (packed and cos is None) else _BW_BYTES
    for t in tensors:
        if (t.dtype not in allowed_q or t.layout != ttnn.TILE_LAYOUT
                or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED):
            return False
    shape = [int(d) for d in q.shape]
    pad = [int(d) for d in q.padded_shape]
    if len(shape) != 3 or shape != pad:
        return False
    if not packed:
        if any([int(d) for d in t.shape] != shape or [int(d) for d in t.padded_shape] != pad
               or t.dtype != q.dtype for t in (k, v)):
            return False
    B, N, W = shape
    if N % TILE != 0 or B < 1:
        return False
    if packed:
        if packed_chunks < 3 or W % packed_chunks != 0:
            return False
        C = W // packed_chunks
    else:
        C = W
    if n_heads < 1 or C % n_heads != 0:
        return False
    D = C // n_heads
    if D % TILE != 0:
        return False
    do_rms = q_gamma is not None or k_gamma is not None
    if do_rms:
        if q_gamma is None or k_gamma is None:
            return False
        for g in (q_gamma, k_gamma):
            gsh = [int(d) for d in g.shape]
            if (g.dtype not in _BYTES or g.layout != ttnn.TILE_LAYOUT
                    or g.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
                    or gsh[-1] != C or any(d != 1 for d in gsh[:-1])):
                return False
    do_rope = cos is not None or sin is not None
    if do_rope:
        if cos is None or sin is None or D != 64:
            return False
        for t in (cos, sin):
            if (t.dtype not in _BYTES or t.layout != ttnn.TILE_LAYOUT
                    or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
                    or int(t.padded_shape[-1]) != 64 or int(t.padded_shape[-2]) < N):
                return False
    kt = C // TILE
    vc = _vc(kt)
    in_b = _BYTES[q.dtype]
    l1 = kt * in_b + 2 * vc * in_b + 8 * in_b + 20_000
    if do_rms:
        l1 += kt * _BYTES[q_gamma.dtype] + kt * 4096
        if do_rope:
            l1 += kt * 4096
    if do_rope:
        l1 += 2 * (_BYTES[cos.dtype] + _BYTES[sin.dtype])
    return l1 <= _L1_BUDGET


def _build_qkv_fwd(q, k, v, q_gamma, k_gamma, cos, sin, outs, n_heads: int, eps: float, packed: bool,
                   packed_chunks: int = 3):
    dev = q.device()
    B, N, W = (int(d) for d in q.shape)
    C = W // packed_chunks if packed else W
    D = C // n_heads
    kt, lt, dt = C // TILE, N // TILE, D // TILE
    rows = B * lt
    vc = _vc(kt)
    do_rms = int(q_gamma is not None)
    do_rope = int(cos is not None)
    ch4 = 4 if kt % 4 == 0 else (2 if kt % 2 == 0 else 1)
    out_chunk = 2 if do_rope else ch4
    rs = packed_chunks * kt if packed else kt
    to = kt if packed else 0

    grid, rd_rt, cp_rt, wr_rt, _, _, max_qk_rows = _disjoint_qkv_plan(
        dev, rows, compute_heavy_qk=bool(do_rms or do_rope)
    )
    scaler, mean_fix, _ = _scaler_and_fix(C)
    eps_bits = _bits(eps)

    gq_t = q_gamma if do_rms else q
    gk_t = k_gamma if do_rms else q
    cos_t = cos if do_rope else q
    sin_t = sin if do_rope else q
    x_fp32 = int(q.dtype == ttnn.float32)

    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    r_ct = [kt, lt, vc, rs, to, do_rms, do_rope, scaler, x_fp32]
    for t in (q, k, v, gq_t, gk_t, cos_t, sin_t):
        r_ct.extend(acc(t))
    w_ct = [kt, lt, dt, vc, do_rms, do_rope, out_chunk]
    for t in outs:
        w_ct.extend(acc(t))
    c_ct = [kt, do_rms, do_rope, mean_fix, eps_bits, out_chunk, x_fp32]

    f32 = ttnn.float32
    fwd_fid = ttnn.MathFidelity.HiFi3 if (do_rms and not x_fp32 and not do_rope) else ttnn.MathFidelity.HiFi4
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=fwd_fid, math_approx_mode=False, fp32_dest_acc_en=True,
    )
    use_sfpu = bool(do_rope or (do_rms and x_fp32))
    if use_sfpu:
        modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
        if q.dtype == f32:
            modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if do_rope and cos.dtype == f32:
            modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if do_rope and sin.dtype == f32:
            modes[2] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if do_rms:
            modes[9] = ttnn.UnpackToDestMode.UnpackToDestFp32   # cb_rstd (cb_sq=7 stays Default)
            if do_rope:
                modes[10] = ttnn.UnpackToDestMode.UnpackToDestFp32  # cb_xc
        cfg.unpack_to_dest_mode = modes

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_qkv_fwd.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=r_ct, runtime_args=rd_rt, common_runtime_args=[0] * 7,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_qkv_fwd.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=w_ct, runtime_args=wr_rt, common_runtime_args=[0] * 3,
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_qkv_fwd.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=c_ct, runtime_args=cp_rt, config=cfg,
    )

    in_dt = q.dtype
    sq_tiles = kt if (do_rms and not x_fp32 and not do_rope) else 1
    x_depth = 2 * kt if (max_qk_rows > 1 and (do_rms or do_rope)) else kt
    base_l1 = (2 * vc + 2 * out_chunk) * _BYTES[in_dt] + 20_000
    if do_rms:
        base_l1 += kt * _BYTES[q_gamma.dtype] + (sq_tiles + (4 if do_rope else 2)) * 4096 + 2048
    if base_l1 + x_depth * _BYTES[in_dt] > _L1_BUDGET:
        x_depth = kt

    cbs = [_cb(21, grid, 2 * vc, in_dt)]
    if do_rms or do_rope:
        cbs.append(_cb(0, grid, x_depth, in_dt))
        cbs.append(_cb(16, grid, 2 * out_chunk, in_dt))
    if do_rms:
        cbs += [
            _cb(3, grid, kt, q_gamma.dtype),
            _cb(4, grid, 1, ttnn.bfloat16),
            _cb(7, grid, sq_tiles, f32),
            _cb(9, grid, 1, f32),
        ]
        if do_rope:
            cbs.append(_cb(10, grid, 2, f32))
    if do_rope:
        cbs += [_cb(1, grid, 2, cos.dtype), _cb(2, grid, 2, sin.dtype)]

    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _set_addr_mode(pd, 7)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs}


def qkv_heads_fwd_raw(
    q, k, v, q_gamma=None, k_gamma=None, cos=None, sin=None, *,
    n_heads: int, eps: float = 1e-5, packed: bool = False, packed_chunks: int = 3, _checked: bool = False,
):
    """Raw device fused QKV (+ optional QK-RMSNorm + optional RoPE) + Head-Split forward."""
    if not _checked and not eligible_qkv_fwd(
        q, k, v, q_gamma, k_gamma, cos, sin, n_heads=n_heads, packed=packed, packed_chunks=packed_chunks
    ):
        STATS[1] += 1
        return None
    dev = q.device()
    B, N, W = (int(d) for d in q.shape)
    C = W // packed_chunks if packed else W
    D = C // n_heads
    outs = [
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([B, n_heads, N, D]), q.dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        for _ in range(3)
    ]
    do_rms = q_gamma is not None
    do_rope = cos is not None
    gq_t = q_gamma if do_rms else q
    gk_t = k_gamma if do_rms else q
    cos_t = cos if do_rope else q
    sin_t = sin if do_rope else q

    key = (
        _dev_key(dev), B, N, C, n_heads, q.dtype,
        q_gamma.dtype if do_rms else None,
        cos.dtype if do_rope else None,
        sin.dtype if do_rope else None,
        float(eps), bool(packed), int(packed_chunks) if packed else 1,
        q.memory_config().buffer_type, k.memory_config().buffer_type, v.memory_config().buffer_type,
        gq_t.memory_config().buffer_type, gk_t.memory_config().buffer_type,
        cos_t.memory_config().buffer_type, sin_t.memory_config().buffer_type,
    )
    entry = _QKV_FWD_CACHE.get(key)
    if entry is None:
        entry = _QKV_FWD_CACHE[key] = _build_qkv_fwd(
            q, k, v, q_gamma, k_gamma, cos, sin, outs, n_heads, eps, packed, packed_chunks=packed_chunks
        )
    common_r = [
        q.buffer_address(), k.buffer_address(), v.buffer_address(),
        gq_t.buffer_address(), gk_t.buffer_address(),
        cos_t.buffer_address(), sin_t.buffer_address(),
    ]
    common_w = [o.buffer_address() for o in outs]
    pd = _apply_addrs(entry, common_r, common_w)
    io = [q] if packed else [q, k, v]
    if do_rms:
        io += [q_gamma, k_gamma]
    if do_rope:
        io += [cos, sin]
    ttnn.generic_op(io + outs, pd)
    STATS[0] += 1
    return outs[0], outs[1], outs[2]


# --------------------------------------------------------------------------- Pre-SDPA QKV Backward

def eligible_qkv_bw(
    dq_h, dk_h, dv_h, q=None, k=None, q_gamma=None, k_gamma=None, cos=None, sin=None, *,
    need_w_grad: bool = True,
) -> bool:
    if not ROPE_QKV_FUSED or _exact_fp32_active():
        return False
    for t in (dq_h, dk_h, dv_h):
        if (t.dtype not in _BW_BYTES or t.layout != ttnn.TILE_LAYOUT
                or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED):
            return False
    shape = [int(d) for d in dq_h.shape]
    pad = [int(d) for d in dq_h.padded_shape]
    if len(shape) != 4 or shape != pad:
        return False
    if any([int(d) for d in t.shape] != shape or [int(d) for d in t.padded_shape] != pad
           or t.dtype != dq_h.dtype for t in (dk_h, dv_h)):
        return False
    B, H, N, D = shape
    if N % TILE != 0 or D % TILE != 0 or B < 1 or H < 1:
        return False
    C = H * D
    do_rms = q_gamma is not None or k_gamma is not None
    if do_rms:
        if q is None or k is None or q_gamma is None or k_gamma is None:
            return False
        for t in (q, k):
            if (t.dtype not in _BYTES or t.layout != ttnn.TILE_LAYOUT
                    or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
                    or [int(d) for d in t.shape] != [B, N, C]
                    or [int(d) for d in t.padded_shape] != [B, N, C]):
                return False
        for g in (q_gamma, k_gamma):
            gsh = [int(d) for d in g.shape]
            if (g.dtype not in _BYTES or g.layout != ttnn.TILE_LAYOUT
                    or g.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
                    or gsh[-1] != C or any(d != 1 for d in gsh[:-1])):
                return False
    do_rope = cos is not None or sin is not None
    if do_rope:
        if cos is None or sin is None or D != 64:
            return False
        for t in (cos, sin):
            if (t.dtype not in _BYTES or t.layout != ttnn.TILE_LAYOUT
                    or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
                    or int(t.padded_shape[-1]) != 64 or int(t.padded_shape[-2]) < N):
                return False
    kt = C // TILE
    vc = _vc(kt)
    g_b = _BYTES[dq_h.dtype]
    l1 = 2 * vc * g_b + 24_000
    if do_rms:
        l1 += kt * (_BYTES[q.dtype] + g_b + _BYTES[q_gamma.dtype] + g_b) + 4 * kt * 4096
        if need_w_grad:
            l1 += 2 * kt * 4096 + 10 * 4096
    elif do_rope:
        l1 += 2 * kt * g_b + 2 * (_BYTES[cos.dtype] + _BYTES[sin.dtype])
    return l1 <= _L1_BUDGET


def _build_qkv_bw(
    dq_h, dk_h, dv_h, q, k, q_gamma, k_gamma, cos, sin, outs, dgammas, eps: float, packed: bool, need_w: bool
):
    dev = dq_h.device()
    B, H, N, D = (int(d) for d in dq_h.shape)
    C = H * D
    kt, lt, dt = C // TILE, N // TILE, D // TILE
    rows = B * lt
    vc = _vc(kt)
    do_rms = int(q_gamma is not None)
    do_rope = int(cos is not None)
    do_w = int(bool(do_rms and need_w))
    dg_blk = 4
    sem_ready_id, sem_free_id = 0, 1
    out_chunk = 4 if (kt % 4 == 0) else (2 if (kt % 2 == 0) else 1)
    same_f32_in = int(bool(do_rms and q.dtype == ttnn.float32 and (do_rope or dq_h.dtype == ttnn.float32)))
    rs = 3 * kt if packed else kt
    to = kt if packed else 0

    grid, rd_rt, cp_rt, wr_rt, mq, mk, max_qk_rows = _disjoint_qkv_plan(
        dev, rows, compute_heavy_qk=bool(do_rms or do_rope), include_peers=bool(do_w)
    )
    scaler, mean_fix, _ = _scaler_and_fix(C)
    eps_bits = _bits(eps)

    q_t = q if do_rms else dq_h
    k_t = k if do_rms else dq_h
    gq_t = q_gamma if do_rms else dq_h
    gk_t = k_gamma if do_rms else dq_h
    cos_t = cos if do_rope else dq_h
    sin_t = sin if do_rope else dq_h
    dqg_t = dgammas[0] if do_w else outs[0]
    dkg_t = dgammas[1] if do_w else outs[0]

    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    r_ct = [kt, lt, dt, vc, do_rms, do_rope, scaler, do_w, dg_blk, sem_ready_id, sem_free_id]
    for t in (dq_h, dk_h, dv_h, q_t, k_t, gq_t, gk_t, cos_t, sin_t):
        r_ct.extend(acc(t))
    w_ct = [kt, vc, rs, to, do_rms, do_rope, do_w, sem_ready_id, sem_free_id, out_chunk]
    for t in (outs[0], outs[1], outs[2], dqg_t, dkg_t):
        w_ct.extend(acc(t))
    c_ct = [kt, do_rms, do_rope, do_w, mean_fix, eps_bits, dg_blk, out_chunk, same_f32_in]

    f32 = ttnn.float32
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
    )
    if do_rms or do_rope:
        modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
        if do_rms and q.dtype == f32:
            modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if dq_h.dtype == f32:
            modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if do_rope and cos.dtype == f32:
            modes[5] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if do_rope and sin.dtype == f32:
            modes[6] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if do_rms:
            # cb_red (7) stays Default for hardware systolic matmul_tiles row sum.
            modes[9] = ttnn.UnpackToDestMode.UnpackToDestFp32   # cb_rstd
            modes[10] = ttnn.UnpackToDestMode.UnpackToDestFp32  # cb_norm
            modes[12] = ttnn.UnpackToDestMode.UnpackToDestFp32  # cb_b
            modes[14] = ttnn.UnpackToDestMode.UnpackToDestFp32  # cb_gg
            if do_rope:
                modes[13] = ttnn.UnpackToDestMode.UnpackToDestFp32  # cb_xc
            if do_w:
                modes[17] = ttnn.UnpackToDestMode.UnpackToDestFp32  # cb_acc_gn
                modes[18] = ttnn.UnpackToDestMode.UnpackToDestFp32  # cb_dg_in
        cfg.unpack_to_dest_mode = modes

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_qkv_bw.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=r_ct, runtime_args=rd_rt, common_runtime_args=[0] * 9,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_qkv_bw.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=w_ct, runtime_args=wr_rt, common_runtime_args=[0] * 5,
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_qkv_bw.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=c_ct, runtime_args=cp_rt, config=cfg,
    )

    g_dt = dq_h.dtype
    out_dt = outs[0].dtype
    cbs = [_cb(21, grid, 2 * vc, g_dt)]
    if do_rms or do_rope:
        cbs += [_cb(1, grid, kt, g_dt), _cb(16, grid, kt, out_dt)]
    if do_rms:
        cbs += [
            _cb(0, grid, kt, q.dtype),
            _cb(2, grid, kt, q_gamma.dtype),
            _cb(3, grid, 1, ttnn.bfloat16),
            _cb(7, grid, 1, f32),
            _cb(9, grid, 1, f32),
            _cb(10, grid, kt, f32),
            _cb(12, grid, 1, f32),
            _cb(14, grid, kt, f32),
        ]
        if do_rope:
            cbs.append(_cb(13, grid, kt, f32))
        if do_w:
            acc_depth = 2 * kt if max_qk_rows > 1 else kt
            # Deep cb_dg_in buffer (capped to _L1_BUDGET) so reducer readers pull peer tiles in parallel.
            l1_base = (
                2 * vc * _BYTES[g_dt]
                + kt * (_BYTES[q.dtype] + _BYTES[g_dt] + _BYTES[q_gamma.dtype] + _BYTES[out_dt])
                + (2 * kt + (kt if do_rope else 0) + acc_depth + 5) * 4096
                + 24_000
            )
            dg_in_cap = max(2 * dg_blk, (_L1_BUDGET - l1_base) // 4096)
            dg_in_depth = max(2 * dg_blk, min(32, max(mq, mk), dg_in_cap))
            cbs += [
                _cb(17, grid, acc_depth, f32),
                _cb(18, grid, dg_in_depth, f32),
                _cb(19, grid, 2, f32),
            ]
    if do_rope:
        cbs += [_cb(5, grid, 2, cos.dtype), _cb(6, grid, 2, sin.dtype)]

    sems = (
        [
            ttnn.SemaphoreDescriptor(id=sem_ready_id, core_ranges=grid, initial_value=0),
            ttnn.SemaphoreDescriptor(id=sem_free_id, core_ranges=grid, initial_value=0),
        ]
        if do_w
        else []
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
    _set_addr_mode(pd, 9)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs, "sems": sems, "mq": mq, "mk": mk}


def _build_dual_sum(pq, pk, dq_g, dk_g, mq: int, mk: int):
    dev = pq.device()
    C = int(pq.shape[-1])
    kt = C // TILE
    blk = next(g for g in (4, 3, 2, 1) if mq % g == 0 and mk % g == 0)
    grid, rd_rt, _, wr_rt = _tile_plan(dev, 2 * kt)
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_dual_sum.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, mq, mk, blk] + acc(pq) + acc(pk),
        runtime_args=rd_rt, common_runtime_args=[0, 0], config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_dual_sum.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt] + acc(dq_g) + acc(dk_g),
        runtime_args=wr_rt, common_runtime_args=[0, 0], config=ttnn.WriterConfigDescriptor(),
    )
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
    )
    modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
    modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_dual_sum.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, mq, mk, blk], runtime_args=rd_rt, config=cfg,
    )
    cbs = [
        _cb(0, grid, 2 * blk, ttnn.float32),
        _cb(16, grid, 2, ttnn.float32),
    ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _set_addr_mode(pd, 2)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs}


def _dual_sum_raw(pq, pk, mq: int, mk: int):
    dev = pq.device()
    C = int(pq.shape[-1])
    dq_g = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, C]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    dk_g = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, C]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    key = (_dev_key(dev), C, mq, mk, pq.memory_config().buffer_type, pk.memory_config().buffer_type)
    entry = _DUAL_SUM_CACHE.get(key)
    if entry is None:
        entry = _DUAL_SUM_CACHE[key] = _build_dual_sum(pq, pk, dq_g, dk_g, mq, mk)
    pd = _apply_addrs(entry, [pq.buffer_address(), pk.buffer_address()], [dq_g.buffer_address(), dk_g.buffer_address()])
    ttnn.generic_op([pq, pk, dq_g, dk_g], pd)
    return dq_g, dk_g


def qkv_heads_bw_raw(
    dq_h, dk_h, dv_h, q=None, k=None, q_gamma=None, k_gamma=None, cos=None, sin=None, *,
    eps: float = 1e-5, packed: bool = False, need_w_grad: bool = True,
):
    """Raw device fused QKV Head-Merge (+ optional inverse RoPE + optional QK-RMSNorm) backward."""
    if not eligible_qkv_bw(
        dq_h, dk_h, dv_h, q, k, q_gamma, k_gamma, cos, sin, need_w_grad=need_w_grad
    ):
        STATS[3] += 1
        return None
    dev = dq_h.device()
    B, H, N, D = (int(d) for d in dq_h.shape)
    C = H * D
    out_dt = ttnn.float32 if dq_h.dtype == ttnn.float32 else ttnn.bfloat16
    do_rms = q_gamma is not None
    do_rope = cos is not None
    do_w = bool(do_rms and need_w_grad)

    if packed:
        dqkv = ttnn.allocate_tensor_on_device(
            ttnn.Shape([B, N, 3 * C]), out_dt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        outs = [dqkv, dqkv, dqkv]
    else:
        outs = [
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([B, N, C]), out_dt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
            )
            for _ in range(3)
        ]

    dgammas = []
    if do_w:
        dgammas = [
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, C]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
            ),
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, C]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
            ),
        ]

    q_t = q if do_rms else dq_h
    k_t = k if do_rms else dq_h
    gq_t = q_gamma if do_rms else dq_h
    gk_t = k_gamma if do_rms else dq_h
    cos_t = cos if do_rope else dq_h
    sin_t = sin if do_rope else dq_h
    dqg_t = dgammas[0] if do_w else outs[0]
    dkg_t = dgammas[1] if do_w else outs[0]

    key = (
        _dev_key(dev), B, H, N, D, dq_h.dtype,
        q.dtype if do_rms else None,
        q_gamma.dtype if do_rms else None,
        cos.dtype if do_rope else None,
        sin.dtype if do_rope else None,
        float(eps), bool(packed), bool(do_w),
        dq_h.memory_config().buffer_type, dk_h.memory_config().buffer_type, dv_h.memory_config().buffer_type,
        q_t.memory_config().buffer_type, k_t.memory_config().buffer_type,
        gq_t.memory_config().buffer_type, gk_t.memory_config().buffer_type,
        cos_t.memory_config().buffer_type, sin_t.memory_config().buffer_type,
    )
    entry = _QKV_BW_CACHE.get(key)
    if entry is None:
        entry = _QKV_BW_CACHE[key] = _build_qkv_bw(
            dq_h, dk_h, dv_h, q, k, q_gamma, k_gamma, cos, sin, outs, dgammas, eps, packed, do_w
        )
    common_r = [
        dq_h.buffer_address(), dk_h.buffer_address(), dv_h.buffer_address(),
        q_t.buffer_address(), k_t.buffer_address(),
        gq_t.buffer_address(), gk_t.buffer_address(),
        cos_t.buffer_address(), sin_t.buffer_address(),
    ]
    common_w = [
        outs[0].buffer_address(), outs[1].buffer_address(), outs[2].buffer_address(),
        dqg_t.buffer_address(), dkg_t.buffer_address(),
    ]
    pd = _apply_addrs(entry, common_r, common_w)
    io = [dq_h, dk_h, dv_h]
    if do_rms:
        io += [q, k, q_gamma, k_gamma]
    if do_rope:
        io += [cos, sin]
    io += ([outs[0]] if packed else outs) + dgammas
    ttnn.generic_op(io, pd)
    STATS[2] += 1

    dq_gamma = dgammas[0] if do_w else None
    dk_gamma = dgammas[1] if do_w else None

    if packed:
        return outs[0], dq_gamma, dk_gamma
    return outs[0], outs[1], outs[2], dq_gamma, dk_gamma


# --------------------------------------------------------------------------- Post-SDPA Merge+Gate

def eligible_merge_gate_fwd(o, g=None, *, out_dtype=None, g_row_stride: int = 0, g_col_off: int = 0) -> bool:
    if not ROPE_QKV_FUSED or _exact_fp32_active():
        return False
    if (o.dtype not in _BW_BYTES or o.layout != ttnn.TILE_LAYOUT
            or o.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED):
        return False
    osh = [int(d) for d in o.shape]
    opad = [int(d) for d in o.padded_shape]
    if len(osh) != 4 or osh != opad:
        return False
    B, H, N, D = osh
    if N % TILE != 0 or D % TILE != 0 or B < 1 or H < 1:
        return False
    if g is not None:
        kt = (H * D) // TILE
        if g_row_stride > 0:
            if g_col_off < 0 or g_col_off + kt > g_row_stride:
                return False
            exp_g = [B, N, g_row_stride * TILE]
        else:
            if g_col_off != 0:
                return False
            exp_g = [B, N, H * D]
        if (g.dtype not in _BYTES or g.layout != ttnn.TILE_LAYOUT
                or g.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
                or [int(d) for d in g.shape] != exp_g
                or [int(d) for d in g.padded_shape] != exp_g):
            return False
    od = out_dtype or (g.dtype if g is not None else o.dtype)
    return od in _BW_BYTES


def _build_merge_gate_fwd(o, g, out, *, gate_sigmoid: bool, g_row_stride: int = 0, g_col_off: int = 0):
    dev = o.device()
    B, H, N, D = (int(d) for d in o.shape)
    C = H * D
    kt, lt, dt = C // TILE, N // TILE, D // TILE
    total_tiles = B * lt * kt
    do_gate = int(g is not None)
    do_sig = int(bool(gate_sigmoid)) if do_gate else 0

    grid, rd_rt, cp_rt, wr_rt = _tile_plan(dev, total_tiles)
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    g_t = g if do_gate else o

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_merge_gate_fwd.cpp"), source_type=src,
        core_ranges=grid,
        compile_time_args=[GRAN, kt, lt, dt, do_gate, int(g_row_stride), int(g_col_off)] + acc(o) + acc(g_t),
        runtime_args=rd_rt, common_runtime_args=[0, 0], config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_merge_gate_fwd.cpp"), source_type=src,
        core_ranges=grid, compile_time_args=[GRAN] + acc(out),
        runtime_args=wr_rt, common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(),
    )
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
    )
    if o.dtype == ttnn.float32 or (do_gate and g.dtype == ttnn.float32):
        modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
        if o.dtype == ttnn.float32:
            modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if do_gate and g.dtype == ttnn.float32:
            modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes

    both_bf16 = int(o.dtype == ttnn.bfloat16 and g_t.dtype == ttnn.bfloat16)
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_merge_gate_fwd.cpp"), source_type=src,
        core_ranges=grid,
        compile_time_args=[do_gate, do_sig, int(o.dtype == g_t.dtype), int(out.dtype == ttnn.bfloat16), both_bf16],
        runtime_args=cp_rt, config=cfg,
    )
    cbs = [_cb(0, grid, 2 * GRAN, o.dtype), _cb(16, grid, 2 * GRAN, out.dtype)]
    if do_gate:
        cbs.append(_cb(1, grid, 2 * GRAN, g.dtype))
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _set_addr_mode(pd, 2)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs}


def merge_heads_gate_fwd_raw(
    o, g=None, *, gate_sigmoid: bool = True, out_dtype=None, g_row_stride: int = 0, g_col_off: int = 0,
    _checked: bool = False,
):
    """Raw device fused Head-Merge (+ optional cast + optional sigmoid gate) forward."""
    if not _checked and not eligible_merge_gate_fwd(
        o, g, out_dtype=out_dtype, g_row_stride=g_row_stride, g_col_off=g_col_off
    ):
        STATS[5] += 1
        return None
    dev = o.device()
    B, H, N, D = (int(d) for d in o.shape)
    od = out_dtype or (g.dtype if g is not None else o.dtype)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, N, H * D]), od, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    g_t = g if g is not None else o
    key = (
        _dev_key(dev), B, H, N, D, o.dtype, g.dtype if g is not None else None, od,
        bool(gate_sigmoid), int(g_row_stride), int(g_col_off),
        o.memory_config().buffer_type, g_t.memory_config().buffer_type,
    )
    entry = _MG_FWD_CACHE.get(key)
    if entry is None:
        entry = _MG_FWD_CACHE[key] = _build_merge_gate_fwd(
            o, g, out, gate_sigmoid=gate_sigmoid, g_row_stride=g_row_stride, g_col_off=g_col_off
        )
    pd = _apply_addrs(entry, [o.buffer_address(), g_t.buffer_address()], [out.buffer_address()])
    io = [o, g, out] if g is not None else [o, out]
    ttnn.generic_op(io, pd)
    STATS[4] += 1
    return out


def eligible_merge_gate_bw(d_gated, o, g) -> bool:
    if not ROPE_QKV_FUSED or _exact_fp32_active():
        return False
    for t in (d_gated, o, g):
        if (t.dtype not in _BW_BYTES or t.layout != ttnn.TILE_LAYOUT
                or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED):
            return False
    osh = [int(d) for d in o.shape]
    opad = [int(d) for d in o.padded_shape]
    if len(osh) != 4 or osh != opad:
        return False
    B, H, N, D = osh
    if N % TILE != 0 or D % TILE != 0 or B < 1 or H < 1:
        return False
    flat = [B, N, H * D]
    return ([int(d) for d in d_gated.shape] == flat and [int(d) for d in d_gated.padded_shape] == flat
            and [int(d) for d in g.shape] == flat and [int(d) for d in g.padded_shape] == flat)


def _build_merge_gate_bw(d_gated, o, g, do, dg, *, gate_sigmoid: bool):
    dev = o.device()
    B, H, N, D = (int(d) for d in o.shape)
    C = H * D
    kt, lt, dt = C // TILE, N // TILE, D // TILE
    total_tiles = B * lt * kt
    do_sig = int(bool(gate_sigmoid))

    grid, rd_rt, cp_rt, wr_rt = _tile_plan(dev, total_tiles)
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_merge_gate_bw.cpp"), source_type=src,
        core_ranges=grid, compile_time_args=[GRAN, kt, lt, dt] + acc(d_gated) + acc(o) + acc(g),
        runtime_args=rd_rt, common_runtime_args=[0, 0, 0], config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_merge_gate_bw.cpp"), source_type=src,
        core_ranges=grid, compile_time_args=[GRAN, kt, lt, dt] + acc(do) + acc(dg),
        runtime_args=wr_rt, common_runtime_args=[0, 0], config=ttnn.WriterConfigDescriptor(),
    )
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
    )
    if any(t.dtype == ttnn.float32 for t in (d_gated, o, g)):
        modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
        if d_gated.dtype == ttnn.float32:
            modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if o.dtype == ttnn.float32:
            modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if g.dtype == ttnn.float32:
            modes[2] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes

    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_merge_gate_bw.cpp"), source_type=src,
        core_ranges=grid,
        compile_time_args=[
            do_sig,
            int(d_gated.dtype == o.dtype == g.dtype),
            int(do.dtype == dg.dtype),
            int(do.dtype == ttnn.bfloat16),
            int(dg.dtype == ttnn.bfloat16),
        ],
        runtime_args=cp_rt, config=cfg,
    )
    cbs = [
        _cb(0, grid, 2 * GRAN, d_gated.dtype),
        _cb(1, grid, 2 * GRAN, o.dtype),
        _cb(2, grid, 2 * GRAN, g.dtype),
        _cb(16, grid, 2 * GRAN, do.dtype),
        _cb(17, grid, 2 * GRAN, dg.dtype),
    ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _set_addr_mode(pd, 3)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs}


def merge_heads_gate_bw_raw(d_gated, o, g, *, gate_sigmoid: bool = True):
    """Raw device fused Head-Merge + Sigmoid-Gate backward -> (do [B, H, N, D], dg [B, N, H*D])."""
    if not eligible_merge_gate_bw(d_gated, o, g):
        STATS[7] += 1
        return None
    dev = o.device()
    B, H, N, D = (int(d) for d in o.shape)
    do = ttnn.allocate_tensor_on_device(
        o.shape, o.dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    dg = ttnn.allocate_tensor_on_device(
        g.shape, g.dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    key = (
        _dev_key(dev), B, H, N, D, d_gated.dtype, o.dtype, g.dtype, bool(gate_sigmoid),
        d_gated.memory_config().buffer_type, o.memory_config().buffer_type, g.memory_config().buffer_type,
    )
    entry = _MG_BW_CACHE.get(key)
    if entry is None:
        entry = _MG_BW_CACHE[key] = _build_merge_gate_bw(
            d_gated, o, g, do, dg, gate_sigmoid=gate_sigmoid
        )
    pd = _apply_addrs(
        entry,
        [d_gated.buffer_address(), o.buffer_address(), g.buffer_address()],
        [do.buffer_address(), dg.buffer_address()],
    )
    ttnn.generic_op([d_gated, o, g, do, dg], pd)
    STATS[6] += 1
    return do, dg


# --------------------------------------------------------------------------- Taped + Untaped API

def qkv_qk_rms_heads(
    q, k, v, q_gamma, k_gamma, n_heads: int, eps: float = 1e-5, *, cos=None, sin=None
):
    """Taped + untaped fused QKV (+ optional QK-RMSNorm + optional NeoX RoPE) + Head-Split.

    Returns `(q_h, k_h, v_h)` in `[B, H, N, D]` layout, or `None` on decline so the caller
    cleanly falls back to stock ops. Does not deallocate inputs.
    """
    if not ROPE_QKV_FUSED or _exact_fp32_active():
        return None

    if not ops.taping():
        return qkv_heads_fwd_raw(
            q, k, v, q_gamma, k_gamma, cos, sin, n_heads=n_heads, eps=eps, packed=False
        )

    ag = _get_ag()

    q_t, k_t, v_t = ag._wrap(q), ag._wrap(k), ag._wrap(v)
    do_rms = q_gamma is not None and k_gamma is not None
    gq_t = ag._wrap(q_gamma) if do_rms else None
    gk_t = ag._wrap(k_gamma) if do_rms else None
    cos_v = None if cos is None else getattr(cos, "value", cos)
    sin_v = None if sin is None else getattr(sin, "value", sin)

    q_v, k_v, v_v = q_t.value, k_t.value, v_t.value
    gq_v = None if gq_t is None else gq_t.value
    gk_v = None if gk_t is None else gk_t.value

    if not eligible_qkv_fwd(
        q_v, k_v, v_v, gq_v, gk_v, cos_v, sin_v, n_heads=n_heads, packed=False
    ):
        STATS[1] += 1
        return None

    with ops.suspend_tape():
        outs_v = qkv_heads_fwd_raw(
            q_v, k_v, v_v, gq_v, gk_v, cos_v, sin_v,
            n_heads=n_heads, eps=eps, packed=False, _checked=True,
        )
    if outs_v is None:
        return None

    parents = [q_t, k_t, v_t] + ([gq_t, gk_t] if do_rms else [])
    if not any(p.requires_grad for p in parents):
        return tuple(ag.Tensor(o, requires_grad=False) for o in outs_v)

    reads = (0, 1, 3, 4) if do_rms else ()
    grads = [None, None, None]
    out_shape = [int(d) for d in outs_v[0].shape]
    out_dt = outs_v[0].dtype
    dev = outs_v[0].device()
    need_w = do_rms and (gq_t.requires_grad or gk_t.requires_grad)

    def fire():
        dq_h, dk_h, dv_h = grads
        grads[:] = [None, None, None]
        zeros = []
        if dq_h is None:
            dq_h = ag.grad_zeros(out_shape, out_dt, dev)
            zeros.append(dq_h)
        if dk_h is None:
            dk_h = ag.grad_zeros(out_shape, out_dt, dev)
            zeros.append(dk_h)
        if dv_h is None:
            dv_h = ag.grad_zeros(out_shape, out_dt, dev)
            zeros.append(dv_h)
        with ops.suspend_tape():
            res = qkv_heads_bw_raw(
                dq_h, dk_h, dv_h,
                q_v if do_rms else None, k_v if do_rms else None,
                gq_v, gk_v, cos_v, sin_v,
                eps=eps, packed=False, need_w_grad=need_w,
            )
        for z in zeros:
            ttnn.deallocate(z)
        if res is None:
            raise RuntimeError("qkv_heads_bw_raw unexpectedly declined a taped forward shape")
        dq, dk, dv, dq_g, dk_g = res
        if q_t.requires_grad:
            q_t.add_grad(dq)
        else:
            ttnn.deallocate(dq)
        if k_t.requires_grad:
            k_t.add_grad(dk)
        else:
            ttnn.deallocate(dk)
        if v_t.requires_grad:
            v_t.add_grad(dv)
        else:
            ttnn.deallocate(dv)
        if do_rms and dq_g is not None:
            if gq_t.requires_grad:
                with ops.suspend_tape():
                    dq_g_sh = ttnn.reshape(dq_g, list(gq_v.shape))
                    if dq_g_sh.buffer_address() != dq_g.buffer_address():
                        ttnn.deallocate(dq_g)
                gq_t.add_grad(dq_g_sh)
            else:
                ttnn.deallocate(dq_g)
        if do_rms and dk_g is not None:
            if gk_t.requires_grad:
                with ops.suspend_tape():
                    dk_g_sh = ttnn.reshape(dk_g, list(gk_v.shape))
                    if dk_g_sh.buffer_address() != dk_g.buffer_address():
                        ttnn.deallocate(dk_g)
                gk_t.add_grad(dk_g_sh)
            else:
                ttnn.deallocate(dk_g)

    def _make(idx: int):
        def make():
            def bw(g_in):
                grads[idx] = g_in
            return bw
        return make

    wrapped = []
    for idx in range(3):
        t = ag._tape(outs_v[idx], parents, _make(idx), reads=reads)
        if t.node is not None:
            t.node.group = fire
        wrapped.append(t)
    return tuple(wrapped)


def qkv_qk_rms_heads_packed(qkv, q_gamma, k_gamma, n_heads: int, eps: float, *, packed_chunks: int = 3):
    """Untaped fused packed `[B, N, packed_chunks*H*D]` + optional QK RMSNorm -> `(Q, K, V)` `[B, H, N, D]`."""
    if not ROPE_QKV_FUSED or _exact_fp32_active() or ops.taping():
        return None
    return qkv_heads_fwd_raw(
        qkv, qkv, qkv, q_gamma, k_gamma, None, None, n_heads=n_heads, eps=eps, packed=True,
        packed_chunks=packed_chunks,
    )


def rope_qkv_fwd_packed(qkv, cos, sin, n_heads: int):
    """Taped + untaped fused packed `[B, N, 3*H*D]` + NeoX RoPE -> `(Q_rope, K_rope, V)` `[B, H, N, D]`."""
    if not ROPE_QKV_FUSED or _exact_fp32_active():
        return None
    if not ops.taping():
        return qkv_heads_fwd_raw(
            qkv, qkv, qkv, None, None, cos, sin, n_heads=n_heads, eps=0.0, packed=True
        )

    ag = _get_ag()

    qkv_t = ag._wrap(qkv)
    qkv_v = qkv_t.value
    cos_v = None if cos is None else getattr(cos, "value", cos)
    sin_v = None if sin is None else getattr(sin, "value", sin)
    if not eligible_qkv_fwd(
        qkv_v, qkv_v, qkv_v, None, None, cos_v, sin_v, n_heads=n_heads, packed=True
    ):
        STATS[1] += 1
        return None
    with ops.suspend_tape():
        outs_v = qkv_heads_fwd_raw(
            qkv_v, qkv_v, qkv_v, None, None, cos_v, sin_v,
            n_heads=n_heads, eps=0.0, packed=True, _checked=True,
        )
    if outs_v is None:
        return None
    if not qkv_t.requires_grad:
        return tuple(ag.Tensor(o, requires_grad=False) for o in outs_v)

    grads = [None, None, None]
    out_shape = [int(d) for d in outs_v[0].shape]
    out_dt = outs_v[0].dtype
    dev = outs_v[0].device()

    def fire():
        dq_h, dk_h, dv_h = grads
        grads[:] = [None, None, None]
        zeros = []
        if dq_h is None:
            dq_h = ag.grad_zeros(out_shape, out_dt, dev)
            zeros.append(dq_h)
        if dk_h is None:
            dk_h = ag.grad_zeros(out_shape, out_dt, dev)
            zeros.append(dk_h)
        if dv_h is None:
            dv_h = ag.grad_zeros(out_shape, out_dt, dev)
            zeros.append(dv_h)
        with ops.suspend_tape():
            dqkv, _, _ = qkv_heads_bw_raw(
                dq_h, dk_h, dv_h, None, None, None, None, cos_v, sin_v,
                eps=0.0, packed=True, need_w_grad=False,
            )
        for z in zeros:
            ttnn.deallocate(z)
        qkv_t.add_grad(dqkv)

    def _make(idx: int):
        def make():
            def bw(g_in):
                grads[idx] = g_in
            return bw
        return make

    wrapped = []
    for idx in range(3):
        t = ag._tape(outs_v[idx], [qkv_t], _make(idx), reads=())
        if t.node is not None:
            t.node.group = fire
        wrapped.append(t)
    return tuple(wrapped)


def merge_heads_gate(o, g, *, gate_sigmoid: bool = True, out_dtype=None, g_row_stride: int = 0, g_col_off: int = 0):
    """Taped + untaped fused `[B, H, N, D] -> [B, N, H*D]` head-merge + optional cast + gate multiply.

    Returns `gated` (`[B, N, H*D]`), or `None` on decline. Does not deallocate inputs.
    """
    if not ROPE_QKV_FUSED or _exact_fp32_active():
        return None
    if not ops.taping():
        return merge_heads_gate_fwd_raw(
            o, g, gate_sigmoid=gate_sigmoid, out_dtype=out_dtype,
            g_row_stride=g_row_stride, g_col_off=g_col_off,
        )
    if g_row_stride != 0 or g_col_off != 0:
        return None

    ag = _get_ag()

    o_t, g_t = ag._wrap(o), ag._wrap(g)
    o_v, g_v = o_t.value, g_t.value
    od = out_dtype or g_v.dtype
    if not eligible_merge_gate_fwd(o_v, g_v, out_dtype=od):
        STATS[5] += 1
        return None

    with ops.suspend_tape():
        out_v = merge_heads_gate_fwd_raw(
            o_v, g_v, gate_sigmoid=gate_sigmoid, out_dtype=od, _checked=True
        )
    if out_v is None:
        return None
    if not (o_t.requires_grad or g_t.requires_grad):
        return ag.Tensor(out_v, requires_grad=False)

    def make():
        def bw(g_in):
            with ops.suspend_tape():
                res = merge_heads_gate_bw_raw(g_in, o_v, g_v, gate_sigmoid=gate_sigmoid)
            if res is None:
                raise RuntimeError("merge_heads_gate_bw_raw declined a taped forward shape")
            do, dg = res
            if o_t.requires_grad:
                o_t.add_grad(do)
            else:
                ttnn.deallocate(do)
            if g_t.requires_grad:
                g_t.add_grad(dg)
            else:
                ttnn.deallocate(dg)
        return bw

    return ag._tape(out_v, [o_t, g_t], make, reads=(0, 1))
