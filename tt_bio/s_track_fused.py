"""Blackhole 120-core fused Pairformer single-track (`s`-track) kernels.

Replaces 12 sequential ops in each PairformerLayer `s`-track (3,072 dispatches/fold at 64 blocks x 4 passes)
with 2 single-program kernels (`kernels/s_track/`):
  - `s_ln_qkvg`: fused `LN(s) -> (qkv [1, S, 3*HP] L1, g [1, S, HP] L1)` reading existing `qkv_weight`,
    `qkv_bias`, `g_weight` directly with zero weight repack and 1.0x DRAM weight reads via 1D col mcast.
  - `s_gate_o_swiglu_resid`: fused `s_mid = s + (o * sigmoid(g)) @ W_o` + `s = s_mid + SwiGLU(LN(s_mid))`
    in-place into `s` using 1-hop row all-gather (`s_mid`) and 1-hop fp32 reduce-scatter (`fc3` partials)
    across the 12 core columns (`CT == 12`, `HC = HT // 12 <= 4`).

Blackhole-only; Wormhole is untouched by construction.
"""

from __future__ import annotations

import struct
from pathlib import Path

import ttnn

from . import mm_generic as MG
from . import ops

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "s_track"
TILE = 32
_NUM_CBS = 64

_CACHE: dict = {}
STATS = [0, 0, 0]  # (s_ln_qkvg served, s_gate_o_swiglu_resid served, declined)


def _cb(idx: int, core_grid, tiles: int, dtype=ttnn.bfloat16):
    tb = MG.tile_bytes(dtype)
    return ttnn.CBDescriptor(
        total_size=tiles * tb,
        core_ranges=core_grid,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=tb)],
    )


def _gy_use(mt: int, gy: int) -> int:
    if gy >= 8 and mt % 8 == 0:
        return 8
    if gy >= 6 and mt % 6 == 0 and mt <= 12:
        return 6
    return min(gy, mt)


def _split_even(n: int, k: int) -> list[tuple[int, int]]:
    base, rem = divmod(n, k)
    out, cur = [], 0
    for i in range(k):
        c = base + (i < rem)
        out.append((cur, c))
        cur += c
    return out


def _phys(dev, cx: int, cy: int):
    return dev.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))


def _qkvg_ok(s, gamma, beta, w_qkv, b_qkv, w_g, grid) -> bool:
    if ops.taping() or len(s.shape) != 3 or int(s.shape[0]) != 1:
        return False
    if s.dtype != ttnn.bfloat16 or s.layout != ttnn.TILE_LAYOUT:
        return False
    if not all(t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT
               and t.memory_config().buffer_type == ttnn.BufferType.DRAM
               for t in (gamma, beta, w_qkv, b_qkv, w_g)):
        return False
    seq, c = int(s.shape[1]), int(s.shape[2])
    if seq != int(s.padded_shape[1]) or c != int(s.padded_shape[2]) or seq % TILE or c % TILE:
        return False
    hp = int(w_g.shape[-1])
    if hp != int(w_g.padded_shape[-1]) or hp % TILE or int(w_qkv.shape[-1]) != 3 * hp:
        return False
    if int(w_qkv.shape[0]) != c or int(w_g.shape[0]) != c:
        return False
    gx, gy = grid
    if gx < 4 or gy < 1:
        return False
    return True


def s_ln_qkvg(s, gamma, beta, w_qkv, b_qkv, w_g, grid, eps: float = 1e-5,
              memory_config=ttnn.L1_MEMORY_CONFIG):
    """Return `(qkv [1, S, 3*HP], g [1, S, HP])` or None if declined."""
    if not _qkvg_ok(s, gamma, beta, w_qkv, b_qkv, w_g, grid):
        STATS[2] += 1
        return None
    dev = s.device()
    seq, c = int(s.shape[1]), int(s.shape[2])
    hp = int(w_g.shape[-1])
    mt, kt, hpt = seq // TILE, c // TILE, hp // TILE
    gx, gy = grid
    gy_u = _gy_use(mt, gy)

    qkv_out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, seq, 3 * hp]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, memory_config,
    )
    g_out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, seq, hp]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, memory_config,
    )

    key = ("qkvg", id(dev), mt, kt, hpt, gx, gy_u,
           str(s.memory_config()), str(qkv_out.memory_config()), str(g_out.memory_config()),
           str(w_qkv.memory_config()), str(b_qkv.memory_config()), str(w_g.memory_config()), float(eps))
    entry = _CACHE.get(key)
    if entry is None:
        core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy_u - 1))])
        row_splits = _split_even(mt, gy_u)
        gx_qkv = max(1, min(gx - 1, round(gx * 3 / 4)))
        gx_g = gx - gx_qkv
        qkv_cols = _split_even(3 * hpt, gx_qkv)
        g_cols = _split_even(hpt, gx_g)
        col_info = [(0, n0, nc) for (n0, nc) in qkv_cols] + [(1, n0, nc) for (n0, nc) in g_cols]
        max_nc = max(nc for _, _, nc in col_info)

        lo2, hi2 = _phys(dev, 0, 0), _phys(dev, gx - 1, gy_u - 1)
        mc2d = [lo2.x, lo2.y, hi2.x, hi2.y, gx * gy_u, (lo2.x << 16) | lo2.y]

        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for cy in range(gy_u):
            r0, nr = row_splits[cy]
            p_r0 = _phys(dev, 0, cy)
            p_r1 = _phys(dev, 1, cy) if gx > 1 else p_r0
            p_rn = _phys(dev, gx - 1, cy)
            for cx in range(gx):
                is_g, n0, nc = col_info[cx]
                has_bias = int(is_g == 0 and n0 < hpt)
                is_origin = int(cx == 0 and cy == 0)
                if gy_u == 1:
                    col_role, col_args = 0, [0, 0, 0, 0, 0]
                elif cy == 0:
                    pc1, pcn = _phys(dev, cx, 1), _phys(dev, cx, gy_u - 1)
                    col_role, col_args = 1, [pc1.x, pc1.y, pcn.x, pcn.y, gy_u - 1]
                else:
                    pc0 = _phys(dev, cx, 0)
                    col_role, col_args = 2, [(pc0.x << 16) | pc0.y, 0, 0, 0, 0]
                if gx == 1:
                    row_role, row_args = 0, [0, 0, 0, 0, 0]
                elif cx == 0:
                    row_role, row_args = 1, [p_r1.x, p_r1.y, p_rn.x, p_rn.y, gx - 1]
                else:
                    row_role, row_args = 2, [(p_r0.x << 16) | p_r0.y, 0, 0, 0, 0]

                rd[cx][cy] = [r0, nr, is_g, n0, nc, has_bias, is_origin, col_role, *col_args, row_role, *row_args]
                wr[cx][cy] = [r0, nr, is_g, n0, nc]
                cp[cx][cy] = [nr, nc, has_bias]

        inv = struct.unpack("<I", struct.pack("<f", 1.0 / (kt * TILE)))[0] >> 16
        eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        src = ttnn.KernelDescriptor.SourceType.FILE_PATH

        reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "qkvg_reader.cpp"),
            source_type=src,
            core_ranges=core_grid,
            compile_time_args=[kt, hpt, (inv << 16) | inv, eps_bits, gx, gy_u]
            + acc(s) + acc(gamma) + acc(beta) + acc(w_qkv) + acc(b_qkv) + acc(w_g),
            runtime_args=rd,
            common_runtime_args=[0] * 6 + mc2d,
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "qkvg_writer.cpp"),
            source_type=src,
            core_ranges=core_grid,
            compile_time_args=[hpt, max_nc] + acc(qkv_out) + acc(g_out),
            runtime_args=wr,
            common_runtime_args=[0, 0],
            config=ttnn.WriterConfigDescriptor(),
        )
        compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "qkvg_compute.cpp"),
            source_type=src,
            core_ranges=core_grid,
            compile_time_args=[kt, max_nc],
            defines=[("LN_FIDELITY", "MathFidelity::HiFi4"), ("LN_RFID", "MathFidelity::HiFi2")],
            runtime_args=cp,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                dst_full_sync_en=False,
            ),
        )
        cbs = [
            _cb(0, core_grid, kt * max_nc, ttnn.bfloat16),
            _cb(1, core_grid, kt, ttnn.bfloat16),
            _cb(2, core_grid, 2 * max_nc, ttnn.bfloat16),
            _cb(3, core_grid, max_nc, ttnn.bfloat16),
            _cb(4, core_grid, 4, ttnn.float32),
            _cb(7, core_grid, 2 * kt, ttnn.bfloat16),
            _cb(8, core_grid, kt, ttnn.bfloat16),
            _cb(9, core_grid, kt, ttnn.bfloat16),
            _cb(10, core_grid, 1, ttnn.bfloat16),
            _cb(11, core_grid, 1, ttnn.float32),
            _cb(12, core_grid, 1, ttnn.float32),
            _cb(13, core_grid, 1, ttnn.float32),
            _cb(14, core_grid, 1, ttnn.float32),
            _cb(16, core_grid, kt, ttnn.float32),
            _cb(17, core_grid, kt, ttnn.float32),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=core_grid, initial_value=0) for i in range(6)]
        entry = _CACHE[key] = {"kernels": [reader, writer, compute], "cbs": cbs, "sems": sems, "mc2d": mc2d}

    addrs = (
        s.buffer_address(), gamma.buffer_address(), beta.buffer_address(),
        w_qkv.buffer_address(), b_qkv.buffer_address(), w_g.buffer_address(),
        qkv_out.buffer_address(), g_out.buffer_address(),
    )
    pd = MG.bound_descriptor(entry, addrs)
    if pd is None:
        reader, writer, _ = entry["kernels"]
        reader.common_runtime_args = list(addrs[:6]) + entry["mc2d"]
        writer.common_runtime_args = list(addrs[6:])
        pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
        MG.remember_bound(entry, addrs, pd)
    ttnn.generic_op([s, gamma, beta, w_qkv, b_qkv, w_g, qkv_out, g_out], pd)
    STATS[0] += 1
    return qkv_out, g_out


def _gosw_ok(s, o, g, w_o, gamma, beta, w1, w2, w3, grid) -> bool:
    if ops.taping() or len(s.shape) != 3 or int(s.shape[0]) != 1:
        return False
    if not all(t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT
               for t in (s, o, g, w_o, gamma, beta)):
        return False
    if not all(t.dtype in (ttnn.bfloat16, ttnn.bfloat8_b) and t.layout == ttnn.TILE_LAYOUT
               and t.memory_config().buffer_type == ttnn.BufferType.DRAM
               for t in (w1, w2, w3)):
        return False
    if not all(t.memory_config().buffer_type == ttnn.BufferType.DRAM for t in (s, w_o, gamma, beta)):
        return False
    seq, c = int(s.shape[1]), int(s.shape[2])
    hp = int(o.shape[2])
    h = int(w1.shape[1])
    if (seq != int(s.padded_shape[1]) or c != int(s.padded_shape[2])
            or seq % TILE or c % TILE or hp % TILE or h % TILE):
        return False
    if int(o.shape[1]) != seq or int(g.shape[1]) != seq or int(g.shape[2]) != hp:
        return False
    if int(w_o.shape[0]) != hp or int(w_o.shape[1]) != c:
        return False
    if (int(w1.shape[0]) != c or int(w2.shape[0]) != c or int(w2.shape[1]) != h
            or int(w3.shape[0]) != h or int(w3.shape[1]) != c):
        return False
    ct, ht = c // TILE, h // TILE
    gx, gy = grid
    if ct != gx or ct % 4 != 0 or ht % ct != 0 or (ht // ct) > 4 or gy < 1:
        return False
    return True


def s_gate_o_swiglu_resid(s, o, g, w_o, gamma, beta, w1, w2, w3, grid, eps: float = 1e-5):
    """Update `s` in-place with APB gated output projection + residual + Transition(s) + residual.
    Returns `s` if served, or None if declined."""
    if not _gosw_ok(s, o, g, w_o, gamma, beta, w1, w2, w3, grid):
        STATS[2] += 1
        return None
    dev = s.device()
    seq, c = int(s.shape[1]), int(s.shape[2])
    hp, h = int(o.shape[2]), int(w1.shape[1])
    mt, ct, hpt, ht = seq // TILE, c // TILE, hp // TILE, h // TILE
    hc = ht // ct
    gx, gy = grid
    gy_u = _gy_use(mt, gy)

    key = ("gosw", id(dev), mt, ct, hpt, hc, gy_u,
           str(s.memory_config()), str(o.memory_config()), str(g.memory_config()),
           str(w_o.memory_config()), str(w1.dtype), str(w2.dtype), str(w3.dtype), float(eps))
    entry = _CACHE.get(key)
    if entry is None:
        core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(ct - 1, gy_u - 1))])
        row_splits = _split_even(mt, gy_u)

        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for cy in range(gy_u):
            r0, nr = row_splits[cy]
            peers = [_phys(dev, p, cy) for p in range(ct)]
            peer_xys = [(p.x << 16) | p.y for p in peers]
            for cx in range(ct):
                if gy_u == 1:
                    col_role, col_args = 0, [0, 0, 0, 0, 0]
                elif cy == 0:
                    pc1, pcn = _phys(dev, cx, 1), _phys(dev, cx, gy_u - 1)
                    col_role, col_args = 1, [pc1.x, pc1.y, pcn.x, pcn.y, gy_u - 1]
                else:
                    pc0 = _phys(dev, cx, 0)
                    col_role, col_args = 2, [(pc0.x << 16) | pc0.y, 0, 0, 0, 0]
                if cx == 0:
                    row_role, row_args = 1, [peers[1].x, peers[1].y, peers[ct - 1].x, peers[ct - 1].y, ct - 1]
                else:
                    row_role, row_args = 2, [peer_xys[0], 0, 0, 0, 0]
                rd[cx][cy] = [r0, nr, cx, col_role, *col_args, row_role, *row_args]
                wr[cx][cy] = [r0, nr, cx, *peer_xys]
                cp[cx][cy] = [nr]

        inv = struct.unpack("<I", struct.pack("<f", 1.0 / (ct * TILE)))[0] >> 16
        eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        src = ttnn.KernelDescriptor.SourceType.FILE_PATH

        reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "gosw_reader.cpp"),
            source_type=src,
            core_ranges=core_grid,
            compile_time_args=[ct, hpt, hc, (inv << 16) | inv, eps_bits]
            + acc(s) + acc(o) + acc(g) + acc(w_o) + acc(gamma) + acc(beta) + acc(w1) + acc(w2) + acc(w3),
            runtime_args=rd,
            common_runtime_args=[0] * 9,
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "gosw_writer.cpp"),
            source_type=src,
            core_ranges=core_grid,
            compile_time_args=[ct] + acc(s),
            runtime_args=wr,
            common_runtime_args=[0],
            config=ttnn.WriterConfigDescriptor(),
        )
        utd = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
        utd[20] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        ccfg.unpack_to_dest_mode = utd
        compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "gosw_compute.cpp"),
            source_type=src,
            core_ranges=core_grid,
            compile_time_args=[ct, hpt, hc],
            defines=[("LN_FIDELITY", "MathFidelity::HiFi4"), ("LN_RFID", "MathFidelity::HiFi2")],
            runtime_args=cp,
            config=ccfg,
        )
        cbs = [
            _cb(0, core_grid, hpt, ttnn.bfloat16),
            _cb(1, core_grid, ct * hc, w1.dtype),
            _cb(2, core_grid, ct * hc, w2.dtype),
            _cb(3, core_grid, hc * ct, w3.dtype),
            _cb(4, core_grid, 2 * hpt, ttnn.bfloat16),
            _cb(5, core_grid, 2 * hpt, ttnn.bfloat16),
            _cb(6, core_grid, 2, ttnn.bfloat16),
            _cb(7, core_grid, ct, ttnn.bfloat16),
            _cb(8, core_grid, ct, ttnn.bfloat16),
            _cb(9, core_grid, ct, ttnn.bfloat16),
            _cb(10, core_grid, 1, ttnn.bfloat16),
            _cb(11, core_grid, 1, ttnn.float32),
            _cb(12, core_grid, 1, ttnn.float32),
            _cb(13, core_grid, 1, ttnn.float32),
            _cb(14, core_grid, 1, ttnn.float32),
            _cb(15, core_grid, hpt, ttnn.bfloat16),
            _cb(16, core_grid, ct, ttnn.float32),
            _cb(17, core_grid, ct, ttnn.float32),
            _cb(18, core_grid, ct, ttnn.bfloat16),
            _cb(19, core_grid, hc, ttnn.bfloat16),
            _cb(20, core_grid, ct, ttnn.float32),
            _cb(21, core_grid, hc, ttnn.bfloat16),
            _cb(22, core_grid, ct, ttnn.float32),
            _cb(23, core_grid, 1, ttnn.bfloat16),
            _cb(24, core_grid, 1, ttnn.bfloat16),
            _cb(25, core_grid, 1, ttnn.bfloat16),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=core_grid, initial_value=0) for i in range(8)]
        entry = _CACHE[key] = {"kernels": [reader, writer, compute], "cbs": cbs, "sems": sems}

    addrs = (
        s.buffer_address(), o.buffer_address(), g.buffer_address(), w_o.buffer_address(),
        gamma.buffer_address(), beta.buffer_address(), w1.buffer_address(), w2.buffer_address(),
        w3.buffer_address(),
    )
    pd = MG.bound_descriptor(entry, addrs)
    if pd is None:
        reader, writer, _ = entry["kernels"]
        reader.common_runtime_args = list(addrs)
        writer.common_runtime_args = [addrs[0]]
        pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
        MG.remember_bound(entry, addrs, pd)
    ttnn.generic_op([s, o, g, w_o, gamma, beta, w1, w2, w3, s], pd)
    STATS[1] += 1
    return s
