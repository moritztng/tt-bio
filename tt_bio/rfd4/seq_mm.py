# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Blackhole 12x10 sequence-linear (`M=1024` / `M=256`) matmul & `dW+db` kernels.

Targets the sequence-token linear bucket (`[B, S, C]` with `M = B*S` around 256..1024)
across RFD4 `TrunkBlock` forward, `dX`, and `dW` (+ optional bias gradient `db`):

- `seq_mm_fwd`: zero-copy 3D->2D view into Blackhole `12x10` `MatmulMultiCoreReuseMultiCast`
  (`transpose_mcast=False`) or `minimal_matmul` configs with optional fused bias.
- `seq_mm_dx`: Blackhole `12x10` 2D multicast `g @ w^T` configs avoiding `in0_block_w=1`
  fallbacks on small `Mt` (`Mt <= 32`).
- `seq_mm_dw`: hybrid router combining a custom K-streamed double-buffered 2D-multicast
  C++ `seq_dw` kernel (`tt_bio/kernels/rfd4_seq_mm/`) with swept `2D` `fp32` `dW` configs.
  The C++ kernel uses `fp32` DEST + hardware `packer_l1_acc`, natively consumes mixed
  `bfloat8_b` activations with `bfloat16` upstream gradients (lossless `transpose_wh_tile`
  into `bfloat16`, zero typecast kernel), and optionally fuses exact `fp32` `db = sum_m(g)`
  while `g` is already resident in L1.

Pure `bfloat16` / `HiFi4` is the default-safe path (`PCC >= 0.99999` vs `float64`, zero NaNs).
`bfloat8_b` / `HiFi2` routing activates only when the caller passes `bfloat8_b` tensors or a
`HiFi2` `compute_kernel_config`.
"""
from __future__ import annotations

import collections
import math
from pathlib import Path
from typing import Any

try:
    import ttnn
except ImportError:  # pragma: no cover - CPU-only environments without ttnn
    ttnn = None

from ..envflags import env_flag

KERNEL_DIR = Path(__file__).resolve().parent.parent / "kernels" / "rfd4_seq_mm"

_TILE = 32
_NUM_CBS = 64
_L1_LIMIT = 1_380_000
_MIN_MT = 8
_MAX_MT = 128

#: Master switch (default ON; set TT_BIO_RFD4_SEQ_MM=0 to force stock ttnn fallbacks).
SEQ_MM_ENABLED = env_flag("TT_BIO_RFD4_SEQ_MM", True)

#: Live dispatch telemetry counters.
SEQ_MM_STATS: collections.Counter = collections.Counter()
STATS = SEQ_MM_STATS

_PD_CACHE: dict[tuple, dict[str, Any]] = {}
_PC_CACHE: dict[tuple, Any] = {}
_ADDR_WRITE_MODE: str | None = None


def reset_stats() -> None:
    """Clear cumulative dispatch counters in `SEQ_MM_STATS`."""
    SEQ_MM_STATS.clear()


def clear_cache() -> None:
    """Clear cached `ProgramDescriptor` and program-config entries."""
    _PD_CACHE.clear()
    _PC_CACHE.clear()


def _dev_key(device) -> Any:
    """Hashable key for both single `Device` and `MeshDevice`."""
    get_ids = getattr(device, "get_device_ids", None)
    if callable(get_ids):
        return tuple(int(i) for i in get_ids())
    did = getattr(device, "id", None)
    return int(did()) if callable(did) else id(device)


def _grid_xy(device) -> tuple[int, int]:
    """Return `(gx, gy)` compute grid dimensions for `device`."""
    grid = device.compute_with_storage_grid_size()
    return int(grid.x), int(grid.y)


def _tile_bytes(dtype) -> int:
    if dtype == ttnn.bfloat16:
        return 2048
    if dtype == ttnn.bfloat8_b:
        return 1088
    if dtype == ttnn.float32:
        return 4096
    raise ValueError(f"unsupported dtype for seq_mm: {dtype}")


def _is_dram_interleaved(t) -> bool:
    mc = t.memory_config()
    return (
        mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and mc.buffer_type == ttnn.BufferType.DRAM
    )


def _split_dim(n_tiles: int, g: int) -> tuple[list[tuple[int, int]], int]:
    base, rem = divmod(n_tiles, g)
    splits: list[tuple[int, int]] = []
    pos = 0
    for i in range(g):
        sz = base + (1 if i < rem else 0)
        splits.append((pos, sz))
        pos += sz
    return splits, base + (1 if rem > 0 else 0)


def _leading_rows(shape) -> int:
    dims = tuple(int(v) for v in shape)
    rows = 1
    for d in dims[:-1]:
        rows *= d
    return rows


def _is_tile_aligned_3d_view(shape) -> bool:
    """Return True when flattening leading dims to `(M, C)` is a zero-copy tile view."""
    dims = tuple(int(v) for v in shape)
    if len(dims) < 2:
        return False
    if dims[-1] <= 0 or dims[-1] % _TILE != 0:
        return False
    if len(dims) == 2:
        return dims[0] > 0 and dims[0] % _TILE == 0
    # Tile layout pads the second-to-last dimension to multiples of 32.
    return dims[-2] > 0 and dims[-2] % _TILE == 0 and all(d > 0 for d in dims[:-2])


def _extract_fidelity(compute_kernel_config) -> str:
    """Return `'hifi4'`, `'hifi3'`, `'hifi2'`, or `'lofi'` from a `compute_kernel_config` (default `'hifi4'`)."""
    if compute_kernel_config is None or ttnn is None:
        return "hifi4"
    fid = getattr(compute_kernel_config, "math_fidelity", None)
    if fid == ttnn.MathFidelity.HiFi3:
        return "hifi3"
    if fid == ttnn.MathFidelity.HiFi2:
        return "hifi2"
    if fid == ttnn.MathFidelity.LoFi:
        return "lofi"
    return "hifi4"


def _fidelity_enum(fid_name: str):
    if fid_name == "hifi3":
        return ttnn.MathFidelity.HiFi3
    if fid_name == "hifi2":
        return ttnn.MathFidelity.HiFi2
    if fid_name == "lofi":
        return ttnn.MathFidelity.LoFi
    return ttnn.MathFidelity.HiFi4


def _default_compute_config(fid_name: str = "hifi4", *, fp32_acc: bool = True):
    key = ("ccfg", fid_name, fp32_acc)
    cfg = _PC_CACHE.get(key)
    if cfg is None:
        cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=_fidelity_enum(fid_name),
            math_approx_mode=False,
            fp32_dest_acc_en=fp32_acc,
            packer_l1_acc=True,
        )
        _PC_CACHE[key] = cfg
    return cfg


def eligible_shape(
    m: int,
    k: int,
    n: int,
    *,
    op: str = "fwd",
    grid: tuple[int, int] = (12, 10),
) -> bool:
    """Pure shape-level eligibility check (CPU-safe, does not require `ttnn`).

    For `op="fwd"`: `x[M, K] @ w[K, N]`.
    For `op="dx"`:  `g[M, K] @ w[N, K]^T` where `K=C_out, N=C_in`.
    For `op="dw"`:  `x[M, K]^T @ g[M, N]` where `M=rows, K=C_in, N=C_out`.
    """
    if not SEQ_MM_ENABLED:
        return False
    gx, gy = grid
    if gx < 8 or gy < 8:
        return False
    if m <= 0 or k <= 0 or n <= 0:
        return False
    if (m % _TILE) or (k % _TILE) or (n % _TILE):
        return False
    mt, kt, nt = m // _TILE, k // _TILE, n // _TILE
    if not (_MIN_MT <= mt <= _MAX_MT):
        return False
    if kt < 4 or nt < 4:
        return False
    if op not in ("fwd", "dx", "dw"):
        return False
    return True


def eligible(
    a,
    b,
    *,
    op: str = "fwd",
    return_db: bool = False,
) -> bool:
    """Return True if tensors `(a, b)` can run on `seq_mm`'s BH `12x10` fast path."""
    if not SEQ_MM_ENABLED or ttnn is None:
        return False
    if a is None or b is None:
        return False
    if a.layout != ttnn.TILE_LAYOUT or b.layout != ttnn.TILE_LAYOUT:
        return False
    if not (_is_dram_interleaved(a) and _is_dram_interleaved(b)):
        return False
    if a.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b):
        return False
    if b.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b):
        return False
    if not _is_tile_aligned_3d_view(a.shape):
        return False
    dev = a.device()
    if dev is None or _dev_key(dev) != _dev_key(b.device()):
        return False
    gx, gy = _grid_xy(dev)

    if op == "fwd":
        if len(b.shape) != 2:
            return False
        m = _leading_rows(a.shape)
        k, n = int(a.shape[-1]), int(b.shape[-1])
        if int(b.shape[0]) != k:
            return False
        return eligible_shape(m, k, n, op="fwd", grid=(gx, gy))
    if op == "dx":
        if len(b.shape) != 2:
            return False
        m = _leading_rows(a.shape)
        k = int(a.shape[-1])
        n, w_k = int(b.shape[0]), int(b.shape[1])
        if w_k != k:
            return False
        return eligible_shape(m, k, n, op="dx", grid=(gx, gy))
    if op == "dw":
        if not _is_tile_aligned_3d_view(b.shape):
            return False
        m = _leading_rows(a.shape)
        if _leading_rows(b.shape) != m:
            return False
        c1, c2 = int(a.shape[-1]), int(b.shape[-1])
        if return_db and b.dtype != ttnn.bfloat16:
            return False
        return eligible_shape(m, c1, c2, op="dw", grid=(gx, gy))
    return False


# ---------------------------------------------------------------------------
# Swept Blackhole 12x10 program-config tables (measured at 1350 MHz on BH)
# ---------------------------------------------------------------------------
# Tuple for 2D config: ("2d", gx, gy, per_core_M, per_core_N, in0_block_w, sbh, sbw)
# Tuple for minimal_matmul: ("min", M_blk, K_blk, N_blk, sbh, sbw)

_FWD_H4_TABLE: dict[tuple[int, int, int], tuple] = {
    (1024, 256, 768): ("2d", 12, 8, 4, 2, 8, 2, 2),
    (1024, 256, 1536): ("min", 4, 4, 4, 1, 4),
    (1024, 768, 768): ("2d", 12, 8, 4, 2, 8, 2, 2),
    (1024, 768, 1536): ("min", 4, 4, 6, 2, 2),
    (1024, 768, 2048): ("2d", 11, 8, 4, 6, 12, 2, 2),
    (1024, 768, 2304): ("min", 4, 4, 6, 2, 2),
    (1024, 768, 3072): ("2d", 11, 8, 4, 9, 12, 4, 1),
    (1024, 768, 4096): ("2d", 12, 8, 4, 11, 12, 4, 1),
    (1024, 768, 6144): ("min", 4, 4, 8, 4, 1),
    (1024, 2048, 768): ("2d", 12, 8, 4, 2, 16, 2, 2),
    (1024, 3072, 768): ("2d", 12, 8, 4, 2, 16, 2, 2),
    (256, 256, 768): ("2d", 12, 8, 1, 2, 8, 1, 2),
    (256, 256, 1536): ("2d", 12, 8, 1, 4, 8, 1, 4),
    (256, 768, 768): ("2d", 12, 8, 1, 2, 8, 1, 2),
    (256, 768, 1536): ("2d", 12, 8, 1, 4, 8, 1, 4),
    (256, 768, 2048): ("2d", 11, 8, 1, 6, 8, 1, 3),
    (256, 768, 2304): ("2d", 12, 8, 1, 6, 8, 1, 3),
    (256, 768, 3072): ("2d", 11, 8, 1, 9, 8, 1, 3),
    (256, 768, 4096): ("2d", 12, 8, 1, 11, 8, 1, 1),
    (256, 768, 6144): ("2d", 12, 8, 1, 16, 8, 1, 4),
    (256, 2048, 768): ("2d", 12, 8, 1, 2, 16, 1, 2),
    (256, 3072, 768): ("2d", 12, 8, 1, 2, 16, 1, 2),
}

# Opt-in fast overrides when fidelity == HiFi2 or bfp8 weights/activations are passed.
_FWD_FAST_TABLE: dict[tuple[int, int, int, bool], tuple] = {
    # key = (M, K, N, x_is_bfp8)
    (1024, 256, 768, False): ("min", 4, 4, 4, 2, 2),
    (1024, 256, 768, True): ("min", 4, 4, 4, 2, 2),
    (1024, 768, 768, False): ("min", 4, 4, 4, 2, 2),
    (1024, 768, 768, True): ("2d", 12, 8, 4, 2, 8, 2, 2),
    (1024, 768, 4096, False): ("2d", 12, 8, 4, 11, 12, 4, 1),
    (1024, 768, 4096, True): ("2d", 12, 8, 4, 11, 12, 4, 1),
    (1024, 2048, 768, False): ("min", 4, 8, 4, 2, 2),
    (1024, 2048, 768, True): ("2d", 12, 8, 4, 2, 16, 2, 2),
}

# dX: g[M, C_out] @ w[C_in, C_out]^T -> [M, C_in]; key = (M, C_out, C_in).
_DX_TABLE: dict[tuple[int, int, int], tuple] = {
    (1024, 768, 256): ("2d", 8, 8, 4, 1, 8, 4, 1),
    (1024, 1536, 256): ("2d", 8, 8, 4, 1, 16, 4, 1),
    (1024, 768, 768): ("2d", 12, 8, 4, 2, 8, 2, 2),
    (1024, 1536, 768): ("2d", 12, 8, 4, 2, 16, 2, 2),
    (1024, 2048, 768): ("2d", 12, 8, 4, 2, 16, 2, 2),
    (1024, 2304, 768): ("2d", 12, 8, 4, 2, 8, 2, 2),
    (1024, 3072, 768): ("2d", 12, 8, 4, 2, 16, 2, 2),
    (1024, 4096, 768): ("2d", 12, 8, 4, 2, 16, 2, 2),
    (1024, 6144, 768): ("2d", 12, 8, 4, 2, 16, 2, 2),
    (1024, 768, 2048): ("2d", 11, 8, 4, 6, 12, 2, 2),
    (1024, 768, 3072): ("2d", 12, 8, 4, 8, 8, 2, 2),
    (256, 768, 256): ("2d", 8, 8, 1, 1, 8, 1, 1),
    (256, 1536, 256): ("2d", 8, 8, 1, 1, 16, 1, 1),
    (256, 768, 768): ("2d", 12, 8, 1, 2, 8, 1, 2),
    (256, 1536, 768): ("2d", 12, 8, 1, 2, 16, 1, 2),
    (256, 2048, 768): ("2d", 12, 8, 1, 2, 16, 1, 2),
    (256, 2304, 768): ("2d", 12, 8, 1, 2, 8, 1, 2),
    (256, 3072, 768): ("2d", 12, 8, 1, 2, 16, 1, 2),
    (256, 4096, 768): ("2d", 12, 8, 1, 2, 16, 1, 2),
    (256, 6144, 768): ("2d", 12, 8, 1, 2, 16, 1, 2),
    (256, 768, 2048): ("2d", 11, 8, 1, 6, 8, 1, 3),
    (256, 768, 3072): ("2d", 11, 8, 1, 9, 8, 1, 3),
}

# Tuned 2D fp32 dW configs (used when return_db=False, x.dtype == g.dtype, and 2D beats C++ seq_dw).
_DW_2D_TABLE: dict[tuple[int, int, int], tuple] = {
    (1024, 256, 768): ("2d", 12, 8, 1, 2, 16, 1, 2),
    (1024, 256, 1536): ("2d", 12, 8, 1, 4, 16, 1, 4),
    (1024, 768, 768): ("2d", 12, 8, 3, 2, 8, 3, 1),
    (1024, 768, 1536): ("2d", 12, 8, 3, 4, 16, 1, 4),
    (1024, 768, 2048): ("2d", 11, 8, 3, 6, 16, 1, 3),
    (1024, 768, 2304): ("2d", 12, 8, 3, 6, 16, 1, 3),
    (1024, 768, 3072): ("2d", 11, 9, 3, 9, 16, 1, 3),
    (1024, 768, 4096): ("2d", 12, 8, 3, 11, 16, 3, 1),
    (1024, 768, 6144): ("2d", 12, 8, 3, 16, 8, 1, 4),
    (1024, 2048, 768): ("2d", 12, 10, 7, 2, 8, 1, 2),
    (1024, 3072, 768): ("2d", 12, 10, 10, 2, 8, 2, 2),
}

# Tuned C++ seq_dw (swap_mn, kb) winners from BH 12x10 traced sweeps.
_SEQ_DW_CPP_TABLE: dict[tuple[int, int, int], tuple[int, int]] = {
    (1024, 256, 768): (1, 4),
    (1024, 256, 1536): (1, 8),
    (1024, 768, 768): (0, 4),
    (1024, 768, 1536): (1, 4),
    (1024, 768, 2048): (1, 4),
    (1024, 768, 2304): (1, 4),
    (1024, 768, 3072): (1, 4),
    (1024, 768, 4096): (1, 4),
    (1024, 768, 6144): (1, 8),
    (1024, 2048, 768): (0, 4),
    (1024, 3072, 768): (0, 8),
    (256, 256, 768): (1, 8),
    (256, 256, 1536): (1, 4),
    (256, 768, 768): (0, 4),
    (256, 768, 1536): (1, 4),
    (256, 768, 2048): (1, 4),
    (256, 768, 2304): (1, 4),
    (256, 768, 4096): (1, 4),
    (256, 2048, 768): (0, 4),
}


def _pick_subblock(pm: int, pn: int, max_tiles: int = 4) -> tuple[int, int]:
    best = (1, 1)
    for sh in range(1, min(pm, max_tiles) + 1):
        if pm % sh:
            continue
        for sw in range(1, min(pn, max_tiles // sh) + 1):
            if pn % sw:
                continue
            area = sh * sw
            b_area = best[0] * best[1]
            # Prefer largest area, then squarest (2x2 over 4x1)
            if area > b_area or (area == b_area and abs(sh - sw) < abs(best[0] - best[1])):
                best = (sh, sw)
    return best


def _synthesize_2d_spec(
    mt: int,
    kt: int,
    nt: int,
    max_gx: int,
    max_gy: int,
    *,
    fp32_out: bool = False,
    transpose_a: bool = False,
) -> tuple | None:
    """Analytic BH 2D multicast config for eligible shapes outside the swept table."""
    gy = min(max_gy, mt)
    # Prefer gy=8 when mt is divisible by 8 (matches BH 8-row sweet spot)
    if mt % 8 == 0 and max_gy >= 8 and mt <= 32:
        gy = 8
    gx = min(max_gx, nt)
    pm = math.ceil(mt / gy)
    pn = math.ceil(nt / gx)
    sbh, sbw = _pick_subblock(pm, pn, max_tiles=4)
    out_tb = 4096 if fp32_out else 2048
    # Account for both cb_intermed and cb_out (2x when fp32_out) plus transpose_a scratch.
    out_bytes = (2 if fp32_out else 1) * pm * pn * out_tb
    if out_bytes > 900_000:
        return None
    bw = None
    in0_mult = 3 if transpose_a else 2
    for cand in (16, 12, 8, 4, 2, 1):
        if kt % cand != 0:
            continue
        l1 = (in0_mult * pm * cand + 2 * pn * cand) * 2048 + out_bytes
        if l1 <= 1_150_000:
            bw = cand
            break
    if bw is None:
        return None
    return ("2d", gx, gy, pm, pn, bw, sbh, sbw)


def _make_2d_pc(spec: tuple, max_gx: int, max_gy: int):
    _, gx, gy, pm, pn, bw, sbh, sbw = spec
    if gx > max_gx or gy > max_gy:
        return None
    key = ("pc2d", gx, gy, pm, pn, bw, sbh, sbw)
    pc = _PC_CACHE.get(key)
    if pc is None:
        pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(gx, gy),
            in0_block_w=bw,
            out_subblock_h=sbh,
            out_subblock_w=sbw,
            out_block_h=pm,
            out_block_w=pn,
            per_core_M=pm,
            per_core_N=pn,
            transpose_mcast=False,
            fused_activation=None,
        )
        _PC_CACHE[key] = pc
    return pc


def _make_min_cfg(spec: tuple, max_gx: int, max_gy: int):
    _, mb, kb, nb, sbh, sbw = spec
    key = ("min", mb, kb, nb, sbh, sbw, max_gx, max_gy)
    cfg = _PC_CACHE.get(key)
    if cfg is None:
        cfg = ttnn.MinimalMatmulConfig(
            M_block_size=mb,
            K_block_size=kb,
            N_block_size=nb,
            subblock_h=sbh,
            subblock_w=sbw,
            compute_with_storage_grid_size=(max_gx, max_gy),
        )
        _PC_CACHE[key] = cfg
    return cfg


# ---------------------------------------------------------------------------
# Custom C++ BH 12x10 K-streamed seq_dw (+ optional fused db) kernel
# ---------------------------------------------------------------------------

def _pick_seq_dw_params(
    mt: int,
    kt: int,
    nt: int,
    max_gx: int,
    max_gy: int,
    x_tb: int,
    g_tb: int,
    has_db: bool,
) -> tuple[int, int, int, int, int, int] | None:
    """Return `(swap_mn, gx, gy, kb, pm_max, pn_max)` for custom C++ `seq_dw`, or None if OOM."""
    shape_key = (kt * _TILE, mt * _TILE, nt * _TILE)
    preferred = _SEQ_DW_CPP_TABLE.get(shape_key)

    def _try(sw: int, kb: int):
        if kt % kb != 0:
            return None
        if sw == 0:
            gy, gx = min(max_gy, mt), min(max_gx, nt)
            pm_max = math.ceil(mt / gy)
            pn_max = math.ceil(nt / gx)
        else:
            gx, gy = min(max_gx, mt), min(max_gy, nt)
            pm_max = math.ceil(mt / gx)
            pn_max = math.ceil(nt / gy)
        dbuf = 2 if (kt // kb) > 1 else 1
        x_slot = pm_max * kb
        g_slot = pn_max * kb
        l1 = (
            dbuf * x_slot * x_tb
            + dbuf * g_slot * g_tb
            + x_slot * 2048
            + pm_max * pn_max * 4096
            + ((2048 + pn_max * 4096) if has_db else 0)
        )
        if l1 > _L1_LIMIT:
            return None
        return (sw, gx, gy, kb, pm_max, pn_max, l1)

    if preferred is not None and max_gx >= 12 and max_gy >= 10:
        res = _try(preferred[0], preferred[1])
        if res is not None:
            return res[:6]

    best = None
    for sw in (0, 1):
        for kb in (32, 16, 8, 4, 2, 1):
            res = _try(sw, kb)
            if res is None:
                continue
            _, gx, gy, _, pm_max, pn_max, l1 = res
            score = (pm_max * pn_max, -(gx * gy), l1)
            if best is None or score < best[0]:
                best = (score, res[:6])
    return best[1] if best is not None else None


def _set_addr_mode(pd) -> None:
    global _ADDR_WRITE_MODE
    if _ADDR_WRITE_MODE is None:
        probe = 0xABCD1234
        pd.kernels[0].common_runtime_args = [probe]
        _ADDR_WRITE_MODE = (
            "in_place" if pd.kernels[0].common_runtime_args[0] == probe else "rebuild"
        )


def _build_seq_dw_pd(
    dev,
    x,
    g,
    dw,
    db,
    fid_name: str,
    sw: int,
    gx: int,
    gy: int,
    kb: int,
    has_db: bool,
) -> dict[str, Any]:
    kt = _leading_rows(x.shape) // _TILE
    mt = int(x.shape[-1]) // _TILE
    nt = int(g.shape[-1]) // _TILE

    if sw == 0:
        m_splits, pm_max = _split_dim(mt, gy)
        n_splits, pn_max = _split_dim(nt, gx)
    else:
        m_splits, pm_max = _split_dim(mt, gx)
        n_splits, pn_max = _split_dim(nt, gy)

    dbuf = 2 if (kt // kb) > 1 else 1
    x_dt, g_dt = x.dtype, g.dtype
    x_tb, g_tb = _tile_bytes(x_dt), _tile_bytes(g_dt)
    bf16_tb, f32_tb = 2048, 4096

    x_slot = pm_max * kb
    g_slot = pn_max * kb
    out_slot = pm_max * pn_max
    db_slot = pn_max

    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])

    def phys(cx: int, cy: int) -> tuple[int, int]:
        p = dev.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
        return int(p.x), int(p.y)

    cbs = [
        ttnn.CBDescriptor(
            total_size=dbuf * x_slot * x_tb,
            core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=x_dt, page_size=x_tb)],
        ),
        ttnn.CBDescriptor(
            total_size=dbuf * g_slot * g_tb,
            core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=g_dt, page_size=g_tb)],
        ),
        ttnn.CBDescriptor(
            total_size=x_slot * bf16_tb,
            core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=bf16_tb)],
        ),
        ttnn.CBDescriptor(
            total_size=out_slot * f32_tb,
            core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.float32, page_size=f32_tb)],
        ),
    ]
    if has_db:
        cbs.append(
            ttnn.CBDescriptor(
                total_size=bf16_tb,
                core_ranges=core_set,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.bfloat16, page_size=bf16_tb)
                ],
            )
        )
        cbs.append(
            ttnn.CBDescriptor(
                total_size=db_slot * f32_tb,
                core_ranges=core_set,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=17, data_format=ttnn.float32, page_size=f32_tb)
                ],
            )
        )

    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=core_set, initial_value=0) for i in range(4)]

    r_src_t = x if sw == 0 else g
    w_src_t = g if sw == 0 else x
    r_width = mt if sw == 0 else nt
    r_slot = x_slot if sw == 0 else g_slot
    w_slot = g_slot if sw == 0 else x_slot

    r_cta = [sw, kt, kb, r_width, r_slot, 0, 1, gx - 1]
    r_cta.extend(ttnn.TensorAccessorArgs(r_src_t).get_compile_time_args())

    w_cta = [sw, kt, kb, mt, nt, w_slot, out_slot, db_slot, 2, 3, gy - 1, 1 if has_db else 0]
    w_cta.extend(ttnn.TensorAccessorArgs(w_src_t).get_compile_time_args())
    w_cta.extend(ttnn.TensorAccessorArgs(dw).get_compile_time_args())
    w_cta.extend(ttnn.TensorAccessorArgs(db if has_db else dw).get_compile_time_args())

    same_dt = 1 if (x_dt == ttnn.bfloat16 and g_dt == ttnn.bfloat16) else 0
    c_cta = [kt, kb, x_slot, g_slot, out_slot, db_slot, 1 if has_db else 0, same_dt]

    r_rta, w_rta, c_rta = [], [], []
    for cy in range(gy):
        left = phys(0, cy)
        left1 = phys(1, cy) if gx > 1 else left
        right = phys(gx - 1, cy)
        for cx in range(gx):
            top = phys(cx, 0)
            top1 = phys(cx, 1) if gy > 1 else top
            bottom = phys(cx, gy - 1)
            if sw == 0:
                m0, pm = m_splits[cy]
                n0, pn = n_splits[cx]
                r_dim0, r_diml = m0, pm
                is_db_owner = 1 if (has_db and cy == 0) else 0
            else:
                m0, pm = m_splits[cx]
                n0, pn = n_splits[cy]
                r_dim0, r_diml = n0, pn
                is_db_owner = 1 if (has_db and cx == 0) else 0
            cc = ttnn.CoreCoord(cx, cy)
            if cx == 0:
                r_rta.append((cc, [1, r_dim0, r_diml, left1[0], left1[1], right[0], right[1]]))
            else:
                r_rta.append((cc, [0, r_dim0, r_diml, left[0], left[1], 0, 0]))
            if cy == 0:
                w_rta.append((cc, [1, m0, pm, n0, pn, is_db_owner, top1[0], top1[1], bottom[0], bottom[1]]))
            else:
                w_rta.append((cc, [0, m0, pm, n0, pn, is_db_owner, top[0], top[1], 0, 0]))
            c_rta.append((cc, [pm, pn, is_db_owner]))

    src_type = ttnn.KernelDescriptor.SourceType.FILE_PATH
    rk = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_seq_dw.cpp"),
        source_type=src_type,
        core_ranges=core_set,
        compile_time_args=r_cta,
        runtime_args=r_rta,
        common_runtime_args=[0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    wk = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_seq_dw.cpp"),
        source_type=src_type,
        core_ranges=core_set,
        compile_time_args=w_cta,
        runtime_args=w_rta,
        common_runtime_args=[0, 0, 0],
        config=ttnn.WriterConfigDescriptor(),
    )
    ccfg = ttnn.ComputeConfigDescriptor()
    ccfg.math_fidelity = _fidelity_enum(fid_name)
    ccfg.math_approx_mode = False
    ccfg.fp32_dest_acc_en = True
    ccfg.dst_full_sync_en = False
    ccfg.unpack_to_dest_mode = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
    ck = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_seq_dw.cpp"),
        source_type=src_type,
        core_ranges=core_set,
        compile_time_args=c_cta,
        runtime_args=c_rta,
        common_runtime_args=[],
        config=ccfg,
    )
    pd = ttnn.ProgramDescriptor(kernels=[rk, wk, ck], semaphores=sems, cbs=cbs)
    _set_addr_mode(pd)
    return {"kernels": [rk, wk, ck], "sems": sems, "cbs": cbs, "pd": pd, "sw": sw}


def _run_seq_dw_cpp(
    x,
    g,
    *,
    fid_name: str,
    return_db: bool,
    bias_shape,
):
    dev = x.device()
    gx_max, gy_max = _grid_xy(dev)
    m = _leading_rows(x.shape)
    c1, c2 = int(x.shape[-1]), int(g.shape[-1])
    kt, mt, nt = m // _TILE, c1 // _TILE, c2 // _TILE

    params = _pick_seq_dw_params(
        mt, kt, nt, gx_max, gy_max, _tile_bytes(x.dtype), _tile_bytes(g.dtype), return_db
    )
    if params is None:
        return None
    sw, gx, gy, kb, _, _ = params

    dw = ttnn.empty((c1, c2), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    db = None
    if return_db:
        out_bshape = tuple(int(d) for d in bias_shape) if bias_shape is not None else (1, c2)
        db = ttnn.empty(out_bshape, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)

    key = (
        _dev_key(dev),
        mt,
        kt,
        nt,
        x.dtype,
        g.dtype,
        fid_name,
        return_db,
        sw,
        gx,
        gy,
        kb,
    )
    entry = _PD_CACHE.get(key)
    if entry is None:
        entry = _build_seq_dw_pd(dev, x, g, dw, db, fid_name, sw, gx, gy, kb, return_db)
        _PD_CACHE[key] = entry

    r_addr = int((x if sw == 0 else g).buffer_address())
    w_addr = int((g if sw == 0 else x).buffer_address())
    dw_addr = int(dw.buffer_address())
    db_addr = int(db.buffer_address()) if return_db else 0

    if _ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = [r_addr]
        pd.kernels[1].common_runtime_args = [w_addr, dw_addr, db_addr]
    else:
        k0, k1, k2 = entry["kernels"]
        k0.common_runtime_args = [r_addr]
        k1.common_runtime_args = [w_addr, dw_addr, db_addr]
        pd = ttnn.ProgramDescriptor(kernels=[k0, k1, k2], semaphores=entry["sems"], cbs=entry["cbs"])

    io_tensors = [x, g, dw, db] if return_db else [x, g, dw]
    ttnn.generic_op(io_tensors, pd)
    SEQ_MM_STATS["dw_cpp_db" if return_db else "dw_cpp"] += 1
    return (dw, db) if return_db else dw


# ---------------------------------------------------------------------------
# Public drop-in API
# ---------------------------------------------------------------------------

def seq_mm_fwd(
    x,
    w,
    bias=None,
    *,
    compute_kernel_config=None,
    dtype=None,
    memory_config=None,
    transpose_b: bool = False,
):
    """Forward sequence linear `x @ w (+ bias)` tuned for Blackhole `12x10` (`M=256..1024`).

    Accepts 2D `[M, K]` or ND `[*lead, K]` tile-aligned DRAM tensors and returns the exact
    same leading shape `[*lead, N]`. Falls back transparently to stock `ttnn.linear` when
    ineligible or `SEQ_MM_ENABLED=False`.
    """
    if transpose_b:
        return seq_mm_dx(
            x,
            w,
            compute_kernel_config=compute_kernel_config,
            dtype=dtype,
            memory_config=memory_config,
        )

    fid_name = _extract_fidelity(compute_kernel_config)
    ccfg = compute_kernel_config or _default_compute_config(fid_name)

    if not eligible(x, w, op="fwd"):
        SEQ_MM_STATS["fwd_fallback"] += 1
        kw: dict[str, Any] = {"compute_kernel_config": ccfg}
        if bias is not None:
            kw["bias"] = bias
        if dtype is not None:
            kw["dtype"] = dtype
        if memory_config is not None:
            kw["memory_config"] = memory_config
        return ttnn.linear(x, w, **kw)

    dev = x.device()
    gx, gy = _grid_xy(dev)
    orig_shape = tuple(int(d) for d in x.shape)
    m = _leading_rows(orig_shape)
    k, n = int(x.shape[-1]), int(w.shape[-1])
    x2 = x if len(orig_shape) == 2 else ttnn.reshape(x, (m, k))

    is_fast = (fid_name in ("hifi2", "lofi")) or (x.dtype == ttnn.bfloat8_b) or (w.dtype == ttnn.bfloat8_b)
    spec = None
    if is_fast:
        spec = _FWD_FAST_TABLE.get((m, k, n, x.dtype == ttnn.bfloat8_b))
    if spec is None:
        spec = _FWD_H4_TABLE.get((m, k, n))
    if spec is None:
        spec = _synthesize_2d_spec(m // _TILE, k // _TILE, n // _TILE, gx, gy, fp32_out=(dtype == ttnn.float32))

    out2 = None
    if spec is not None and spec[0] == "min" and (bias is None or bias.dtype == ttnn.bfloat16):
        # minimal_matmul requires matching bias dtype / supported input dtypes; guard cleanly.
        mcfg = _make_min_cfg(spec, gx, gy)
        kw = {"config": mcfg, "compute_kernel_config": ccfg}
        if bias is not None:
            kw["bias_tensor"] = bias
        if dtype is not None:
            kw["dtype"] = dtype
        if memory_config is not None:
            kw["memory_config"] = memory_config
        out2 = ttnn.experimental.minimal_matmul(x2, w, **kw)
        SEQ_MM_STATS["fwd_min"] += 1
    elif spec is not None and spec[0] == "2d":
        pc = _make_2d_pc(spec, gx, gy)
        if pc is not None:
            kw = {"program_config": pc, "compute_kernel_config": ccfg}
            if bias is not None:
                kw["bias"] = bias
            if dtype is not None:
                kw["dtype"] = dtype
            if memory_config is not None:
                kw["memory_config"] = memory_config
            out2 = ttnn.linear(x2, w, **kw)
            SEQ_MM_STATS["fwd_2d"] += 1

    if out2 is None:
        SEQ_MM_STATS["fwd_fallback"] += 1
        kw = {"compute_kernel_config": ccfg, "core_grid": ttnn.CoreGrid(y=gy, x=gx)}
        if bias is not None:
            kw["bias"] = bias
        if dtype is not None:
            kw["dtype"] = dtype
        if memory_config is not None:
            kw["memory_config"] = memory_config
        out2 = ttnn.linear(x2, w, **kw)

    return out2 if len(orig_shape) == 2 else ttnn.reshape(out2, (*orig_shape[:-1], n))


def seq_mm_dx(
    g,
    w,
    *,
    compute_kernel_config=None,
    dtype=None,
    memory_config=None,
):
    """Backward activation gradient `g @ w^T` tuned for Blackhole `12x10` (`M=256..1024`).

    `g` has shape `[*lead, C_out]`, `w` has shape `[C_in, C_out]` (the forward weight).
    Returns `dX` with shape `[*lead, C_in]`.
    """
    fid_name = _extract_fidelity(compute_kernel_config)
    ccfg = compute_kernel_config or _default_compute_config(fid_name)

    if not eligible(g, w, op="dx"):
        SEQ_MM_STATS["dx_fallback"] += 1
        kw: dict[str, Any] = {"transpose_b": True, "compute_kernel_config": ccfg}
        if dtype is not None:
            kw["dtype"] = dtype
        if memory_config is not None:
            kw["memory_config"] = memory_config
        return ttnn.matmul(g, w, **kw)

    dev = g.device()
    gx, gy = _grid_xy(dev)
    orig_shape = tuple(int(d) for d in g.shape)
    m = _leading_rows(orig_shape)
    c_out = int(g.shape[-1])
    c_in = int(w.shape[0])
    g2 = g if len(orig_shape) == 2 else ttnn.reshape(g, (m, c_out))

    spec = _DX_TABLE.get((m, c_out, c_in))
    if spec is None:
        spec = _synthesize_2d_spec(
            m // _TILE, c_out // _TILE, c_in // _TILE, gx, gy, fp32_out=(dtype == ttnn.float32)
        )

    out2 = None
    if spec is not None and spec[0] == "2d":
        pc = _make_2d_pc(spec, gx, gy)
        if pc is not None:
            kw = {"transpose_b": True, "program_config": pc, "compute_kernel_config": ccfg}
            if dtype is not None:
                kw["dtype"] = dtype
            if memory_config is not None:
                kw["memory_config"] = memory_config
            out2 = ttnn.matmul(g2, w, **kw)
            SEQ_MM_STATS["dx_2d"] += 1

    if out2 is None:
        SEQ_MM_STATS["dx_fallback"] += 1
        kw = {
            "transpose_b": True,
            "compute_kernel_config": ccfg,
            "core_grid": ttnn.CoreGrid(y=gy, x=gx),
        }
        if dtype is not None:
            kw["dtype"] = dtype
        if memory_config is not None:
            kw["memory_config"] = memory_config
        out2 = ttnn.matmul(g2, w, **kw)

    return out2 if len(orig_shape) == 2 else ttnn.reshape(out2, (*orig_shape[:-1], c_in))


def _fallback_dw(x, g, ccfg, *, return_db: bool, bias_shape):
    SEQ_MM_STATS["dw_fallback"] += 1
    m = _leading_rows(x.shape)
    x2 = x if len(x.shape) == 2 else ttnn.reshape(x, (m, int(x.shape[-1])))
    g2 = g if len(g.shape) == 2 else ttnn.reshape(g, (m, int(g.shape[-1])))
    if x2.dtype != g2.dtype:
        g_cast = ttnn.typecast(g2, x2.dtype)
        dw = ttnn.matmul(x2, g_cast, transpose_a=True, dtype=ttnn.float32, compute_kernel_config=ccfg)
        ttnn.deallocate(g_cast)
    else:
        dw = ttnn.matmul(x2, g2, transpose_a=True, dtype=ttnn.float32, compute_kernel_config=ccfg)
    if not return_db:
        return dw
    db = ttnn.sum(g2, dim=0, keepdim=True)
    if db.dtype != ttnn.float32:
        db32 = ttnn.typecast(db, ttnn.float32)
        ttnn.deallocate(db)
        db = db32
    if bias_shape is not None and tuple(int(d) for d in db.shape) != tuple(int(d) for d in bias_shape):
        db = ttnn.reshape(db, tuple(int(d) for d in bias_shape))
    return dw, db


def seq_mm_dw(
    x,
    g,
    *,
    compute_kernel_config=None,
    return_db: bool = False,
    bias_shape=None,
    backend: str = "auto",
):
    """Backward weight gradient `x^T @ g` (always `float32`, `fp32_dest_acc_en=True`)
    with optional fused exact `fp32` bias gradient `db = sum_m(g)`.

    - `backend="auto"` (default): routes to the custom BH `12x10` C++ `seq_dw` kernel whenever
      `return_db=True`, mixed `bfp8_b x` + `bf16 g`, `M <= 256`, or `(M=1024, 768->768)`;
      routes to swept `2D` `fp32` `ttnn.matmul` when `return_db=False`, matching dtypes, and
      `2D` is faster.
    - `backend="cpp"`: forces the custom BH `12x10` C++ `seq_dw` kernel (when eligible).
    - `backend="2d"`: forces the swept `2D` `fp32` `ttnn.matmul` path (no fused `db`).
    """
    fid_name = _extract_fidelity(compute_kernel_config)
    ccfg = compute_kernel_config or _default_compute_config(fid_name, fp32_acc=True)

    if not eligible(x, g, op="dw", return_db=return_db):
        return _fallback_dw(x, g, ccfg, return_db=return_db, bias_shape=bias_shape)

    m = _leading_rows(x.shape)
    c1, c2 = int(x.shape[-1]), int(g.shape[-1])
    mixed_dt = x.dtype != g.dtype

    use_cpp = False
    if backend == "cpp":
        use_cpp = True
    elif backend == "auto":
        # C++ seq_dw wins unconditionally on fused +db, mixed bfp8/bf16 (no typecast),
        # M <= 256 (mbs=1), and square 768->768.
        use_cpp = (
            return_db
            or mixed_dt
            or m <= 256
            or (m == 1024 and c1 == 768 and c2 == 768)
        )

    if use_cpp:
        res = _run_seq_dw_cpp(
            x, g, fid_name=fid_name, return_db=return_db, bias_shape=bias_shape
        )
        if res is not None:
            return res

    # Tuned 2D fp32 dW path (same-dtype unbiased M=1024 shapes).
    dev = x.device()
    gx, gy = _grid_xy(dev)
    x2 = x if len(x.shape) == 2 else ttnn.reshape(x, (m, c1))
    g2 = g if len(g.shape) == 2 else ttnn.reshape(g, (m, c2))
    spec = _DW_2D_TABLE.get((m, c1, c2))
    if spec is None:
        spec = _synthesize_2d_spec(
            c1 // _TILE, m // _TILE, c2 // _TILE, gx, gy, fp32_out=True, transpose_a=True
        )

    dw = None
    if spec is not None and spec[0] == "2d" and not mixed_dt:
        pc = _make_2d_pc(spec, gx, gy)
        if pc is not None:
            dw = ttnn.matmul(
                x2,
                g2,
                transpose_a=True,
                dtype=ttnn.float32,
                program_config=pc,
                compute_kernel_config=ccfg,
            )
            SEQ_MM_STATS["dw_2d"] += 1

    if dw is None:
        return _fallback_dw(x, g, ccfg, return_db=return_db, bias_shape=bias_shape)

    if not return_db:
        return dw
    db = ttnn.sum(g2, dim=0, keepdim=True)
    if db.dtype != ttnn.float32:
        db32 = ttnn.typecast(db, ttnn.float32)
        ttnn.deallocate(db)
        db = db32
    if bias_shape is not None and tuple(int(d) for d in db.shape) != tuple(int(d) for d in bias_shape):
        db = ttnn.reshape(db, tuple(int(d) for d in bias_shape))
    return dw, db


__all__ = [
    "KERNEL_DIR",
    "SEQ_MM_ENABLED",
    "SEQ_MM_STATS",
    "STATS",
    "clear_cache",
    "eligible",
    "eligible_shape",
    "reset_stats",
    "seq_mm_dw",
    "seq_mm_dx",
    "seq_mm_fwd",
]
