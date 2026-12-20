"""RFD4's Hadamard pair write and its residual add into the float32 pair stream as one Tensix program.

`PairUpdate._write` makes the update pj[b, i, :] * pi[b, j, :] for every pair (i, j) and `_residual` adds it to z:
a broadcast multiply that writes the [n, n, pair] update in bfloat16, then `rne_add.residual_dual` reading it back
with z and writing z and its bfloat16 copy. Here the product is formed in DEST from one pi tile and one row of pj
and added to z there, so the update never touches DRAM: at 512 tokens 1.0 GB a call against 1.41 GB plus the
multiply's pass (state/rfd4/bets/pairbias.md). The program walks z in (b, jt, i, ct) order so a core holds one
run's pi tiles and reads only row 0 of each pj4 tile: z is the only tensor it streams (state/rfd4/bets/ptrans.md;
1.41 -> ~1.02 GB a call at 512 tokens, every bit the same). The product is exact in the 32-bit DEST and the sum is rounded once
to float32, so the result is closer to float64 than the two-op path, whose update is rounded to bfloat16 first;
the bfloat16 copy is that sum rounded to even, as `residual_dual` writes it.

`outer_residual` returns `(z', zb')` as new tensors or None, and None means the caller keeps its own path. A bfloat16
z (RFD4's `pair_bf16z` stream) is its own copy: the sum rounded once to even is the one output, `(z', z')`.

With `stats_eps` the program also writes the LayerNorm row statistics of zb' at that eps, the input trimul T1 reads
in place of computing them (`trimul_tail.fused_in_ln(stats=)`): the same two-pass code T1 runs
(kernels/common/ln_prologue.hpp row_stats), on otherwise idle compute (state/spd-m-rfd4-2.md, LN stat forwarding).
"""

from __future__ import annotations

import os
from pathlib import Path

import struct

import ttnn

from . import core_split
from . import ops as _ops
from .envflags import env_flag

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "outer_residual"
Z_CB, I_CB, J_CB, OUT_CB, LO_CB = 0, 1, 2, 16, 17
_GRAN_ENV = os.environ.get("TT_BIO_OR_GRAN", "")
GRAN = int(_GRAN_ENV or "4")
# Bench knob (0 in every model path): bits that skip DM work, 1 z reads, 2 pj4 row reads, 4 writes.
# 8 skips the reader's per-tile pj row copy (PJ_TILES), 16 the writer's statistics page build (stats_eps), 32 the
# arithmetic (compute copies z to the output: the program's plumbing alone), 64 walks z's pages in sequence (wrong
# tiles meet, same bytes: the cost of the (b, jt, i, ct) walk alone).
DM = 0
# Groups of GRAN tiles a core holds of z, the pj rows and the output (bench knob; 2 in every model path).
DEPTH = 2
# The writer releases a group when its writes have left the core, not when DRAM has acknowledged them (writer.cpp
# OR_WFL). Bit-identical. Default on for OR_STATS=1 calls (see `_OR_STATS_DEFAULTS`); off for OR_STATS=0.
_WFL_ENV = os.environ.get("TT_BIO_OR_WFL")
WRITE_FLUSH = env_flag("TT_BIO_OR_WFL", False)
# Opt-in fast OR_STATS path (0 = original two-pass ln_prologue::row_stats; 1 = two-pass with
# LN_FAST_MEAN + LN_FAST_VAR + LN_BLK=4; 2 = one-pass fp32 E[x^2] - E[x]^2 with relu clamp;
# 3 = same as 2 with LoFi for the x*x square on bfp8; 4 = two-pass fused mean/rstd directly into
# ST_CB with exact fp32 1/C and HiFi4 xc^2; 5 = same as 4 with LoFi xc^2; 6 = one-pass exact fp32 1/C + hi/lo TF32-split
# reduce (HiFi4 x*x); 7 = same as 6 with LoFi x*x). Out tensor is bit-identical in all modes.
# Default 4 for OR_STATS=1 calls (see `_OR_STATS_DEFAULTS`).
_STATS_FAST_ENV = os.environ.get("TT_BIO_OR_STATS_FAST", "")
STATS_FAST = int(_STATS_FAST_ENV or "0")
# Opt-in 2-tile DEST batching for the Hadamard + residual loop under OR_BF16/OR_BFP8 (bit-identical).
_DST2_ENV = os.environ.get("TT_BIO_OR_DST2")
DST2 = env_flag("TT_BIO_OR_DST2", False)
# 4-tile fused ELWMUL(acc_to_dest=1) into z in DEST under OR_BF16/OR_BFP8 (bit-identical, drops add_binary_tile).
# Default on for OR_STATS=1 calls (see `_OR_STATS_DEFAULTS`); off for OR_STATS=0.
_ACC4_ENV = os.environ.get("TT_BIO_OR_ACC4")
ACC4 = env_flag("TT_BIO_OR_ACC4", False)
# 32-byte __builtin_memcpy for OR_PJT's local L1 row copy instead of volatile uint32_t loop (bit-identical).
# Default on for OR_STATS=1 calls (see `_OR_STATS_DEFAULTS`); off for OR_STATS=0.
_FAST_PJ_ENV = os.environ.get("TT_BIO_OR_FAST_PJ")
FAST_PJ = env_flag("TT_BIO_OR_FAST_PJ", False)

# Default tuning for OR_STATS=1 calls (Wormhole `trimul_t1_stats`; rfn-outer-res, state/rfn/OUTER-RES.md):
# WH 336 b4 -0.4761 s/d (1.0332x, n=32 binder grade PASS); BH 512 OR_STATS=1 -0.2254 s/d (-23.3%, exact).
# Kept strictly off OR_STATS=0 calls (BH NORMAL_LEVERS already runs at 403.2 GB/s and regresses +0.047..0.056 s/d).
_OR_STATS_DEFAULTS = dict(gran=12, wfl=True, acc4=True, fast_pj=True, stats_fast=4)


def _resolve_params(stats_enabled: bool) -> dict:
    """Effective kernel flags for one call. Explicit `TT_BIO_OR_*` env vars always override; otherwise
    `OR_STATS=1` takes `_OR_STATS_DEFAULTS` and `OR_STATS=0` keeps the original defaults untouched."""
    if not stats_enabled:
        return {
            "gran": GRAN,
            "wfl": bool(WRITE_FLUSH),
            "dst2": bool(DST2),
            "acc4": bool(ACC4),
            "fast_pj": bool(FAST_PJ),
            "stats_fast": 0,
        }
    return {
        "gran": GRAN if _GRAN_ENV else _OR_STATS_DEFAULTS["gran"],
        "wfl": bool(WRITE_FLUSH) if (_WFL_ENV is not None and _WFL_ENV != "") else _OR_STATS_DEFAULTS["wfl"],
        "dst2": bool(DST2),
        "acc4": bool(ACC4) if (_ACC4_ENV is not None and _ACC4_ENV != "") else _OR_STATS_DEFAULTS["acc4"],
        "fast_pj": bool(FAST_PJ) if (_FAST_PJ_ENV is not None and _FAST_PJ_ENV != "") else _OR_STATS_DEFAULTS["fast_pj"],
        "stats_fast": int(STATS_FAST) if _STATS_FAST_ENV else _OR_STATS_DEFAULTS["stats_fast"],
    }
# pj as [B, n, C] tiles, read a block of 32 rows at a time and row i copied in L1 (kernels/outer_residual/reader.cpp
# OR_PJT), instead of pj4 [B, n, 1, C] and two 64 B DRAM reads a work tile. Bit-identical. False: the pj4 reads (bench
# base arm).
PJ_TILES = True
PJ_CB = 3
# OR_STATS circular buffers: the output row as T1 reads it, 1/K scaler, eps, then mean, var, rstd, x - mean, its square
# (fp32), the mean / rstd tiles to the writer and the writer's staging page.
S_CB, SC_CB, EPS_CB, MEAN_CB, VAR_CB, RSTD_CB, XC_CB, TMP_CB, ST_CB, SP_CB = 4, 5, 6, 24, 25, 26, 27, 28, 29, 30
_NUM_CBS = 64
_CACHE: dict = {}


def eligible(z, pi, pj) -> bool:
    """z [B, n, n, C] float32, bfloat16 or bfloat8_b (`pair_bfp8z`), pi [B, n, C] and pj [B, n, C] (or pj4
    [B, n, 1, C]) bfloat16, all TILE interleaved, n and C tile multiples (no padding: every tile of z has a whole pi
    tile)."""
    # A `generic_op` with no tape entry: under a tape, with an operand on it, decline so the composed
    # path (every verb of it taped) runs instead of cutting the graph. A no-op with no tape open.
    if _ops.declines_under_tape("outer_residual", z, pi, pj):
        return False
    if z.dtype not in (ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b) or pi.dtype != ttnn.bfloat16 or pj.dtype != ttnn.bfloat16:
        return False
    if any(t.layout != ttnn.TILE_LAYOUT or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
           for t in (z, pi, pj)):
        return False
    zs, ps, js = ([int(d) for d in t.shape] for t in (z, pi, pj))
    if len(zs) != 4 or len(ps) != 3:
        return False
    B, n, m, c = zs
    return n == m and n % 32 == 0 and c % 32 == 0 and ps == [B, n, c] and js in ([B, n, c], [B, n, 1, c])


def _build(z, pi, pj4, out, lo, device, stats=None, eps=None, params=None):
    p = params if params is not None else _resolve_params(stats is not None)
    gran = p["gran"]
    wfl = p["wfl"]
    dst2 = p["dst2"]
    acc4 = p["acc4"]
    fast_pj = p["fast_pj"]
    B, n, _, c = (int(d) for d in z.shape)
    b16z = z.dtype in (ttnn.bfloat16, ttnn.bfloat8_b)   # a narrow z: one rounded output, no float32 master
    b8z = z.dtype == ttnn.bfloat8_b
    kt, nt = c // 32, n // 32
    pages = B * n * nt * kt
    g = device.compute_with_storage_grid_size()
    # under stats a core owns whole row tiles (KT consecutive work items), so its statistics are local
    unit = kt if stats is not None else 1
    _, grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(g, pages // unit, 0)
    work1, work2 = work1 * unit, work2 * unit

    def cb(idx, dtype, size, tiles=DEPTH * gran):
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=size)
        return ttnn.CBDescriptor(total_size=tiles * size, core_ranges=grid, format_descriptors=[fmt])

    f32, b16, b8 = 32 * 32 * 4, 32 * 32 * 2, 32 * 32 + 64
    if b16z:
        zf, zp = (ttnn.bfloat8_b, b8) if b8z else (ttnn.bfloat16, b16)
        cbs = [cb(Z_CB, zf, zp), cb(I_CB, ttnn.bfloat16, b16, 2 * kt), cb(J_CB, ttnn.bfloat16, b16),
               cb(OUT_CB, zf, zp)]
    else:
        cbs = [cb(Z_CB, ttnn.float32, f32), cb(I_CB, ttnn.bfloat16, b16, 2 * kt), cb(J_CB, ttnn.bfloat16, b16),
               cb(OUT_CB, ttnn.float32, f32), cb(LO_CB, ttnn.bfloat16, b16)]
    pjt = len(pj4.shape) == 3
    if pjt:   # the reader's block of pj: KT tiles of 32 rows i
        cbs.append(cb(PJ_CB, ttnn.bfloat16, b16, kt))
    if stats is not None:
        sf, sp = (zf, zp) if b16z else (ttnn.bfloat16, b16)
        cbs += [cb(S_CB, sf, sp, kt), cb(SC_CB, ttnn.bfloat16, b16, 1), cb(EPS_CB, ttnn.float32, f32, 1),
                cb(MEAN_CB, ttnn.float32, f32, 1), cb(VAR_CB, ttnn.float32, f32, 1), cb(RSTD_CB, ttnn.float32, f32, 1),
                cb(XC_CB, ttnn.float32, f32, kt), cb(TMP_CB, ttnn.float32, f32, kt),
                cb(ST_CB, ttnn.float32, f32, 2 * (2 * gran // kt + 2)), cb(SP_CB, ttnn.float32, 256, 1)]
    defines = ([("OR_BF16", "1")] if b16z else []) + ([("OR_BFP8", "1")] if b8z else []) + ([("OR_DM", str(DM))] if DM else []) \
        + ([("OR_PJT", "1")] if pjt else []) + ([("OR_WFL", "1")] if wfl else []) + ([("OR_STATS", "1")] if stats is not None else []) \
        + ([("OR_DST2", "1")] if dst2 and (b16z or b8z) else []) \
        + ([("OR_ACC4", "1")] if acc4 and (b16z or b8z) else []) \
        + ([("OR_FAST_PJ", "1")] if fast_pj else [])
    sf = int(p["stats_fast"]) if stats is not None else 0
    if sf == 1:
        defines += [("OR_STATS_FAST", "1"), ("LN_FAST_MEAN", "1"), ("LN_FAST_VAR", "1"), ("LN_BLK", "4")]
    elif sf in (2, 3, 4, 5, 6, 7):
        defines += [("OR_STATS_FAST", str(sf))]
    st_args = []
    eps_bits = 0
    inv_c_bits = 0
    if stats is not None:
        if sf in (4, 5, 6, 7) and kt >= 2 and kt % 2 == 0:
            inv = 0x3F80   # exact 1.0f in bf16; compute scales by exact fp32 1/C
        else:
            inv = struct.unpack("<I", struct.pack("<f", 1.0 / c))[0] >> 16   # as trimul_tail.fused_in_ln's scaler
        eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
        inv_c_bits = struct.unpack("<I", struct.pack("<f", 1.0 / c))[0]
        st_args = [(inv << 16) | inv, eps_bits]
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    first = 0
    for group, per in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    rd[cx][cy] = cp[cx][cy] = wr[cx][cy] = [first, per]
                    first += per
    assert first == pages, (first, pages)
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    path = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=[kt, nt, n, gran] + acc(z) + acc(pi) + acc(pj4) + st_args,
                                   runtime_args=rd, common_runtime_args=[0] * 3, defines=defines,
                                   config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=[gran, kt, nt, n] + acc(out) + ([] if b16z else acc(lo))
                                   + (acc(stats) if stats is not None else []),
                                   runtime_args=wr, common_runtime_args=[0] * 3, defines=defines,
                                   config=ttnn.WriterConfigDescriptor())
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
    if not b16z:    # a bf16 or bfp8 z goes through srcA exactly
        modes[Z_CB] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=path,
                                    core_ranges=grid, compile_time_args=[gran, n * kt, kt, eps_bits, inv_c_bits],
                                    runtime_args=cp, defines=defines, config=cfg)
    return [reader, writer, compute], cbs


def outer_residual(z, pi, pj, stats_eps=None):
    """`(z + pj4 * pi4, the same rounded to even in bfloat16)` for the float32 pair stream z [B, n, n, C], pi [B, n, C]
    and pj [B, n, C] or pj4 [B, n, 1, C] (pi4 = pi as [B, 1, n, C], pj4 = pj as [B, n, 1, C]), or None when `eligible`
    declines. For a bfloat16 or bfloat8_b z, `(out, out)` with out the sum packed in z's format. Nothing is freed.
    With `stats_eps`, a third output: the LayerNorm row statistics of the second at that eps, ROW_MAJOR float32
    [B, n, n/32, 64] (per 32-row tile 32 means, then 32 rsqrt(var + eps)), as `trimul_tail.fused_in_ln(stats=)`."""
    if not eligible(z, pi, pj):
        return None
    pj4 = pj
    if len(pj.shape) == 3 and not PJ_TILES:
        b, n, c = (int(d) for d in pj.shape)
        pj4 = ttnn.reshape(pj, (b, n, 1, c))
    device = z.device()
    alloc = lambda dt: ttnn.allocate_tensor_on_device(z.shape, dt, ttnn.TILE_LAYOUT, device,  # noqa: E731
                                                      ttnn.DRAM_MEMORY_CONFIG)
    out = alloc(z.dtype)
    lo = out if z.dtype != ttnn.float32 else alloc(ttnn.bfloat16)
    stats = None
    if stats_eps is not None:
        B, n = int(z.shape[0]), int(z.shape[1])
        stats = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n // 32, 64]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT,
                                               device, ttnn.DRAM_MEMORY_CONFIG)
    params = _resolve_params(stats is not None)
    key = (device.id(), tuple(int(d) for d in z.shape), str(z.dtype), params["gran"], DM, DEPTH, params["wfl"],
           params["stats_fast"], params["dst2"], params["acc4"], params["fast_pj"], len(pj4.shape), stats_eps)
    if key not in _CACHE:
        _CACHE[key] = _build(z, pi, pj4, out, lo, device, stats, stats_eps, params=params)
    kernels, cbs = _CACHE[key]
    kernels[0].common_runtime_args = [z.buffer_address(), pi.buffer_address(), pj4.buffer_address()]
    kernels[1].common_runtime_args = [out.buffer_address(), lo.buffer_address(),
                                      stats.buffer_address() if stats is not None else 0]
    ttnn.generic_op([z, pi, pj4] + ([out] if lo is out else [out, lo]) + ([stats] if stats is not None else []),
                    ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return (out, lo) if stats is None else (out, lo, stats)
