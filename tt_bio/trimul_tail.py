"""F1: the trimul output tail's two projections and its gate as one `generic_op`.

    production   p_out = x_norm @ Wp ; g_out = x_norm_in @ Wg
                 multiply_(p_out, g_out, SIGMOID on b)              4P read, 3P write
    F1           one kernel over both (activation, weight) pairs    2P read, 1P write

At 512 aa `P` is 134.22 MB, so this deletes 268.4 MB of DRAM reads and 268.4 MB of writes per
trimul call. The kernels are generated from the wheel's own `minimal_matmul` sources by
`kernels/trimul_tail/patch_trimul_tail.py`, which also carries the rounding argument; the
descriptor is `mm_generic`'s transcription with three circular buffers and one runtime address
added per data-movement kernel.

Scoped to the class the fold actually issues at 512 aa: bf16 in and out, interleaved DRAM, both
activations and both weights the same shape/dtype/layout, one K block whose (kt, nt) key is in
`F1_BLOCK_KEYS`, no bias, no ternary. Outside that `fused_tail` returns None and the caller keeps
today's three ops.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import ttnn

from . import dest_guard
from . import mm_generic as MG
from .envflags import env_flag
from . import rne_add as _rne_add

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "trimul_tail"

TILE = 32
PASSES = 2

# How the product reaches bf16 before it is packed. MEASURED at N=128 against
# multiply_(p, g, SIGMOID) (perf/trimul_f1/f1_round_diag.py, qb1 card 3, ttnn 0.67.4):
#     0  leave it to the packer         38004/4194304 elements miss (0.906%)
#     1  float_to_fp16b + reinterpret   38004/4194304, byte-identical to 0 -- a silent NO-OP
#     2  the same rounding in integers  0/4194304, torch.equal
# 1 does nothing because under fp32 DST the SFPSTOCHRND result does not land where
# reinterpret<vFloat> reads it; it only works in the 16-bit DST the LLK's own sigmoid runs in.
# SKIP_SIGMOID drops the gate so the multiply can be scored alone. Diagnostic only.
ROUND = 2
SKIP_SIGMOID = 0
# TRIMUL_TAIL_ABL, the kernels' stage ablation (see the patch script's HEADER). Diagnostic only.
ABL = 0

# The epilogue (`TRIMUL_TAIL_EPI` in compute.cpp). 0 is the bit-exact production order above. 1
# packs each GEMM pass straight out of DST into bf16 (sigmoid applied in DST on the gate pass) and
# gates with the FPU multiply, so no fp32 accumulator copy, no gate copy, no SFPU multiply and no
# integer rounding: a numerics change at the bf16-ULP level (sigmoid of the unrounded g, the
# packer's tie rule). spd-trimul A/B, `perf/spd_trimul/bench.py` arm `epi1`. 2 is 1 plus the
# residual add, for a caller that passes `resid` (the pair tensor the update is added to): the
# product is added to z in DST and written back into z, and the caller's `add_` is skipped. Without
# `resid` a call runs as 1.
EPI = int(os.environ.get("TT_BIO_TRIMUL_TAIL_EPI", "0"))


def set_epi(v: int) -> int:
    """A/B switch for the paired harness. Returns the previous value."""
    global EPI
    prev, EPI = EPI, int(v)
    return prev


_TT_MOD = None
_OPS_MOD = None
_TQ_MOD = None
_ALLOC_REFUSAL = None


def _tt():
    global _TT_MOD
    if _TT_MOD is None:
        from . import tenstorrent as _m
        _TT_MOD = _m
    return _TT_MOD


def _ops():
    global _OPS_MOD
    if _OPS_MOD is None:
        from . import ops as _m
        _OPS_MOD = _m
    return _OPS_MOD


def _tq():
    global _TQ_MOD
    if _TQ_MOD is None:
        from . import triatt_qkv as _m
        _TQ_MOD = _m
    return _TQ_MOD


def _is_alloc_refusal(exc):
    global _ALLOC_REFUSAL
    if _ALLOC_REFUSAL is None:
        from .size_limits import is_alloc_refusal as _f
        _ALLOC_REFUSAL = _f
    return _ALLOC_REFUSAL(exc)


def _epi() -> int:
    """EPI, or 2 under Protenix's `trimul_tail` precision lever."""
    return EPI or (2 if _tt().lever("trimul_tail") else 0)

# The swept block config each pass runs, resolved per call from the weight's (kt, nt) key through
# the same `tenstorrent._MM_BLOCK` table production's own projections read, so a served call folds
# the identical single K block in the identical order the ops it replaces would.
#
# The key set is an allow-list, not the whole table, and (8, 8) is the only entry that is SAFE.
# MEASURED on qb2 card 2, 2026-08-15: at (12, 12) -- `_MM_BLOCK`'s opendde c_z = 384 entry,
# (8, 12, 1, 2, 1) -- this descriptor builds and runs, returns wrong numbers at N = 32 and 64
# (max_abs_diff 3.19 and 4.75 against the ops it replaces, on an O(1) distribution) and then
# HANGS THE DEVICE at N = 128: `generic_op` enqueues, and the sync never returns. The kernels are
# a transcription of `minimal_matmul` swept only at (4, 8, 1, 4, 1); `out_block` doubles to 8
# tiles and `subblock_h` halves to 2 at the wider key, and the circular buffers do not follow.
#
# So this is an allow-list and not `_mm_block_for`, for two independent reasons. `_MM_BLOCK` also
# holds (4, 4) and (2, 2), so a general lookup would switch F1 ON for boltz2 and openfold3, which
# decline 100 % of their calls today -- a four-model default flip inside a one-model change. And
# it would hand those models a block this kernel does not correctly implement. Widening the set
# is a kernel fix first, then a five-model release gate, and never a one-line table swap.
#
# A trimul tail's weights are square ([c_z, c_z]), so the key is always (kt, kt).
F1_BLOCK_KEYS = {(8, 8)}

# P7 step 3: (4, 4) is boltz2's and openfold3's key at c_z = 128, and it is the reason F1 ships on
# by default while declining 100 % of both models' calls. `_MM_BLOCK` maps it to (4, 4, 1, 4, 1)
# against (8, 8)'s (4, 8, 1, 4, 1): same M_block, same subblock_h, same subblock_w, only K_block
# halving, and kt = 4 still means exactly one K block, which is this kernel's stated precondition.
# Neither of the two things that broke (12, 12) -- out_block doubling, subblock_h halving -- moves
# here, so the entry itself is most likely correct.
#
# It is still a loss, and now a measured one. `fused_tail` allocates its output in
# DRAM_MEMORY_CONFIG, while the incumbent tail at c_z = 128 is `_pair_proj_linear(l1_out=True)` and
# keeps both projections and their product in L1, so F1 at this key turns an L1-resident product
# into a DRAM round trip: +2.000 Z per trimul for -2 ops, +2.019 ms/trimul, 1.066 s on a 512 aa
# Boltz-2 fold. The general statement is the useful one: F1 deletes bytes wherever its incumbent is
# DRAM-resident and ADDS them wherever the incumbent is L1-resident, and nothing in its eligibility
# check looks at where the ops it replaces put their output.
# perf/b2x_trimul/fold_ab_512_qb2c2.json, state/b2x-trimul-fusion-unlock.md.
#
# OFF by default, and it stays off, on both counts: it is slower here, and turning it on would be a
# two-model flip (boltz2 AND openfold3 share the key) needing openfold3's own parity leg.
def set_f1_cz128(on: bool) -> bool:
    """A/B switch for the paired harness. Returns the previous state."""
    global F1_BLOCK_KEYS
    prev = (4, 4) in F1_BLOCK_KEYS
    F1_BLOCK_KEYS = {(8, 8), (4, 4)} if on else {(8, 8)}
    _block_for.cache_clear()
    return prev


if env_flag("TT_BIO_TRIMUL_TAIL_F1_CZ128", False):
    F1_BLOCK_KEYS = {(8, 8), (4, 4)}


def _tiles(n):
    return (int(n) + TILE - 1) // TILE


@lru_cache(maxsize=None)
def _block_for(kt, nt):
    TT = _tt()    # late: `tenstorrent` imports this module at its own import
    return TT._MM_BLOCK[(kt, nt)] if (kt, nt) in F1_BLOCK_KEYS else None


# A/B only (spd-trimul): the tail's own (M, K, N, subblock_h, subblock_w) in place of `_MM_BLOCK`'s
# for an allow-listed key. K must stay the whole contraction (one K block), so the order of the sum
# and the numerics do not move; only how output tiles map to cores and how often a core reads each
# activation tile. None is production's entry.
BLOCK = None


def set_block(b):
    """A/B switch for the paired harness. Returns the previous value."""
    global BLOCK
    prev, BLOCK = BLOCK, (tuple(b) if b else None)
    return prev


def _block(w):
    """F1's block config for this weight, or None when its (kt, nt) key is not allow-listed."""
    b = _block_for(_tiles(w.shape[-2]), _tiles(w.shape[-1]))
    return b if b is None or BLOCK is None else BLOCK

STATS = [0, 0]          # served, declined
OUT_L1_STATS = [0, 0]   # products packed straight into L1, products that went to DRAM
REJECTS: dict = {}      # (reason, shape) -> count, so a decline is diagnosable from the fold JSON


def _reject(why, shape=""):
    STATS[1] += 1
    REJECTS[(why, shape)] = REJECTS.get((why, shape), 0) + 1
    return None


def eligible(xa, xb, wa, wb):
    """None when F1's descriptor covers this call, else the reason it does not.

    Every clause is a real assumption of the fork, so a decline names which one.
    """
    # Membership widened, the pair tests below untouched: this clause used to be "bf16 must
    # appear somewhere", and a fast dtype appearing somewhere is a strict superset of it.
    if not (MG.FAST_DTYPES & {xa.dtype, xb.dtype, wa.dtype, wb.dtype}):
        return "dtype"
    if xa.dtype != xb.dtype or wa.dtype != wb.dtype:
        return "dtype_pair"
    if tuple(xa.padded_shape) != tuple(xb.padded_shape):
        return "act_shape_pair"
    if len(wa.shape) != 2 or tuple(wa.shape) != tuple(wb.shape):
        return "weight_shape_pair"
    if str(xa.memory_config()) != str(xb.memory_config()):
        return "act_memcfg_pair"
    if str(wa.memory_config()) != str(wb.memory_config()):
        return "weight_memcfg_pair"
    kt = _tiles(wa.shape[-2])
    nt = _tiles(wa.shape[-1])
    block = _block(wa)
    if block is None:
        # One K block is the fusion's whole simplification, and the block has to be the one
        # production folds with or the fusion is a numerics change rather than a rewrite. At 512 aa
        # this declines the narrow-hidden trimuls (c_hidden 64, kt = 2), which production does not
        # put through `minimal_matmul` either: `_MM_BLOCK` has no entry for a 2-tile output.
        return f"k_tiles={kt}"
    M, K, N, _, _ = block
    if nt % N:
        return f"n_tiles={nt}"
    mt = 1
    for d in [int(d) for d in xa.padded_shape][:-1]:
        mt *= d
    mt = (mt + TILE - 1) // TILE
    if mt % M:
        return f"m_tiles={mt}"
    if mt <= nt:
        return "m_le_n"               # `transpose`, the only core-grid orientation this is run on
    return None


def _cb(idx, core_grid, tiles):
    fmt = ttnn.CBFormatDescriptor(
        buffer_index=idx, data_format=ttnn.bfloat16, page_size=MG.tile_bytes(ttnn.bfloat16))
    return ttnn.CBDescriptor(
        total_size=tiles * MG.tile_bytes(ttnn.bfloat16), core_ranges=core_grid,
        format_descriptors=[fmt])


def _build(device, xa, xb, wa, wb, outs, grid, ckc, block, epi, shared):
    defs = {"TRIMUL_TAIL_PASSES": PASSES, "TRIMUL_TAIL_ROUND": ROUND,
            "TRIMUL_TAIL_SKIP_SIGMOID": SKIP_SIGMOID, "TRIMUL_TAIL_EPI": epi,
            "TRIMUL_TAIL_SHARED_IN0": int(shared), "TRIMUL_TAIL_ABL": ABL}
    # EPI >= 1 applies the sigmoid to the DST a GEMM pass packs from, which is the finished sum
    # only when the contraction is one K block.
    assert epi == 0 or block[1] == _tiles(wa.shape[-2]), (epi, block, tuple(wa.shape))
    entry = MG.build(device, xa, wa, list(outs), (block, grid), ckc,
                     defines=defs, kernel_dir=KERNEL_DIR)

    gx, gy = grid
    core_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    out_block = block[0] * block[2]
    # c_4 / c_5: the two bf16 GEMM results, double buffered. c_6: the rounded gate, one tile live.
    entry["cbs"] += [_cb(4, core_grid, out_block * 2),
                     _cb(5, core_grid, out_block * 2),
                     _cb(6, core_grid, 2)]
    if epi == 2:
        # c_7: the residual block, read by the non-writer DM kernel, double buffered.
        entry["cbs"].append(_cb(7, core_grid, out_block * 2))

    # The compute kernel is the fork's, not the wheel's, and it needs the pass count too.
    compute = entry["kernels"][4]
    compute.kernel_source = str(KERNEL_DIR / "compute.cpp")
    compute.defines = [(k, str(v)) for k, v in defs.items()]

    _bind_b(entry, xb.buffer_address(), wb.buffer_address())
    _repack(entry)
    return entry


def _bind_b(entry, xb_addr, wb_addr):
    """Pass 1's two addresses ride in the unused `in2_addr` runtime slot, index 1 in both kernels."""
    for name in ("in0_sender", "in0_recv"):
        for _, a in entry["rt"][name]:
            a[1] = xb_addr
    for name in ("in1_sender", "in1_recv"):
        for _, a in entry["rt"][name]:
            a[1] = wb_addr
    entry["b_addrs"] = (xb_addr, wb_addr)


def _repack(entry):
    for k, name in zip(entry["kernels"][:4],
                       ("in0_sender", "in0_recv", "in1_sender", "in1_recv")):
        k.runtime_args = entry["rt"][name]
    entry["pd"] = ttnn.ProgramDescriptor(
        kernels=entry["kernels"], semaphores=entry["semaphores"], cbs=entry["cbs"])


# The weights-resident program (`kernels/trimul_tail_res`): every core keeps both [K, N] weights
# in L1 and streams only its own activation rows, so no core forwards anything to another. The
# stage ablation found the 2D program's in0 multicast chain and CB handshakes binding (~2.8 ms of
# a 3.4 ms GEMM pass at 736 with every stage's work removed). Same epilogue as EPI 1 / 2, op for
# op, so the output is the same bits (torch.equal at 128 and 736, EPI 1 and 2, shared and unshared
# in0). At 736 on WH it takes the EPI 2 tail from 8.66 to 6.72 ms; what is left is the bf16 SFPU
# sigmoid (~2.0 ms) and the GEMM math (~1.8 ms) serialized on the math thread, over a 3.7 ms data
# floor (perf/spd_trimul/tail_res.py --abl). bf16, one K block, DRAM output, no split.
RES = env_flag("TT_BIO_TRIMUL_TAIL_RES", True)
# The gated in-projection's pair mask folded into the resident epilogue (`mask_ok`).
MASK_FOLD = env_flag("TT_BIO_TRIMUL_MASK_FOLD", True)
MASK_STATS = [0]     # calls that folded the mask


if env_flag("TT_BIO_TRIMUL_STATS", False):
    # One stderr line at exit: which trimul routes a whole run took (fold-level proof a lever fired).
    import atexit, json, sys

    def _print_stats():
        _T = _tt()
        print("TRIMUL_STATS " + json.dumps({
            "tail": STATS, "res": RES_STATS, "mask_fold": MASK_STATS, "resid": RESID_STATS, "t1": T1_STATS, "t1_why": T1_WHY, "t2": T2_STATS,
            "rejects": {f"{k[0]}:{k[1]}": v for k, v in REJECTS.items()},
            "routes": {f"{k[0]}/{k[1]}": v for k, v in _T.TRIMUL_MM_TRANSPOSE_STATS.items()}}),
            file=sys.stderr, flush=True)
    atexit.register(_print_stats)


def set_mask_fold(on: bool) -> bool:
    """A/B switch for the paired harness. Returns the previous state."""
    global MASK_FOLD
    prev, MASK_FOLD = MASK_FOLD, bool(on)
    return prev
# The gates' sigmoid as a degree-8 polynomial in gin_moved and the resident tail
# (kernels/trimul_gin_moved/sigmoid_poly.hpp), max |error| 3e-4 against exp + reciprocal's bf16 rounding.
# Resident tail at 736 on WH (1000 MHz): 6.53 -> 5.51 ms, rel_rms to float64 0.00307 -> 0.00304.
# triatt_tail ships the same polynomial (TT_BIO_TRIATT_TAIL_SIGPOLY).
SIGPOLY = env_flag("TT_BIO_TRIMUL_SIGPOLY", True)
SIGPOLY_OV = None                 # optional override (1=poly8, 2=poly6, 3=BH SFPLUTFP32 LUT2)


def _sigpoly(allow_lut2=False, allow_lut2z=False, t2=False, resid=None, retile=True):
    """The kernels' SIGPOLY arg: 0 metal's sigmoid, 1 degree-8 poly, 2 degree-6 poly,
    3 BH/WH LUT2 (T1/T2 only; WH opt-in on T2PK via t2_sig_lut2, bfp8 z and retile only),
    4 BH zero-leakage LUT2 s=0.60 (T1 only)."""
    if SIGPOLY_OV is not None:
        v = int(SIGPOLY_OV)
        if v == 4:
            return 4 if allow_lut2z else 1
        return v if (allow_lut2 or v != 3) else 1
    if not SIGPOLY:
        return 0
    if allow_lut2 or allow_lut2z:
        is_wormhole = _tt().is_wormhole
        if not is_wormhole():
            if allow_lut2z and (_lever("trimul_t1_lut2z") or _lever("trimul_t1_lut2z_c4") or _lever("trimul_t1_v3")):
                return 4
            if allow_lut2 and _lever("trimul_sig_lut2"):
                return 3
        elif t2 and allow_lut2 and retile and (
            _lever("t2_sig_lut2") if resid is None else _t2_wh_z8_lever("t2_sig_lut2", resid)
        ):
            return 3
    return 2 if _lever("trimul_sig6") else 1
# Round DST to bf16 nearest-even in those two kernels: bit 0 before the output pack, bit 1 before the p/g
# packs, bit 2 (resident tail, EPI 2) the product before the residual add, whose move into srcA truncates.
# Bits 0 and 1 measured null on the outputs (gm8): the packs round already. Bit 2 brings EPI 2 to one rounding
# (tests/test_trimul_tail_epi.py's bound holds, rel_rms 0.00240 -> 0.00224) for +5 % tail time (gm9/gm10), so it
# stays off: the fold grades pass without it.
RNE = int(os.environ.get("TT_BIO_TRIMUL_RNE", "0"))
# T2's residual z + update as one exact float32 SFPU add and one round to nearest-even (compute_ln.cpp T2_RNE), where
# the FPU add truncates the update into srcA and breaks the sum's ties away from zero. Follows the pair-residual switch
# (rne_add.PAIR); bfloat16 z, plain form only. The GATE form (`trimul_t2g`) serves only where it reproduces F1's
# residual fold bit for bit (tenstorrent `_t2g_exact`), and F1 keeps the FPU add, as do FOLD and EXTRA.
RES_RNE = _rne_add.PAIR
RES_ABL = 0          # the resident compute's stage ablation (see its compute.cpp). Diagnostic only.
RES_STATS = [0, 0]   # served by the resident program, declined to the 2D one


def set_res(on: bool) -> bool:
    """A/B switch for the paired harness. Returns the previous state."""
    global RES
    prev, RES = RES, bool(on)
    return prev


def _res_ok(xa, wa, epi, split, mem):
    return (RES and epi >= 1 and split in (1, 2) and mem == ttnn.DRAM_MEMORY_CONFIG
            and xa.dtype == ttnn.bfloat16 and wa.dtype == ttnn.bfloat16
            and xa.memory_config() == ttnn.DRAM_MEMORY_CONFIG
            and wa.memory_config() == ttnn.DRAM_MEMORY_CONFIG)


def mask_ok(mask, xa, wa):
    """Whether `fused_tail(..., split=2, mask=mask)` can fold the pair mask into the resident
    epilogue: a bf16 tiled DRAM [B, S, S] mask, S a whole number of tiles, and the activation
    [B, S, S, K] so its flattened rows are the mask's (b, x, y)."""
    if not (RES and MASK_FOLD) or mask is None or len(mask.shape) != 3:
        return False
    B, S, S2 = (int(d) for d in mask.shape)
    return (S == S2 and S % TILE == 0 and tuple(int(d) for d in mask.padded_shape) == (B, S, S)
            and mask.dtype == ttnn.bfloat16 and mask.layout == ttnn.TILE_LAYOUT
            and mask.memory_config() == ttnn.DRAM_MEMORY_CONFIG
            and [int(d) for d in xa.shape][:-1] in ([B, S, S], [1, B, S, S])
            and _tiles(wa.shape[-1]) % 8 == 0)


def _build_res(xa, xb, wa, wb, outs, grid, ckc, block, epi, shared, mask=None):
    Mb = block[0]
    sbw = block[4]
    kt, nt = _tiles(wa.shape[-2]), _tiles(wa.shape[-1])
    mt = 1
    for d in [int(d) for d in xa.padded_shape][:-1]:
        mt *= d
    mt //= TILE
    nb = mt // Mb
    gx, gy = grid
    ncores = gx * gy
    core_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    b0 = 0
    for c in range(ncores):
        n = nb // ncores + (c < nb % ncores)
        x, y = c % gx, c // gx
        rd[x][y] = [b0 * Mb, n]
        wr[x][y] = [b0 * Mb, n]
        cp[x][y] = [n]
        b0 += n
    assert b0 == nb, (b0, nb)
    resid = int(epi == 2)
    S_t = int(mask.shape[-1]) // TILE if mask is not None else 0
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    d = KERNEL_DIR.parent / "trimul_tail_res"
    reader = ttnn.KernelDescriptor(
        kernel_source=str(d / "reader.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[kt, nt, Mb, int(shared), resid] + acc(xa) + acc(wa) + acc(xb)
        + acc(wb) + acc(outs[0]) + [int(mask is not None), S_t] + acc(mask if mask is not None else xa),
        runtime_args=rd, common_runtime_args=[0] * 6, config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(d / "writer.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[nt, Mb, len(outs), 0] + acc(outs[0]) + acc(outs[-1]),
        runtime_args=wr, common_runtime_args=[0, 0], config=ttnn.WriterConfigDescriptor())
    fid, approx, fp32, full = ckc
    compute = ttnn.KernelDescriptor(
        kernel_source=str(d / "compute.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[kt, nt, Mb, sbw, int(shared), resid, RES_ABL, int(mask is not None),
                           _sigpoly(), RNE],
        runtime_args=cp,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, math_approx_mode=approx, fp32_dest_acc_en=fp32,
            dst_full_sync_en=full))
    blk = Mb * nt
    cbs = [_cb(0, core_grid, 2 * Mb * kt), _cb(1, core_grid, 2 * kt * nt),
           _cb(2, core_grid, 2 * blk), _cb(4, core_grid, blk), _cb(5, core_grid, blk)]
    if resid:
        cbs.append(_cb(7, core_grid, 2 * blk))
    if mask is not None:
        cbs += [_cb(3, core_grid, 1), _cb(6, core_grid, 2 * Mb)]
    return {"kernels": [reader, writer, compute], "cbs": cbs}


def _run_res(entry, xa, xb, wa, wb, outs, mask=None):
    reader, writer, _ = entry["kernels"]
    reader.common_runtime_args = [xa.buffer_address(), wa.buffer_address(), xb.buffer_address(),
                                  wb.buffer_address(), outs[0].buffer_address(),
                                  (mask if mask is not None else xa).buffer_address()]
    writer.common_runtime_args = [outs[0].buffer_address(), outs[-1].buffer_address()]
    pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=[], cbs=entry["cbs"])
    ttnn.generic_op([xa, wa, xb, wb, *outs] + ([mask] if mask is not None else []), pd)


_CACHE: dict = {}


RESID_STATS = [0, 0]    # residual folded into the tail, offered but not taken


def _resid_ok(resid, xa, wa, mem):
    """Whether `resid` can be the tail's in-place destination: the output's exact shape, bf16,
    tiled, interleaved DRAM, and the product not headed for L1."""
    return (resid is not None and mem == ttnn.DRAM_MEMORY_CONFIG
            and resid.dtype == ttnn.bfloat16 and resid.layout == ttnn.TILE_LAYOUT
            and resid.memory_config() == ttnn.DRAM_MEMORY_CONFIG
            and [int(d) for d in resid.shape] == [int(d) for d in xa.shape][:-1] + [int(wa.shape[-1])]
            and tuple(resid.padded_shape) == tuple(xa.padded_shape)[:-1] + (int(wa.padded_shape[-1]),))


def f1_folds_resid(xa, xb, wa, wb, resid, ckc_args, mem):
    """Whether `fused_tail(xa, xb, wa, wb, ckc_args, ..., out_memory_config=mem, resid=resid)` serves the
    call with the residual folded in (EPI 2, product in DRAM). T2's GATE form computes exactly those bits
    (`perf/spd_trifuse/t2probe.py`: `torch.equal` at 512 and 1024 under ESMFold2's sets), and different ones
    where F1 lands its product in L1 and adds it separately, so `trimul_t2g` takes only these calls."""
    ops = _ops()
    return (not ops.taping() and not dest_guard.exposed_args(ckc_args) and eligible(xa, xb, wa, wb) is None
            and _epi() == 2 and _resid_ok(resid, xa, wa, mem or ttnn.DRAM_MEMORY_CONFIG))


def _alloc_out(shape, device, mem):
    """The product's buffer and where it landed: `mem`, or DRAM if the allocator refuses L1."""
    try:
        out = ttnn.allocate_tensor_on_device(
            shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mem)
    except Exception:                                                      # noqa: BLE001
        if mem == ttnn.DRAM_MEMORY_CONFIG:
            raise
        mem = ttnn.DRAM_MEMORY_CONFIG
        OUT_L1_STATS[1] += 1
        out = ttnn.allocate_tensor_on_device(
            shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mem)
    else:
        OUT_L1_STATS[0 if mem != ttnn.DRAM_MEMORY_CONFIG else 1] += 1
    return out, mem


def fused_tail(xa, xb, wa, wb, ckc, grid, out_memory_config=None, resid=None, split=1, mask=None):
    """`p * sigmoid(g)` for `p = xa @ wa`, `g = xb @ wb`, in one kernel. None if out of scope.

    `xa is xb` (the trimul in-projection: p and g of one activation) reads each activation block
    once for both passes. `split` > 1 writes the product as that many equal column chunks, separate
    tensors, and returns them as a list (no residual then). With `split=2` and `mask` (only where
    `mask_ok`) the first chunk comes out multiplied by the pair mask; None if the resident program
    does not serve the call, so a mask is never silently dropped.

    With `resid` and EPI == 2 it computes `resid + p * sigmoid(g)` into `resid` itself and returns
    `resid` (the caller's in-place add is then already done: `_add_input` sees `u is x`). Any
    other case ignores `resid` and returns the bare product.

    `out_memory_config` is where the product lands. It is a real perf decision and not a
    detail: the three ops this replaces put their product wherever `_trimul_out_proj` put
    `p_out`, which at c_z = 128 is L1. Allocating in DRAM there turns an L1-resident product
    into a round trip and F1 ADDS bytes instead of deleting them (measured +2.019 ms/trimul,
    state/b2x-trimul-fusion-unlock.md). The writer reads its buffer type out of
    `TensorAccessorArgs`, so an L1 destination needs no kernel change -- only its own cache
    entry, which is why the memory config is part of the key. Falls back to DRAM if the
    allocator refuses, which is the only test that knows what the block is already holding.
    """
    ops = _ops()
    if ops.taping():
        return None   # no backward for `generic_op`; the three composed ops run instead
    if dest_guard.exposed_args(ckc):
        return None   # the kernel keeps all of K in dest; see dest_guard

    why = eligible(xa, xb, wa, wb)
    if why is not None:
        return _reject(why, "x".join(str(int(d)) for d in xa.padded_shape)
                       + "@" + "x".join(str(int(d)) for d in wa.shape))
    device = xa.device()
    spec = lambda t: (str(t.padded_shape), t.dtype, t.memory_config())
    mem = out_memory_config or ttnn.DRAM_MEMORY_CONFIG
    nt = _tiles(wa.shape[-1])
    if split > 1 and (nt % split or (nt // split) % _block(wa)[2]):
        return _reject(f"split={split}", f"n_tiles={nt}")
    shared = xa.buffer_address() == xb.buffer_address()
    want = _epi()
    epi = min(want, 1)
    if want == 2 and resid is not None and split == 1:
        if _resid_ok(resid, xa, wa, mem):
            epi = 2
            RESID_STATS[0] += 1
        else:
            RESID_STATS[1] += 1
    shape = ttnn.Shape([int(d) for d in xa.shape][:-1] + [int(wa.shape[-1]) // split])
    if epi == 2:
        outs = [resid]
    else:
        outs = []
        for _ in range(split):
            out, mem = _alloc_out(shape, device, mem)
            outs.append(out)
    key = (spec(xa), spec(wa), tuple(grid), tuple(str(c) for c in ckc), ROUND, SKIP_SIGMOID,
           ABL, epi, str(mem), _block(wa), shared, split)
    if mask is not None and not (split == 2 and mask_ok(mask, xa, wa)
                                 and _res_ok(xa, wa, epi, split, mem) and not ABL):
        for o in outs:
            ttnn.deallocate(o)
        return _reject("mask", "x".join(str(int(d)) for d in mask.padded_shape))
    if _res_ok(xa, wa, epi, split, mem) and not ABL:
        key = ("res", RES_ABL, _sigpoly(), RNE, None if mask is None else str(mask.padded_shape)) + key
        entry = _CACHE.get(key)
        if entry is None:
            entry = _CACHE[key] = _build_res(xa, xb, wa, wb, outs, grid, ckc, _block(wa), epi,
                                             shared, mask)
        _run_res(entry, xa, xb, wa, wb, outs, mask)
        MASK_STATS[0] += mask is not None
        STATS[0] += 1
        RES_STATS[0] += 1
        return outs if split > 1 else outs[0]
    if RES:
        RES_STATS[1] += 1

    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(device, xa, xb, wa, wb, outs, grid, ckc, _block(wa), epi,
                                     shared)
    else:
        # `MG.rebind` repacks the descriptor itself, so only bind B separately when it does not run.
        addrs = (xa.buffer_address(), wa.buffer_address(), tuple(o.buffer_address() for o in outs))
        b = (xb.buffer_address(), wb.buffer_address())
        stale_b = b != entry["b_addrs"]
        if stale_b:
            _bind_b(entry, *b)
        if addrs != entry["addrs"]:
            MG.rebind(entry, *addrs)
        elif stale_b:
            _repack(entry)

    ttnn.generic_op([xa, wa, xb, wb, *outs], entry["pd"])
    STATS[0] += 1
    return outs if split > 1 else outs[0]


# The gated in-projection with its channel move fused in (`kernels/trimul_gin_moved`). The
# resident program above writes a and b as [B, S, S, C] and two plain moves then bring C to the
# batch axis (2.0 ms each at 736 on WH, gather-transaction bound). Here the projection is computed
# transposed, W^T @ X^T per row tile, so each product tile is [channel x y] and the writer gathers
# the moved [B, C, S, S] tiles straight out of L1: the moves' DRAM round trip is gone and their
# gather runs on the writer, which has slack under the resident kernel's compute bound.
# Default on wherever trimul_gin runs: at 736 on WH (HiFi3, 1000 MHz) it is 7.33 ms against the 10.43 ms
# of the resident split plus its two moves, rel_rms to float64 unchanged (perf/spd_trimul/gin_move.py,
# BOARD 2026-10-09 04:55Z). TT_BIO_TRIMUL_GIN_MOVE=0 takes the split route back.
GIN_MOVE = env_flag("TT_BIO_TRIMUL_GIN_MOVE", True)
GIN_MOVE_STATS = [0, 0]   # served, declined
GIN_MOVE_ABL = 0          # the three kernels' stage ablation bits (see each .cpp). Diagnostic only.
GIN_MOVE_NB = int(os.environ.get("TT_BIO_TRIMUL_GIN_MOVE_NB", "2"))   # writer tiles per read barrier


def _gin_fuse(masked):
    """Whether gin_moved runs its fused gate (lever trimul_gin_fuse): p and g side by side in DST, multiplied
    there, no p/g buffers in L1. Unmasked calls on the polynomial sigmoid only."""
    return not masked and _sigpoly() != 0 and _lever("trimul_gin_fuse")


def _gin_out_tiles(kt, ct2, masked):
    """The output buffer: two channel tiles' worth (compute runs one ahead of the writer's gather), or one when
    the fused gate gets the call into a single launch only that way (ESMFold2's c_z 256 on Wormhole)."""
    if not _gin_fuse(masked):
        return 64
    _l1_bank_bytes = _tt()._l1_bank_bytes
    full = (2 * ct2 * kt + 32 * kt + 64 + 2 * GIN_MOVE_NB) * MG.tile_bytes(ttnn.bfloat16)
    return 64 if full <= 0.85 * _l1_bank_bytes() else 32


def _gin_move_tiles(kt, ct2, mask):
    if _gin_fuse(mask):
        return 2 * ct2 * kt + 32 * kt + _gin_out_tiles(kt, ct2, False) + 2 * GIN_MOVE_NB
    return 2 * ct2 * kt + 32 * kt + 64 + 2 * 32 + 2 * GIN_MOVE_NB + (33 if mask else 0)


def _gin_move_bytes(kt, ct2, mask, wdt=ttnn.bfloat16):
    """L1 bytes of a gin_moved launch whose resident weights are `wdt` (bf16, or bfp8 under trimul_gin_w8)."""
    bf = MG.tile_bytes(ttnn.bfloat16)
    return _gin_move_tiles(kt, ct2, mask) * bf - 2 * ct2 * kt * (bf - MG.tile_bytes(wdt))


def gin_move_split(x, c, mask=None, wdt=ttnn.bfloat16):
    """How many channel slices `gin_moved` runs `c` output channels of `a` (and of `b`) in, or None.

    One launch keeps the whole [2c, K] weight pair resident, which is 256 of the 677 tiles at
    ESMFold2's c_z 256 / hidden 256 and over the 0.85-of-L1 budget. Each slice holds 1/n of the
    weights and reads the activations again; per channel the arithmetic is the one-launch kernel's,
    so the output is the same bits. The smallest n that fits, with every slice whole tiles of a and b.
    """
    shp = [int(d) for d in x.shape]
    if c % TILE or shp[-1] % TILE:
        return None
    _l1_bank_bytes = _tt()._l1_bank_bytes
    ct, kt = c // TILE, shp[-1] // TILE
    for n in (1, 2, 4):
        if ct % n == 0 and (_gin_move_bytes(kt, 2 * ct // n, mask is not None, wdt)
                            <= 0.85 * _l1_bank_bytes()):
            return n
    return None


def gin_moved_ok(x, wpT, mask=None):
    """Whether `gin_moved` serves this call: bf16 tiled interleaved DRAM pair tensor [B?, S, S, K]
    with S a whole number of tiles, transposed weights [2C, K] with C a whole number of tiles, the
    mask (if any) as `mask_ok` wants it, and the program's circular buffers inside L1."""
    shp = [int(d) for d in x.shape]
    if not (GIN_MOVE and len(shp) in (3, 4) and shp[-2] == shp[-3] and shp[-2] % TILE == 0
            and x.dtype == ttnn.bfloat16 and wpT.dtype in (ttnn.bfloat16, ttnn.bfloat8_b)
            and x.layout == ttnn.TILE_LAYOUT
            and x.memory_config() == ttnn.DRAM_MEMORY_CONFIG
            and wpT.memory_config() == ttnn.DRAM_MEMORY_CONFIG
            and int(wpT.shape[-1]) == shp[-1] and shp[-1] % TILE == 0
            and int(wpT.shape[-2]) % (2 * TILE) == 0):
        return False
    if mask is not None:
        S = shp[-2]
        B = shp[0] if len(shp) == 4 else 1
        if not (tuple(int(d) for d in mask.padded_shape) == (B, S, S) and mask.dtype == ttnn.bfloat16
                and mask.layout == ttnn.TILE_LAYOUT and mask.memory_config() == ttnn.DRAM_MEMORY_CONFIG):
            return False
    _l1_bank_bytes = _tt()._l1_bank_bytes
    return (_gin_move_bytes(shp[-1] // TILE, int(wpT.shape[-2]) // TILE, mask is not None, wpT.dtype)
            <= 0.85 * _l1_bank_bytes())


def _build_gin_move(x, wpT, wgT, outs, grid, ckc, mask, cto=0, ctt=None):
    shp = [int(d) for d in x.shape]
    B = shp[0] if len(shp) == 4 else 1
    St, kt, ct2 = shp[-2] // TILE, shp[-1] // TILE, int(wpT.shape[-2]) // TILE
    nu = B * St * St
    gx, gy = grid
    ncores = gx * gy
    core_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    u0 = 0
    for c in range(ncores):
        n = nu // ncores + (c < nu % ncores)
        x_, y_ = c % gx, c // gx
        rd[x_][y_] = [u0, n]
        wr[x_][y_] = [u0, n]
        cp[x_][y_] = [n]
        u0 += n
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    d = KERNEL_DIR.parent / "trimul_gin_moved"
    reader = ttnn.KernelDescriptor(
        kernel_source=str(d / "reader.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[kt, ct2, St, int(mask is not None), GIN_MOVE_ABL] + acc(x) + acc(wpT) + acc(wgT)
        + acc(mask if mask is not None else x),
        runtime_args=rd, common_runtime_args=[0] * 4, config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(d / "writer.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[ct2, St, GIN_MOVE_ABL, GIN_MOVE_NB, cto, ct2 // 2 if ctt is None else ctt]
        + acc(outs[0]) + acc(outs[1]),
        runtime_args=wr, common_runtime_args=[0, 0], config=ttnn.WriterConfigDescriptor())
    fid, approx, fp32, full = ckc
    # The fused gate holds a subblock's p and g in DST at once: half of DST each.
    fuse = _gin_fuse(mask is not None)
    sbw = min(4, (4 if fp32 else 8) * (2 if full else 1) // 2) if fuse else 4
    compute = ttnn.KernelDescriptor(
        kernel_source=str(d / "compute.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[kt, ct2, sbw, int(mask is not None), GIN_MOVE_ABL, _sigpoly(), RNE, int(fuse)],
        runtime_args=cp,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, math_approx_mode=approx, fp32_dest_acc_en=fp32,
            dst_full_sync_en=full))
    if fuse:
        cbs = [_cb_fmt(0, core_grid, 2 * ct2 * kt, wpT.dtype), _cb(1, core_grid, 32 * kt),
               _cb(2, core_grid, _gin_out_tiles(kt, ct2, False)), _cb(24, core_grid, 2 * GIN_MOVE_NB)]
        return {"kernels": [reader, writer, compute], "cbs": cbs}
    cbs = [_cb_fmt(0, core_grid, 2 * ct2 * kt, wpT.dtype), _cb(1, core_grid, 32 * kt), _cb(2, core_grid, 64),
           _cb(4, core_grid, 32), _cb(5, core_grid, 32), _cb(24, core_grid, 2 * GIN_MOVE_NB)]
    if mask is not None:
        cbs += [_cb(3, core_grid, 1), _cb(6, core_grid, 32)]
    return {"kernels": [reader, writer, compute], "cbs": cbs}


def gin_moved(x, wpT, wgT, ckc, grid, mask=None):
    """`a, b` of the gated in-projection, already channel-moved: [B, C, S, S] each, for
    `[a | b] = (x @ Wp) * sigmoid(x @ Wg)` with `wpT`, `wgT` the transposed [2C, K] weights, and
    `a` times the pair mask when `mask` is given. None where `gin_moved_ok` declines.

    `wpT` and `wgT` may also be equal-length sequences of channel slices (`gin_move_split`): slice
    s holds rows s of `[p_a | p_b]`'s n equal parts of each half, and writes channels
    [s * C/n, (s+1) * C/n) of `a` and of `b`."""
    ops = _ops()
    wps = list(wpT) if isinstance(wpT, (list, tuple)) else [wpT]
    wgs = list(wgT) if isinstance(wgT, (list, tuple)) else [wgT]
    if ops.taping() or dest_guard.exposed_args(ckc) or not all(gin_moved_ok(x, w, mask) for w in wps):
        GIN_MOVE_STATS[1] += 1
        return None
    shp = [int(d) for d in x.shape]
    B = shp[0] if len(shp) == 4 else 1
    n = len(wps)
    S, Cs = shp[-2], int(wps[0].shape[-2]) // 2
    device = x.device()
    outs = [ttnn.allocate_tensor_on_device(ttnn.Shape([B, n * Cs, S, S]), ttnn.bfloat16,
                                           ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
            for _ in range(2)]
    for s_, (wp, wg) in enumerate(zip(wps, wgs)):
        key = ("gin_move", str(x.padded_shape), str(wp.padded_shape), str(wp.dtype), tuple(grid),
               tuple(str(c) for c in ckc), mask is not None, GIN_MOVE_ABL, GIN_MOVE_NB, _sigpoly(), RNE,
               s_, n, _gin_fuse(mask is not None))
        entry = _CACHE.get(key)
        if entry is None:
            entry = _CACHE[key] = _build_gin_move(x, wp, wg, outs, grid, ckc, mask,
                                                  cto=s_ * Cs // TILE, ctt=n * Cs // TILE)
        reader, writer, _ = entry["kernels"]
        reader.common_runtime_args = [x.buffer_address(), wp.buffer_address(), wg.buffer_address(),
                                      (mask if mask is not None else x).buffer_address()]
        writer.common_runtime_args = [outs[0].buffer_address(), outs[1].buffer_address()]
        pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=[], cbs=entry["cbs"])
        ttnn.generic_op([x, wp, wg, *outs] + ([mask] if mask is not None else []), pd)
    GIN_MOVE_STATS[0] += 1
    MASK_STATS[0] += mask is not None
    return outs


# gin_moved for a ragged pair grid with the projection biases: AF2's trimul at 195 tokens, whose
# in-projection carries biases and whose S is not a whole number of tiles, runs today as a biased
# minimal_matmul into L1 and two reblock_permute_gated moves (~1.09 ms per 64-channel chunk on WH).
# kernels/trimul_gin_ragged: x rows past S re-read row S - 1, the bias tile seeds DST before the K
# loop, the writer zeroes rows and columns >= S, and a unit is (cube, channel range) so 49 cubes still
# fill the grid. x and the outputs may sit in L1. Opt-in (perf/spd_gap_bind/gin195.py grades it).
GIN_RAGGED_QS = int(os.environ.get("TT_BIO_TRIMUL_GIN_RAGGED_QS", "0"))   # 0: auto (`_gin_ragged_qs`)
GIN_RAGGED_STATS = [0, 0]   # served, declined


def gin_ragged_ok(x, wpT, S, mask=None):
    shp = [int(d) for d in x.shape]
    if not (len(shp) in (3, 4) and shp[-2] == shp[-3] == S
            and x.dtype == ttnn.bfloat16 and wpT.dtype == ttnn.bfloat16
            and x.layout == ttnn.TILE_LAYOUT and not x.memory_config().is_sharded()
            and wpT.memory_config() == ttnn.DRAM_MEMORY_CONFIG
            and int(wpT.shape[-1]) == shp[-1] and shp[-1] % TILE == 0
            and int(wpT.shape[-2]) % (2 * TILE) == 0):
        return False
    if mask is not None:
        St = -(-S // TILE)
        B = shp[0] if len(shp) == 4 else 1
        if not (tuple(int(d) for d in mask.padded_shape) == (B, St * TILE, St * TILE)
                and mask.dtype == ttnn.bfloat16 and mask.layout == ttnn.TILE_LAYOUT
                and mask.memory_config() == ttnn.DRAM_MEMORY_CONFIG):
            return False
    _l1_bank_bytes = _tt()._l1_bank_bytes
    tiles = _gin_move_tiles(shp[-1] // TILE, int(wpT.shape[-2]) // TILE, mask is not None) \
        + int(wpT.shape[-2]) // TILE * 2 + 2
    return tiles * MG.tile_bytes(ttnn.bfloat16) <= 0.85 * _l1_bank_bytes()


def gin_ragged_bias(bp, bg, S, device):
    """The bias tiles gin_ragged takes, from the [2C] value and gate biases (torch): [bp | bg], each
    row c of channel tile t carrying bias[32 t + c] in every column, then one column-mask tile for
    the last column tile of an S-wide grid (1 in columns < S - 32 * (ceil(S / 32) - 1))."""
    import torch
    rows = torch.cat([bp.reshape(-1), bg.reshape(-1)]).float()
    last = S - TILE * (-(-S // TILE) - 1)
    cmask = (torch.arange(TILE) < last).float()[None, :].expand(TILE, -1)
    t = torch.cat([rows[:, None].expand(-1, TILE), cmask])
    return ttnn.from_torch(t.contiguous().to(torch.bfloat16),
                           layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def _gin_ragged_qs(ct2, cubes=0, ncores=0):
    # Channel splits per cube. A split re-reads x, so it pays only where one unit per cube leaves
    # half the grid idle: qs 2 when twice the cubes still fit the cores. At 224 tokens on Blackhole's
    # 110 cores (49 cubes) qs 2 takes the whole call 0.513 -> 0.358 ms and the 64-channel chunk 0.310
    # -> 0.238, qs 4 is slower again, and the output is bit-identical (a split reorders no sum;
    # perf/bc4_genroof/gin_probe.py). At 195 x 64 channels on the Wormhole 8x9 grid (98 > 72) qs 1
    # read 0.49 ms against 0.58 at qs 4, and it keeps qs 1 here.
    if GIN_RAGGED_QS:
        return GIN_RAGGED_QS if ct2 % GIN_RAGGED_QS == 0 else 1
    return 2 if cubes and ct2 % 2 == 0 and 2 * cubes <= ncores else 1


def _build_gin_ragged(x, wpT, wgT, bias, outs, grid, ckc, mask, S, qs):
    shp = [int(d) for d in x.shape]
    B = shp[0] if len(shp) == 4 else 1
    St, kt, ct2 = -(-S // TILE), shp[-1] // TILE, int(wpT.shape[-2]) // TILE
    nu = B * St * St * qs
    gx, gy = grid
    ncores = gx * gy
    core_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    u0 = 0
    for c in range(ncores):
        n = nu // ncores + (c < nu % ncores)
        x_, y_ = c % gx, c // gx
        rd[x_][y_] = [u0, n]
        wr[x_][y_] = [u0, n]
        cp[x_][y_] = [u0, n]
        u0 += n
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    d = KERNEL_DIR.parent / "trimul_gin_ragged"
    reader = ttnn.KernelDescriptor(
        kernel_source=str(d / "reader.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[kt, ct2, St, S, int(mask is not None), qs] + acc(x) + acc(wpT) + acc(wgT)
        + acc(mask if mask is not None else x) + acc(bias),
        runtime_args=rd, common_runtime_args=[0] * 5, config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(d / "writer.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[ct2, St, S, GIN_MOVE_NB, qs] + acc(outs[0]) + acc(outs[1]),
        runtime_args=wr, common_runtime_args=[0, 0], config=ttnn.WriterConfigDescriptor())
    fid, approx, fp32, full = ckc
    compute = ttnn.KernelDescriptor(
        kernel_source=str(d / "compute.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[kt, ct2, 4, int(mask is not None), GIN_MOVE_ABL, _sigpoly(), RNE, qs, St],
        runtime_args=cp,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, math_approx_mode=approx, fp32_dest_acc_en=fp32,
            dst_full_sync_en=full))
    cbs = [_cb(0, core_grid, 2 * ct2 * kt), _cb(1, core_grid, 32 * kt), _cb(2, core_grid, 64),
           _cb(4, core_grid, 32), _cb(5, core_grid, 32), _cb(7, core_grid, 2 * ct2 + 1),
           _cb(24, core_grid, 2 * GIN_MOVE_NB), _cb(25, core_grid, 1)]
    if mask is not None:
        cbs += [_cb(3, core_grid, 1), _cb(6, core_grid, 32)]
    return {"kernels": [reader, writer, compute], "cbs": cbs}


def gin_ragged(x, wpT, wgT, bias, ckc, grid, S, mask=None, memory_config=None):
    """`a, b` of the biased gated in-projection, channel-moved, for a pair grid of S rows that need
    not be whole tiles: [B, C, S, S] each with zero padding, for `[a | b] = (x @ Wp + bp) *
    sigmoid(x @ Wg + bg)` [* m on a]. `bias` from `gin_ragged_bias` at the same S. None where it declines."""
    ops = _ops()
    if ops.taping() or dest_guard.exposed_args(ckc) or not gin_ragged_ok(x, wpT, S, mask):
        GIN_RAGGED_STATS[1] += 1
        return None
    shp = [int(d) for d in x.shape]
    B = shp[0] if len(shp) == 4 else 1
    C = int(wpT.shape[-2]) // 2
    ct2 = int(wpT.shape[-2]) // TILE
    St = -(-S // TILE)
    qs = _gin_ragged_qs(ct2, B * St * St, grid[0] * grid[1])
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    device = x.device()
    outs = [ttnn.allocate_tensor_on_device(ttnn.Shape([B, C, S, S]), ttnn.bfloat16,
                                           ttnn.TILE_LAYOUT, device, mc)
            for _ in range(2)]
    key = ("gin_ragged", str(x.padded_shape), str(x.memory_config().buffer_type), str(wpT.padded_shape),
           tuple(grid), tuple(str(c) for c in ckc), mask is not None, GIN_MOVE_NB, _sigpoly(), RNE, S, qs, GIN_MOVE_ABL,
           str(mc.buffer_type))
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build_gin_ragged(x, wpT, wgT, bias, outs, grid, ckc, mask, S, qs)
    reader, writer, _ = entry["kernels"]
    reader.common_runtime_args = [x.buffer_address(), wpT.buffer_address(), wgT.buffer_address(),
                                  (mask if mask is not None else x).buffer_address(), bias.buffer_address()]
    writer.common_runtime_args = [outs[0].buffer_address(), outs[1].buffer_address()]
    pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=[], cbs=entry["cbs"])
    ttnn.generic_op([x, wpT, wgT, bias, *outs] + ([mask] if mask is not None else []), pd)
    GIN_RAGGED_STATS[0] += 1
    return outs


# T2: the whole c_z = 128 output tail in the resident program (`kernels/trimul_tail_res`,
# compute_ln.cpp / reader_ln.cpp, its writer): z += (layer_norm(x) @ Wp) * sigmoid(g) with g the
# fused in-projection's g_out read from DRAM, z written in place. Today that is four ops: at
# N = 512 layer_norm 511 us, the projection 287 us, multiply_ with SIGMOID 522 us, add_ 348 us
# (1.67 ms); T2's floor is reading x, g, z and writing z, 4 x 67 MB = 600 us at 448 GB/s. Each
# core holds whole rows of K, so the channel LayerNorm is a per-core prologue. NEVER RUN ON A
# DEVICE: OFF by default, perf/spd_trimul/tail_t2.py is its first accuracy and timing check.
# The model path takes it under the `trimul_t2` lever; T2 here only forces it on for the benches.
T2 = False
T2_STATS = [0, 0]       # served, declined
# T2's stage ablation: compute_ln.cpp's bits 1 LN, 2 p GEMM, 4 gate GEMM + sigmoid, 8 epilogue, 16 the plain form's
# sigmoid alone (the reader and writer still move every byte); 64 the reader skips its per-block DRAM reads, 32 the
# writer its writes (non-moved T2 only). Diagnostic only, 0 in every model path.
T2_ABL = 0
# T2m / T2CM data-movement ablation (bench only, 0 in every model path): reader_moved.cpp bits 1 skip the gather's
# L1 reads, 2 skip the stage's DRAM reads; writer_moved.cpp 4 skips the g / z reads, 8 the writes.
T2_DMABL = 0
T2_WOVERLAP = False
T2_STAGE_DBL = False
T2_RD_GZ = 0
# T2m / T2CM stage read size (bench only, 0 in every model path): reader_moved.cpp reads the stage's bytes as
# T2_SBIG-byte contiguous reads with wrong values, to price a layout with a unit's stage in large pages.
T2_SBIG = 0
# and the stage's channel page stride (bench only, 0 = St * St): moves the same reads to other banks / DRAM rows.
T2_SSTR = 0
# T2m / T2CM gather grouping (A/B knob, on in production): the reader gathers a whole row's Kt - Cp x tiles under
# one read barrier into a two-row input CB instead of one tile a barrier into a two-tile CB. Taken only where the
# larger CB fits at the block and parts chosen without it, so eligibility, Mb and P are unchanged and the output is
# bit-identical. RFD4's tail 2.70 -> 2.04 ms at 512, 1.65 -> 1.27 at 384 (p300c, state/rfd4/bets/g512.md).
T2_GROW = True
# T2m / T2CM stage read (A/B knob, on in production): at P = 2 a part's 16 rows of one channel tile are its two
# whole faces side by side, so reader_moved.cpp reads them as one 1 KB read instead of two 512 B ones. Same bytes,
# same places, bit-identical; RFD4's tail 1.99 -> 1.91 ms at 512, 1.25 -> 1.20 at 384 (state/rfd4/bets/tri512.md).
T2_S1K = True
# trimul_t2_psig: the plain form's gate sigmoid on the packer thread's SFPU, interleaved with the p GEMM's sections
# (compute_ln.cpp T2_PSIG). One more block in L1 (c_26) holds sigmoid(g) for the epilogue's multiply: 1 float32, 2 bf16
# (the lever's form). Not with GATE, FOLD, the float32 stream, EXTRA or RNE; those callers build the program they built
# before. The hand-off rounds sigmoid(g) where the in-DST form did not, so outputs differ from the plain tail's: RFD4's
# tail at 352 on a Galaxy chip at 1000 MHz (rfn-wh-tail psigf352), update rel rms vs float64 0.00936 plain, 0.00724
# float32, 0.00703 bf16; T2 7.32 -> 6.26 ms a call at batch 4 (bf16), 2.05 -> 1.78 at batch 1. T2_PSIG forces a form on
# for the benches.
T2_PSIG = 0
T2_PSIG_FIRST = None              # tri-state: None = auto (BH always; WH under T2PK only, bit-exact), True/False = force
T2_LN_BATCH = None                # tri-state: None = auto (BH kt<=4; WH (8,12) batch>=2 or trimul_ln_fused), True/False = force
T2_LN_BLK = None                  # tri-state: None = auto (4 on WH, 1 on BH, bit-identical), int = force
T2_LN_FUSED = None                # tri-state: None = auto under lever trimul_ln_fused (3 T2PK / 1 seq when ln_batch), int/False = force
T2_XPACE = None                   # tri-state: None = auto on BH (4 for L1 x), int = force (0 = off)
T2_GPACE = None                   # tri-state: None = auto on BH (1 plain / 2 psig or bfp8 g), int = force
T2_WPACE = None                   # tri-state: None = auto on BH under LUT2 bfp8 g (4), int = force


def _t2_psig(gate=False, fold=False, res32=False, extra=0, resid=None, retile=True):
    """0, or the hand-off form (1 float32, 2 bf16) the call's program takes."""
    mode = T2_PSIG or (2 if _lever("trimul_t2_psig") else 0)
    return mode if not (gate or fold or res32 or extra or RNE) and _sigpoly(True, t2=True, resid=resid, retile=retile) else 0


def _t2_psig_first(psig, retile=None):
    if not psig:
        return False
    if T2_PSIG_FIRST is not None:
        return bool(T2_PSIG_FIRST)
    is_wormhole = _tt().is_wormhole
    return (retile is not None) if is_wormhole() else True


def _t2_ln_blk():
    if T2_LN_BLK is not None:
        return int(T2_LN_BLK)
    is_wormhole = _tt().is_wormhole
    return 4 if is_wormhole() else 1


T2_KEYS = {(4, 4), (8, 8)}   # (kt, nt): c_z 128 and 256 (ESMFold2)
# T2_FOLD (off): fold the LN's centring and gamma into Wp, LN(x) @ Wp = rstd * (x @ Wc) + beta @ Wp with
# Wc = (I - 11^T / K) diag(gamma) Wp, so compute_ln.cpp only needs rstd and skips four of the LN's five Kt-tile
# passes. Exact algebra; in bf16 its error scales with |x| instead of |x - mean|. Non-moved GATE form, K == N.
T2_FOLD = env_flag("TT_BIO_T2_FOLD", False)
_FOLD_W: dict = {}


def _fold_weights(wp, ln_w, ln_b):
    """(Wc, bias tiles) for `wp`, `ln_w`, `ln_b`, derived once per weight set. The entry holds the three tensors,
    so the ids it is keyed on stay theirs."""
    key = (id(wp), id(ln_w), id(ln_b))
    hit = _FOLD_W.get(key)
    if hit is None:
        import torch
        K, N = int(wp.shape[-2]), int(wp.shape[-1])
        w = ttnn.to_torch(wp).double().reshape(K, N)
        g = ttnn.to_torch(ln_w).double().reshape(-1)[:K]
        b = ttnn.to_torch(ln_b).double().reshape(-1)[:K]
        wg = w * g[:, None]
        wc = (wg - wg.sum(0, keepdim=True) / K).to(torch.bfloat16).reshape(tuple(wp.shape))
        bias = (b @ w).to(torch.bfloat16).reshape(1, 1, 1, N).expand(1, 1, TILE, N).contiguous()
        dev = wp.device()
        hit = _FOLD_W[key] = (wp, ln_w, ln_b,
                              ttnn.from_torch(wc, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                              memory_config=wp.memory_config()),
                              ttnn.from_torch(bias, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                              memory_config=ln_b.memory_config()))
    return hit[3], hit[4]
# c_z 384 (OpenDDE) under the `trimul_t2w` lever, at T2's own block: `_MM_BLOCK`'s (8, 12, 1, 2, 1) does not
# fit L1 and declines. (2, 12, 1, 2, 1) keeps the single K block, so the contraction order is the projection's.
# WH chip, perf/spd_trimul/tail_t2.py --c 384 vs float64 (10-13): N 512 13.63 -> 6.19 ms, rel_rms 0.0028
# (four ops it replaces 0.0025), max_abs 2.94 (3.30); every N 32-512 finite, no hang.
# Every other c_z = hidden key above 256 (320, 448 and 512) takes the same lever at `t2_fit_block`'s block.


def t2_wide(kt, nt):
    """A c_z = hidden key above 256, which T2 serves under `trimul_t2w`."""
    return kt == nt and kt > 8


@lru_cache(maxsize=None)
def _t2_fit_here(kt, nt):
    _l1_bank_bytes = _tt()._l1_bank_bytes
    return t2_fit_block(kt, nt, _l1_bank_bytes())


def t2_fit_block(kt, nt, l1):
    """T2's block at a key outside T2_BLOCK: one K block, so the contraction order is the projection's, and the most
    rows per block (4, 2, else 1) whose plain-form buffers fit L1, or None. c_z 320 gets (4, 10, 1, 4, 1), 448 (2, 14, 1, 2, 1),
    512 (1, 16, 1, 1, 1): its 512 KB Wp leaves room for one row tile (1.07 MB of CBs).
    The GATE form, which holds Wg too, still declines on its own L1 check where it does not fit."""
    for mb in (4, 2, 1):
        if (mb * nt) % 4 == 0 and _t2_tiles(kt, nt, mb) * MG.tile_bytes(ttnn.bfloat16) <= 0.85 * l1:
            return (mb, kt, 1, mb, 1)
    return None
# RFD4's (8, 12) (hidden 256 -> c_z 384) at the same block, only in the float32-stream form (`copy`, T2_RES32),
# whose caller (the rfd4 trunk's `pair_tail` lever) gates it: no other model's T2 eligibility changes.
T2_RES32_KEYS = {(8, 12)}
# The float32-stream form declines where a float32 CB cannot be unpacked to DEST (tenstorrent.UNPACK_TO_DEST_FP32_ARCHS,
# Wormhole is wrong there); the bf16 stream16 form the RFD4 trunk runs by default (`pair_bf16z`) is right on both.
# T2 reads x and g through TensorAccessors, so interleaved L1 operands need no kernel change. Accepted under
# RFD4's `pair_tail_small`, whose chain leaves both in L1 below MIN_N; the residual stream and its copy stay DRAM.
# A DRAM copy of the two instead lost (0.98x a trunk pass at 128 tokens, state/rfd4/bets/tri128.md).
T2_BLOCK = {(12, 12): (2, 12, 1, 2, 1), (8, 12): (2, 12, 1, 2, 1)}
# (kt, nt) keys whose plain-form T2 reads Wp, gamma and beta on one core and multicasts them (reader_ln /
# reader_moved T2MCAST, common/weight_mcast.hpp) instead of every core pulling the same 228 KB: RFD4's tail.
# Same bytes in the same CBs, bit-identical. A/B knob (stack_ab --base-set "trimul_tail.T2_MCAST=set()").
T2_MCAST = {(8, 12), (4, 4)}
# T2_ZW: the plain-form T2's z read moves from the reader to the writer, which prefetches the next block's z rows
# while compute works and then writes the block in place. Same bytes into the same CB, bit-identical. T2 is bound on
# its reader (x, g and z on one RISC), the writer idles. Taken at T2_ZW_KEYS: c_z 320 runs a trimul call 1.011-1.017x
# faster at 256, 512 and 1024 tokens on a p150a; 448 reads 1.00x / 1.025x / 0.993x and stays off (mol1
# evidence/bh-trunk2/T2.md). Up to T2_ZW_MAX_ROWS only: past it the writer, now reading and writing z, becomes the
# bound and the call at 1024 tokens is 1.6-2.9 % faster without ZW (768 flat, 512 3.7 % slower; mol1
# evidence/bh/mulroof.md). T2_ZW (bench) forces it at every key and size.
T2_ZW = None if os.environ.get("TT_BIO_T2_ZW", "").strip() == "" else env_flag("TT_BIO_T2_ZW", False)
T2_ZW_KEYS = {(10, 10), (4, 4)}
T2_ZW_MAX_ROWS = 768 * 768


def _rows(x):
    rows = 1
    for d in [int(d) for d in x.padded_shape][:-1]:
        rows *= d
    return rows


def _t2_zw(kt, nt, x, resid=None, retile=None):
    if T2_ZW is not None:
        return bool(T2_ZW)
    is_wormhole = _tt().is_wormhole
    if not is_wormhole() and (kt, nt) == (4, 4):
        # On 120-core BH c_z 128 with batched LN and NOC credit pacing, reader-side z avoids writer
        # read/write bank collisions and beats T2_ZW across poly8, poly6+psig, and LUT2.
        return False
    if not is_wormhole() and (kt, nt) == (8, 12) and _lever("trimul_ln_fused"):
        return True
    if (not is_wormhole() and retile is not None and (kt, nt) == (8, 8)
            and int(retile.shape[2]) // TILE == 16 and resid is not None and resid.dtype == ttnn.bfloat8_b):
        # BH 512 b1 T2PK with bfp8 residual z: writer-side z splits x+g vs z across NOCs (-22 us/call).
        return True
    return (kt, nt) in T2_ZW_KEYS and _rows(x) <= T2_ZW_MAX_ROWS


def _t2_wh_h3_m4_ok(resid=None, retile=None) -> bool:
    """Opt-in Wormhole T2PK lever `t2_wh_h3_m4` (m4 + xcp/rta/dv/mra + HiFi3 p-GEMM + gpace=4/wpace=4).

    Scoped strictly to Wormhole, `retile is not None` (`t2pk`), and `bfloat8_b` residual `z` so non-`t2pk`
    shapes (e.g. `512 b1`, `336 b1`) and `bf16 z` stay untouched. Uses `HiFi3` (never `HiFi2`, which hangs
    Wormhole under Galaxy load).
    """
    return (bool(_lever("t2_wh_h3_m4"))
            and _tt().is_wormhole()
            and retile is not None
            and resid is not None
            and resid.dtype == ttnn.bfloat8_b)


def _t2_bh_v3_ok(resid=None, retile=None) -> bool:
    """Opt-in Blackhole T2PK lever `t2_bh_v3` (mr_alias + xc_p_alias + pk_in=4 + xpace=4).

    Scoped strictly to Blackhole, `retile is not None` (`t2pk`), and `bfloat8_b` residual `z` so
    Wormhole, non-`t2pk` shapes, and `bf16 z` stay untouched. Bit-exact.
    """
    return (bool(_lever("t2_bh_v3"))
            and not _tt().is_wormhole()
            and retile is not None
            and resid is not None
            and resid.dtype == ttnn.bfloat8_b)


def _t2_pace(kt, nt, x, g, moved, psig=0, retile=None, resid=None):
    """Per-stream NOC credit pacing (xpace, gpace, wpace) for plain T2. Bit-identical."""
    if moved is not None:
        return (0, 0, 0)
    is_wormhole = _tt().is_wormhole
    if is_wormhole():
        ax, ag, aw = (8, 4, 4) if _t2_wh_h3_m4_ok(resid=resid, retile=retile) else (0, 0, 0)
    elif _t2_bh_v3_ok(resid=resid, retile=retile):
        ax, ag, aw = 4, 0, 0
    elif retile is not None and (kt, nt) == (8, 8) and int(retile.shape[2]) // TILE == 16:
        ax, ag, aw = 8, 1, 0
    elif (kt, nt) == (4, 4):
        ax = 4 if x.memory_config() == ttnn.L1_MEMORY_CONFIG else 0
        if g.dtype == ttnn.bfloat8_b:
            ag, aw = 2, 4 if _sigpoly(True) == 3 else 0
        else:
            ag, aw = (2 if psig else 1), 0
    elif x.memory_config() == ttnn.L1_MEMORY_CONFIG:
        ax, ag, aw = 4, 0, 0
    else:
        ax = ag = aw = 0
    return (ax if T2_XPACE is None else int(T2_XPACE),
            ag if T2_GPACE is None else int(T2_GPACE),
            aw if T2_WPACE is None else int(T2_WPACE))


def _t2_ln_batch_on(kt, nt, Mb, gate, fold, moved, extra, stats, room, psig=0, batch=1, check_room=True):
    """Whether plain T2 uses stage-major batched LayerNorm across Mb rows (4-tile DST acquires, bit-exact)."""
    if gate or fold or moved is not None or extra or stats is not None:
        return False
    if T2_LN_FUSED is not None and T2_LN_FUSED is not False and int(T2_LN_FUSED):
        return True
    if Mb <= 1:
        return False
    if T2_LN_BATCH is not None:
        return bool(T2_LN_BATCH)
    is_wormhole = _tt().is_wormhole
    if is_wormhole():
        if (kt, nt) != (8, 12) or (batch < 2 and not (T2_LN_FUSED is not False and _lever("trimul_ln_fused"))):
            return False
    elif kt > 4 and not ((kt, nt) == (8, 12) and _lever("trimul_ln_fused")) and not (
            (kt, nt) == (8, 8) and batch == 1 and _lever("trimul_t2pk")):
        return False
    if not check_room:
        return True
    extra_tiles = (6 + 4 * kt) * (Mb - 1) + ((2 if psig == 1 else 1) * Mb * nt if psig else 0)
    return (_t2_tiles(kt, nt, Mb, gate, None, extra) + extra_tiles) * MG.tile_bytes(ttnn.bfloat16) <= room


def _t2_ln_fused(ln_batch, retile, gate, fold, moved, extra, stats):
    """T2_LN_FUSED bitmask: bit 1 = FPU acc_to_dest mean/var + fused var+eps->rsqrt, bit 2 = in-DEST Phase 4."""
    if gate or fold or moved is not None or extra or stats is not None:
        return 0
    if T2_LN_FUSED is False or not ln_batch:
        return 0
    if T2_LN_FUSED is not None:
        return int(T2_LN_FUSED)
    if retile is not None and not _tt().is_wormhole() and _lever("trimul_t2pk") and int(retile) == 16:
        # BH 512 b1 T2PK: FPU acc_to_dest mean/var + rsqrt (bit 1) beats in-DEST Phase 4 (bit 2)
        # by -14..-23 us/call and preserves higher PCC on both bf16 and bfp8 residuals.
        return 1
    if not _lever("trimul_ln_fused"):
        return 0
    return 3 if retile is not None else 1


# trimul_t2_wmc: the plain-form T2 also multicasts at these keys, up to the given row count. OpenDDE v2's c_z 512 (16, 16)
# at 256 tokens: 1.30 -> 1.08 ms a call, torch.equal (tail_t2.py --mcast, qb2 p300c c0, 11-21); at 512 it loses
# (3.64 -> 3.87 ms), so the gate stops at 256 x 256 rows.
T2_WMC_MAX_ROWS = {(16, 16): 256 * 256, (10, 10): 512 * 512, (14, 14): 512 * 512, (8, 8): 512 * 512}
T2_WMC_512 = False


def _t2_mcast(kt, nt, gate, extra, grid, rows):
    _wmc_max = T2_WMC_MAX_ROWS.get((kt, nt), -1)
    if (kt, nt) == (16, 16) and (T2_WMC_512 or env_flag("TT_BIO_T2_WMC_512", False)):
        _wmc_max = max(_wmc_max, 512 * 512)
    on = (kt, nt) in T2_MCAST or (rows <= _wmc_max and _lever("trimul_t2_wmc"))
    return on and not gate and not extra and grid[0] * grid[1] > 1


# trimul_tail_hifi2: the plain-form tail's p GEMM at HiFi2 at these (kt, nt) keys, RFD4's (8, 12) and OpenDDE v2's c_z 512
# (16, 16); the LayerNorm and epilogue multiplies keep the caller's fidelity (compute_ln.cpp T2_MM_FID). T2_HIFI2 forces
# it on for the benches.
T2_HIFI2 = False
T2_HIFI2_KEYS = {(8, 8), (8, 12), (10, 10), (14, 14), (16, 16)}
T2_ROT_CM = False
T2PK_ROT = False
T2_Z8_FPU = False
T2_LN_FAST = False
T2_LOFI = False
T2_LOFI_WH = False          # bench knob / lever t2_lofi: opt-in LoFi for T2 p GEMM on Wormhole
T2_LN_NO_GB = 0             # bench knob / lever t2_ln_nogb: 1 = fold LN gamma into Wp on host (zero-bias LN)
T2_RETILE_BATCH = 0         # bench knob / lever t2_retile_batch: 1 = batched retile_unit CB ops & 4-tile tilize
T2_RT_ALIAS = 0             # bench knob: 1 = alias T2PK c_28 (64 bf16 tiles: rm 0..31, tz 32..63) onto c_16
T2_RT_ALIAS_SPLIT = 0       # bench knob / TT_BIO_T2_RT_ALIAS_SPLIT=1: alias c_28 (32 bf16) -> c_16 & c_29 (32 bf16) -> c_17
T2_Z_SINGLE = 0             # bench knob / TT_BIO_T2_Z_SINGLE=1: 1x buffer c_2 (out) & c_7 (z) when !T2_ZW & !res32
T2_OUT_Z_ALIAS = 0          # bench knob / TT_BIO_T2_OUT_Z_ALIAS=1: alias c_2 (out) onto c_7 (z) (implies T2_Z_SINGLE)
T2PK_EXACT_MB_CB = False    # bench knob / TT_BIO_T2PK_EXACT_MB_CB=1: exact Mb=2 CB selection in t2pk_preflight/build
T2_DROP_VAR = 0             # bench knob: 1 = omit unused c_13 (cb_var) when ln_batch && (ln_fused & 1) && !stats
T2_Z8_FP32 = None           # tri-state bench knob: None = auto (ON on BH, OFF on WH), 0 = force OFF, 1 = force ON
T2_PK_PIPE = 1              # bench knob: ct blocks (32 tiles each) batched per reader barrier in T2_RETILE
T2_PK_PREFETCH = 0          # bench knob: 1 = prefetch up to retile_in ct blocks of next unit at end of last block
T2_MR_ALIAS = 0             # bench knob: 1 = alias c_14 (cb_rstd) onto c_12 (cb_mean) when ln_batch && (ln_fused & 1) && !stats
T2_XC_P_ALIAS = 0           # bench knob: 1 = alias T2PK c_16/c_28 onto c_4 (2*blk bf16 holding p + sg) when psig==2 && no_gb
T1_LN_FAST = False
T1_LN_TMP1 = False
T1_HIFI2 = False
T1_LOFI = False


def _t2_wh_z8_lever(name: str, resid, forced: int = 0) -> bool:
    """Whether a Wormhole `trimul_t2pk` lever activates for residual `resid`.

    Explicit bench knobs (`forced`) bypass the guard. On Wormhole, all three promoted levers
    stay scoped to `bfloat8_b` residual `z` because `bf16 z` regressed under `t2_ln_nogb`
    (+0.5688 ms in screen v2, state/rfn/WH-T2.md) and under `t2_retile_batch`+`t2_sbw4`
    (+0.3321 ms in bf16_guard_check at 1000 MHz, 6.0577 -> 6.3898 ms).
    """
    if forced:
        return True
    if not _lever(name):
        return False
    return not _tt().is_wormhole() or resid.dtype == ttnn.bfloat8_b


def _t2_bh_retile_ok(retile, forced=0) -> bool:
    """Whether BH default `BH_T2_LEVERS` shape gate allows `retile` (`S // 32`).

    Explicit bench knobs (`forced`), Wormhole, and callers without a known 4D tile grid bypass this gate.
    On Blackhole, `BH_T2_LEVERS` is gated to `retile > 8` (`S > 256`, i.e., `352 b4` / `512 b4`) because
    clean `qb2:0` ABBA (`AICLK 1231..1275 MHz`) failed the `>= 1.0%` bar on `256 b32` (`+0.27%` raw,
    `-0.22% @1350`) and `128 b128` (`+1.02%` raw, `-0.45% @1350`), while winning on `512 b4` (`+1.84%` raw,
    `+1.32% @1350`; `v4` `+2.56% @1350`) and `352 b4` (`+0.60%` normal / `+1.86%` fast `@1275 MHz`).
    """
    if forced or _tt().is_wormhole() or retile is None or _lever("t2_pk_all"):
        return True
    return int(retile) > 8


def _t2_bh_v2_hi_ok(retile) -> bool:
    """Whether BH `t2_pk_in2` / `t2_z8_fpu` shape gate allows `retile` (`S // 32 > 8`, i.e., `352 b4` / `512 b4`).

    On Blackhole (`state/rfn/BH-T2-V2.md`), `m4_pk2_lnb1_z8off` wins `512 b4` (`-5.34%` op / `+2.63% @1350`)
    but regresses `256x32` (`+4.16%`) and `128x128` (`+6.59%`), which instead run `t2_pk_all` (`m4_pk1_lnb1`).
    """
    if _tt().is_wormhole() or retile is None:
        return False
    return int(retile) > 8


def _t2pk_ins(bh_t2_ok: bool, retile=None, bh_v3: bool = False):
    if T2PK_IN == 1:
        return (1,)
    if bh_v3:
        return (4, 2, 1)
    if _lever("t2_pk_in2") and bh_t2_ok and _t2_bh_v2_hi_ok(retile):
        return (2, 1)
    if _lever("t2_pk_in1") and bh_t2_ok:
        return (1,)
    return (T2PK_IN, 1)


def t2_nogb_enabled(resid) -> bool:
    """Whether `t2_ln_nogb` activates for residual `resid`."""
    if not _t2_wh_z8_lever("t2_ln_nogb", resid, T2_LN_NO_GB):
        return False
    shp = getattr(resid, "shape", None)
    retile = (int(shp[2]) // TILE) if (shp is not None and len(shp) == 4) else None
    return _t2_bh_retile_ok(retile, forced=T2_LN_NO_GB)


def t2_fold_bias_enabled() -> bool:
    return env_flag("TT_BIO_T2_FOLD_BIAS", False) or _lever("t2_ln_fold_gb")


def t2_host_weights(wp, ln_w):
    """Fold LayerNorm gamma into T2's [K, N] projection weight Wp in float64 (zero-bias norm_out.bias)."""
    g = ln_w.detach().double().reshape(-1, 1)
    assert wp.shape[-2] == g.shape[0], (tuple(wp.shape), tuple(g.shape))
    return (wp.detach().double() * g).float()


def t2_host_bias(wp, ln_b):
    """Fold LayerNorm beta into a [1, 1, 1, N] projection bias vector ``ln_b @ wp`` in float64."""
    b = ln_b.detach().double().reshape(1, -1)
    assert wp.shape[-2] == b.shape[-1], (tuple(wp.shape), tuple(b.shape))
    return (b @ wp.detach().double()).float().reshape(1, 1, 1, -1)


def t2_mm_fid(kt, nt, gate, resid=None, retile=None):
    """The p GEMM's own fidelity when it is not the caller's, else None."""
    hifi2_allowed = _tt().hifi2_allowed
    lofi_allowed = _tt().lofi_allowed
    if not gate and (T2_LOFI_WH or _lever("t2_lofi")):
        return ttnn.MathFidelity.LoFi
    if (T2_LOFI or _lever("trimul_t2_lofi")) and not gate and lofi_allowed():
        return ttnn.MathFidelity.LoFi
    if not gate and _t2_wh_h3_m4_ok(resid=resid, retile=retile):
        return ttnn.MathFidelity.HiFi3
    if T2_HIFI2 and not gate:
        return ttnn.MathFidelity.HiFi2
    on = _lever("trimul_tail_hifi2") and hifi2_allowed()  # HiFi2 here hangs Wormhole chips
    return ttnn.MathFidelity.HiFi2 if on and not gate and (kt, nt) in T2_HIFI2_KEYS else None


def _mcast_args(device, gx, gy):
    """weight_mcast.hpp's common args for the (0, 0)..(gx-1, gy-1) grid, sender (0, 0), and its two semaphores."""
    phys = lambda cx, cy: device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))  # noqa: E731
    lo, hi = phys(0, 0), phys(gx - 1, gy - 1)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    return ([lo.x, lo.y, hi.x, hi.y, gx * gy, (lo.x << 16) | lo.y],
            [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in (0, 1)])


def _t2_block(kt, nt):
    TT = _tt()
    return T2_BLOCK.get((kt, nt)) or (_t2_fit_here(kt, nt) if t2_wide(kt, nt) else TT._MM_BLOCK.get((kt, nt)))


# T2m: T2 reading x where the einsum left it, channel-major, instead of after reblock_permute_back
# (reader_moved.cpp). The gather that bounds the back move (64 NOC packets per tile) runs on the
# reader while compute does T2's LayerNorm, two GEMMs and sigmoid, and the moved x is never written.
# Under the `trimul_t2m` lever (in no mode set: it lost to plain T2 once trimul_bres fed the tail); T2M forces it
# for the benches.
T2M = False
T2M_STATS = [0, 0]      # served, declined
T2M_WHY = {}


def set_t2m(on: bool) -> bool:
    """A/B switch for the paired harness. Returns the previous state."""
    global T2M
    prev, T2M = T2M, bool(on)
    return prev


def set_t2_zw(on: bool) -> bool:
    """A/B switch for T2_ZW. Returns the previous state."""
    global T2_ZW
    prev, T2_ZW = T2_ZW, bool(on)
    return prev


def set_t2(on: bool) -> bool:
    """A/B switch for the paired harness. Returns the previous state."""
    global T2
    prev, T2 = T2, bool(on)
    return prev


def _cb_fmt(idx, core_grid, tiles, dtype):
    fmt = ttnn.CBFormatDescriptor(
        buffer_index=idx, data_format=dtype, page_size=MG.tile_bytes(dtype))
    return ttnn.CBDescriptor(
        total_size=tiles * MG.tile_bytes(dtype), core_ranges=core_grid,
        format_descriptors=[fmt])


def _vec_ok(v, K):
    """gamma / beta as `torch_to_tt` leaves a norm parameter: bf16, tiled, K values in row 0."""
    return (v is not None and v.dtype == ttnn.bfloat16 and v.layout == ttnn.TILE_LAYOUT
            and int(v.shape[-1]) == K and all(int(d) == 1 for d in list(v.shape)[:-1])
            and v.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED)


def t2_eligible(x, ln_w, ln_b, wp, g, resid, wg=None, copy=None, stream16=False):
    """None when T2 serves this call, else the reason it does not. With `wg`, `g` is the trimul's
    input norm and T2 computes sigmoid(g @ wg) itself (the GATE form). With `copy` (bf16, resid's shape) `resid`
    is a float32 stream and `copy` its bf16 copy, both written (T2_RES32). `stream16`: `resid` is RFD4's bf16 pair
    stream (`pair_bf16z`), written in place; its caller gates it, at the same keys as T2_RES32."""
    lever = _tt().lever
    if copy is None and not (stream16 or T2 or lever("trimul_t2" if wg is None else "trimul_t2g")):
        return "off"
    if copy is not None:
        unpack_to_dest_fp32_ok = _tt().unpack_to_dest_fp32_ok
        if not unpack_to_dest_fp32_ok():
            return "res32_arch"
        if (resid is None or resid.dtype != ttnn.float32 or resid.layout != ttnn.TILE_LAYOUT
                or resid.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                or tuple(copy.padded_shape) != tuple(resid.padded_shape)):
            return "res32"
        resid = copy        # bf16, the shape every check below reads
    for t in (x, wp, g, resid) + ((wg,) if wg is not None else ()):
        if t is None or t.layout != ttnn.TILE_LAYOUT:
            return "dtype"
        # A plain-form g_out may be bfp8 (trimul_b8in writes it so): CB 5 takes g's format and
        # compute unpacks it into DEST like the bf16 tile, so b8in and T2 stack.
        # So may the moved x under `pair_x8t`: CB 0 takes x's format, the LN unpacks it. A bfp8 resid is
        # RFD4's stream16 z only (`pair_bfp8z`).
        if (t.dtype != ttnn.bfloat16
                and not (t is g and wg is None and t.dtype == ttnn.bfloat8_b)
                and not (t is wp and wg is None and lever("trimul_t2_w8") and t.dtype == ttnn.bfloat8_b)
                and not ((t is x or t is resid and (stream16 or (wg is None and lever("pair_bfp8z"))))
                         and copy is None and t.dtype == ttnn.bfloat8_b)):
            return "dtype"
        if t.memory_config() != ttnn.DRAM_MEMORY_CONFIG and not (
                (t is x or t is g) and t.memory_config() == ttnn.L1_MEMORY_CONFIG
                and (lever("pair_tail_small")
                     or (t is g and (T1_L1_OUTPUT == "g" or not _tt().is_wormhole()))
                     or (t is x and (T1_L1_BACK == "auto" or "y" in T1_L1_BACK)))):
            return "memcfg"
    return _t2_shape_why([int(d) for d in x.shape], [int(d) for d in x.padded_shape],
                         ln_w, ln_b, wp, g, resid, wg, res32=copy is not None or stream16)


def t2_key(kt, nt, res32=False):
    """Whether some T2 form serves the (kt, nt) key; `res32` admits the float32-stream form's keys."""
    lever = _tt().lever
    return ((kt, nt) in T2_KEYS or (t2_wide(kt, nt) and lever("trimul_t2w"))
            or ((kt, nt) in T2_RES32_KEYS and res32))


def _t2_shape_why(xs, xps, ln_w, ln_b, wp, g, resid, wg=None, res32=False):
    """T2's checks on everything but x's own dtype / memory: `xs` / `xps` are x's logical and padded
    shape in the [.., S, S, K] layout T2 reads (T2CM passes its channel-major x's shape permuted)."""
    if len(wp.shape) != 2:
        return "weight_shape"
    K, N = int(wp.shape[-2]), int(wp.shape[-1])
    kt, nt = _tiles(K), _tiles(N)
    if not t2_key(kt, nt, res32) or K % TILE or N % TILE:
        return f"key={kt}x{nt}"
    if xs[-1] != K or xps[-1] != K:
        return "act_k"
    if not (_vec_ok(ln_w, K) and _vec_ok(ln_b, K)):
        return "ln_params"
    if wg is not None and [int(d) for d in wg.shape] != [K, N]:
        return "gate_weight_shape"
    want = xs[:-1] + [N]
    g_want, g_pad = (want, tuple(xps[:-1]) + (N,)) if wg is None else (xs, tuple(xps))
    if [int(d) for d in g.shape] != g_want or [int(d) for d in resid.shape] != want:
        return "out_shape"
    if (tuple(g.padded_shape) != g_pad
            or tuple(resid.padded_shape) != tuple(xps[:-1]) + (N,)):
        return "padded_shape"
    TT = _tt()    # late: `tenstorrent` imports this module at its own import
    block = _t2_block(kt, nt)
    if block is None:
        return "block"
    mt = 1
    for d in xps[:-1]:
        mt *= d
    mt //= TILE
    if mt % block[0] or (block[0] * nt) % 4 or nt % block[4]:
        return f"m_tiles={mt}"
    return None


def _t2_tiles(kt, nt, Mb, gate=False, moved=None, extra=0, res32=False, grow=False, no_gb=False, wdt=ttnn.bfloat16):
    """bf16-tile equivalents of T2's circular buffers per core (an fp32 tile counts 2). The GATE
    form adds Wg and the double-buffered xb rows, and computes g single-buffered. `moved` = (Cp, P):
    T2m assembles one x row at a time (Kt tiles instead of 2 Mb Kt), plus the gather's two-tile
    input (two rows of Kt - Cp tiles with `grow`), the Cp prev tiles and the stage, (Kt - Cp) * 32 channel
    parts of 2048 / P bytes."""
    blk = Mb * nt
    wt = (1 + int(gate)) * kt * nt
    w_eq = -(-(wt * MG.tile_bytes(wdt)) // MG.tile_bytes(ttnn.bfloat16))
    bf16 = 2 * Mb * kt + w_eq + 2 * blk + Mb * kt + blk + 2 * blk + 2 * blk + (0 if no_gb else 2 * kt) + 1
    if gate:
        bf16 += 2 * Mb * kt - blk
    if moved is not None:
        cp, P = moved
        bf16 += kt - 2 * Mb * kt + (2 * (kt - cp) if grow else 2) + 2 * cp + -(-(kt - cp) * 32 // P)
    bf16 += ((extra & 1) + (extra >> 1 & 1)) * nt + (2 * nt if extra & 4 else 0)
    if res32:   # c_2 and c_7 float32, plus c_21 the bf16 copy
        bf16 += 6 * blk
    fp32 = 1 + 3 + 2 * kt
    return bf16 + 2 * fp32


def _extra_bits(ex):
    """compute_ln.cpp's EXTRA for `ex` = (bp, bg, mask, out), each a tensor or None."""
    return sum(b for b, t in zip((1, 2, 4, 8), ex or (None,) * 4) if t is not None)


def _t2_stats_tiles(kt, nt, Mb):
    """T2STATS's extra L1 in bf16 tiles: the block again (c_22), the stats scaler, 2 * Mb fp32 stats tiles, the fp32
    temporaries grown from kt to nt tiles, the staging page."""
    return Mb * nt + 1 + 4 * Mb + 4 * max(0, nt - kt) + 1


def _build_t2(x, ln_w, ln_b, wp, g, resid, grid, ckc, block, eps, wg=None, moved=None, ex=None, fold=False, rot=False,
              copy=None, stats=None, ln_batch=False, pace=(0, 0, 0), retile=None, retile_in=None, ln_fused=0, ln_blk=1,
              no_gb=False, fold_bias=False, retile_batch=False, rt_alias=False, drop_var=False,
              mr_alias=False, xc_p_alias=False, rt_alias_split=False, z_single=False, out_z_alias=False, z8_fp32=None, pk_pipe=1, pk_prefetch=0):
    """T2's program. `wg`: the GATE form. `moved` (T2m, and T2CM with c_off 0): see `fused_tail_ln`.
    `retile` (T2PK): the channel-major x the reader reads and compute re-tiles; `x` gives the moved shape and format.
    `ex` (moved only) = (bp, bg, mask, out), see `fused_tail_ln_cm`. `fold`: T2_FOLD, `wp` and `ln_b`
    already Wc and the bias tiles. `no_gb`: `wp` already has zero-bias LN gamma folded in float64."""
    import struct
    EXTRA = _extra_bits(ex)
    assert moved is not None or not EXTRA, "EXTRA is the moved reader's and writer's"
    Mb, sbw = block[0], block[4]
    K = int(wp.shape[-2])
    kt, nt = _tiles(K), _tiles(wp.shape[-1])
    gate = wg is not None
    res32 = copy is not None
    assert not (res32 and (moved is not None or fold)), "T2_RES32 is the plain or GATE form"
    no_gb = bool(no_gb) and not (gate or fold or moved is not None or res32 or EXTRA)
    fold_bias = bool(fold_bias) and no_gb
    defines = ([("T2_RES32", "1")] if res32 else []) + ([("T2STATS", "1")] if stats is not None else [])
    if no_gb:
        defines.append(("T2_LN_NO_GB", "1"))
    if fold_bias:
        defines.append(("T2_LN_FOLD_BIAS", "1"))
    is_wormhole = _tt().is_wormhole
    wh_t2_rne = env_flag("TT_BIO_WH_T2_RNE", False)
    wh_t2_z8_fp32 = env_flag("TT_BIO_WH_T2_Z8_FP32", False)
    if RES_RNE and (not is_wormhole() or wh_t2_rne) and not (gate or res32 or fold or EXTRA) and resid.dtype == ttnn.bfloat16:
        defines.append(("T2_RNE", "1"))
    if _t2_zw(kt, nt, x, resid=resid, retile=retile) and moved is None:
        defines.append(("T2_ZW", "1"))
    z8 = resid.dtype == ttnn.bfloat8_b      # pair_bfp8z: z in c_7 and the sum out of c_2 are bfp8
    if z8:
        defines.append(("T2_Z8", "1"))
        _z8_fpu = os.environ["TT_BIO_T2_Z8_FPU"] == "1" if "TT_BIO_T2_Z8_FPU" in os.environ else bool(T2_Z8_FPU)
        use_z8_fp32 = ((not is_wormhole() or wh_t2_z8_fp32) and not (fold or EXTRA) and not _z8_fpu) if z8_fp32 is None else bool(z8_fp32 and not (fold or EXTRA))
        if use_z8_fp32:
            defines.append(("T2_Z8_FP32", "1"))
    gx, gy = grid
    ncores = gx * gy
    mcast = _t2_mcast(kt, nt, gate, EXTRA, grid, _rows(x) if moved is None else int(x.padded_shape[-1]) ** 2)
    mc, sems = _mcast_args(x.device(), gx, gy) if mcast else ([], [])
    zw_on = _t2_zw(kt, nt, x, resid=resid, retile=retile) and moved is None
    out_z_alias = bool(out_z_alias) and not zw_on and not res32 and moved is None and stats is None
    z_depth = 1 if ((z_single or out_z_alias) and not zw_on and not res32 and moved is None) else 2
    if out_z_alias:
        defines.append(("T2_OUT_Z_ALIAS", "1"))
        sems = list(sems) + [ttnn.SemaphoreDescriptor(id=2, core_ranges=ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))]), initial_value=0)]
    me = lambda c: [int(c == 0)] if mcast else []  # noqa: E731
    grow = moved is not None and T2_GROW and _t2_grow_fits(kt, nt, Mb, gate, moved[1] // TILE, moved[2], EXTRA)
    stage_dbl = (moved is not None and T2_STAGE_DBL and not T2_SBIG
                 and _t2_stage_dbl_fits(kt, nt, Mb, gate, moved[1] // TILE, moved[2], EXTRA, grow))
    core_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    xpace, gpace, wpace = pace if moved is None else (0, 0, 0)
    if retile is not None:
        xpace = xpace if T2_XPACE is None else int(T2_XPACE)
        St = int(retile.shape[2]) // TILE
        defines.append(("T2_RETILE", str(St)))
        if retile_batch:
            defines.append(("T2_RETILE_BATCH", "1"))
        if rt_alias_split:
            defines.append(("T2_RT_ALIAS_SPLIT", "1"))
        elif rt_alias:
            defines.append(("T2_RT_ALIAS", "1"))
        if int(pk_pipe) > 1:
            defines.append(("T2_PK_PIPE", str(int(pk_pipe))))
        if int(pk_prefetch) > 0:
            defines.append(("T2_PK_PREFETCH", str(int(pk_prefetch))))
    if xpace:
        defines.append(("T2_XPACE", str(int(xpace))))
    if gpace:
        defines.append(("T2_GPACE", str(int(gpace))))
    if wpace:
        defines.append(("T2_WPACE", str(int(wpace))))
    if retile is not None:
        # T2PK: work is (b, it, jt) units of 32 row tiles, 32 / Mb blocks each.
        # When unsplit balance < 0.85 (e.g. 512 b1: 256 units on 120 cores = 71.1%), split the
        # remainder units across p_tail slices of 32 // p_tail rows each (512 b1 p=4 -> 94.8% util).
        units = int(retile.shape[0]) * St * St
        p_tail, _ = _t2pk_tail_split(units, ncores, Mb)
        if p_tail > 1:
            defines.append(("T2_RETILE_TAIL", "1"))
            base_u, rem = divmod(units, ncores)
            t_nrows = TILE // p_tail
            t_nb = t_nrows // Mb
            for c in range(ncores):
                u0 = c * base_u
                nb = base_u * TILE // Mb
                if c < rem * p_tail:
                    tu = ncores * base_u + (c // p_tail)
                    t_row0 = (c % p_tail) * t_nrows
                    tnb_c = t_nb
                else:
                    tu = t_row0 = tnb_c = 0
                cx, cy = c % gx, c // gx
                rd[cx][cy] = [u0, nb] + me(c) + [tu, t_row0, tnb_c]
                wr[cx][cy] = [u0, nb, tu, t_row0, tnb_c]
                cp[cx][cy] = [nb, t_row0, tnb_c]
        else:
            u0 = 0
            for c in range(ncores):
                n = units // ncores + (c < units % ncores)
                cx, cy = c % gx, c // gx
                nb = n * TILE // Mb   # arg 1 of all three kernels counts blocks, arg 0 is the first unit
                rd[cx][cy] = [u0, nb] + me(c)
                wr[cx][cy] = [u0, nb]
                cp[cx][cy] = [nb]
                u0 += n
            assert u0 == units, (u0, units)
    elif moved is None:
        mt = 1
        for d in [int(d) for d in x.padded_shape][:-1]:
            mt *= d
        mt //= TILE
        nb = mt // Mb
        b0 = 0
        for c in range(ncores):
            n = nb // ncores + (c < nb % ncores)
            cx, cy = c % gx, c // gx
            rd[cx][cy] = [b0 * Mb, n] + me(c)
            wr[cx][cy] = [b0 * Mb, n]
            cp[cx][cy] = [n]
            b0 += n
        assert b0 == nb, (b0, nb)
    else:
        # T2m: work is (it, jt, part) units of R = 32 / P rows i, R / Mb blocks each.
        chunk, c_off, P = moved
        St, Cp = int(chunk.shape[2]) // TILE, c_off // TILE
        units = St * St * P
        u0 = 0
        for c in range(ncores):
            n = units // ncores + (c < units % ncores)
            cx, cy = c % gx, c // gx
            rd[cx][cy] = [u0, n] + me(c)
            wr[cx][cy] = [u0, n]
            cp[cx][cy] = [n * (TILE // P) // Mb]
            u0 += n
        assert u0 == units, (u0, units)
    # 1/K as a packed bf16 pair (exact: K is a power of two) and eps as fp32 bits, as lnbw generates them.
    inv = struct.unpack("<I", struct.pack("<f", 1.0 / K))[0] >> 16
    scaler = (inv << 16) | inv
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    # T2STATS: 1/C over the output channels, truncated to bf16 as fused_in_ln's scaler (the bias T1's own stats carry)
    st_inv = struct.unpack("<I", struct.pack("<f", 1.0 / int(wp.shape[-1])))[0] >> 16
    st_scaler = [(st_inv << 16) | st_inv] if stats is not None else []
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    d = KERNEL_DIR.parent / "trimul_tail_res"
    ln_fused = int(ln_fused) if (ln_fused and not gate and not fold and moved is None and not EXTRA and stats is None) else 0
    if no_gb:
        ln_fused &= ~2
    ln_batch = bool((ln_batch or ln_fused) and (Mb > 1 or ln_fused) and not gate and not fold and moved is None and not EXTRA and stats is None)
    if ln_fused:
        defines = defines + [("T2_LN_FUSED", str(ln_fused)), ("T2_LN_EPS", f"0x{eps_bits:08x}u")]
    if moved is None:
        reader = ttnn.KernelDescriptor(
            kernel_source=str(d / "reader_ln.cpp"), source_type=src, core_ranges=core_grid,
            compile_time_args=[kt, nt, Mb, scaler, eps_bits, int(gate), T2_ABL] + acc(x if retile is None else retile) + acc(wp) + acc(g)
            + acc(resid) + acc(ln_w) + acc(ln_b) + acc(wg if gate else wp) + st_scaler,
            runtime_args=rd, common_runtime_args=[0] * (7 + len(mc)),
            defines=defines + ([("T2MCAST", "1")] if mcast else []) + ([("T2_ROT", "1")] if (retile is not None and rot) else []), config=ttnn.ReaderConfigDescriptor())
        writer = ttnn.KernelDescriptor(
            kernel_source=str(d / "writer.cpp"), source_type=src, core_ranges=core_grid,
            compile_time_args=[nt, Mb, 1, T2_ABL] + acc(resid) + acc(copy if res32 else resid)
            + (acc(stats) if stats is not None else []),
            runtime_args=wr, common_runtime_args=[0, 0, 0], defines=defines, config=ttnn.WriterConfigDescriptor())
    else:
        rd_gz = int(T2_RD_GZ) if stage_dbl else 0
        reader = ttnn.KernelDescriptor(
            kernel_source=str(d / "reader_moved.cpp"), source_type=src, core_ranges=core_grid,
            compile_time_args=[kt, nt, St, Cp, P, scaler, eps_bits, int(gate), EXTRA, Mb] + acc(chunk) + acc(x)
            + acc(wp) + acc(wg if gate else wp) + acc(ln_w) + acc(ln_b)
            + acc(ex[0] if EXTRA & 1 else wp) + acc(ex[1] if EXTRA & 2 else wp) + acc(g) + acc(resid),
            runtime_args=rd, common_runtime_args=[0] * (10 + len(mc)),
            defines=([("T2MCAST", "1")] if mcast else []) + ([("T2_ROT", "1")] if rot else []) + ([("T2STATS", "1")] if stats is not None else []) + _t2m_dm_defines(grow, stage_dbl, rd_gz),
            config=ttnn.ReaderConfigDescriptor())
        writer = ttnn.KernelDescriptor(
            kernel_source=str(d / "writer_moved.cpp"), source_type=src, core_ranges=core_grid,
            compile_time_args=[kt, nt, St, Mb, P, int(gate), EXTRA] + acc(g) + acc(resid)
            + acc(ex[2] if EXTRA & 4 else resid) + acc(ex[3] if EXTRA & 8 else resid)
            + (acc(stats) if stats is not None else []),
            runtime_args=wr, common_runtime_args=[0] * (5 if stats is not None else 4),
            defines=([("T2STATS", "1")] if stats is not None else []) + _t2m_dm_defines(False, False, rd_gz),
            config=ttnn.WriterConfigDescriptor())
    fid, approx, _, full = ckc
    ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=fid, math_approx_mode=approx, fp32_dest_acc_en=True,
                                        dst_full_sync_en=full, bfp8_pack_precise=z8)
    mmfid = t2_mm_fid(kt, nt, gate, resid=resid, retile=retile)
    if mmfid is not None:
        defines = defines + [("T2_MM_FID", str(mmfid.value))]
    psig = _t2_psig(gate, fold, res32, EXTRA, resid=resid, retile=retile is not None)
    if ln_batch:
        defines = defines + [("T2_LN_BATCH", "1")]
    elif ln_blk != 1 and kt % int(ln_blk) == 0:
        defines = defines + [("LN_BLK", str(int(ln_blk)))]
        if moved is not None and grow and int(ln_blk) >= 4:
            defines = defines + [("T2_XPOSE4", "1")]
    if T2_LN_FAST and not ln_fused:
        defines = defines + [("LN_FAST_MEAN", "1"), ("LN_FAST_VAR", "1")]
    if psig:
        defines = defines + [("T2_PSIG", "1")] + ([("T2_PSIG_FIRST", "1")] if _t2_psig_first(psig, retile) else [])
    if res32:   # the float32 z straight to DST: through srcA it would lose 13 mantissa bits
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[7] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = modes
    blk = Mb * nt
    f32 = ttnn.float32
    f32_b = MG.tile_bytes(f32)
    b16 = MG.tile_bytes(ttnn.bfloat16)
    ln_s = Mb if ln_batch else 1
    ln_k = Mb * kt if ln_batch else (max(kt, nt) if stats is not None else kt)
    tmp_k = Mb if (no_gb and ln_batch and (ln_fused & 1) and stats is None) else ln_k
    rt_alias_split = bool(rt_alias_split) and retile is not None and not fold and not gate and moved is None
    rt_alias = bool(rt_alias) and not rt_alias_split and retile is not None and not fold and not gate and moved is None
    drop_var = bool(drop_var) and ln_batch and bool(ln_fused & 1) and stats is None and not fold and not gate and moved is None and not EXTRA
    mr_alias = bool(mr_alias) and ln_batch and bool(ln_fused & 1) and stats is None and not fold and not gate and moved is None and not EXTRA
    xc_p_alias = bool(xc_p_alias) and not rt_alias_split and _t2pk_xc_p_alias_ok(
        kt, nt, Mb, psig, ln_batch, ln_fused, stats is not None, no_gb, rt_alias,
        fold=fold, gate=gate, moved=moved is not None, extra=EXTRA)
    if rt_alias_split:
        _c16_sz = max(ln_k * f32_b, TILE * b16)
        _c17_sz = max(tmp_k * f32_b, TILE * b16)
        defines = defines + [("T2_RM_WRAP_PAD", str((_c16_sz // b16) - TILE)),
                             ("T2_TZ_WRAP_PAD", str((_c17_sz // b16) - TILE))]
    if xc_p_alias:
        p_bytes = 2 * blk * b16
        rt_pad = (p_bytes // b16) - 2 * TILE
        xc_pad = (p_bytes // f32_b) - ln_k
        defines = defines + [("T2_XC_P_ALIAS", "1"), ("T2_RT_WRAP_PAD", str(rt_pad)),
                             ("T2_XC_WRAP_PAD", str(xc_pad))]
    elif rt_alias and is_wormhole():   # the pads are graded on Wormhole only
        c16_sz = max(ln_k * f32_b, 2 * TILE * b16)
        rt_pad = (c16_sz // b16) - 2 * TILE
        xc_pad = (c16_sz // f32_b) - ln_k
        if rt_pad > 0:
            defines = defines + [("T2_RT_WRAP_PAD", str(rt_pad))]
        if xc_pad > 0:
            defines = defines + [("T2_XC_WRAP_PAD", str(xc_pad))]
    compute = ttnn.KernelDescriptor(
        kernel_source=str(d / "compute_ln.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[kt, nt, Mb, sbw, _sigpoly(True, t2=True, resid=resid, retile=retile is not None), RNE, int(gate), int(moved is not None),
                           0 if moved is None else Cp, T2_ABL, EXTRA, int(fold)],
        runtime_args=cp, defines=defines,
        # fp32 DEST always: the LayerNorm statistics are packed to fp32 CBs and the 4-tile
        # epilogue fits half-sync fp32 DEST. The fidelity stays the caller's, so the GEMM is
        # computed as the incumbent projection computes it; the LN multiplies share it.
        config=ccfg)
    x_tiles = kt if moved is not None else (TILE * kt if retile is not None else 2 * Mb * kt)
    _z_fmt = f32 if res32 else resid.dtype
    _z_b = MG.tile_bytes(_z_fmt)
    cbs = [_cb_fmt(0, core_grid, x_tiles, ttnn.bfloat16 if moved is not None else x.dtype),
           _cb_fmt(1, core_grid, (1 + gate) * kt * nt, wp.dtype)]
    if out_z_alias:
        cbs.append(ttnn.CBDescriptor(
            total_size=blk * _z_b,
            core_ranges=core_grid,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=2, data_format=_z_fmt, page_size=_z_b),
                ttnn.CBFormatDescriptor(buffer_index=7, data_format=_z_fmt, page_size=_z_b),
            ]))
    else:
        cbs.append(_cb_fmt(2, core_grid, z_depth * blk, _z_fmt))
    cbs.append(_cb(3, core_grid, Mb * kt))
    f32_b = MG.tile_bytes(f32)
    if xc_p_alias:
        cbs.append(ttnn.CBDescriptor(
            total_size=2 * blk * b16,
            core_ranges=core_grid,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=4, data_format=ttnn.bfloat16, page_size=b16),
                ttnn.CBFormatDescriptor(buffer_index=16, data_format=f32, page_size=f32_b),
                ttnn.CBFormatDescriptor(buffer_index=28, data_format=ttnn.bfloat16, page_size=b16),
            ]))
    else:
        cbs.append(_cb(4, core_grid, blk))
    cbs.append(_cb_fmt(5, core_grid, (2 - gate) * blk, ttnn.bfloat16 if gate and moved is not None else g.dtype))
    if not out_z_alias:
        cbs.append(_cb_fmt(7, core_grid, z_depth * blk, _z_fmt))
    if not no_gb:
        cbs += [_cb(8, core_grid, kt), _cb(9, core_grid, kt)]
    elif fold_bias:
        cbs.append(_cb(9, core_grid, nt))
    cbs += [_cb(10, core_grid, 1),
            _cb_fmt(11, core_grid, 1, f32)]
    if mr_alias:
        cbs.append(ttnn.CBDescriptor(
            total_size=ln_s * f32_b,
            core_ranges=core_grid,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=12, data_format=f32, page_size=f32_b),
                ttnn.CBFormatDescriptor(buffer_index=14, data_format=f32, page_size=f32_b),
            ]))
    else:
        cbs.append(_cb_fmt(12, core_grid, ln_s, f32))
    if not drop_var:
        cbs.append(_cb_fmt(13, core_grid, ln_s, f32))
    if not mr_alias:
        cbs.append(_cb_fmt(14, core_grid, Mb if (fold or ln_batch) else 1, f32))
    if not xc_p_alias:
        if rt_alias_split:
            cbs.append(ttnn.CBDescriptor(
                total_size=max(ln_k * f32_b, TILE * b16),
                core_ranges=core_grid,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=16, data_format=f32, page_size=f32_b),
                    ttnn.CBFormatDescriptor(buffer_index=28, data_format=ttnn.bfloat16, page_size=b16),
                ]))
            cbs.append(ttnn.CBDescriptor(
                total_size=max(tmp_k * f32_b, TILE * b16),
                core_ranges=core_grid,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=17, data_format=f32, page_size=f32_b),
                    ttnn.CBFormatDescriptor(buffer_index=29, data_format=ttnn.bfloat16, page_size=b16),
                ]))
        elif rt_alias:
            cbs.append(ttnn.CBDescriptor(
                total_size=max(ln_k * f32_b, 2 * TILE * b16),
                core_ranges=core_grid,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=16, data_format=f32, page_size=f32_b),
                    ttnn.CBFormatDescriptor(buffer_index=28, data_format=ttnn.bfloat16, page_size=b16),
                ]))
        else:
            cbs.append(_cb_fmt(16, core_grid, ln_k, f32))
    if not rt_alias_split:
        cbs.append(_cb_fmt(17, core_grid, tmp_k, f32))
    if psig and not xc_p_alias:
        cbs.append(_cb_fmt(26, core_grid, blk, ttnn.bfloat16 if psig == 2 else f32))
    if stats is not None:
        cbs += [_cb_fmt(22, core_grid, blk, resid.dtype), _cb(23, core_grid, 1), _cb_fmt(24, core_grid, 2 * Mb, f32)]
        fmt = ttnn.CBFormatDescriptor(buffer_index=25, data_format=f32, page_size=256)
        cbs.append(ttnn.CBDescriptor(total_size=256, core_ranges=core_grid, format_descriptors=[fmt]))
    if gate:
        cbs.append(_cb(6, core_grid, 2 * Mb * kt))
    if res32:
        cbs.append(_cb(21, core_grid, 2 * blk))
    if moved is not None:
        cbs.append(_cb(15, core_grid, 2 * (kt - Cp) if grow else 2))
        if Cp:
            cbs.append(_cb(18, core_grid, 2 * Cp))
        stage = (kt - Cp) * TILE * 2 * (TILE // P) * TILE     # each channel's part: two faces' rows
        fmt = ttnn.CBFormatDescriptor(buffer_index=24, data_format=ttnn.bfloat16, page_size=stage)
        cbs.append(ttnn.CBDescriptor(total_size=(2 if stage_dbl else 1) * stage, core_ranges=core_grid, format_descriptors=[fmt]))
    if retile is not None:
        rin = T2PK_IN if retile_in is None else retile_in
        cbs.append(_cb_fmt(15, core_grid, TILE * rin, retile.dtype))
        if not rt_alias and not rt_alias_split:
            cbs += [_cb(28, core_grid, TILE), _cb(29, core_grid, TILE)]
    nbias = (EXTRA & 1) + (EXTRA >> 1 & 1)
    if nbias:
        cbs.append(_cb(19, core_grid, nbias * nt))
    if EXTRA & 4:
        cbs.append(_cb(20, core_grid, 2 * nt))
    return {"kernels": [reader, writer, compute], "cbs": cbs, "mc": mc, "sems": sems}


def _t2m_dm_defines(grow, stage_dbl=False, rd_gz=0):
    return [(k, str(int(v))) for k, v in (("T2_DMABL", T2_DMABL), ("T2_WOVERLAP", int(T2_WOVERLAP)),
                                          ("T2_STAGE_DBL", int(stage_dbl)), ("T2_RD_GZ", int(rd_gz)),
                                          ("T2_GROW", grow), ("T2_S1K", T2_S1K),
                                          ("T2_SBIG", T2_SBIG), ("T2_SSTR", T2_SSTR)) if v]


def _t2_stage_dbl_fits(kt, nt, Mb, gate, cp, P, extra, grow):
    TT = _tt()
    extra_stage = -(-(kt - cp) * 32 // P)
    return ((_t2_tiles(kt, nt, Mb, gate, (cp, P), extra, grow=grow) + extra_stage) * MG.tile_bytes(ttnn.bfloat16)
            <= 0.85 * TT._l1_bank_bytes())


def _t2_grow_fits(kt, nt, Mb, gate, cp, P, extra):
    TT = _tt()
    return (_t2_tiles(kt, nt, Mb, gate, (cp, P), extra, grow=True) * MG.tile_bytes(ttnn.bfloat16)
            <= 0.85 * TT._l1_bank_bytes())


def t2m_parts(kt, nt, Mb, gate, cp, min_parts=1, extra=0):
    """Row parts per (it, jt) block for T2m: the fewest (>= min_parts) whose stage fits beside T2's
    buffers, or None. Fewer parts read each channel tile in fewer, longer pieces."""
    TT = _tt()
    for P in (p for p in (1, 2, 4) if p >= min_parts):
        if ((TILE // P) % Mb == 0 and _t2_tiles(kt, nt, Mb, gate, (cp, P), extra) * MG.tile_bytes(ttnn.bfloat16)
                <= 0.85 * TT._l1_bank_bytes()):
            return P
    return None


def t2m_eligible(x_chunk, x, c_off, own_switch=False):
    """None when T2m can read `x` as the einsum left it: `x_chunk` a bf16 channel-major
    [1, C, N, N] DRAM chunk that ends the channels of `x` ([1, N, N, K], channels [0, c_off) already
    moved there), else the reason."""
    if not (own_switch or T2M or _lever("trimul_t2m")):
        return "off"
    cs, xs = [int(d) for d in x_chunk.shape], [int(d) for d in x.shape]
    if len(cs) != 4 or cs[0] != 1 or cs[2] != cs[3] or cs[2] % TILE or cs[1] % TILE:
        return "chunk_shape"
    if xs != [1, cs[2], cs[2], c_off + cs[1]] or c_off % TILE:
        return "x_shape"
    if (x_chunk.dtype != ttnn.bfloat16 or x_chunk.layout != ttnn.TILE_LAYOUT
            or x_chunk.memory_config() != ttnn.DRAM_MEMORY_CONFIG):
        return "chunk_dtype"
    return None


_TT_MOD = None


def _tt_mod():
    global _TT_MOD
    if _TT_MOD is None:
        tt = _tt()
        _TT_MOD = tt
    return _TT_MOD


def _lever(name):
    return _tt_mod().lever(name)


def _t1_exp_swar() -> bool:
    """`TT_BIO_T1_EXP_SWAR`, defaulting to RFD4's Wormhole lever `t1_exp_swar`.

    T1's gather transposes the bfp8 exponents with SWAR word ops instead of the byte loop. Bit-exact
    (op-level `maxd=0.0`): the same bytes land in the same places. Read through one predicate because
    `_build_t1` compiles the define and `_t1_launches` keys the program cache on it; two readings would
    let a defaulted-on run reuse a program built without the define.
    """
    return env_flag("TT_BIO_T1_EXP_SWAR", _lever("t1_exp_swar"))


def _t1_il32_one_pkt() -> bool:
    """`TT_BIO_T1_IL32_OP` (opt-in): T1's IL32 bfp8 tile write as one packet. One predicate for the
    same reason as `_t1_exp_swar`: `_build_t1` compiles the define and `_t1_launches` keys the program
    cache on it."""
    return env_flag("TT_BIO_T1_IL32_OP", False)


T2_MV_CACHE = False
_T2_MV_CACHE = {}
def _t2_free_l1(dev):
    if T2_MV_CACHE or env_flag("TT_BIO_T2_MV_CACHE", False):
        k = dev.id()
        v = _T2_MV_CACHE.get(k)
        if v is None:
            v = int(ttnn.get_memory_view(dev, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank)
            _T2_MV_CACHE[k] = v
        return v
    return int(ttnn.get_memory_view(dev, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank)
def _cb_room(TT):
    """Per-core bytes T2's static circular buffers may take now: 0.85 of the L1 bank, and no more than the largest free
    run, since a pair-sized tensor a caller left in L1 sits where the buffers would grow. At c_z 512 the one-row block's
    1.07 MB clashed with a 256-token pair tensor's 0.6 MB per bank (program.cpp:1052); c_z 384's blocks fit beside it."""
    free = _t2_free_l1(TT.get_device())
    return min(0.85 * TT._l1_bank_bytes(), int(free))


def fused_tail_ln(x, ln_w, ln_b, wp, g, resid, ckc, grid, eps=1e-5, wg=None, moved=None, copy=None,
                  stream16=False, stats=None, xcm=None, no_gb=False, rot=False, fold_bias=False):
    """`resid += (layer_norm(x; ln_w, ln_b, eps) @ wp) * sigmoid(g)` in one kernel (with `wg`:
    `* sigmoid(g @ wg)`, g the trimul's input norm), `resid`
    written in place and returned (the caller's `_add_input` then sees `u is x`). None when T2 is
    off or does not cover the call; nothing has been touched then. `x` is not deallocated.
    `moved` = (x_chunk, c_off) is T2m: x's channels from c_off on are still in the einsum's
    channel-major chunk and are read from there (`x` holds only [0, c_off), and its shape).
    `copy` (T2_RES32, not with `moved`): `resid` is a float32 stream, the sum is one float32 rounding of
    resid + update written over it, and its bf16 rounding over `copy`; returns `resid`. `stream16` (not with `copy`):
    `resid` is RFD4's bf16 pair stream, the plain form admitted at the T2_RES32 keys (see `t2_eligible`).
    `stats` (stream16 only): a ROW_MAJOR float32 [B, S, S/32, 64] tensor the program also fills with the LayerNorm row
    statistics of the written `resid` at `eps` (per 32-row tile 32 means, then 32 rsqrt(var + eps)), which the next
    trimul's T1 reads in place of computing them (`fused_in_ln(stats=)`). Where this form cannot write them (`fold`),
    the call returns None and nothing is touched.
    `xcm` (T2PK, the `trimul_t2pk` lever): x is still the einsum's channel-major [B, K, S, S] `xcm` and the program
    re-tiles it as `permute_back_pk` would (`t2pk_eligible`); `x` is the move's unwritten destination, read for its
    shape and format only. None where T2PK declines; the caller moves x then."""
    ops = _ops()
    if ops.taping() or dest_guard.exposed_args(ckc):
        T2_STATS[1] += 1
        return None
    why = t2_eligible(x, ln_w, (ln_w if fold_bias else ln_b), wp, g, resid, wg, copy, stream16 and copy is None) or (
        "res32_moved" if copy is not None and moved is not None else None)
    if why is not None:
        T2_STATS[1] += 1
        if why != "off":
            REJECTS[("t2:" + why, "x".join(str(int(d)) for d in x.padded_shape))] = \
                REJECTS.get(("t2:" + why, "x".join(str(int(d)) for d in x.padded_shape)), 0) + 1
        return None
    TT = _tt()
    kt, nt = _tiles(wp.shape[-2]), _tiles(wp.shape[-1])
    block = _t2_block(kt, nt)
    P = None
    if moved is not None:
        why = t2m_eligible(moved[0], x, moved[1]) or ("g_dtype" if g.dtype != ttnn.bfloat16 else None)
        P = None if why else t2m_parts(kt, nt, block[0], wg is not None, moved[1] // TILE)
        if P is None:
            T2M_STATS[1] += 1
            if why != "off":
                why = why or "l1"
                T2M_WHY[why] = T2M_WHY.get(why, 0) + 1
            T2_STATS[1] += 1
            return None
    retile = None
    retile_in = T2PK_IN
    retile_batch = _t2_wh_z8_lever("t2_retile_batch", resid, T2_RETILE_BATCH)
    pk_retile = (int(xcm.shape[2]) // TILE) if (xcm is not None and len(xcm.shape) == 4) else None
    bh_t2_ok = _t2_bh_retile_ok(pk_retile)
    wh_h3_m4 = _t2_wh_h3_m4_ok(resid=resid, retile=xcm)
    bh_v3 = _t2_bh_v3_ok(resid=resid, retile=xcm)
    rt_alias_split = bool(T2_RT_ALIAS_SPLIT or env_flag("TT_BIO_T2_RT_ALIAS_SPLIT", False))
    out_z_alias = (bool(T2_OUT_Z_ALIAS or env_flag("TT_BIO_T2_OUT_Z_ALIAS", False))
                   and moved is None and copy is None and stats is None and not _t2_zw(kt, nt, x, resid=resid, retile=xcm))
    z_single = ((bool(T2_Z_SINGLE or env_flag("TT_BIO_T2_Z_SINGLE", False)) or out_z_alias)
                and moved is None and copy is None and not _t2_zw(kt, nt, x, resid=resid, retile=xcm))
    rt_alias = bool(T2_RT_ALIAS or wh_h3_m4 or bh_v3 or (_lever("t2_rt_alias") and bh_t2_ok)) and not rt_alias_split
    drop_var = bool(T2_DROP_VAR or wh_h3_m4 or bh_v3 or (_lever("t2_rt_alias") and bh_t2_ok))
    mr_alias = bool(T2_MR_ALIAS or wh_h3_m4 or bh_v3)
    xc_p_alias = bool(T2_XC_P_ALIAS or wh_h3_m4 or bh_v3) and not rt_alias_split
    no_gb = bool(no_gb) and wg is None and moved is None and copy is None
    fold_bias = bool(fold_bias) and no_gb
    if fold_bias and not _vec_ok(ln_b, int(wp.shape[-1])):
        T2_STATS[1] += 1
        return None
    psig = _t2_psig(wg is not None, False, copy is not None, 0, resid=resid, retile=xcm is not None)
    if xcm is not None:
        why = t2pk_eligible(xcm, x, kt, 1, wg, moved, copy)
        if why is not None:
            T2PK_WHY[why] = T2PK_WHY.get(why, 0) + 1
            T2_STATS[1] += 1
            return None
        retile = int(xcm.shape[2]) // TILE
        # T2PK uses exact CB byte accounting (bfp8 x/g + psig + optional ln_batch) and requires Mb >= 2 and
        # unit balance >= 0.85 unless T2PK_MB is forced (352 b4: 484 units on 72 cores, bal 0.960, Mb=2 wins;
        # 352 b1: 121 units, bal 0.840, bf16 x -> Mb=1, declines cleanly to permute_back_pk + T2).
        ncores = grid[0] * grid[1]
        nu = int(xcm.shape[0]) * retile * retile
        if T2PK_MB is None:
            unsplit_bal = nu / (((nu + ncores - 1) // ncores) * ncores)
            if unsplit_bal < T2PK_MIN_BAL:
                # Defer exact tail-split balance check until Mb is selected below.
                pass
        all_dram = (g.memory_config() == ttnn.DRAM_MEMORY_CONFIG and resid.memory_config() == ttnn.DRAM_MEMORY_CONFIG)
        _free_l1 = _t2_free_l1(TT.get_device())
        pk_limit = min(int(0.91 * TT._l1_bank_bytes()) if all_dram else int(0.85 * TT._l1_bank_bytes()), _free_l1)
        mbs = _t2pk_mbs(block, bh_t2_ok, wh_h3_m4=wh_h3_m4, wdt=wp.dtype)
        ins = (_t2pk_ins(bh_t2_ok, pk_retile, bh_v3=True) if bh_v3
               else ((1,) if (T2PK_IN == 1 or (_lever("t2_pk_in1") and bh_t2_ok)) else ((2, 1) if (_lever("t2_pk_in2") and bh_t2_ok) else _t2pk_ins(bh_t2_ok, pk_retile))))
        picked = None
        exact_mb_cb = env_flag("TT_BIO_T2PK_EXACT_MB_CB", bool(T2PK_EXACT_MB_CB))
        batch_pk = int(x.padded_shape[0]) if len(x.padded_shape) == 4 else 1
        psig_pk = _t2_psig(wg is not None, False, copy is not None, 0, resid=resid, retile=True)
        for mb in mbs:
            if TILE % mb or (mb * nt) % 4:
                continue
            if T2PK_MB is None and _t2pk_tail_split(nu, ncores, mb)[1] < T2PK_MIN_BAL:
                continue
            lb_mb = False
            lf_mb = 0
            if exact_mb_cb:
                lb_mb = _t2_ln_batch_on(kt, nt, mb, wg is not None, False, moved, 0, stats, pk_limit,
                                        psig=psig_pk, batch=batch_pk, check_room=False)
                lf_mb = _t2_ln_fused(lb_mb, retile, wg is not None, False, moved, 0, stats)
                if no_gb:
                    lf_mb &= ~2
            for rin in ins:
                cb_b = _t2pk_cb_bytes(kt, nt, mb, x.dtype, g.dtype, resid.dtype, psig=psig, ln_batch=lb_mb,
                                      stats=stats is not None, pk_in=rin, no_gb=no_gb, ln_fused=lf_mb,
                                      rt_alias=rt_alias, drop_var=(drop_var if exact_mb_cb else False),
                                      fold_bias=fold_bias, mr_alias=mr_alias, xc_p_alias=xc_p_alias,
                                      rt_alias_split=rt_alias_split, z_single=z_single, out_z_alias=out_z_alias,
                                      wdt=wp.dtype)
                if cb_b <= pk_limit:
                    picked = (mb, rin, cb_b)
                    break
            if picked is not None:
                break
        if picked is None:
            if T2PK_MB is None and not any(_t2pk_tail_split(nu, ncores, mb)[1] >= T2PK_MIN_BAL for mb in mbs if TILE % mb == 0 and (mb * nt) % 4 == 0):
                T2PK_WHY["balance"] = T2PK_WHY.get("balance", 0) + 1
                T2_STATS[1] += 1
                return None
            T2PK_WHY["l1"] = T2PK_WHY.get("l1", 0) + 1
            T2_STATS[1] += 1
            k = ("t2:l1", "x".join(str(int(d)) for d in x.padded_shape))
            REJECTS[k] = REJECTS.get(k, 0) + 1
            return None
        block = (picked[0], block[1], block[2], min(block[3], picked[0]), block[4])
        retile_in = picked[1]
        tiles = -(-picked[2] // MG.tile_bytes(ttnn.bfloat16))
    else:
        room = _cb_room(TT)
        tiles = (_t2_tiles(kt, nt, block[0], wg is not None, (moved[1] // TILE, P), wdt=wp.dtype) if moved is not None
                 else _t2_tiles(kt, nt, block[0], wg is not None, res32=copy is not None, no_gb=no_gb, wdt=wp.dtype))
        if tiles * MG.tile_bytes(ttnn.bfloat16) > room:
            T2_STATS[1] += 1
            k = ("t2:l1", "x".join(str(int(d)) for d in x.padded_shape))
            REJECTS[k] = REJECTS.get(k, 0) + 1
            return None
    fold = (T2_FOLD or TT.lever("trimul_t2fold")) and moved is None and wg is not None and kt == nt and copy is None
    if stats is not None and retile is None and (not stream16 or copy is not None or moved is not None or fold or (
            tiles + _t2_stats_tiles(kt, nt, block[0])) * MG.tile_bytes(
            ttnn.bfloat16) > 0.85 * TT._l1_bank_bytes()):
        T2_STATS[1] += 1
        return None
    if fold:
        wp, ln_b = _fold_weights(wp, ln_w, ln_b)
    psig = _t2_psig(wg is not None, fold, copy is not None, 0, resid=resid, retile=xcm is not None)
    batch = int(x.padded_shape[0]) if len(x.padded_shape) == 4 else 1
    if retile is not None:
        # T2PK checks exact CB bytes via _t2pk_cb_bytes below (accounting for bfp8, no_gb, rt_alias, drop_var);
        # skip _t2_ln_batch_on's conservative bf16 non-retile estimate when those opt-ins are active so Mb=4
        # does not silently fall back to ln_batch=False.
        exact_pk_room = bool(no_gb or rt_alias or rt_alias_split or drop_var or mr_alias or xc_p_alias or out_z_alias)
        ln_batch = _t2_ln_batch_on(kt, nt, block[0], wg is not None, fold, moved, 0, stats, pk_limit,
                                   psig=psig, batch=batch, check_room=not exact_pk_room)
        ln_fused_cand = _t2_ln_fused(ln_batch, retile, wg is not None, fold, moved, 0, stats)
        if no_gb:
            ln_fused_cand &= ~2
        if ln_batch and _t2pk_cb_bytes(kt, nt, block[0], x.dtype, g.dtype, resid.dtype, psig=psig, ln_batch=True,
                                       stats=stats is not None, pk_in=retile_in, no_gb=no_gb,
                                       ln_fused=ln_fused_cand, rt_alias=rt_alias, drop_var=drop_var,
                                       fold_bias=fold_bias, mr_alias=mr_alias, xc_p_alias=xc_p_alias,
                                       rt_alias_split=rt_alias_split, z_single=z_single, out_z_alias=out_z_alias,
                                       wdt=wp.dtype) > pk_limit:
            if retile_in > 1 and _t2pk_cb_bytes(kt, nt, block[0], x.dtype, g.dtype, resid.dtype, psig=psig,
                                                ln_batch=True, stats=stats is not None, pk_in=1, no_gb=no_gb,
                                                ln_fused=ln_fused_cand, rt_alias=rt_alias, drop_var=drop_var,
                                                fold_bias=fold_bias, mr_alias=mr_alias, xc_p_alias=xc_p_alias,
                                                rt_alias_split=rt_alias_split, z_single=z_single, out_z_alias=out_z_alias,
                                                wdt=wp.dtype) <= pk_limit:
                retile_in = 1
            else:
                ln_batch = False
    else:
        ln_batch = _t2_ln_batch_on(kt, nt, block[0], wg is not None, fold, moved, 0, stats, room, psig=psig, batch=batch)
    ln_fused = _t2_ln_fused(ln_batch, retile, wg is not None, fold, moved, 0, stats)
    if no_gb:
        ln_fused &= ~2
    rt_alias = bool(rt_alias) and retile is not None and not fold and wg is None and moved is None
    drop_var = bool(drop_var) and ln_batch and bool(ln_fused & 1) and stats is None and not fold and wg is None and moved is None
    mr_alias = bool(mr_alias) and ln_batch and bool(ln_fused & 1) and stats is None and not fold and wg is None and moved is None
    xc_p_alias = bool(xc_p_alias) and _t2pk_xc_p_alias_ok(
        kt, nt, block[0], psig, ln_batch, ln_fused, stats is not None, no_gb, rt_alias,
        fold=fold, gate=wg is not None, moved=moved is not None, extra=0)
    sbw = (int(T2_SBW) if T2_SBW is not None
           else (4 if (kt, nt) in ((8, 12), (8, 8)) and nt % 4 == 0
                 and (((kt, nt) == (8, 12)
                       and (_t2_wh_z8_lever("t2_sbw4", resid)
                            or (TT.is_wormhole() and ln_batch and not ln_fused)
                            or (not TT.is_wormhole() and TT.lever("trimul_ln_fused"))))
                      or ((kt, nt) == (8, 8) and _lever("t2_sbw4"))) else None))
    if sbw is not None and 1 <= sbw <= 4 and nt % sbw == 0:
        block = (*block[:4], sbw)
    ln_blk = _t2_ln_blk()
    pace = _t2_pace(kt, nt, x, g, moved, psig=psig, retile=xcm, resid=resid)
    pk_pipe = (int(T2_PK_PIPE)
               if (retile is not None and int(T2_PK_PIPE) > 1
                   and retile_in % int(T2_PK_PIPE) == 0 and kt % int(T2_PK_PIPE) == 0)
               else 1)
    pk_prefetch = (min(int(T2_PK_PREFETCH), int(retile_in), kt)
                   if (retile is not None and int(T2_PK_PREFETCH) > 0 and int(retile_in) >= 1)
                   else 0)
    if pk_prefetch and pk_prefetch % pk_pipe != 0:
        pk_prefetch = 0
    z_retile = pk_retile if pk_retile is not None else (
        (int(resid.shape[2]) // TILE) if (getattr(resid, "shape", None) is not None and len(resid.shape) == 4) else None
    )
    z8_fp32_opt = (
        (False if (_lever("t2_z8_fpu") and _t2_bh_v2_hi_ok(z_retile)) else None)
        if T2_Z8_FP32 is None
        else T2_Z8_FP32
    )
    spec = lambda t: (str(t.padded_shape), t.dtype, t.memory_config())
    key = ("t2", spec(x), spec(wp), spec(g), resid.dtype, spec(ln_w), spec(ln_b), wg is not None, tuple(grid),
           ckc, float(eps), _sigpoly(True, t2=True, resid=resid, retile=xcm is not None),
           RNE, RES_RNE, T2_ABL, psig, _t2_psig_first(psig, xcm), ln_batch, ln_fused, ln_blk, pace,
           T2_DMABL, T2_GROW, T2_S1K, T2_SBIG, T2_SSTR, _t2_zw(kt, nt, x, resid=resid, retile=xcm), tuple(block),
           None if moved is None else (spec(moved[0]), moved[1], P), fold, copy is not None,
           _t2_mcast(kt, nt, wg is not None, 0, grid, _rows(x)), t2_mm_fid(kt, nt, wg is not None, resid=resid, retile=xcm), stats is not None,
           None if xcm is None else (spec(xcm), retile_in, retile_batch, rt_alias, pk_pipe, pk_prefetch, bool(rot),
                                    _t2pk_tail_split(int(xcm.shape[0]) * (int(xcm.shape[2]) // TILE) ** 2,
                                                     grid[0] * grid[1], block[0])[0]),
           bool(no_gb), bool(fold_bias), bool(drop_var), bool(mr_alias), bool(xc_p_alias), bool(rt_alias_split),
           bool(z_single), bool(out_z_alias),
           bool(T2_LN_FAST), bool(T2_WOVERLAP), bool(T2_STAGE_DBL), int(T2_RD_GZ),
           None if z8_fp32_opt is None else bool(z8_fp32_opt),
           env_flag("TT_BIO_WH_T2_RNE", False),
           env_flag("TT_BIO_WH_T2_Z8_FP32", False))
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build_t2(x, ln_w, ln_b, wp, g, resid, grid, ckc, block, eps, wg,
                                        None if moved is None else (moved[0], moved[1], P), fold=fold, copy=copy,
                                        stats=stats, ln_batch=ln_batch, pace=pace, retile=xcm, retile_in=retile_in,
                                        ln_fused=ln_fused, ln_blk=ln_blk, no_gb=no_gb, fold_bias=fold_bias,
                                        retile_batch=retile_batch, rt_alias=rt_alias, drop_var=drop_var,
                                        mr_alias=mr_alias, xc_p_alias=xc_p_alias, rt_alias_split=rt_alias_split,
                                        z_single=z_single, out_z_alias=out_z_alias,
                                        rot=bool(rot) if xcm is not None else False,
                                        z8_fp32=z8_fp32_opt, pk_pipe=pk_pipe, pk_prefetch=pk_prefetch)
    wg_ = wg if wg is not None else wp
    dev = x.device()
    if moved is None:
        r_addrs = ((x if xcm is None else xcm).buffer_address(), wp.buffer_address(), g.buffer_address(),
                   resid.buffer_address(), ln_w.buffer_address(), ln_b.buffer_address(), wg_.buffer_address())
        w_addrs = (resid.buffer_address(), (resid if copy is None else copy).buffer_address(),
                   stats.buffer_address() if stats is not None else 0)
    else:
        # reader_moved.cpp takes 10 buffer args (bp, bg at 6, 7; sg, sz at 8, 9) and weight_mcast::send<10>/receive<10>
        # reads mc at 10..15; omitting unused slots shifted mc early and hung T2MCAST.
        wp_addr = wp.buffer_address()
        res_addr = resid.buffer_address()
        r_addrs = (moved[0].buffer_address(), x.buffer_address(), wp_addr,
                   wg_.buffer_address(), ln_w.buffer_address(), ln_b.buffer_address(),
                   wp_addr, wp_addr, g.buffer_address(), res_addr)
        w_addrs = (g.buffer_address(), res_addr, res_addr, res_addr)
    addrs = (r_addrs, w_addrs)
    mpd = MG.bound_mpd(entry, dev, addrs)
    if mpd is None:
        pd, pks = MG.descriptor(entry)
        pks[0].common_runtime_args = list(r_addrs) + entry["mc"]
        pks[1].common_runtime_args = list(w_addrs)
        mpd = MG.remember_bound_mpd(entry, dev, addrs, pd)
    ttnn.generic_op([x, wp, g, ln_w, ln_b] + ([] if copy is None else [copy]) + [resid] + ([wg] if wg is not None else [])
                    + ([moved[0]] if moved is not None else []) + ([stats] if stats is not None else [])
                    + ([xcm] if xcm is not None else []), mpd)
    T2_STATS[0] += 1
    if moved is not None:
        T2M_STATS[0] += 1
    if xcm is not None:
        T2PK_STATS[0] += 1
    return resid


# T2PK (the `trimul_t2pk` lever, in no set): T2 reads the einsum's channel-major x [B, K, S, S] itself and the compute
# re-tiles it the way `permute_back_pk` does (packer untilize of 32 channel tiles, tilize a page, transpose in the
# unpacker; compute_ln.cpp T2_RETILE), so the move back and its x write and re-read never run. T2CM and T2m did the same
# job with a NOC gather and one transpose a DST round and lost to the move on Wormhole (state/rfn/WH-FUSE.md section 2).
# Same bits as move + T2: the re-tile is a copy through a 16-bit dest and the tile is packed in the moved x's format.
T2PK_STATS = [0]
T2PK_WHY = {}
# Channel blocks (32 tiles each) of the next unit the reader may stage ahead in c_15. A/B knob, bit-identical.
T2PK_IN = 2
# Bench knobs: force T2PK's Mb (None = largest fitting of (block[0], 1)) or T2's matmul subblock width SBW (None = block[4]).
T2PK_MB = None


def _t2pk_mbs(block, bh_t2_ok: bool, wh_h3_m4: bool = False, wdt=ttnn.bfloat16) -> tuple[int, ...]:
    if T2PK_MB is not None:
        return (T2PK_MB,)
    if block is None:
        return ()
    if (wh_h3_m4 or (_lever("t2_pk_mb4") and bh_t2_ok)) and block[0] < 4:
        base = (4, block[0], 2) if block[0] > 2 else (4, 2)
    elif block[0] > 2:
        base = (block[0], 2)
    else:
        base = (block[0],) if block[0] >= 2 else ()
    if wdt == ttnn.bfloat8_b and 1 not in base:
        return base + (1,)
    return base


T2PK_TAIL_SPLIT = None  # None = auto (split remainder units when unsplit balance < 0.85); int = force (1, 2, 4, 8)
# Minimum unit balance required for T2PK (default 0.85; opt-in TT_BIO_T2PK_MIN_BAL=0.84 unlocks WH 352 b1: 121/144=0.8403).
T2PK_MIN_BAL = float(os.environ.get("TT_BIO_T2PK_MIN_BAL", "0.85"))
T2_SBW = None


def _t2pk_tail_split(units: int, ncores: int, Mb: int) -> tuple[int, float]:
    """Return ``(p_tail, balance)`` for T2PK unit scheduling on ``ncores``.

    Leaves shapes with unsplit balance >= 0.85 untouched (``p_tail=1``). When unsplit balance
    is < 0.85 and remainder units fit split across ``ncores`` in whole ``Mb``-row blocks, picks
    the highest-balance factor in ``(4, 2)`` (or ``(8, 4, 2)`` when ``Mb <= 2``).
    """
    unsplit = units / (((units + ncores - 1) // ncores) * ncores)
    base_u, rem = divmod(units, ncores)
    if rem == 0 or (T2PK_TAIL_SPLIT is None and unsplit >= 0.85):
        return 1, unsplit
    cands = (int(T2PK_TAIL_SPLIT),) if T2PK_TAIL_SPLIT is not None else ((8, 4, 2) if Mb <= 2 else (4, 2))
    best_p, best_bal = 1, unsplit
    for p in cands:
        if p <= 1:
            continue
        if TILE % (p * Mb) == 0 and rem * p <= ncores:
            bal = (units * TILE) / ((base_u * TILE + TILE // p) * ncores)
            if bal > best_bal or T2PK_TAIL_SPLIT is not None:
                best_p, best_bal = p, bal
                if T2PK_TAIL_SPLIT is not None:
                    return best_p, best_bal
    return best_p, best_bal


def t2pk_would_serve(batch: int, H: int, kt: int, nt: int, grid, xdt, g, resid, no_gb: bool = False,
                     fold_bias: bool = False, check_free_l1: bool = False, wdt=ttnn.bfloat16) -> bool:
    """Pure-host pre-check before `bmm_res`: True when T2PK will accept `[batch, kt*32, H, H]` of `xdt`."""
    if not (T2PK or _lever("trimul_t2pk")):
        return False
    if H % TILE or H < MIN_N:
        return False
    retile = H // TILE
    ncores = grid[0] * grid[1]
    nu = batch * retile * retile
    TT = _tt()
    block = _t2_block(kt, nt)
    if block is None:
        return False
    bh_t2_ok = _t2_bh_retile_ok(retile)
    bh_v3 = _t2_bh_v3_ok(resid=resid, retile=True)
    wh_h3_m4 = _t2_wh_h3_m4_ok(resid=resid, retile=True)
    mbs = _t2pk_mbs(block, bh_t2_ok, wh_h3_m4=wh_h3_m4, wdt=wdt)
    ins = (_t2pk_ins(bh_t2_ok, retile, bh_v3=True) if bh_v3
           else ((1,) if (T2PK_IN == 1 or (_lever("t2_pk_in1") and bh_t2_ok)) else ((2, 1) if (_lever("t2_pk_in2") and bh_t2_ok) else _t2pk_ins(bh_t2_ok, retile))))
    psig = _t2_psig(False, False, False, 0, resid=resid, retile=True)
    rt_alias_split = bool(T2_RT_ALIAS_SPLIT or env_flag("TT_BIO_T2_RT_ALIAS_SPLIT", False))
    out_z_alias = bool(T2_OUT_Z_ALIAS or env_flag("TT_BIO_T2_OUT_Z_ALIAS", False)) and not _t2_zw(kt, nt, resid, resid=resid)
    z_single = (bool(T2_Z_SINGLE or env_flag("TT_BIO_T2_Z_SINGLE", False)) or out_z_alias) and not _t2_zw(kt, nt, resid, resid=resid)
    rt_alias = bool(T2_RT_ALIAS or bh_v3 or wh_h3_m4 or (_lever("t2_rt_alias") and bh_t2_ok)) and not rt_alias_split
    exact_mb_cb = env_flag("TT_BIO_T2PK_EXACT_MB_CB", bool(T2PK_EXACT_MB_CB))
    all_dram = (g.memory_config() == ttnn.DRAM_MEMORY_CONFIG and resid.memory_config() == ttnn.DRAM_MEMORY_CONFIG)
    cap = int(0.91 * TT._l1_bank_bytes()) if all_dram else _cb_room(TT)
    if check_free_l1:
        cap = min(cap, _t2_free_l1(TT.get_device()))
    for mb in mbs:
        if not (TILE % mb == 0 and (mb * nt) % 4 == 0):
            continue
        if not (T2PK_MB is not None or _t2pk_tail_split(nu, ncores, mb)[1] >= T2PK_MIN_BAL):
            continue
        lb_mb = _t2_ln_batch_on(kt, nt, mb, False, False, None, 0, None, cap, psig=psig, batch=batch, check_room=False) if exact_mb_cb else False
        lf_mb = (_t2_ln_fused(lb_mb, retile, False, False, None, 0, None) & (~2 if no_gb else ~0)) if exact_mb_cb else 0
        for rin in ins:
            if _t2pk_cb_bytes(kt, nt, mb, xdt, g.dtype, resid.dtype,
                              psig=psig, ln_batch=lb_mb, stats=False, pk_in=rin, no_gb=no_gb,
                              ln_fused=lf_mb, drop_var=(bool(T2_DROP_VAR or bh_v3 or wh_h3_m4) if exact_mb_cb else False),
                              mr_alias=(bool(T2_MR_ALIAS or bh_v3 or wh_h3_m4) if exact_mb_cb else False),
                              xc_p_alias=(bool(T2_XC_P_ALIAS or bh_v3 or wh_h3_m4) if exact_mb_cb else False) and not rt_alias_split,
                              rt_alias=rt_alias, rt_alias_split=rt_alias_split, z_single=z_single,
                              out_z_alias=out_z_alias, fold_bias=fold_bias, wdt=wdt) <= cap:
                return True
    return False


def _t2pk_xc_p_alias_ok(kt, nt, Mb, psig, ln_batch, ln_fused, stats, no_gb, rt_alias,
                        fold=False, gate=False, moved=False, extra=0):
    """Whether T2PK c_16/c_28 may alias onto c_4 (2*blk bf16 holding p + sg)."""
    if not (rt_alias and psig == 2 and no_gb and not stats and not fold and not gate and not moved and not extra):
        return False
    b16, f32 = MG.tile_bytes(ttnn.bfloat16), MG.tile_bytes(ttnn.float32)
    blk = Mb * nt
    ln_k = Mb * kt if ln_batch else kt
    p_bytes = 2 * blk * b16
    return p_bytes >= max(ln_k * f32, 2 * TILE * b16) and (p_bytes % f32 == 0)


def _t2pk_cb_bytes(kt, nt, Mb, xdt, gdt, zdt, psig=0, ln_batch=False, stats=False, pk_in=None, no_gb=False,
                   ln_fused=0, rt_alias=False, drop_var=False, fold_bias=False, mr_alias=False, xc_p_alias=False,
                   rt_alias_split=False, z_single=False, out_z_alias=False, wdt=ttnn.bfloat16):
    """Exact CB bytes per core for T2PK (plain stream16 form with T2_RETILE)."""
    pk_in = T2PK_IN if pk_in is None else pk_in
    b16, f32 = MG.tile_bytes(ttnn.bfloat16), MG.tile_bytes(ttnn.float32)
    xb, gb, zb, wb = MG.tile_bytes(xdt), MG.tile_bytes(gdt), MG.tile_bytes(zdt), MG.tile_bytes(wdt)
    blk = Mb * nt
    ln_s = Mb if ln_batch else 1
    ln_k = Mb * kt if ln_batch else (max(kt, nt) if stats else kt)
    tmp_k = Mb if (no_gb and ln_batch and (int(ln_fused) & 1) and not stats) else ln_k
    gb_tiles = (nt if fold_bias else 0) if no_gb else 2 * kt
    var_tiles = 0 if (drop_var and ln_batch and (int(ln_fused) & 1) and not stats) else ln_s
    mr_on = bool(mr_alias and ln_batch and (int(ln_fused) & 1) and not stats)
    xcp_on = bool(xc_p_alias and not rt_alias_split and _t2pk_xc_p_alias_ok(kt, nt, Mb, psig, ln_batch, ln_fused, stats, no_gb, rt_alias))
    if xcp_on:
        xc_rt_bytes = 0
        tmp_bytes = tmp_k * f32
    elif rt_alias_split:
        xc_rt_bytes = max(ln_k * f32, TILE * b16)
        tmp_bytes = max(tmp_k * f32, TILE * b16)
    elif rt_alias:
        xc_rt_bytes = max(ln_k * f32, 2 * TILE * b16)
        tmp_bytes = tmp_k * f32
    else:
        xc_rt_bytes = ln_k * f32 + 2 * TILE * b16
        tmp_bytes = tmp_k * f32
    z_depth = 1 if (z_single or out_z_alias) else 2
    z_bytes = (blk * zb) if (out_z_alias and not stats) else (2 * z_depth * blk * zb)
    tot = (TILE * kt * xb + kt * nt * wb + z_bytes + Mb * kt * b16 + blk * b16
           + 2 * blk * gb + (gb_tiles + 1) * b16
           + (1 + (ln_s if mr_on else 2 * ln_s) + var_tiles) * f32 + tmp_bytes + xc_rt_bytes + TILE * pk_in * xb)
    if psig:
        tot += blk * (b16 if psig == 2 else f32)
    if stats:
        tot += blk * zb + b16 + 2 * Mb * f32 + 256
    return tot


def _t2pk_extra_tiles(kt, Mb, xdt):
    """T2PK's L1 beyond plain T2's, in bf16 tiles: the unit's 32 * kt re-tiled tiles in c_0 (in place of plain T2's
    2 * Mb * kt), T2PK_IN channel blocks in c_15, 32 untilized pages (c_28), 32 tilized tiles (c_29)."""
    w = MG.tile_bytes(xdt) / MG.tile_bytes(ttnn.bfloat16)
    return int(-(-(32 * kt - 2 * Mb * kt + 32 * T2PK_IN) * w // 1)) + 64


def t2pk_eligible(xcm, x, kt, Mb, wg, moved, copy):
    """None when T2PK can read `xcm` [B, K, S, S] in place of `x` [B, S, S, K] (the move's destination), else the
    reason. Pure host checks."""
    if not (T2PK or _lever("trimul_t2pk")):
        return "off"
    if wg is not None or moved is not None or copy is not None:
        return "form"
    cs, xs = [int(d) for d in xcm.padded_shape], [int(d) for d in x.padded_shape]
    if len(cs) != 4 or xs != [cs[0], cs[2], cs[3], cs[1]] or cs[2] != cs[3] or cs[2] % TILE or cs[1] != kt * TILE:
        return "shape"
    if TILE % Mb:
        return "block"
    if (xcm.dtype != x.dtype or xcm.layout != ttnn.TILE_LAYOUT
            or (xcm.memory_config().buffer_type != ttnn.BufferType.DRAM
                and (_tt().is_wormhole() or xcm.memory_config().buffer_type != ttnn.BufferType.L1))
            or xcm.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED):
        return "dtype"
    return None


def t2pk_preflight(xcm, x, kt, nt, grid, g, resid, wg=None, moved=None, copy=None, record=False, no_gb=False,
                   fold_bias=False, wdt=ttnn.bfloat16):
    """Pure-host T2PK fit check (no get_memory_view pipeline drain): None when T2PK can serve on `grid`,
    else the decline reason. Called before deferring `permute_back_pk` so shapes that decline on balance
    (352 b1) or L1 (512 b1) run `permute_back_pk` immediately without a failed T2PK attempt."""
    why = t2pk_eligible(xcm, x, kt, 1, wg, moved, copy)
    if why is None:
        retile = int(xcm.shape[2]) // TILE
        ncores = grid[0] * grid[1]
        nu = int(xcm.shape[0]) * retile * retile
        TT = _tt()
        block = _t2_block(kt, nt)
        bh_t2_ok = _t2_bh_retile_ok(retile)
        wh_h3_m4 = _t2_wh_h3_m4_ok(resid=resid, retile=xcm)
        bh_v3 = _t2_bh_v3_ok(resid=resid, retile=xcm)
        mbs = _t2pk_mbs(block, bh_t2_ok, wh_h3_m4=wh_h3_m4, wdt=wdt)
        if T2PK_MB is None and not any(_t2pk_tail_split(nu, ncores, mb)[1] >= T2PK_MIN_BAL for mb in mbs):
            why = "balance"
    if why is None:
        ins = (_t2pk_ins(bh_t2_ok, retile, bh_v3=True) if bh_v3
               else ((1,) if (T2PK_IN == 1 or (_lever("t2_pk_in1") and bh_t2_ok)) else ((2, 1) if (_lever("t2_pk_in2") and bh_t2_ok) else _t2pk_ins(bh_t2_ok, retile))))
        psig = _t2_psig(wg is not None, False, copy is not None, 0, resid=resid, retile=True)
        all_dram = (g.memory_config() == ttnn.DRAM_MEMORY_CONFIG and resid.memory_config() == ttnn.DRAM_MEMORY_CONFIG)
        res_b = 0
        for _t in (g, resid):
            if _t.memory_config().buffer_type == ttnn.BufferType.L1:
                _ps = [int(d) for d in _t.padded_shape]
                _tiles = 1
                for _d in _ps:
                    _tiles *= _d
                _tiles //= (TILE * TILE)
                res_b += -(-_tiles // ncores) * MG.tile_bytes(_t.dtype)
        cap = int((0.91 if all_dram else 0.85) * TT._l1_bank_bytes()) - res_b
        _rt_split = bool(T2_RT_ALIAS_SPLIT or env_flag("TT_BIO_T2_RT_ALIAS_SPLIT", False))
        _out_z_alias = (bool(T2_OUT_Z_ALIAS or env_flag("TT_BIO_T2_OUT_Z_ALIAS", False))
                        and copy is None and not _t2_zw(kt, nt, x, resid=resid, retile=xcm))
        _z_single = ((bool(T2_Z_SINGLE or env_flag("TT_BIO_T2_Z_SINGLE", False)) or _out_z_alias)
                     and copy is None and not _t2_zw(kt, nt, x, resid=resid, retile=xcm))
        _exact_mb_cb = env_flag("TT_BIO_T2PK_EXACT_MB_CB", bool(T2PK_EXACT_MB_CB))
        _batch = int(xcm.shape[0])
        _fits = False
        for mb in mbs:
            if TILE % mb or (mb * nt) % 4:
                continue
            if T2PK_MB is None and _t2pk_tail_split(nu, ncores, mb)[1] < T2PK_MIN_BAL:
                continue
            _lb = _t2_ln_batch_on(kt, nt, mb, False, False, None, 0, None, cap, psig=psig, batch=_batch, check_room=False) if _exact_mb_cb else False
            _lf = (_t2_ln_fused(_lb, retile, False, False, None, 0, None) & (~2 if no_gb else ~0)) if _exact_mb_cb else 0
            for rin in ins:
                if _t2pk_cb_bytes(kt, nt, mb, x.dtype, g.dtype, resid.dtype,
                                  psig=psig, ln_batch=_lb, stats=False, pk_in=rin, no_gb=no_gb,
                                  ln_fused=_lf,
                                  rt_alias=bool(T2_RT_ALIAS or wh_h3_m4 or bh_v3 or (_lever("t2_rt_alias") and bh_t2_ok)) and not _rt_split,
                                  drop_var=(bool(T2_DROP_VAR or wh_h3_m4 or bh_v3 or (_lever("t2_rt_alias") and bh_t2_ok)) if _exact_mb_cb else False),
                                  mr_alias=bool(T2_MR_ALIAS or wh_h3_m4 or bh_v3) if _exact_mb_cb else False,
                                  xc_p_alias=bool(T2_XC_P_ALIAS or wh_h3_m4 or bh_v3) and not _rt_split,
                                  rt_alias_split=_rt_split,
                                  z_single=_z_single,
                                  out_z_alias=_out_z_alias,
                                  fold_bias=fold_bias,
                                  wdt=wdt) <= cap:
                    _fits = True
                    break
            if _fits:
                break
        if not _fits:
            why = "l1"
    if why is not None and record:
        T2PK_WHY[why] = T2PK_WHY.get(why, 0) + 1
    return why


T2PK = False            # bench switch, as T2


# T2CM (the `trimul_t2cm` lever): T2 reading the einsum's channel-major output [1, K, S, S] directly, so
# the trimul's `reblock_permute_back` into [1, S, S, K] (0.58 ms a call on Blackhole p150a at 512, 384
# calls a fold) never runs. It is T2m with the whole hidden in the one chunk (c_off 0): reader_moved.cpp
# gathers each x row out of the channel-major tiles and compute transposes it, as reblock_permute_back
# does, so the x tile the LayerNorm reads is the tile the permute would have written. Bit-exact against
# T2 on the permuted tensor; T2CM had its own reader / writer until T2m's whole-tile staging read
# matched it (Blackhole c128, N 512 4.51 vs 4.64 ms, N 1024 level, bit-exact).
T2CM = False            # bench switch, as T2
T2CM_L1_X = False       # bench switch: allow interleaved L1 xcm in t2cm_eligible
T2CM_STATS = [0, 0]     # served, declined (lever on)


def set_t2cm(on: bool) -> bool:
    """A/B switch for the paired harness. Returns the previous state."""
    global T2CM
    prev, T2CM = T2CM, bool(on)
    return prev


def t2cm_eligible(xcm, ln_w, ln_b, wp, g, resid, ckc=None, wg=None, ex=None, prev=None, own_switch=False,
                  stream16=False):
    """None when T2CM serves `resid += T2(xcm permuted to [1, S, S, K])`, else the reason it does not.
    `wg`, `ex`, `prev`, `stream16`: see `fused_tail_ln_cm`; `own_switch`: the caller is switched on by its own flag
    (AF2's TT_BIO_AF2_T2CM), not the levers. Pure host checks; nothing is touched."""
    lever = _tt().lever
    ops = _ops()
    ex = ex or (None,) * 4
    if stream16:
        if not (T2CM or lever("pair_tail_cm")):
            return "off"
        if wg is not None or any(t is not None for t in ex) or prev is not None:
            return "stream16_form"
    elif not (own_switch or ((T2CM or lever("trimul_t2cm")) and (T2 or lever("trimul_t2")))):
        return "off"
    if ops.recording():
        return "tape"
    if ckc is not None and dest_guard.exposed_args(ckc):
        return "dest_guard"
    for t in (xcm, wp, g, resid) + ((wg,) if wg is not None else ()) + tuple(t for t in ex if t is not None):
        if t is None or t.layout != ttnn.TILE_LAYOUT:
            return "dtype"
        # a plain-form g may be bfp8 (trimul_t1g8), as in fused_tail_ln; so may the stream16 z (pair_bfp8z)
        b8 = t.dtype == ttnn.bfloat8_b and (
            t is g and wg is None
            or t is resid and (stream16 or (wg is None and prev is None and lever("pair_bfp8z"))))
        if t.dtype != ttnn.bfloat16 and not b8:
            return "dtype"
        if t.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            if not (T2CM_L1_X and t is xcm and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED):
                return "memcfg"
    xs, xps = [int(d) for d in xcm.shape], [int(d) for d in xcm.padded_shape]
    if len(xs) != 4 or xs[0] != 1 or xs[2] != xs[3] or xs != xps or xs[2] % TILE:
        return "cm_shape"
    c_off = 0
    if prev is not None:
        c_off = int(prev[1])
        why = t2m_eligible(xcm, prev[0], c_off, own_switch=True)
        if why is not None:
            return why
    K = c_off + xs[1]
    why = _t2_shape_why([1, xs[2], xs[3], K], [1, xps[2], xps[3], K], ln_w, ln_b, wp, g, resid, wg,
                        res32=stream16)
    if why is not None:
        return why
    N = int(wp.shape[-1])
    for b in ex[:2]:
        if b is not None and [int(d) for d in b.padded_shape] != [TILE, N]:
            return "bias_rows"
    m = ex[2]
    ms = [int(d) for d in m.padded_shape] if m is not None else None
    if ms is not None and (ms[-2:] != [xs[2], N] or any(d != 1 for d in ms[:-2])):
        return "mask_shape"
    if ex[3] is not None and (tuple(ex[3].padded_shape) != tuple(resid.padded_shape)
                              or ex[3].buffer_address() == resid.buffer_address()):
        return "out_shape"
    return t2cm_fit(wp, wg is not None, _extra_bits(ex), c_off // TILE)


# The most row parts T2CM's stage may take. Above it each channel tile is read in 256-byte pieces and the
# gather loses to reblock_permute_back + T2: OpenDDE (c_z 384, P = 4) on a Wormhole Galaxy chip at 1000 MHz,
# cdk2x2 512 x 1, trimul_t2cm on vs off (spd-m-opendde cmab, 2026-10-18): normal 102.81 -> 99.88 s, fast
# 96.93 -> 94.91 s, CIFs byte-identical; in the fold census the tail read 10.53 ms a call against 4.68 + 2.65.
# At c_z 128 (P = 1) it wins (OpenFold3 WH 43.76 -> 43.45 s). On Wormhole P = 2 loses too: Protenix-v2
# (c_z 256, P = 2) on a Galaxy chip at 1000 MHz, cdk2x2 512 x 1 normal, 5 paired warm folds, trimul_t2cm on vs
# off (spd-m-protenix cmn, 2026-10-19): 60.39 -> 59.38 s median, 4 of 5 pairs faster, CIFs byte-identical.
# Blackhole keeps P = 2 until measured there.
T2CM_MAX_P = {"wormhole_b0": 1, "blackhole": 2}


def t2cm_fit(wp, gate=False, extra=0, cp=0):
    """None when T2CM's stage fits L1 in at most T2CM_MAX_P parts for the [K, K] weight `wp`, else the reason."""
    arch_name = _tt().arch_name
    P = _t2cm_parts(wp, 1, gate, extra, cp)
    if P is None:
        return "l1"
    return "parts" if P > T2CM_MAX_P.get(arch_name(), 1) else None


def _t2cm_parts(wp, min_parts=1, gate=False, extra=0, cp=0):
    """T2CM's row parts for the [K, K] weight `wp`, or None where T2 has no block or the stage fits beside it in no part
    count (c_z 512: T2 runs at (1, 16, 1, 1, 1), T2CM declines)."""
    kt, nt = _tiles(wp.shape[-2]), _tiles(wp.shape[-1])
    block = _t2_block(kt, nt)
    return None if block is None else t2m_parts(kt, nt, block[0], gate, cp, min_parts, extra)


def bias_rows(b):
    """A [N] linear bias as T2CM's bias operand: [32, N] bf16 tiles with the bias in every row, which
    compute_ln.cpp copies into DST under the GEMM. Built once per weight by the caller."""
    t = ttnn.to_torch(b).reshape(1, -1).float()
    return ttnn.from_torch(t.expand(TILE, -1).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           device=b.device(), memory_config=ttnn.DRAM_MEMORY_CONFIG)


def balance_split(units, ncores):
    """2 when cutting every work unit in two lifts the round balance (units per core-round) by at
    least 10 %, else 1. At 512 tokens 256 units on 110 cores run at 78 %, 512 halves at 93 %."""
    eff = lambda u: u / (-(-u // ncores) * ncores)  # noqa: E731
    return 2 if eff(2 * units) >= 1.1 * eff(units) else 1


T1_GRID_TRIM = True               # A/B knob for t1_grid; True is production


def t1_grid(grid, items):
    """The fewest core rows of `grid` that keep T1's busiest core at the same item count: cores past that only add
    DRAM and NoC traffic to the same number of rounds. 512 tokens on a Galaxy BH chip (12x10): 512 items run 5 rounds
    on 120 cores and on 108, and 12x9 measured -0.06 to -0.10 ms a call alone and -0.20 more with the split gather
    (two chips, 1318-1337 MHz, byte-identical, state/bzg/PIPET1.md). 110- and 130-core grids have no slack at 512."""
    gx, gy = grid
    if not T1_GRID_TRIM:
        return grid
    rounds = -(-items // (gx * gy))
    return gx, max(1, -(-items // (rounds * gx)))


def t1_rows(plan_il, units, ncores):
    """Row tiles per T1 work item: the plan's (T1_PLANS), except that whole 32-row units run as two
    16-row halves where balance_split says so (`units` of them on `ncores`). Under `trimul_t1_il4` a plan of
    16 or 8 rows halves the same way, down to 4 (T1_IL4). T1_ROWS forces it."""
    _fil = int(os.environ.get("TT_BIO_T1_FORCE_IL", "0") or 0)
    if _fil in (8, 16, 32):
        return _fil
    if T1_ROWS:
        return min(plan_il, T1_ROWS)
    if plan_il == 32:
        return plan_il // balance_split(units, ncores)
    il = plan_il
    while il > 4 and _lever("trimul_t1_il4") and balance_split(units * 32 // il, ncores) == 2:
        il //= 2
    return il


# RFD4's pair_tail on the bf16 stream (`pair_tail_cm`) reads channel-major only where balance_split cuts its units in
# two and the halves fill at least T2CM_STREAM16_BALANCE of the core rounds. qb2 p300c chip (110 cores), paired traced
# trunk vs the move + pair_tail (state/rfd4/bets/tailcm.md), parts and balance in brackets: 512 1.012-1.017x in four
# readings (P 2, 0.93), 384 1.014-1.015x (P 2, 0.87); 352 0.978x (P 2, 0.73); whole units lose or sit in the noise:
# 448 0.991x (0.89), 320 1.012x (0.91), 288 0.982x (0.74), 256 0.94x (0.58). The gather costs most of the move it saves.
T2CM_STREAM16_BALANCE = 0.85


def t2cm_stream16_fits(n, ncores):
    """Whether `pair_tail_cm` takes an n-token pair on `ncores` cores (see T2CM_STREAM16_BALANCE)."""
    units = _tiles(n) ** 2
    u = 2 * units
    return balance_split(units, ncores) == 2 and u / (-(-u // ncores) * ncores) >= T2CM_STREAM16_BALANCE

# A/B knob: the fewest row parts T2CM splits each (it, jt) block into; 0 = balance_split's choice
# (production). Each part's rows compute exactly as in the whole block, so the choice is bit-exact
# (bht1f: identical CIFs at 512 on both models, OpenBind-0 --fast -0.14 s on p150a).
T2CM_MIN_P = 0


def fused_tail_ln_cm(xcm, ln_w, ln_b, wp, g, resid, ckc, grid, eps=1e-5, wg=None, bp=None, bg=None,
                     mask=None, out=None, prev=None, stream16=False, rot=False, stats=None):
    """`fused_tail_ln` on the channel-major [1, K, S, S] x: `resid += (layer_norm(x) @ wp) *
    sigmoid(g)` with x[0, i, j, c] = xcm[0, c, i, j], `resid` written in place and returned. None when
    T2CM is off or does not cover the call; nothing has been touched then. `xcm` is not deallocated.

    AF2's form (each argument optional, absent for every other caller): `wg` the GATE form, g the
    trimul's input norm and the gate sigmoid(g @ wg + bg); `bp` / `bg` the two projections' biases as
    `bias_rows` builds them; `mask` a per-row dropout mask [.., S, N] (shared over i), multiplying the
    update before the add; `out` a separate destination, so `resid` stays as it was (the checkpointed
    forward keeps it as its saved input). `prev` = (x, c_off): xcm holds only channels c_off.., the
    earlier ones are already in x [1, S, S, K] (T2m's split, for a channel loop of several chunks).

    `stream16` (RFD4's pair_tail under `pair_bf16z` and `pair_tail_cm`; plain form only): `resid` is the bf16
    pair stream, admitted at the T2_RES32 keys as `fused_tail_ln(stream16=)` is. `rot`: xcm was written page-rotated
    (`bmm_res.matmul(rot=)`) and the reader undoes it; same values, same output."""
    ex = (bp, bg, mask, out)
    why = t2cm_eligible(xcm, ln_w, ln_b, wp, g, resid, ckc, wg, ex, prev, own_switch=out is not None,
                        stream16=stream16)
    if why is not None:
        if why != "off":
            T2CM_STATS[1] += 1
            k = ("t2cm:" + why, "x".join(str(int(d)) for d in xcm.padded_shape))
            REJECTS[k] = REJECTS.get(k, 0) + 1
        return None
    TT = _tt()
    kt, nt = _tiles(wp.shape[-2]), _tiles(wp.shape[-1])
    block = _t2_block(kt, nt)
    gate, extra = wg is not None, _extra_bits(ex)
    if stats is not None and (extra or int(xcm.shape[0]) != 1 or stats.layout != ttnn.ROW_MAJOR_LAYOUT
                              or stats.dtype != ttnn.float32):
        stats = None
    c_off = 0 if prev is None else int(prev[1])
    parts = lambda m: _t2cm_parts(wp, m, gate, extra, c_off // TILE)  # noqa: E731
    P = parts(T2CM_MIN_P or balance_split(_tiles(xcm.shape[2]) ** 2, grid[0] * grid[1])) or parts(1)
    spec = lambda t: (str(t.padded_shape), t.dtype, t.memory_config())
    key = ("t2cm", spec(xcm), spec(wp), spec(g), resid.dtype, spec(ln_w), spec(ln_b), tuple(grid),
           ckc, float(eps), _sigpoly(True, t2=True, resid=resid, retile=False), RNE, RES_RNE, T2_ABL, _t2_psig(resid=resid, retile=False), T2_DMABL, T2_GROW, T2_S1K, T2_SBIG, T2_SSTR, T2_ZW, tuple(block), P, gate,
           tuple(None if t is None else spec(t) for t in ex), c_off, _t2_mcast(kt, nt, gate, extra, grid, int(xcm.padded_shape[-1]) ** 2),
           t2_mm_fid(kt, nt, gate), bool(rot), _t2_ln_blk(), bool(T2_LN_FAST), bool(T2_WOVERLAP), bool(T2_STAGE_DBL), int(T2_RD_GZ), stats is not None)
    entry = _CACHE.get(key)
    if entry is None:
        # x is only read for the channels before c_off, so with c_off 0 xcm stands in for it.
        entry = _CACHE[key] = _build_t2(xcm, ln_w, ln_b, wp, g, resid, grid, ckc, block,
                                        eps, wg=wg, moved=(xcm, c_off, P), ex=ex, rot=bool(rot),
                                        stats=stats, ln_blk=_t2_ln_blk())
    dev = xcm.device()
    a, addr = xcm.buffer_address(), lambda t, d: (t if t is not None else d).buffer_address()  # noqa: E731
    r_addrs = (a, a if prev is None else prev[0].buffer_address(), wp.buffer_address(), addr(wg, wp),
               ln_w.buffer_address(), ln_b.buffer_address(), addr(bp, wp), addr(bg, wp),
               g.buffer_address(), resid.buffer_address())
    w_addrs = (g.buffer_address(), resid.buffer_address(), addr(mask, resid), addr(out, resid)) + (
        (stats.buffer_address(),) if stats is not None else ())
    addrs = (r_addrs, w_addrs)
    mpd = MG.bound_mpd(entry, dev, addrs)
    if mpd is None:
        pd, pks = MG.descriptor(entry)
        pks[0].common_runtime_args = list(r_addrs) + entry["mc"]
        pks[1].common_runtime_args = list(w_addrs)
        mpd = MG.remember_bound_mpd(entry, dev, addrs, pd)
    ttnn.generic_op([xcm, wp, g, ln_w, ln_b, resid] + [t for t in (wg,) + ex if t is not None]
                    + ([prev[0]] if prev is not None else []) + ([stats] if stats is not None else []), mpd)
    T2CM_STATS[0] += 1
    return resid if out is None else out


# T1: the input side of the c_z = 128 trimul in one resident program (`kernels/trimul_in_t1`):
# layer_norm(z) per row tile, then gin_moved's transposed gated projection (a = p_a * sigmoid(g_a)
# [* m], b alike, written straight into the einsum's (0,3,1,2) layout), and the tail's gate
# g_out = layer_norm(z) @ Wg_out in z's own layout, for T2 or the incumbent tail. z is read once.
# Today that is layer_norm (510 us at N = 512), the fused in-projection with g_out appended, two
# gated moves (645 us each) and the moved mask multiply: 14 P of DRAM traffic, 16 P with the mask,
# P = one bf16 [S, S, 128] pair tensor (67.1 MB at 512). T1's is 4 P plus every core's copy of the
# weights. The model path takes it under the `trimul_t1` lever; T1 here only forces it on for the
# benches (perf/spd_trimul/in_t1.py). Below MIN_N tokens the incumbent ops are faster (N <= 128 on
# Blackhole), so both kernels decline there.
T1 = False
MIN_N = 160
T1_STATS = [0, 0]                 # served, declined
T1_FG_STATS = [0, 0]              # register gate and split gather, counted independently
T1_MC_STATS = [0]                 # served calls that multicast their weights (T1_MCAST)
T1_WS_STATS = [0]                 # served calls that streamed their weights in one launch (trimul_t1_wstream)
T1_REFUSED = set()                # padded x shapes whose outputs DRAM refused (fused_in_ln)
T1_WHY = {}                       # decline reason -> calls (tenstorrent._t1_in)
# (kt, ct2, ntg) -> (channel groups, row tiles per unit). c_z 128 (openfold3, boltz2) is one launch of
# whole 32-row units. c_z 256 (protenix-v2, opendde, esmfold2) holds twice the weights and twice the
# normalised rows per unit, ~1.9 MB of CBs a core; as two channel groups of 16-row units it is ~1.0 MB,
# at the price of reading z twice (5 pair passes instead of the incumbent's 14).
# RFD4 (c_z 384, hidden 256) fits two channel groups of 8-row units in 1.15 MB: 15.0 -> 11.3 ms a call at
# 512 tokens and 3.8 -> 3.5 at 256 on a p300 chip, 1350 MHz; (4, 16) and (4, 8) ran 13.0 / 14.1 ms (tri2 t1-512).
T1_PLANS = {(4, 8, 4): (1, 32), (8, 16, 8): (2, 16), (12, 24, 12): (3, 8), (12, 16, 12): (2, 8)}
T1_KEYS = set(T1_PLANS)
# The plans when the resident weights are bfp8 (lever trimul_t1w8): half the weight bytes per core, so c_z 384
# fits its [a | b] and g_out weights in two channel groups instead of three, one launch and one xn pass fewer.
# c_z 256 fits ONE launch of 16-row units (1072 KB of CBs, what its two bf16 groups take now): z is read once.
# RFD4's c_z 384 / hidden 256 fits one launch of 8-row units, so xn is never written and read back: 512 tokens on
# a p300c chip at 1350 MHz, 11.1 -> 10.6 ms a call (16-row units: 13.9 ms; state/rfd4/bets/tri4.md).
T1_PLANS_W8 = {(8, 16, 8): (1, 16), (12, 24, 12): (2, 8), (12, 16, 12): (1, 8)}
# trimul_t1_c448g2: Mol-1's c_z 448 at bfp8 weights plans (4, 8), four channel groups, so the fold reads the pair
# tensor four times for one T1 call (measured in-fold, perf/bxf_mol1/t1_groups_infold.py: LAUNCHES=4, 732 calls a
# fold at 512 aa). Two groups needs 1254016 B of circular buffers against t1_fit's 0.85 x L1 = 1242496 B budget: it
# misses by 11520 B, 0.93 %, while fitting real L1 (1461760 B) with 207 KB to spare. t1_fit will not take that on its
# own and should not -- the margin is there for every other caller. This table lets Mol-1's one shape take it behind
# a lever. Splitting channels moves no arithmetic (see t1_fit), so the output is bit-identical and the lever owes a
# rate reading, not a grade. trimul_t1_il4g cannot reach it: t1_rows never cuts this shape to 4 rows (balance_split
# does not split the units), so the regroup that fits at (2, 4) never fires.
T1_PLANS_W8_TIGHT = {(14, 28, 14): (2, 8)}


@lru_cache(maxsize=None)
def _t1_tight_here(key):
    """The tight plan for `key`, but only where it fits THIS part's real L1 bank.

    The bytes behind the table were measured on Blackhole (1461760 B a bank), and `MOL1_BH_512` is folded into
    `MOL1_WH_FAST`, so the table can reach a part it was never measured on. The whole point of the entry is that
    it exceeds `t1_fit`'s 0.85 budget, so it cannot be checked against that; it is checked against the real bank
    instead. A part whose bank is smaller falls through to `t1_fit`'s own search rather than planning circular
    buffers that do not fit."""
    tight = T1_PLANS_W8_TIGHT.get(key)
    if not tight:
        return None
    _l1_bank_bytes = _tt()._l1_bank_bytes
    fits = t1_cb_bytes(*key, True, nb=GIN_MOVE_NB, w8=True, plan=tight) <= _l1_bank_bytes()
    return tight if fits else None


def _t1_psig():
    """T1's gate sigmoid on the packer thread's SFPU (lever trimul_t1_psig): the same sigmoid_poly on the same
    values, so a, b and g_out are bit-identical, but it overlaps the FPU's next [a|b] matmul block instead of
    following it. Needs the polynomial sigmoid; off under RNE bit 1, which rounds DST on the math thread first."""
    on = _lever("trimul_t1_psig") if T1_PSIG is None else T1_PSIG
    return bool(on and _sigpoly() and not RNE & 2)


def t1_plan(key, w8=False):
    """(channel groups, row tiles per unit) for a (kt, ct2, ntg) key; `w8`: the weights are bfp8. A key outside the
    measured tables takes `t1_fit`'s plan where one fits, else (1, 32)."""
    if w8 and _lever("trimul_t1_c448g2"):
        tight = _t1_tight_here(key)
        if tight:
            return tight
    return (w8 and T1_PLANS_W8.get(key)) or T1_PLANS.get(key) or _t1_fit_here(key, w8) or (1, 32)


@lru_cache(maxsize=None)
def _t1_fit_here(key, w8):
    _l1_bank_bytes = _tt()._l1_bank_bytes
    return t1_fit(key, w8, _l1_bank_bytes())


def t1_fit(key, w8, l1):
    """The fewest channel groups whose circular buffers fit L1 (masked, as `t1_eligible` gates them), at the widest
    unit that fits in them, or None. Splitting channels or rows moves no arithmetic: every channel tile and row is
    computed as in one whole launch. Mol-1's c_z 320 gets (2, 8), bfp8 weights (1, 8); its 448 gets (4, 8), g_out's 14
    tiles split 4, 4, 3, 3 (`t1_group`)."""
    kt, ct2, ntg = key
    for g in range(1, ct2 + 1):
        if ct2 % g == 0:
            for il in (32, 16, 8):
                if t1_cb_bytes(*key, True, nb=GIN_MOVE_NB, w8=w8, plan=(g, il)) <= 0.85 * l1:
                    return g, il
    return None


def t1_group(ct2, ntg, groups, g):
    """(Q0, QN, N0, NG) of channel group `g`: the [a | b] tiles split evenly (`groups` divides ct2), g_out's as evenly
    as they go, larger groups first. The kernels take every one as a compile-time arg."""
    q, r = divmod(ntg, groups)
    return g * (ct2 // groups), ct2 // groups, g * q + min(g, r), q + (g < r)


# trimul_t1_lnpass: under T1_LN1 the launches after the first read xn and run no layer_norm, so their circular buffers
# are ~320 KB a core smaller at c_z 512 (t1_cb_plan `pre`) and fit wider channel groups. The first launch keeps the
# plan's group; the rest take the widest multiple of it that fits. OpenDDE v2's c_z 512: 4 + 8 + 8 + 8 + 4 tiles, five
# launches instead of eight, so xn is read back four times instead of seven (T1 is data-movement-bound there: the
# stage ablation reads 11.35 of 11.93 ms with every compute stage skipped). Every channel tile is computed as before,
# so it is on by default: torch.equal with the eight-launch plan at 256 and 512 tokens on BH, T1 512 12.35 -> 11.02 ms.
T1_LNPASS = True


T1_REGROUP = 0                    # bench knob for lever trimul_t1_il4g


def t1_regroup(key, w8, il, mask=True, nb=None):
    """The plan's channel groups, or under `trimul_t1_il4g` (T1_REGROUP forces it), where t1_rows cut the items below
    the plan's rows, the fewest groups (a divisor of the plan's) whose first launch fits L1 at those rows: the row
    CBs shrink with il, so wider groups fit and T1 runs fewer launches, each reading xn once. Every channel tile is
    computed as before (bit-identical). OpenDDE v2's c_z 512 at 256 tokens: IL 4 takes 4 groups, 4 launches, not 5."""
    groups, plan_il = t1_plan(key, w8)
    if il >= plan_il or not (T1_REGROUP or _lever("trimul_t1_il4g")):
        return groups
    _l1_bank_bytes = _tt()._l1_bank_bytes
    nb = GIN_MOVE_NB if nb is None else nb
    return next(g for g in range(1, groups + 1) if groups % g == 0 and (
        g == groups or t1_cb_bytes(*key, mask, nb=nb, w8=w8, il=il, plan=(g, il)) <= 0.85 * _l1_bank_bytes()))


def t1_layout(key, w8=False, lnpass=False, il=None, mask=True, nb=None, groups=None):
    """Each launch's (Q0, QN, N0, NG): t1_group's even split of t1_plan's groups (or `groups`), or under `lnpass`
    (T1_LN1 plans of three or more groups) the first group then the widest whole multiple of it whose xn-reading
    launch fits L1. g_out's tiles follow the [a | b] tiles in proportion where they divide evenly, else the even split
    stands."""
    kt, ct2, ntg = key
    plan_groups, plan_il = t1_plan(key, w8)
    groups = groups or plan_groups
    even = [t1_group(ct2, ntg, groups, g) for g in range(groups)]
    q1 = ct2 // groups
    if not (lnpass and T1_LN1 and groups > 2) or (ntg * q1) % ct2:
        return even
    _l1_bank_bytes = _tt()._l1_bank_bytes
    il = plan_il if il is None else il
    nb = GIN_MOVE_NB if nb is None else nb
    fits = lambda qn: t1_cb_bytes(kt, ct2, ntg, mask, nb=nb, w8=w8, il=il, plan=(groups, il), qn=qn,  # noqa: E731
                                  ng=ntg * qn // ct2, pre=True) <= 0.85 * _l1_bank_bytes()
    wide = max((m * q1 for m in range(2, (ct2 - q1) // q1 + 1) if (ntg * m * q1) % ct2 == 0 and fits(m * q1)),
               default=q1)
    if wide == q1:
        return even
    out, q = [(0, q1, 0, ntg * q1 // ct2)], q1
    while q < ct2:
        qn = min(wide, ct2 - q)
        out.append((q, qn, ntg * q // ct2, ntg * qn // ct2))
        q += qn
    return out


def t1_wide_lever(key):
    """The lever that turns T1 on at a c_z = hidden key wider than 128 (trimul_t1_c256, _c384, _c320, _c448, _c512),
    else None. Those keys run channel groups, so each width carries its own grade; c_z 128 and RFD4's c_z 384 / hidden
    256 run under trimul_t1."""
    kt, ct2, ntg = key
    return f"trimul_t1_c{kt * TILE}" if kt > 4 and ct2 == 2 * kt and ntg == kt else None


T1_WIDE_LEVERS = ("trimul_t1_c256", "trimul_t1_c320", "trimul_t1_c384", "trimul_t1_c448", "trimul_t1_c512")
T1_RB = 8                         # z row tiles per reader barrier
T1_SBW = 4                        # DST tiles per matmul block (half-sync fp32 DST holds 4)
T1_ABL = 0                        # bench-only stage-skip bits (kernels/trimul_in_t1 ABL); 0 = the real T1
# Bench-only: a uint32 ROW_MAJOR [512, 16] DRAM tensor turns on the reader's and writer's per-stage cycle counters
# (kernels/trimul_in_t1/gather.hpp T1PROF); each dumps its 16 counters to row (noc0 y * 16 + x) * 2 + risc. None = off.
T1_PROF = None
# Pair-combined mantissa hold (gather.hpp T1_WPAIR, bit-exact at bfp8 IL 8 split): 0 off, 1 batched 512+32 B + per-tile
# barrier/flush, 2 interleaved 512+32 B per tile + deferred flush at the next pair's hl == 0.
T1_WPAIR = 0
T1_OR = False
T1_OR_STATS = [0, 0]   # [served, declined]
# T1OR v2 knobs (auto-select rb=2 + double-buffered cb_pj when L1 fits; wr_mode=2 ping-pongs z_out into g_out):
T1_OR_RB = 0           # 0 = auto (2 if L1 fits, else 1), else 1 or 2
T1_OR_PJ_DBL = -1      # -1 = auto (0 preferred; saves 24 KB L1 and beat pj_dbl=1 on all 3 BH shapes), else 0 or 1
T1_OR_XC_BFP8 = 0      # 0 = fp32 cb_xc (12 tiles, Mb=1), 1 = bfp8 cb_xc (rb*12 tiles, Mb=rb batched LN)
T1_OR_WR_MODE = 0      # 0 = sync (cleanest on BH v2_rb2), 1 = ping-pong z_out + flush, 2 = ping-pong carried into g_out
T1_OR_ZO_OP = 0        # 1 = one_packet_with_trid for z_out / g_out writes when T1_OR_WR_MODE >= 1
T1_OR_PFID = 0         # pi * pj math fidelity: 4 (HiFi4), 2 (HiFi2), 0 (LoFi)
T1_OR_QFID = 0         # xc^2 math fidelity: 4 (HiFi4), 2 (HiFi2), 0 (LoFi)
T1_OR_NO_PRE = 0       # 1 = disable cross-unit pi/pj prefetch
T1_OR_LN_MB = 0        # 0 = auto (or_rb when xc_bfp8 and or_rb>=2 else 1), else explicit 1, 2, or 4
T1_OR_DROP_EPS = 0     # 1 = drop dead cb_eps (c_11, 4096 B) in T1OR mode (uses T1OR_EPS_BITS scalar)
T1_OR_FAST_COPY = 0    # 1 = __builtin_memcpy(32) for pj row patching + skip redundant r==0 copy on pj_miss
T1_OR_OVLP = 0         # 1 = overlap pj row L1 memcpy with z NoC reads (cb36024e7f WH reader pipeline)
T1_OR_PRE_DEFER = 0    # T1OR_OVLP u_next prefetch: 0=before z, 1=overlap w/ z issue, 3=single-barrier z+pi+pj
T1_OR_WH_V2 = True     # True = on Wormhole, auto-apply verified r1_pj1_ov1_pd0_zo1 profile (no effect on Blackhole)
# Opt-in reader/writer diag knobs for wpair (bit-exact, 0 = off):
T1_WPAIR_OP = 0                   # 1: one_packet(+trid=0 w/ T1_GOUT_FL>=2); 2: separate 512 B then exp write loops
T1_PAIR4 = 0                      # 1: 4-item tile order (h=0..3 contiguous), 64 B coalesced exp write at h==3
T1_WPAIR4_TILE = 0                # K (0..SLOTS): first K slots hold full 1088 B bfp8 tiles in stage_cb, 1 write at h==3
T1_ZPIPE = 0                      # 1: overlap u_next PRE*RB z reads behind gathers; 2: overlap RB then RB (needs T1_GATH_WR)
T1_GOUT_FL = 0                    # 1: double-buffered 4x g_out flush; 2: trid=2 one_packet; 4: ping-pong trid=2/3; 5: deferred last row
T1_WPAIR_TRID = 0                 # 1: per-slot trid=4..11 for wpair=2 DRAM writes (no all-slot flush at hl==0)
T1_ALLOW_PAIR4_L1 = 0             # bench-only: allow PAIR4's +16 KB hold CB on stats=True (1,189 KB vs 1,186 KB 0.85 gate)
# L1 operand placement for Boltz-2 512-token c_z=128 on BH ("auto" places a + bfp8 x/y in L1 when free L1 fits; "" = DRAM).
T1_L1_OUTPUT = "auto"             # "auto", "", or explicit a, b, g, ab
T1_L1_BACK = "auto"               # "auto", "", or explicit x, y, xy
T1_NOG = 0                        # bench-only: no launch computes or writes g_out (NG 0), the price of T1 without it
T1_LN_BLK = None                  # tri-state: None = auto (4 on WH, 1 on BH, bit-identical), int = force
T1_PSIG = None                    # tri-state override for lever trimul_t1_psig (None = follow lever, 0/1 = force)
T1_PSIG_FIRST = True              # run g + packer sigmoid before p matmul so IL == SBW overlaps (bit-exact)
T1_PSIG_NOSTALL = False           # A/B knob: packer sigmoid without STALLWAIT(STALL_SFPU, MATH) (bit-exact)
T1_DBL_OUT = False                # A/B knob: double-buffer c_2 / c_21 under T1_SPLIT
T1_RR = False                     # A/B knob: round-robin unit assignment across cores (breaks DRAM bank lockstep)
T1_Q_ORDER = 0                    # A/B knob: channel-tile order (0=seq, 1=R:a/W:b, 2=alternating aa/bb)
T1_DIRECT_L1_A = False            # A/B knob: bypass local gather for L1-resident a
T1_DIRECT_L1_B8 = False           # A/B knob: bypass stage_cb mantissa copy for L1-resident bfp8 a/b (IL=16)
T1_LN_BATCH = False               # A/B knob: stage-major batched LayerNorm in T1 (False/0, True, or 2/4 rows)
T1_LN_FUSED = None                # tri-state: None = auto under lever trimul_ln_fused, int/False = force
T1_LN_HIFI4 = False               # bench knob: keep LN at HiFi4 even under non-LoFi fidelity (LoFi forces HiFi4)
T1_LN_RFID = None                 # optional per-stage LN fidelity override (0=LoFi, 2=HiFi2, 4=HiFi4) for reduce
T1_LN_QFID = None                 # optional per-stage LN fidelity override (0=LoFi, 2=HiFi2, 4=HiFi4) for xc^2
T1_LN_CFID = None                 # optional per-stage LN fidelity override (0=LoFi, 2=HiFi2, 4=HiFi4) for xc*rstd
T1_LN_NO_GB = 0                   # bench knob (lever t1_ln_nogb): 1 = fold LN gamma into the projection weights
T1_LN_FOLD_BIAS = False           # opt-in: fold LN gamma AND non-zero beta into T1 bias tiles (c_8)
T1_LUT2Z_PHALF = 0                # opt-in: 1/2/3 = p_half+tanh 6/7/8-instr/row gate_lut2z (0=off)
def t1_lut2z_phalf() -> int:
    v = int(os.environ.get("TT_BIO_T1_LUT2Z_PHALF", "0") or 0)
    return v if v else int(T1_LUT2Z_PHALF)
T1_XN8 = False                    # bench knob (lever trimul_t1_xn8): pack single-group xn_cb (c_1) as bfp8
T1_H_OUTER = False                # A/B knob: decode unit h outer (u -> b, h, xt, yt) for collision-free rr
T1_GATH_WR = False                # A/B knob (int/bool or {(kt,ct2,ntg): int}): TRID=1 local write gather; NEVER set 2 globally (hangs OpenDDE v2)
T1_B8 = 0                         # bench knob: a and b as bfp8 (lever trimul_t1b8 in a model)
T1_B8_B = 0                       # bench knob: b only as bfp8 while a stays bf16 in L1 (lever trimul_t1_b8b; 8/16 forces IL)
T1_B8_IL16 = 0                    # bench knob: bfp8 a / b also at 16-row items (lever trimul_t1b8_il16)
T1_WSTREAM = 0                    # bench knob for lever trimul_t1_wstream: single-launch weight-streaming T1 via multicast
T1_L1_FRAC = 0.85
T1_WS_XN8 = False
T1_WS_QC = 1
T1_WS_WO_RES = False
T1_WS_IL = 0
T1_LN_FID = ""
T1_C256 = 0                       # bench knob: the c_z 256 / 384 plans without their levers
# Output tiles T1's writer gathers per read barrier (a divisor of 32) by plan key, where L1 holds the staging
# (2 * NB tiles); else gin_moved's GIN_MOVE_NB. An int (bench knob) applies to every key. T1 at RFD4's key is bound by
# its writer, not the FPU: at 512 tokens on a p300c chip, 1350 MHz, NB 2 / 4 / 8 / 16 read 3.59 / 3.32 / 3.07 / 3.32 ms
# a call, 384 tokens 2.27 -> 1.97, 256 1.37 -> 1.24. Where the tiles land does not depend on NB, so a, b and g_out are
# bit-identical at every key; at the other models' keys NB 8 measured within noise of NB 2 (state/rfd4/bets/t1k.md).
T1_NB = {(12, 16, 12): 8, (16, 32, 16): 8}
# Plans with channel groups normalise z once: the first launch stores xn (bf16, z's layout) beside its outputs
# and the later launches read it instead of re-running the layer_norm. The matmuls read the same bf16 tiles,
# so a, b and g_out are bit-identical. At OpenDDE's c_z 384 (3 launches) the layer_norm was 4.67 of T1's 16.18 ms
# at 512 on a Wormhole Galaxy chip, 1000 MHz (t1abl, ABL 1). A/B knob; True is production.
T1_LN1 = True
# Row tiles per work item: 32 = one unit (b, xt, yt) per item; 16 = each unit as two items, rows 0-15 and
# 16-31, which are faces 0-1 and 2-3 of every [B, C, S, S] tile the writer gathers, so the two halves
# write disjoint bytes. Every row is computed exactly as in the whole unit (same LN, same K order).
# The point is balance: at 512 tokens 256 units on 110 cores is 3 rounds for 36 cores and 2 for the
# rest (78 %), and T1 is compute-bound (t1abl2-512: 2.08 of 2.18 ms with every DRAM stage skipped);
# 512 halves is 5 rounds against 4.65 (93 %). Bit-exact (same digest at 64/128/512, identical CIFs);
# the op runs 2.07 -> 1.78 ms at 512 on a p150a. A/B knob; 0 = balance_split's choice (production).
T1_ROWS = 0
# T1_IL4 (lever trimul_t1_il4): a plan that already runs 16- or 8-row items (OpenDDE v2's c_z 512 plans 8) halves them
# again while balance_split lifts the core-round fill by >= 10 %, down to the kernel's 4-row items. 256 tokens on a
# 110-core p300c chip: 256 items fill 78 % of the rounds (busiest core 3, mean 2.33), 512 items 93 %. At 512 tokens
# 8-row items are already at 93 %, so the rule leaves 512 and up alone. Rows only move between cores (same LN, same
# K order), so a, b and g_out are bit-identical.
BF16_TILE, FP32_TILE = 2048, 4096


# Both data-movement cores gather (kernels/trimul_in_t1/gather.hpp): compute sends the even [a | b] channel tiles of a
# launch to the reader, which reads z for the next unit ahead (a later channel-group launch reads xn instead) and then
# gathers them, and the odd ones to the writer, beside g_out. The bytes land where the writer alone put them:
# bit-identical. This table turns it on at one-launch keys; trimul_t1split at any key where its staging fits L1 (t1_dm),
# channel-group plans included (Mol-1's c_z 448, and 320 at 256 tokens with bf16 weights). ESMFold2's c_z 256 key
# (8, 16, 8) takes both tables: see T1_MCAST. Boltz-2's c_z 128 (4, 8, 4) is writer-bound the same way: skipping T1's
# writes alone takes 0.31-0.38 of its 1.64-1.71 ms at 512 tokens. On two Galaxy BH chips at 1318-1337 MHz (interleaved
# rounds, a, b, g_out byte-identical, state/bzg/PIPET1.md) the split gather measured -0.15 / -0.21 ms a call on the
# full 12x10 grid and -0.36 / -0.42 together with t1_grid's 12x9; split with 8-row items on 12x10 lost (+0.14 / +0.18).
T1_SPLIT = {(12, 16, 12): 1, (8, 16, 8): 1, (4, 8, 4): 1}
# One core reads T1's resident weights and multicasts them to the grid (kernels/trimul_in_t1/reader.cpp T1MCAST)
# instead of every core pulling the same pages: 575 KB a core, 63 MB a call at RFD4's key. Same bytes in the same
# CBs, so a, b and g_out are bit-identical. An int (bench knob) applies to every key. The channel-group plans load
# the weights once per launch: c_z 320 twice (2 x 44 MB a call), 448 seven times (7 x 25 MB). One trimul call with
# the multicast there, qb2 p300 chip, 1350 MHz (bench.py t1mc), a, b and g_out torch.equal in every cell:
# c320 3.05 -> 2.71 ms at 256 tokens, 9.12 -> 8.94 at 512, 35.6 -> 35.9 at 1024;
# c448 5.27 -> 4.82 at 256, 16.7 -> 15.9 at 512, 66.6 -> 65.6 at 1024.
# c256 (ESMFold2), with T1_SPLIT, under its Blackhole set, same chip and clock: 6.16 -> 5.59 ms at 512, 25.9 -> 24.0 at
# 1024; the multicast alone is slower there (6.28 at 512). A 2 takes the multicast only where T1_SPLIT fires: at c256
# that is the bfp8-weight single launch (ESMFold2 on Blackhole, Protenix-v2 --fast on Wormhole), while Protenix-v2's
# bf16 two-launch plan on Blackhole keeps the plain reader (fold A/B there read 0.3-0.6 s slower with the multicast).
# rel_rms against float64 identical to every digit across arms (state/spd-m-esmfold-3.md, t1k, t1pb).
# c512 (four channel-group launches): the whole module (T1 + einsum + tail) under OpenDDE's Blackhole
# normal set, qb2 p300 chip at 1118-1318 MHz in-loop, output torch.equal: 5.44 -> 4.76 ms at 256 tokens,
# 15.7 -> 15.5 at 512, both orientations (perf/opendde_v2/wcfuse/t1mc.py).
# Boltz-2's c_z 128 (4, 8, 4), the module under boltz2.BH_LEVERS_NORMAL, Galaxy BH chip at 1331-1350 MHz, output
# torch.equal, two runs (perf/opendde_v2/wcfuse/t1mc.py --model boltz2, 15 and 61 reps): 512 start 3.994 -> 3.973 ms,
# end 3.953 -> 3.932 (the 15-rep run -0.005 and -0.049). Small and steady; capped at the sizes measured.
T1_MCAST = {(12, 16, 12): 1, (10, 20, 10): 1, (14, 28, 14): 1, (8, 16, 8): 2, (16, 32, 16): 1, (12, 24, 12): 1,
            (4, 8, 4): 1}
# Largest token count a key multicasts at. c512 at 1024 tokens (trimul_t1_3g, one process, interleaved, qb2 c1 at
# 1093-1150 MHz, output torch.equal): 62.4 -> 63.7 ms and 63.4 -> 64.8 ms with the multicast, so it stops at 512.
# Boltz-2's (4, 8, 4) was swept over the band above its cap, two chips, 31 reps, interleaved, output torch.equal
# everywhere, Galaxy BH at 1300-1350 MHz (t1mc5/t1mc6; host load ~50, so the least-contended rep is the honest
# statistic, start / end): 640 +0.118 / +0.105 ms, 768 +0.055 / +0.042 and +0.008 / +0.023, 896 +0.208 / +0.167,
# 1024 -0.066 / -0.073. Multicast loses across 640-896 and wins again at 1024, so it is not monotonic in S and a
# single maximum cannot hold both ends. 512 keeps the measured wins and skips the whole losing band; the 1024 win
# is 0.5 % of that call and not worth a second threshold.
T1_MCAST_SMAX = {(16, 32, 16): 512, (4, 8, 4): 512}


def _t1_knob(knob, key, default):
    return knob if isinstance(knob, int) else knob.get(key, default)


def _t1_nb_pref(key):
    return _t1_knob(T1_NB, key, 0) or GIN_MOVE_NB


def t1_dm(key, mask, w8, b8=False, split=False, wstream=False, il=None, xn8=False):
    """(NB, split) of T1's writer for the (kt, ct2, ntg) plan: the preferred NB and split (T1_SPLIT or `split`) where
    the staging fits the L1 gate t1_eligible applies, the split with a halved NB next, else GIN_MOVE_NB on the writer
    alone."""
    _l1_bank_bytes = _tt()._l1_bank_bytes
    plan = (1, il) if wstream and il else None
    fits = lambda nb, sp: t1_cb_bytes(*key, mask, nb=nb, w8=w8, split=sp, b8=b8, il=il, plan=plan, wstream=wstream, xn8=xn8) <= 0.85 * _l1_bank_bytes()  # noqa: E731
    nb = _t1_nb_pref(key)
    if split or _t1_knob(T1_SPLIT, key, 0) and (wstream or t1_plan(key, w8)[0] == 1):
        for n in (nb, nb // 2):
            if n >= 2 and fits(n, True):
                return n, True
    return (nb if fits(nb, False) else GIN_MOVE_NB), False


def t1_nb(key, mask, w8):
    return t1_dm(key, mask, w8)[0]


def set_t1(on: bool) -> bool:
    """A/B switch for the paired harness. Returns the previous state."""
    global T1
    prev, T1 = T1, bool(on)
    return prev


def _t1_ln_batch_mb(opt_lnb, il, pre, stats, multi_ln1, no_gb=0):
    if not opt_lnb or pre or (stats and not no_gb):
        return 0
    mb = (2 if (stats or (multi_ln1 and il <= 8)) else 4) if isinstance(opt_lnb, bool) else int(opt_lnb)
    if stats and mb * 256 > 2048:
        return 0
    return mb if mb >= 2 and il % mb == 0 else 0


def t1_cb_plan(kt, ct2, ntg, mask, rb=None, nb=None, il=None, w8=False, split=False, b8=False, fg=False, plan=None,
               ng=None, qn=None, pre=False, stats=False, skip_rd_stage=False, dbl_out=None,
               ln_batch=None, fgd=None, zpre=None, no_gb=0, t1_lnf=0, b8b=False, wstream=False, wpair=0,
               pair4=None, t1_or=False, t1_or_rb=1, t1_or_pj_dbl=0, t1_or_xc_bfp8=0, fold_bias=False, ws_qc=1, ws_wo_res=False,
               t1_or_ln_mb=None, t1_or_drop_eps=0, wpair4_tile=0):
    """T1's circular buffers per core for one launch of the (kt, ct2, ntg) plan,
    ([(index, tiles)], [(index, fp32 tiles)]); tiles are bf16 but in T1_W_CBS under `w8` and T1_B8_CBS under `b8`.
    Independent of N: N only sets how many units each core runs. `split` (T1_SPLIT): c_2's two channel tiles become
    one for each data-movement core, and the reader stages its own gather. `b8` at 8-row items adds the exponent holds
    (kernels/trimul_in_t1/gather.hpp), 1 KB per channel tile a core gathers. `fg` (t1_fgate) has no p / g CBs and
    spends part of their L1 on a second channel tile in each a / b CB, so the gathers keep running through the next
    item's layer_norm instead of idling on an empty CB. `plan`: this (groups, il) instead of `t1_plan`'s (t1_fit's search).
    `mask`: True the mask goes through compute, "gather" the gathers fold it (t1_fgate).
    `ng`: one launch's g_out tiles (`t1_group`), else the largest group's. The g_out CBs must hold whole pushes of
    exactly the launch's NG: a 2 x 4 tile c_19 taking 3-tile pushes wraps inside a push and corrupts g_out.
    `qn`: one launch's [a | b] tiles (t1_layout), else the plan's. `pre`: a launch that reads xn (T1PRE) and runs no
    layer_norm, so it has no z rows (c_7), fp32 scratch (c_16, c_17) or xn stage (c_20). `stats` (fused_in_ln's
    forwarded row statistics): the mean and rstd CBs hold as many row tiles as the z CB, and c_22 stages one barrier's
    256-byte stats pages."""
    nb = _t1_nb_pref((kt, ct2, ntg)) if nb is None else nb
    rb = T1_RB if rb is None else rb
    fgd = T1_FGD if fgd is None else int(fgd)
    zpre = T1_ZPRE if zpre is None else int(zpre)
    groups, plan_il = plan or t1_plan((kt, ct2, ntg), w8)
    il = plan_il if il is None else il
    ln_mb = _t1_ln_batch_mb(T1_LN_BATCH if ln_batch is None else ln_batch, il, pre, stats,
                            bool(T1_LN1 and groups > 1), no_gb=no_gb)
    ln_batch = bool(ln_mb)
    dbl_out = bool(T1_DBL_OUT if dbl_out is None else dbl_out)
    or_rb = int(t1_or_rb) if t1_or else 0
    rb = or_rb if t1_or else (ln_mb if ln_mb else min(rb, il // 4))  # 1/2 under T1OR; 8/4/2 otherwise
    qn, ng = ct2 // groups if qn is None else qn, -(-ntg // groups) if ng is None else ng
    st_n = 32 if nb == 32 else 2 * nb
    bf = [(0, 4 * ws_qc * kt if wstream else 2 * qn * kt),  # [Wp^T | Wg^T]: 2-slot streamed or resident
          (1, il * kt),          # layer_norm(z) of one unit, slot dt * il + row
          (2, 2 * il),           # a / b tiles to the writer, two channel tiles
          (4, il),
          (5, il),               # p and sigmoid(g)
          (7, max(2, zpre) * rb * kt),      # raw z rows, double buffered (zpre: deeper)
          (8, kt), (9, kt),      # gamma, beta
          (10, 1),               # 1/K reduce scaler
          (24, st_n)]            # the writer's gather staging
    if split:
        out_mult = 1 if fg else (2 if dbl_out else 1)
        bf[2] = (2, out_mult * il)
        bf += [(21, out_mult * il),  # the reader's a / b channel tile
               (25, 1 if skip_rd_stage else st_n)]         # the reader's gather staging
    if fg:
        bf = [(i, fgd * t if i in (2, 21) else t) for i, t in bf if i not in (4, 5)]
    if (b8 or b8b) and il == 8:
        slots = qn // (2 if split else 1)
        use_p4 = bool(T1_PAIR4 if pair4 is None else pair4)
        wslots = -(-qn // 2)
        tslots = min(int(wpair4_tile), wslots) if (wpair and b8 and split and not skip_rd_stage and use_p4 and wpair4_tile) else 0
        hmult = 2 if (use_p4 and wpair and b8 and split and not skip_rd_stage) else 1
        hslots = wslots - tslots if (wpair and b8 and split and not skip_rd_stage and use_p4) else slots
        hcnt = -(-hslots // 2) * hmult
        if hcnt:
            bf += [(26, hcnt)] + ([(27, hcnt)] if (split and b8) else [])
    if wpair and b8 and il == 8 and split and not skip_rd_stage:
        use_p4 = bool(T1_PAIR4 if pair4 is None else pair4)
        wslots = -(-qn // 2)
        tslots = min(int(wpair4_tile), wslots) if (use_p4 and wpair4_tile) else 0
        st_tiles = tslots * 17 + (wslots - tslots) * 8
        bf = [(i, st_tiles if i in (24, 25) else t) for i, t in bf]
    if ng:
        gsbw = 4 if ng % 4 == 0 else (2 if ng % 2 == 0 else 1)
        bf += [(18, 2 * kt * gsbw if (wstream and not ws_wo_res) else kt * ng),  # Wg_out: 2-slot streamed or resident
               (19, 2 * gsbw if wstream else 2 * ng)]        # g_out, double buffered
    if mask == "gather":         # t1_fgate with a mask: the mask tile of each gathering core, nothing in compute
        bf += [(28, 1)] + ([(3, 1)] if split else [])
    elif mask:
        bf += [(3, 1), (6, il),  # the mask tile and its row-broadcast cuts
               (15, il if (ln_batch and il <= 16) else 4)]  # g * m of one block (hoisted for IL <= 16 under T1_LN_BATCH)
    if T1_LN1 and groups > 1 and not pre:
        bf += [(20, 2 * kt)]     # xn of one row tile to the writer (T1_LN1), double buffered
    if no_gb:
        bf = [(i, t) for i, t in bf if i not in (8, 9)]
        if fold_bias:
            bf += [(8, 2 * qn + ng)]
    ln_s = ln_mb if ln_mb else 1
    tmp_t = (1 if (stats and no_gb)
             else ln_s if ((t1_lnf & 1) and not stats and (no_gb or (t1_lnf & 2)))
             else ln_s * kt)
    xc_t = ln_s * kt
    var_t = 1 if (stats or (t1_lnf & 1)) else ln_s
    f32 = [(11, 1), (12, ln_s), (13, var_t), (14, ln_s), (16, xc_t), (17, tmp_t)]   # eps, mean, var, rstd, xc, tmp
    if stats:
        assert rb * 256 <= 2048
        f32[1] = (12, max(2, zpre) * rb)
        f32[3] = (14, max(2, zpre) * rb)
        if no_gb and (t1_lnf & 2):
            # compute.cpp's T1_LN_NO_GB && (T1_LN_FUSED & 2) && T1STATS path never references cb_var (13) or cb_tmp (17).
            f32 = [(i, t) for i, t in f32 if i not in (13, 17)]
        bf += [(22, 1)]          # one barrier's stats pages
    if t1_or:
        or_mb = (int(t1_or_ln_mb) if t1_or_ln_mb in (1, 2, 4)
                 else (or_rb if (t1_or_xc_bfp8 and or_rb >= 2) else 1))
        if t1_or_xc_bfp8:
            f32 = [(11, 1), (12, or_mb), (14, or_mb), (17, or_mb)]
            bf += [(16, or_mb * kt)]
        elif or_mb > 1:
            f32 = [(11, 1), (12, or_mb), (14, or_mb), (16, or_mb * kt), (17, or_mb)]
        else:
            f32 = [(11, 1), (12, 1), (14, 1), (16, kt), (17, 1)]   # eps, mean, rstd, xc, tmp (drops c_13 var)
        if t1_or_drop_eps:
            f32 = [(i, t) for i, t in f32 if i != 11]
        bf += [(29, kt), (30, (2 if t1_or_pj_dbl else 1) * kt), (31, 1)]  # pi, pj (1x or 2x), pj row-0 backup
    elif pre:
        bf, f32 = [(i, t) for i, t in bf if i != 7], [(i, t) for i, t in f32 if i not in (16, 17)]
    if T1_L1_OUTPUT == "ab":
        # No gather staging. One push at a time for the writer's operand and gate.
        bf = [(i, il if i == 2 else ng if i == 19 else n) for i, n in bf if i not in (24, 25)]
    return bf, f32


T1_W_CBS = (0, 18)                # the resident weight CBs, bfp8 under trimul_t1w8
T1_B8_CBS = (2, 21, 24, 25)       # a / b on their way out and the gather staging, bfp8 under trimul_t1b8
T1_B8B_CBS = (2, 24)              # b only (writer output + gather staging), bfp8 under trimul_t1_b8b
# trimul_t1g8: g_out (c_19 and the DRAM tensor) bfp8 at RFD4's key, Mol-1's c_z 320 / 448 keys and Protenix-v2's
# c_z 256 (whichever model turns the lever on); T1_G8 forces it on for the benches.
T1_G8 = False
T1_GRID_OVERRIDE = None   # a probe sets a (rows, cols) grid here to replace the planned one
T1_G8_KEYS = {(12, 16, 12), (10, 20, 10), (14, 28, 14), (8, 16, 8), (12, 24, 12), (16, 32, 16)}
# Boltz-2's trunk key (4, 8, 4) (c_z 128, hidden 128, g_out 128) is deliberately NOT here. Priced on the S1 + S4
# normal stack at 512 tokens on a p300c chip, 11 x 10 grid, AICLK 1331-1343: 8.650 s a warm fold with the lever on
# and 8.542 s with trimul_t1b8 beside it, against 8.467 s with the gate bf16, so it COSTS 0.08-0.18 s, and it moves
# the top pose 0.434 A on the stable half of the page cell. Boltz-2's gate is 4 tiles wide, a quarter of RFD4's, so
# the DRAM-bound tail reads too few gate bytes for bfp8 to pay for its pack (state/bzx/PRECISION.md, screen5). It also
# disables auto_l1 at (1, 512) and fails ipTM when stacked with the bfp8 trio.
# trimul_t1_fgate: p and g of a channel tile in one 2 x 2 matmul block and a = p * sigmoid(g) on the packer's SFPU in
# DST, no p / g round trip through L1 and no FPU gate multiply (kernels/trimul_in_t1 T1FGATE). Packer sigmoid only.
# The mask multiply has no room in a 4-tile fp32 DST half, so a masked call qualifies only when the caller says its
# mask is 0/1 (`mask01`): compute then runs unmasked and the gathers zero `a` where the mask does (T1GMASK), which is
# the unmasked result times the mask, value for value. T1_FG forces it on for the benches.
T1_FG = False
T1_FG_G8 = False
T1_FG_B8 = False
T1_FG_AB = False
T1_FG_G_L1 = False
T1_FG_IL = 0
T1_LUT2Z_PIPE = False
T1_GMASK_STATS = [0]             # calls that actually moved a mask to the gather
T1_GMASK = False                 # probe gather masking independently of the gate multiply
T1_FG_KEYS = {(12, 16, 12), (4, 8, 4), (10, 20, 10), (14, 28, 14), (8, 16, 8), (16, 32, 16)}
T1_FGD = 2                        # channel tiles in each a / b CB under t1_fgate
# Bench knobs for T1's reader under T1_SPLIT (kernels/trimul_in_t1/reader.cpp): T1_ZPRE barriers of the next item read
# ahead of the gathers (c_7 holds max(2, T1_ZPRE)), T1_ZIL the rest read between gather tiles. Bit-identical.
T1_ZPRE = 2
T1_ZIL = 0
# Bench knob: T1's gather ends each channel tile on a write flush, not a barrier (gather.hpp T1WFL). Bit-identical.
T1_WFL = 0
# fused_in_ln `stats`: forwarded rstd rounded to bf16 in T1's reader, 1 to nearest even, 2 upward, 0 kept fp32
# (kernels/trimul_in_t1/reader.cpp T1STATS_RND). Upward: T1 bench at 352 vs float64, g rel rms 0.0129 up, 0.0140
# nearest, 0.0156 fp32, 0.0131 with T1's own statistics (stdiag4, WH 1000 MHz).
T1_STATS_RND = 2


def t1_fgate(key, mask, fg=False, mask01=False):
    return (bool(fg or T1_FG) and key in T1_FG_KEYS and (mask is None or mask01) and _t1_psig()
            and not RNE & 1)


def t1_cb_b8(i, w8, b8, b8b=False):
    return (w8 and i in T1_W_CBS) or (b8 and i in T1_B8_CBS) or (b8b and i in T1_B8B_CBS)


def t1_cb_bytes(kt, ct2, ntg, mask, rb=None, nb=None, w8=False, split=False, b8=False, il=None, plan=None, ng=None,
                qn=None, pre=False, fg=False, skip_rd_stage=False, dbl_out=None, ln_batch=None, fgd=None, zpre=None,
                no_gb=0, t1_lnf=0, xn8=False, b8b=False, wstream=False, wpair=0, stats=False, g8=False, x8=False,
                pair4=None, t1_or=False, t1_or_rb=1, t1_or_pj_dbl=0, t1_or_xc_bfp8=0, fold_bias=False, ws_qc=1, ws_wo_res=False,
                t1_or_ln_mb=None, t1_or_drop_eps=0, wpair4_tile=0):
    use_wpair = bool(wpair and b8 and il == 8 and split and not skip_rd_stage)
    bf, f32 = t1_cb_plan(kt, ct2, ntg, mask, rb, nb, il=il, w8=w8, split=split, b8=b8, plan=plan, ng=ng, qn=qn, pre=pre, fg=fg,
                         stats=stats, skip_rd_stage=skip_rd_stage, dbl_out=dbl_out, ln_batch=ln_batch, fgd=fgd, zpre=zpre,
                         no_gb=no_gb, t1_lnf=t1_lnf, b8b=b8b, wstream=wstream, wpair=wpair, pair4=pair4,
                         t1_or=t1_or, t1_or_rb=t1_or_rb, t1_or_pj_dbl=t1_or_pj_dbl, t1_or_xc_bfp8=t1_or_xc_bfp8,
                         fold_bias=fold_bias, t1_or_ln_mb=t1_or_ln_mb, t1_or_drop_eps=t1_or_drop_eps, ws_qc=ws_qc, ws_wo_res=ws_wo_res,
                         wpair4_tile=wpair4_tile)
    return (sum(t * (MG.tile_bytes(ttnn.bfloat8_b) if ((t1_cb_b8(i, w8, b8, b8b) and not (use_wpair and i in (24, 25)))
                                                       or (xn8 and i == 1) or (g8 and i == 19) or (x8 and i == 7)
                                                       or (t1_or and t1_or_xc_bfp8 and i == 16))
                     else BF16_TILE)
                for i, t in bf)
            + sum(t for _, t in f32) * FP32_TILE)


def t1_host_weights(g_in_t, p_in_t, g_out_t, ln_w=None, p_half=False):
    """T1's three weights from the checkpoint's [K, 2 * hidden] g_in / p_in (already transposed, as
    `TriangleMultiplication` keeps them) and [K, c_z] g_out: wpT = [p_a | p_b]^T and
    wgT = [g_a | g_b]^T, each [2 * hidden, K] with the hidden channels in their natural order (one
    chunk, so no gp_roles reordering applies), and Wg_out as is. When `ln_w` is given (zero-bias
    LayerNorm folded on host, lever `t1_ln_nogb`), scales each input-channel row by `ln_w` in float64."""
    h = int(g_in_t.shape[-1]) // 2
    assert int(p_in_t.shape[-1]) == 2 * h
    assert int(g_in_t.shape[0]) == int(p_in_t.shape[0]) == int(g_out_t.shape[0])
    if ln_w is not None:
        g64 = ln_w.detach().double().reshape(-1, 1)
        p_in_t = (p_in_t.double() * g64).float()
        g_in_t = (g_in_t.double() * g64).float()
        g_out_t = (g_out_t.double() * g64).float()
    if p_half:
        p_in_t = p_in_t * 0.5
    return p_in_t.t().contiguous(), g_in_t.t().contiguous(), g_out_t.contiguous()


def t1_fold_bias(ln_b, p_in_t, g_in_t, g_out_t, p_half=False):
    """Pre-broadcast bf16 folded bias tiles [1, 1, 32, (2*QN + NG)*32] for T1_LN_FOLD_BIAS:
    bp = wpT @ ln_b (col-bcast for W^T @ xn^T), bg = wgT @ ln_b (col-bcast), bgo = ln_b @ wgo (row-bcast)."""
    import torch
    b64 = ln_b.detach().double()
    bp = (b64 @ p_in_t.detach().double() * (0.5 if p_half else 1.0)).float()
    bg = (b64 @ g_in_t.detach().double()).float()
    bgo = (b64 @ g_out_t.detach().double()).float()
    qn = bp.numel() // TILE
    ng = bgo.numel() // TILE
    t_bp = bp.reshape(qn, TILE, 1).expand(qn, TILE, TILE)
    t_bg = bg.reshape(qn, TILE, 1).expand(qn, TILE, TILE)
    t_bgo = bgo.reshape(ng, 1, TILE).expand(ng, TILE, TILE)
    all_t = torch.cat([t_bp, t_bg, t_bgo], dim=0).permute(1, 0, 2).reshape(1, 1, TILE, (2 * qn + ng) * TILE)
    return all_t.contiguous()


def t1_pair_rows(wT, groups):
    """`wT` ([2 * hidden, K], rows [a | b]) reordered as one [a_g | b_g] block per channel group, the order
    T1PAIR's launches read (kernels/trimul_in_t1/unit.hpp t1_q::Route): group g's a and b cover the same
    hidden / groups channels. A pure row permutation of the same values."""
    h = int(wT.shape[0]) // 2
    assert h % groups == 0, (h, groups)
    w = h // groups
    return wT[[o + i for g in range(groups) for o in (g * w, h + g * w) for i in range(w)]].contiguous()


def t1_pair_free(nu, ncores, near=False):
    """Whether running `nu` 8-row items in face-pair pairs (bfp8 a / b, t1_unit) keeps the busiest core's item count.
    Where it does not (256 tokens on a 110-core p300c: 4 items instead of 3, the trunk 0.987x in t1s run5), a and b
    stay bf16. On a 130-core p150a it is free at 256 and 512 tokens, not at 384 (5 items -> 6).
    `near` also pairs where the busiest core goes from seven or more items to one more: the contraction then reads
    half the bytes and T1 writes half, which outweighs the item (352 tokens on a 72-core Wormhole chip, 7 -> 8 at
    batch 1 and 27 -> 28 at batch 4: trunk call 408.4 -> 405.5 and 1379.5 -> 1297.7 ms, state/rfn/WH-BYTES.md)."""
    one, two = -(-nu // ncores), 2 * -(-nu // (2 * ncores))
    return two == one or (near and two - one <= one // 7)


def t1_split(nu, ncores, pair=False, pair4=False):
    """Units (b, xt, yt) per core, as gin_moved splits them: [(first unit, count)] per core. `pair`: whole pairs of
    items (t1_unit), so one core runs both 8-row halves of a face pair. `pair4`: whole 4-item tiles (h=0..3)."""
    if pair4:
        return [(4 * u0, 4 * n) for u0, n in t1_split(nu // 4, ncores)]
    if pair:
        return [(2 * u0, 2 * n) for u0, n in t1_split(nu // 2, ncores)]
    out, u0 = [], 0
    for c in range(ncores):
        n = nu // ncores + (c < nu % ncores)
        out.append((u0, n))
        u0 += n
    assert u0 == nu
    return out


# The kernels' page arithmetic, mirrored here so the CPU test can check it against torch.
def t1_unit(u, S_t, h_n, pair=False):
    """kernels/trimul_in_t1/unit.hpp: item u as (b, xt, h, yt), `h_n` = 32 // IL items an x tile. `pair`: items 2k and
    2k + 1 are rows 16 hp .. 16 hp + 15 of one (b, xt, yt), the two halves of a face pair."""
    b, xt = u // (S_t * S_t * h_n), (u // (S_t * h_n)) % S_t
    if pair:
        return b, xt, 2 * ((u // (2 * S_t)) % (h_n // 2)) + (u & 1), (u // 2) % S_t
    return b, xt, (u // S_t) % h_n, u % S_t


def t1_x_page(b, xt, yt, il, dt, S_t, kt):
    """reader.cpp: z tile of row tile (b, x = xt * 32 + il, yt), channel tile dt."""
    return ((b * S_t * 32 + xt * 32 + il) * S_t + yt) * kt + dt


def t1_ab_page(b, q, c, xt, yt, ct, S_t):
    """writer.cpp: [B, C, S, S] tile of channel (q % ct) * 32 + c at (xt, yt); q < ct is a."""
    return ((b * ct + q % ct) * 32 + c) * S_t * S_t + xt * S_t + yt


def t1_g_page(b, xt, yt, il, n, S_t, ntg):
    """writer.cpp: g_out tile of row tile (b, xt * 32 + il, yt), channel tile n, in z's layout."""
    return ((b * S_t * 32 + xt * 32 + il) * S_t + yt) * ntg + n


def t1_mask_ok(mask, x):
    """Whether T1 folds `mask` into `a`: a bf16 tiled DRAM [B, S, S] pair mask for x [B?, S, S, K],
    the shape gin_moved's reader cuts (m[b, x, y], applied before the move)."""
    shp = [int(d) for d in x.shape]
    B = shp[0] if len(shp) == 4 else 1
    return (mask is not None and len(shp) in (3, 4)
            and tuple(int(d) for d in mask.padded_shape) == (B, shp[-2], shp[-2])
            and tuple(int(d) for d in mask.shape) == (B, shp[-2], shp[-2])
            and mask.dtype == ttnn.bfloat16 and mask.layout == ttnn.TILE_LAYOUT
            and mask.memory_config() == ttnn.DRAM_MEMORY_CONFIG)


# Audit for the `mask01` claim trimul_t1_fgmask rides on (TT_BIO_T1_MASK01_AUDIT=1). Under the fused gate a
# masked call computes UNMASKED and the gathers zero `a` where the mask is 0, which equals the masked result
# only if the mask really holds nothing but 0 and 1. Counts [calls, calls with a value outside {0, 1}] and
# keeps the worst offending value seen.
T1_MASK01_AUDIT = [0, 0, 0.0]


def t1_mask01_audit(mask):
    """Download `mask` once per call and record any value that is neither 0 nor 1."""
    m = ttnn.to_torch(mask).float()
    bad = (m != 0) & (m != 1)
    T1_MASK01_AUDIT[0] += 1
    if T1_MASK01_AUDIT[0] == 1:
        print(f"T1_MASK01_AUDIT: live, first mask {tuple(m.shape)} min {float(m.min()):.6g} "
              f"max {float(m.max()):.6g} zeros {int((m == 0).sum())}", flush=True)
    if T1_MASK01_AUDIT[0] % 200 == 0:
        print(f"T1_MASK01_AUDIT: {T1_MASK01_AUDIT[0]} masked fused-gate calls, "
              f"{T1_MASK01_AUDIT[1]} with a value outside {{0, 1}}", flush=True)
    if bool(bad.any()):
        T1_MASK01_AUDIT[1] += 1
        worst = float(m[bad].abs().max())
        T1_MASK01_AUDIT[2] = max(T1_MASK01_AUDIT[2], worst)
        print(f"T1_MASK01_AUDIT: {int(bad.sum())} of {m.numel()} mask values outside "
              f"{{0, 1}}, worst |v| = {worst:.6g}", flush=True)


def t1_any() -> bool:
    """T1 may serve some plan: the knob, trimul_t1 (every plan's master), or a wide plan's own lever."""
    lever = _tt_mod().lever
    return T1 or lever("trimul_t1") or any(lever(v) for v in T1_WIDE_LEVERS)


def t1_eligible(x, ln_w, ln_b, wpT, wgT, wgo, mask=None, fold_bias=False):
    """None when T1 serves this call, else the reason it does not."""
    lever = _tt_mod().lever
    on = T1 or lever("trimul_t1")
    if not t1_any():
        return "off"
    for t in (x, wpT, wgT, wgo):
        if t is None or t.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b) or t.layout != ttnn.TILE_LAYOUT:
            return "dtype"
        if t.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            return "memcfg"
    w8 = t1_w8(wpT, wgT, wgo)
    if x.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b) or w8 is None:   # bfp8: pair_bfp8z's z
        return "dtype"
    shp = [int(d) for d in x.shape]
    if len(shp) not in (3, 4) or shp[-2] != shp[-3] or shp[-2] % TILE or shp[-1] % TILE:
        return "act_shape"
    if [int(d) for d in x.padded_shape] != shp:
        return "padded_shape"
    K = shp[-1]
    if (len(wpT.shape) != 2 or [int(d) for d in wpT.shape] != [int(d) for d in wgT.shape]
            or int(wpT.shape[-1]) != K or int(wpT.shape[-2]) % (2 * TILE)):
        return "weight_shape"
    if len(wgo.shape) != 2 or int(wgo.shape[-2]) != K or int(wgo.shape[-1]) % TILE:
        return "gout_shape"
    key = (K // TILE, int(wpT.shape[-2]) // TILE, int(wgo.shape[-1]) // TILE)
    wide = t1_wide_lever(key)
    if key not in T1_KEYS and not wide:
        return "key=" + "x".join(map(str, key))
    if wide:
        if not (lever(wide) or (on and T1_C256)):
            return wide[len("trimul_t1_"):] + "_off"
    elif not on:
        return "off"
    if not ((_vec_ok(ln_w, K) or fold_bias) and _vec_ok(ln_b, K)):
        return "ln_params"
    if mask is not None and not t1_mask_ok(mask, x):
        return "mask"
    l1_lim = _tt_mod()._l1_bank_bytes()
    # Scope the 1.0x L1 tight-plan allowance to Wormhole (53bb3bb6fd); on Blackhole Mol-1,
    # keeping the 0.85x gate preserves the S11-graded c_z=448 S>512 path (9W8A 2/4 vs 0/4).
    tight = bool(w8 and _tt_mod().is_wormhole() and _lever("trimul_t1_c448g2") and _t1_tight_here(key))
    if t1_cb_bytes(*key, mask is not None, nb=GIN_MOVE_NB, w8=w8) > (1.0 if tight else 0.85) * l1_lim:
        return "l1"
    return None


def t1_w8(wpT, wgT, wgo):
    """True when all three weights are bfp8, False when all are bf16, None when mixed."""
    d = {t.dtype for t in (wpT, wgT, wgo) if t is not None}
    return True if d == {ttnn.bfloat8_b} else False if d == {ttnn.bfloat16} else None


def _t1_ln_blk():
    if T1_LN_BLK is not None:
        return int(T1_LN_BLK)
    is_wormhole = _tt().is_wormhole
    return 4 if is_wormhole() else 1


def _t1_psig_nostall():
    return bool(T1_PSIG_NOSTALL)


def _t1_ln_fused(B, stats, ln1=0):
    if ln1 == 2:
        return 0
    if T1_LN_FUSED is not None and T1_LN_FUSED is not False:
        return int(T1_LN_FUSED)
    _env_lnf = os.environ.get("TT_BIO_T1_LN_FUSED")
    if _env_lnf not in (None, ""):
        return int(_env_lnf)
    if T1_LN_FUSED is False or not _lever("trimul_ln_fused"):
        return 0
    if stats is not None:
        return 2 if B >= 2 else 0
    return 3 if B >= 2 else 1


def _t1_or_eff_opts(is_wh=None):
    """Effective T1OR v2 knobs.

    On Wormhole with T1_OR_WH_V2 enabled, applies the verified r1_pj1_ov1_pd0_zo1
    profile when knobs are left at their sentinel defaults (BH stays verbatim).
    """
    use_wh = (bool(T1_OR_WH_V2) and _tt().is_wormhole()) if is_wh is None else (bool(T1_OR_WH_V2) and bool(is_wh))
    if use_wh:
        return dict(
            rb=int(T1_OR_RB) if int(T1_OR_RB) in (1, 2, 4) else 1,
            pj_dbl=int(T1_OR_PJ_DBL) if int(T1_OR_PJ_DBL) in (0, 1) else -2,
            xc_bfp8=1,
            ln_mb=int(T1_OR_LN_MB) if int(T1_OR_LN_MB) in (1, 2, 4) else 1,
            wr_mode=2,
            zo_op=1,
            pfid=int(T1_OR_PFID),
            qfid=int(T1_OR_QFID),
            no_pre=int(bool(T1_OR_NO_PRE)),
            drop_eps=1,
            fast_copy=1,
            ovlp=1,
            pre_defer=int(T1_OR_PRE_DEFER),
        )
    use_bh_v3 = ((not _tt().is_wormhole()) and _lever("trimul_t1_v3")) if is_wh is None else ((not bool(is_wh)) and _lever("trimul_t1_v3"))
    return dict(
        rb=int(T1_OR_RB),
        pj_dbl=int(T1_OR_PJ_DBL),
        xc_bfp8=int(bool(T1_OR_XC_BFP8)),
        ln_mb=int(T1_OR_LN_MB),
        wr_mode=2 if (use_bh_v3 and int(T1_OR_WR_MODE) == 0) else int(T1_OR_WR_MODE),
        zo_op=1 if (use_bh_v3 and not bool(T1_OR_ZO_OP)) else int(bool(T1_OR_ZO_OP)),
        pfid=int(T1_OR_PFID),
        qfid=int(T1_OR_QFID),
        no_pre=int(bool(T1_OR_NO_PRE)),
        drop_eps=int(bool(T1_OR_DROP_EPS)),
        fast_copy=int(bool(T1_OR_FAST_COPY)),
        ovlp=int(bool(T1_OR_OVLP)),
        pre_defer=int(T1_OR_PRE_DEFER),
    )


def _t1_or_ln_mb_eff(or_rb, or_xc_b8, ln_mb_opt=None):
    v = int(T1_OR_LN_MB if ln_mb_opt is None else ln_mb_opt)
    if v in (1, 2, 4):
        return v
    return or_rb if (or_xc_b8 and or_rb >= 2) else 1


def _t1_or_select_cfg(pkey, mask_tag, nb, w8, split, b8, il, fg, dbl_out, fgd, zpre, no_gb, xn8, b8b,
                      wpair, g8, x8, pair4, l1_gate, is_wh=None):
    """Pick `(rb, pj_dbl, xc_bfp8)` for T1OR that fits `l1_gate`, or None."""
    opts = _t1_or_eff_opts(is_wh=is_wh)
    xc_b8 = int(bool(opts["xc_bfp8"] and x8))
    drop_eps = int(bool(opts["drop_eps"]))
    rbs = (int(opts["rb"]),) if int(opts["rb"]) in (1, 2, 4) else (2, 1)
    pj_opt = int(opts["pj_dbl"])
    pjs = (pj_opt,) if pj_opt in (0, 1) else ((1, 0) if pj_opt == -2 else (0, 1))
    for rb in rbs:
        if il % rb != 0:
            continue
        or_mb = _t1_or_ln_mb_eff(rb, xc_b8, ln_mb_opt=opts["ln_mb"])
        if il % or_mb != 0 or or_mb > rb:
            continue
        for pj_dbl in pjs:
            if t1_cb_bytes(*pkey, mask_tag, nb=nb, w8=w8, split=split, b8=b8, il=il, fg=fg,
                           dbl_out=dbl_out, ln_batch=False, fgd=fgd, zpre=zpre, no_gb=no_gb,
                           t1_lnf=0, xn8=xn8, b8b=b8b, wpair=wpair, stats=False, g8=g8, x8=x8,
                           pair4=pair4, t1_or=True, t1_or_rb=rb, t1_or_pj_dbl=pj_dbl,
                           t1_or_xc_bfp8=xc_b8, t1_or_ln_mb=or_mb, t1_or_drop_eps=drop_eps) <= l1_gate:
                return (rb, pj_dbl, xc_b8)
    return None


def _build_t1(x, ln_w, ln_b, wpT, wgT, wgo, outs, grid, ckc, mask, eps, il, nb, b8=False, group=0, ln1=0, xn=None,
              split=False, mcast=False, fg=False, pair=False, launch=None, stats=None, gm=False, opts=None,
              no_gb=0, xn8=False, b8b=False, wstream=False, wpair=0, pair4=None,
              zpipe=None, gout_fl=None, outer_res=None, z_out=None, t1_or_cfg=None, fold_bias=False, p_half=0,
              sigpoly_ov=None, wpair_trid=None, ln_fid=None, wpair4_tile=0):
    """The program of channel group `group` of the T1_PLANS entry for this call, `il` row tiles per item.
    `ln1` (T1_LN1): 1 the launch also writes xn into `xn`, 2 it reads xn as `x` and runs no layer_norm.
    `launch`: this launch's (Q0, QN, N0, NG) from t1_layout, else t1_group's for `group`.
    `split` (T1_SPLIT): the reader gathers the even channel tiles. `mcast` (T1_MCAST): core (0, 0) reads the
    weights and multicasts them; the entry's "mc" common args and "sems" go with every launch. `fg` (t1_fgate):
    the gate is fused in DST. `stats`: z's forwarded row statistics (fused_in_ln), read by a launch that runs the
    layer_norm."""
    import struct
    shp = [int(d) for d in x.shape]
    B = shp[0] if len(shp) == 4 else 1
    St, kt, ct2 = shp[-2] // TILE, shp[-1] // TILE, int(wpT.shape[-2]) // TILE
    ntg = int(wgo.shape[-1]) // TILE
    w8 = bool(t1_w8(wpT, wgT, wgo))
    groups = 1 if wstream else t1_plan((kt, ct2, ntg), w8)[0]   # a wstream launch is the whole plan
    q0, qn, n0, ng = launch or t1_group(ct2, ntg, groups, group)
    if opts is None:
        opts = (T1_LN_BATCH, bool(T1_RR), bool(T1_DIRECT_L1_A), int(os.environ["TT_BIO_T1_Q_ORDER"]) if "TT_BIO_T1_Q_ORDER" in os.environ else int(T1_Q_ORDER),
                bool(T1_DBL_OUT), int(T1_WFL), _t1_psig_nostall(), int(T1_ZIL),
                bool(T1_H_OUTER), int(_t1_knob(T1_GATH_WR, (kt, ct2, ntg), 0)), int(T1_FGD), int(T1_ZPRE))
    elif len(opts) == 8:
        opts = tuple(opts) + (bool(T1_H_OUTER), int(_t1_knob(T1_GATH_WR, (kt, ct2, ntg), 0)), int(T1_FGD), int(T1_ZPRE))
    (opt_lnb, opt_rr, opt_dl1a, opt_qo, opt_dbl, opt_wfl, opt_nostall, opt_zil,
     opt_ho, opt_gwr, opt_fgd, opt_zpre) = opts
    no_gb = 1 if no_gb else 0
    t1_or = outer_res is not None
    or_opts = _t1_or_eff_opts() if t1_or else None
    or_rb, or_pj_dbl, or_xc_b8 = (t1_or_cfg if (t1_or and t1_or_cfg is not None) else (1, 0, 0))
    or_mb = _t1_or_ln_mb_eff(or_rb, or_xc_b8, ln_mb_opt=or_opts["ln_mb"]) if t1_or else 1
    or_drop_eps = int(bool(or_opts["drop_eps"])) if t1_or else 0
    or_fast_copy = int(bool(or_opts["fast_copy"])) if t1_or else 0
    or_ovlp = int(bool(or_opts["ovlp"])) if t1_or else 0
    or_pre_defer = int(or_opts["pre_defer"]) if (t1_or and or_ovlp) else 0
    ln_mb = 0 if t1_or else _t1_ln_batch_mb(opt_lnb, il, ln1 == 2, stats is not None, bool(T1_LN1 and groups > 1), no_gb=no_gb)
    ln_batch = bool(ln_mb)
    rb = or_rb if t1_or else (ln_mb if ln_mb else min(T1_RB, il // 4))
    gx, gy = grid
    core_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    nu = B * St * St * (32 // il)
    ncores = gx * gy
    want_p4 = bool(T1_PAIR4 if pair4 is None else pair4)
    use_pair4 = bool(want_p4 and wpair and b8 and il == 8 and split and not wstream and nu % 4 == 0)
    use_rr = bool(opt_rr and not ((b8 or b8b) and il == 8))
    if use_rr:
        splits = [(c, nu // ncores + (c < nu % ncores)) for c in range(ncores)]
    else:
        splits = t1_split(nu, ncores, pair=(b8 or b8b) and il == 8, pair4=use_pair4)
    if wstream and mcast:
        row_max = [max((splits[cy * gx + cx][1] for cx in range(gx) if cy * gx + cx < len(splits)), default=0)
                   for cy in range(gy)]
        row_py = [x.device().worker_core_from_logical_core(ttnn.CoreCoord(0, cy)).y for cy in range(gy)]
        for c, (u0, n) in enumerate(splits):
            cx, cy = c % gx, c // gx
            rd[cx][cy] = [u0, n, int(cx == 0), row_max[cy], row_py[cy]]
            wr[cx][cy] = [u0, n]
            cp[cx][cy] = [n, u0] if t1_or else [n]
        mc, sems = _mcast_args(x.device(), gx, gy)
        mc[4] = gx
    else:
        max_n = max((n for _, n in splits), default=0)
        for c, (u0, n) in enumerate(splits):
            cx, cy = c % gx, c // gx
            rd[cx][cy] = [u0, n] + ([int(c == 0)] if mcast else []) + ([max_n] if wstream else [])
            wr[cx][cy] = [u0, n]
            cp[cx][cy] = [n, u0] if t1_or else [n]
        mc, sems = _mcast_args(x.device(), gx, gy) if mcast else ([], [])
    # 1/K as a packed bf16 pair (exact for K a power of two) and eps as fp32 bits, as T2 has them.
    inv_c_bits = struct.unpack("<I", struct.pack("<f", 1.0 / shp[-1]))[0]
    inv = inv_c_bits >> 16
    scaler_bits = 0x3F803F80 if t1_or else ((inv << 16) | inv)
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    fid, approx, _, full = ckc
    d = KERNEL_DIR.parent / "trimul_in_t1"
    m = mask if mask is not None else x
    cmask = int(mask is not None and not gm)
    gmd = [("T1GMASK", "1")] if gm else []
    abl = [("ABL", str(T1_ABL))] if T1_ABL else []
    if T1_L1_OUTPUT == "ab":
        abl.append(("T1_DIRECT_L1", "1"))
    dl1b8 = bool((os.environ["TT_BIO_T1_DL1_B8"] == "1" if "TT_BIO_T1_DL1_B8" in os.environ else T1_DIRECT_L1_B8)
                 and b8 and il == 16 and not wpair
                 and outs[0].memory_config() == ttnn.L1_MEMORY_CONFIG
                 and outs[1].memory_config() == ttnn.L1_MEMORY_CONFIG)
    if dl1b8:
        abl.append(("T1_DIRECT_L1_B8", "1"))
    dl1a = bool(opt_dl1a and outs[0].memory_config() == ttnn.L1_MEMORY_CONFIG and not b8 and not dl1b8)
    skip_rd_stage = bool(dl1a and split and opt_qo == 1)
    if dl1a:
        abl.append(("T1_DIRECT_L1_A", "1"))
    if use_rr:
        abl.append(("T1_USTRIDE", str(ncores)))
    if opt_qo:
        abl.append(("T1_Q_ORDER", str(int(opt_qo))))
    if ln_mb:
        abl.append(("T1_LN_BATCH", str(ln_mb)))
    t1_lnf = 0 if t1_or else _t1_ln_fused(B, stats, ln1)
    t1_lnb = _t1_ln_blk()
    if t1_lnf:
        abl.append(("T1_LN_FUSED", str(t1_lnf)))
        abl.append(("T1_LN_EPS", f"0x{eps_bits:08x}u"))
    if no_gb:
        abl.append(("T1_LN_NO_GB", str(no_gb)))
    if fold_bias and no_gb:
        abl.append(("T1_LN_FOLD_BIAS", "1"))
    _ph = int(p_half) if (p_half and fg and mask is None and _sigpoly(True, allow_lut2z=True) == 4) else 0
    if _ph:
        abl.append(("T1_LUT2Z_PHALF", str(_ph)))
    _t1_ln_fid = (os.environ.get("TT_BIO_T1_LN_FID", "").strip() or T1_LN_FID)
    if _t1_ln_fid:
        abl.append(("LN_FIDELITY", f"MathFidelity::{_t1_ln_fid}"))
    elif T1_LN_HIFI4 or fid == ttnn.MathFidelity.LoFi:
        abl.append(("LN_FIDELITY", "MathFidelity::HiFi4"))
    if opt_ho:
        abl.append(("T1_H_OUTER", "1"))
    if opt_gwr:
        abl.append(("T1_GATH_WR", str(int(opt_gwr))))
    if opt_wfl:
        abl.append(("T1WFL", "1"))
    wpair = int(wpair) if (wpair and b8 and il == 8 and split and not skip_rd_stage) else 0
    eff_wpt = int(wpair4_tile) if (wpair and use_pair4 and wpair4_tile) else 0
    if wpair:
        abl.append(("T1_WPAIR", str(wpair)))
        if T1_WPAIR_OP:
            abl.append(("T1_WPAIR_OP", str(int(T1_WPAIR_OP))))
        eff_wpair_trid = int(T1_WPAIR_TRID) if wpair_trid is None else int(wpair_trid)
        if eff_wpair_trid:
            abl.append(("T1_WPAIR_TRID", str(eff_wpair_trid)))
        if use_pair4:
            abl.append(("T1_PAIR4", "1"))
        if eff_wpt:
            abl.append(("T1_WPAIR4_TILE", str(eff_wpt)))
    eff_zpipe = int(T1_ZPIPE) if zpipe is None else int(zpipe)
    eff_gout_fl = int(T1_GOUT_FL) if gout_fl is None else int(gout_fl)
    if eff_zpipe and opt_gwr and split and not (ln1 == 2) and (eff_zpipe != 2 or qn >= 4):
        abl.append(("T1_ZPIPE", str(eff_zpipe)))
    if eff_gout_fl:
        abl.append(("T1_GOUT_FL", str(eff_gout_fl)))
    if _t1_exp_swar():
        abl.append(("T1_EXP_SWAR", "1"))
    if _t1_il32_one_pkt():
        abl.append(("T1_IL32_ONE_PKT", "1"))
    sp_sig = _sigpoly(True, allow_lut2z=True) if sigpoly_ov is None else int(sigpoly_ov)
    if _t1_psig() or (fg and sp_sig and not RNE & 2):
        abl.append(("T1_PSIG", "1"))
        if T1_PSIG_FIRST:
            abl.append(("T1_PSIG_FIRST", "1"))
        if opt_nostall:
            abl.append(("T1_PSIG_NOSTALL", "1"))
    xout, pre = [("T1XOUT", "1")] if ln1 == 1 else [], [("T1PRE", "1")] if ln1 == 2 else []
    if pair:
        abl.append(("T1PAIR", "1"))
    ws_qc = 1
    ws_wo_res = False
    if wstream:
        abl.append(("T1WSTREAM", "1"))
        _qc = int(os.environ.get("TT_BIO_T1_WS_QC", str(T1_WS_QC)) or T1_WS_QC)
        if _qc > 1 and qn % _qc == 0:
            ws_qc = _qc
            abl.append(("T1_WS_QC", str(ws_qc)))
        ws_wo_res = bool(T1_WS_WO_RES or env_flag("TT_BIO_T1_WS_WO_RES", False))
        if ws_wo_res:
            abl.append(("T1_WS_WO_RES", "1"))
    sp = [("T1SPLIT", "1"), ("T1ZPRE", str(int(opt_zpre))), ("T1ZIL", str(opt_zil))] if split else []
    st = [("T1STATS", "1"), ("T1STATS_RND", str(T1_STATS_RND))] if stats is not None else []
    ord_def = [("T1OR", "1")] if t1_or else []
    rd_or_def = (ord_def + ([("T1OR_NO_PRE", "1")] if or_opts["no_pre"] else [])
                 + ([("T1OR_DROP_EPS", "1")] if or_drop_eps else [])
                 + ([("T1OR_FAST_COPY", "1")] if or_fast_copy else [])
                 + ([("T1OR_OVLP", "1")] if or_ovlp else [])
                 + ([("T1OR_PRE_DEFER", str(or_pre_defer))] if (or_ovlp and or_pre_defer) else [])) if t1_or else []
    wr_or_def = (ord_def + [("T1OR_WR_MODE", str(int(or_opts["wr_mode"]))),
                            ("T1OR_ZO_OP", str(int(bool(or_opts["zo_op"]))))]) if t1_or else []
    cp_or_def = (ord_def + [("T1OR_BFP8", str(int(x.dtype == ttnn.bfloat8_b))),
                            ("T1OR_PAIR", str(int((b8 or b8b) and il == 8))),
                            ("T1OR_XC_BFP8", str(int(or_xc_b8))),
                            ("T1OR_LN_BATCH", str(int(or_mb))),
                            ("T1OR_PFID", str(int(or_opts["pfid"]))),
                            ("T1OR_QFID", str(int(or_opts["qfid"])))]
                 + ([("T1OR_DROP_EPS", "1")] if or_drop_eps else [])) if t1_or else []
    rd_cta = ([kt, qn, St, cmask, ng, rb, scaler_bits, eps_bits, q0, n0, ntg, il]
              + acc(xn if ln1 == 2 else x) + acc(wpT) + acc(wgT) + acc(wgo) + acc(ln_w) + acc(ln_b) + acc(m)
              + ([ct2, nb] + acc(outs[0]) + acc(outs[1]) if split else [])
              + (acc(stats) if st else [])
              + (acc(outer_res[0]) + acc(outer_res[1]) if t1_or else []))
    rd_def = (abl + pre + sp + st + gmd + rd_or_def + ([("T1B8", "1")] if b8 else []) + ([("T1B8_B", "1")] if b8b else [])
              + ([("T1MCAST", "1")] if mcast else []))
    rd_ca = (9 if split else 7) + bool(st) + (2 if t1_or else 0) + len(mc)
    wr_cta = ([ct2, St, nb, ng, q0, qn, n0, ntg, il] + acc(outs[0]) + acc(outs[1]) + acc(outs[2])
              + ([kt] + acc(xn) if ln1 == 1 else []) + (acc(mask) if gm else [])
              + ([kt] + acc(z_out) if t1_or else []))
    wr_def = abl + xout + sp + gmd + wr_or_def + ([("T1B8", "1")] if b8 else []) + ([("T1B8_B", "1")] if b8b else [])
    wr_ca = (4 if ln1 == 1 or gm else 3) + (1 if t1_or else 0)
    if T1_PROF is not None:   # the counters' accessor and address go last, so every other offset is unchanged
        pa = acc(T1_PROF)
        rd_def = rd_def + [("T1PROF", str(len(rd_cta))), ("T1PROF_CA", str(rd_ca))]
        wr_def = wr_def + [("T1PROF", str(len(wr_cta))), ("T1PROF_CA", str(wr_ca))]
        rd_cta, wr_cta, rd_ca, wr_ca = rd_cta + pa, wr_cta + pa, rd_ca + 1, wr_ca + 1
    reader = ttnn.KernelDescriptor(
        kernel_source=str(d / "reader.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=rd_cta, defines=rd_def,
        runtime_args=rd, common_runtime_args=[0] * rd_ca, config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(d / "writer.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=wr_cta, defines=wr_def, runtime_args=wr,
        common_runtime_args=[0] * wr_ca, config=ttnn.WriterConfigDescriptor())
    compute = ttnn.KernelDescriptor(
        kernel_source=str(d / "compute.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[kt, qn, T1_SBW, cmask, sp_sig, RNE, ng, q0, ct2, il]
        + ([eps_bits, inv_c_bits, St, 32 // il] if t1_or else []),
        defines=abl + xout + pre + sp + st + cp_or_def + ([("T1FGATE", "1")] if fg else [])
        + ([("LN_BLK", str(t1_lnb))] if t1_lnb != 1 else [])
        + ([("LN_FAST_MEAN", "1"), ("LN_FAST_VAR", "1")] if (T1_LN_FAST and not t1_lnf) else [])
        + ([("LN_FIDELITY", "MathFidelity::HiFi4")] if (T1_LOFI or T1_HIFI2 or fid == ttnn.MathFidelity.LoFi) else [])
        + [(k, {0: "MathFidelity::LoFi", 2: "MathFidelity::HiFi2", 4: "MathFidelity::HiFi4"}[int(v)])
           for k, v in zip(("LN_RFID", "LN_QFID", "LN_CFID"),
                           ln_fid if ln_fid is not None else (T1_LN_RFID, T1_LN_QFID, T1_LN_CFID))
           if v is not None], runtime_args=cp,
        # fp32 DEST always, as T2: the LayerNorm statistics live in fp32 CBs. The fidelity stays
        # the caller's, so the projections run as the incumbent in-projection runs them.
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=(ttnn.MathFidelity.LoFi if (T1_LOFI or fid == ttnn.MathFidelity.LoFi) else ttnn.MathFidelity.HiFi2 if T1_HIFI2 else fid),
            math_approx_mode=approx, fp32_dest_acc_en=True,
            dst_full_sync_en=full))
    bf, f32 = t1_cb_plan(kt, ct2, ntg, "gather" if gm else mask is not None, nb=nb, il=il, w8=w8, split=split, b8=b8, fg=fg, ng=ng, qn=qn,
                         pre=ln1 == 2, stats=bool(st), skip_rd_stage=skip_rd_stage,
                         dbl_out=opt_dbl, ln_batch=ln_mb if ln_mb else False, fgd=opt_fgd, zpre=opt_zpre,
                         no_gb=no_gb, t1_lnf=t1_lnf, b8b=b8b, plan=(1, il) if wstream else None, wstream=wstream, wpair=wpair,
                         pair4=use_pair4, t1_or=t1_or, t1_or_rb=or_rb, t1_or_pj_dbl=or_pj_dbl,
                         t1_or_xc_bfp8=or_xc_b8, fold_bias=bool(fold_bias and no_gb), ws_qc=ws_qc, ws_wo_res=ws_wo_res,
                         t1_or_ln_mb=or_mb if t1_or else None, t1_or_drop_eps=or_drop_eps, wpair4_tile=eff_wpt)
    g8 = outs[2].dtype == ttnn.bfloat8_b
    use_xn8 = bool(xn8 and ln1 == 0)
    cbs = ([_cb_fmt(i, core_grid, t, ttnn.bfloat8_b)
            if (t1_cb_b8(i, w8, b8, b8b) and not (wpair and i in (24, 25))) or (g8 and i == 19) or (i == 7 and x.dtype == ttnn.bfloat8_b)
            or (use_xn8 and i == 1) or (t1_or and or_xc_b8 and i == 16)
            else _cb(i, core_grid, t) for i, t in bf]
           + [_cb_fmt(i, core_grid, t, ttnn.float32) for i, t in f32])
    return {"kernels": [reader, writer, compute], "cbs": cbs, "mc": mc, "sems": sems}


def _t1_launches(x, ln_w, ln_b, wpT, wgT, wgo, ckc, grid, mask, eps, b8, g8, fg, sp, pair, stats=None, mask01=False,
                 b8_near=False, b8_il16=False, no_gb=0, xn8=False, wpair=False, gwrp4=False,
                 outer_res=None, z_out_box=None, fold_bias=False, p_half=0):
    """fused_in_ln's launches as a generator: yields nothing and returns when T1 does not take the call; else
    yields `g_out` first (allocated, filled as the groups run), then after each channel-group launch that
    launch's (a, b): the whole hidden's two tensors once, after the last group, or with `pair` (T1PAIR) the
    group's own [B, hidden / groups, S, S] a and b, so the caller can consume and free them before the next.
    `stats`: fused_in_ln's."""
    ops = _ops()
    fid, approx, _, full = ckc
    if ops.taping() or dest_guard.exposed_args((fid, approx, True, full)):
        T1_STATS[1] += 1
        return
    rkey = "x".join(str(int(d)) for d in x.padded_shape)
    why = "dram" if rkey in T1_REFUSED else t1_eligible(x, ln_w, ln_b, wpT, wgT, wgo, mask, fold_bias=fold_bias)
    if why is not None:
        T1_STATS[1] += 1
        if why != "off":
            k = ("t1:" + why, rkey)
            REJECTS[k] = REJECTS.get(k, 0) + 1
        return
    shp = [int(d) for d in x.shape]
    B = shp[0] if len(shp) == 4 else 1
    S, C = shp[-2], int(wpT.shape[-2]) // 2
    device = x.device()
    w8 = bool(t1_w8(wpT, wgT, wgo))
    pkey = (int(x.shape[-1]) // TILE, 2 * C // TILE, int(wgo.shape[-1]) // TILE)
    groups, il = t1_plan(pkey, w8)
    wstream = False
    ws_xn8 = False
    # The streamed launch multicasts gamma/beta, so it does not take a gamma-folded (t1_ln_nogb) call.
    ws_req = (T1_WSTREAM or _lever("trimul_t1_wstream")) and not (T1_LN_NO_GB or no_gb)
    if ws_req and not pair and stats is None and (groups > 1 or int(T1_WSTREAM) == 2):
        _l1_bank_bytes = _tt()._l1_bank_bytes
        l1_gate = float(os.environ.get("TT_BIO_T1_L1_FRAC", str(T1_L1_FRAC)) or T1_L1_FRAC) * _l1_bank_bytes()
        _ws_xn8 = bool(xn8 or T1_XN8) if (T1_WS_XN8 or env_flag("TT_BIO_T1_WS_XN8", False)) else False
        _ws_qc = int(os.environ.get("TT_BIO_T1_WS_QC", str(T1_WS_QC)) or T1_WS_QC)
        _ws_wo_res = bool(T1_WS_WO_RES or env_flag("TT_BIO_T1_WS_WO_RES", False))
        _ws_il_force = int(os.environ.get("TT_BIO_T1_WS_IL", str(T1_WS_IL)) or T1_WS_IL)
        for ws_il in ((_ws_il_force,) if _ws_il_force else (32, 16, 8)):
            if t1_cb_bytes(*pkey, mask is not None, nb=GIN_MOVE_NB, w8=w8, split=bool(sp or _t1_knob(T1_SPLIT, pkey, 0)),
                           b8=bool(b8 or T1_B8), il=ws_il, plan=(1, ws_il), wstream=True, xn8=_ws_xn8, ws_qc=_ws_qc, ws_wo_res=_ws_wo_res) <= l1_gate:
                wstream, groups, il, ws_xn8 = True, 1, ws_il, _ws_xn8
                break
    base_grid = tuple(T1_GRID_OVERRIDE) if T1_GRID_OVERRIDE else grid
    is_wormhole = _tt().is_wormhole
    fg_b8 = (os.environ["TT_BIO_T1_FG_B8"] == "1" if "TT_BIO_T1_FG_B8" in os.environ else T1_FG_B8) and not is_wormhole() and pkey == (4, 8, 4)
    fg_g8 = (os.environ["TT_BIO_T1_FG_G8"] == "1" if "TT_BIO_T1_FG_G8" in os.environ else T1_FG_G8) and not is_wormhole() and pkey == (4, 8, 4)
    fg_ab = (os.environ["TT_BIO_T1_FG_AB"] == "1" if "TT_BIO_T1_FG_AB" in os.environ else T1_FG_AB)
    fg_gl1 = (os.environ["TT_BIO_T1_FG_GL1"] == "1" if "TT_BIO_T1_FG_GL1" in os.environ else T1_FG_G_L1)
    fg_il_env = int(os.environ.get("TT_BIO_T1_FG_IL", "0") or 0) or int(T1_FG_IL)
    g8 = bool(g8 or T1_G8) and pkey in T1_G8_KEYS or fg_g8
    sp_sig = _sigpoly(True, allow_lut2z=True)
    bh_fg = (device is not None and not is_wormhole() and pkey == (4, 8, 4)
             and groups == 1 and not pair and stats is None and (not (b8 or T1_B8) or fg_b8) and not w8
             and not T1_ABL and not T1_GMASK and T1_L1_OUTPUT in ("auto", "")
             and t1_fgate(pkey, mask, fg, mask01) and sp_sig in (2, 4))
    auto_l1 = (T1_L1_OUTPUT == "auto" and device is not None and not is_wormhole()
               and pkey == (4, 8, 4) and (B, S) == (1, 512) and groups == 1 and not pair
               and stats is None and not (b8 or T1_B8) and not w8
               and not T1_ABL and not T1_GMASK and not bh_fg and not t1_fgate(pkey, mask, fg, mask01))
    l1_out = ""
    t1_opts = (T1_LN_BATCH, bool(T1_RR), bool(T1_DIRECT_L1_A), int(os.environ["TT_BIO_T1_Q_ORDER"]) if "TT_BIO_T1_Q_ORDER" in os.environ else int(T1_Q_ORDER),
               bool(T1_DBL_OUT), int(T1_WFL), _t1_psig_nostall(), int(T1_ZIL),
               bool(T1_H_OUTER), int(_t1_knob(T1_GATH_WR, pkey, 0)), int(T1_FGD), int(T1_ZPRE))
    planned = False
    b8b = False
    eff_zpipe = int(os.environ["TT_BIO_T1_ZPIPE"]) if "TT_BIO_T1_ZPIPE" in os.environ else int(T1_ZPIPE)
    eff_gout_fl = int(os.environ["TT_BIO_T1_GOUT_FL"]) if "TT_BIO_T1_GOUT_FL" in os.environ else int(T1_GOUT_FL)
    if bh_fg:
        cand_sp = bool(sp or _t1_knob(T1_SPLIT, pkey, 0))
        if sp_sig == 4:
            _l4p = os.environ["TT_BIO_T1_LUT2Z_PIPE"] == "1" if "TT_BIO_T1_LUT2Z_PIPE" in os.environ else T1_LUT2Z_PIPE
            if _l4p:
                fg_cands = [(min(il, T1_ROWS) if T1_ROWS else 16, 4, 4, 2, 0),
                            (min(il, T1_ROWS) if T1_ROWS else 8, 4, 4, 2, 0)]
                dram_il, dram_fgd, dram_zpre, dram_zil = (min(il, T1_ROWS) if T1_ROWS else (8 if S <= 256 else 16), 4, 2, 0)
                fg_lnb = 2
            else:
                # fgd=4 + zpre=1 + zil=1 + ln_batch=True(4) + zpipe=0 beats old l2zp=1 (fgd=4, zpre=2, zil=0, lnb=2,
                # zpipe=2) by -109.8 us/call (-48.3 ms/f) on bfp8 abL IL=16 (mixed: -135.1 us / -59.4 ms/f) and
                # -35.1 us/call (-15.4 ms/f) on bf16 aL IL=16, bit-identical (eq=True, max_diff=0.0).
                fg_cands = [(min(il, T1_ROWS) if T1_ROWS else 16, 4, 4, 1, 1),
                            (min(il, T1_ROWS) if T1_ROWS else 16, 4, 2, 1, 1),
                            (min(il, T1_ROWS) if T1_ROWS else 8, 4, 2, 2, 0)]
                dram_il, dram_fgd, dram_zpre, dram_zil = (min(il, T1_ROWS) if T1_ROWS else (8 if S <= 256 else 16), 2, 1, 1)
                fg_lnb = True
        else:
            # Bit-exact pipeline schedule for poly6 bh_fg (bzx-last-25ms): overlap z-reads behind write gathers
            # (T1_ZPIPE=2), double-buffer g_out trid=2 one_packet writes (T1_GOUT_FL=3), and use ln_batch=2
            # (saves 127 KB L1/core at zero perf cost).
            fg_cands = [(min(il, T1_ROWS) if T1_ROWS else 8, 4, 4, 2, 0),
                        (min(il, T1_ROWS) if T1_ROWS else 8, 4, 2, 2, 0)]
            dram_il, dram_fgd, dram_zpre, dram_zil = (min(il, T1_ROWS) if T1_ROWS else 8, 4, 2, 0)
            fg_lnb = 2
        cb_mask = "gather" if mask is not None else False
        if fg_il_env in (8, 16):
            if sp_sig == 4 and not _l4p:
                fg_cands = [(fg_il_env, 4, 4, 1, 1), (fg_il_env, 4, 2, 1, 1)]
            else:
                fg_cands = [(fg_il_env, 4, 4, 2, 0), (fg_il_env, 4, 2, 2, 0)]
            dram_il = fg_il_env
        if T1_L1_OUTPUT == "auto" and (B, S) == (1, 512) and cand_sp:
            _free_l1 = _tq()._free_l1
            free = _free_l1(device)
            tile_b = MG.tile_bytes(ttnn.bfloat8_b) if fg_b8 else BF16_TILE
            for cand_il, cand_nb, cand_fgd, cand_zpre, cand_zil in fg_cands:
                cand_grid = t1_grid(base_grid, B * (S // TILE) ** 2 * (32 // cand_il))
                if fg_b8 and cand_il == 8 and not t1_pair_free(B * (S // TILE) ** 2 * 4, cand_grid[0] * cand_grid[1], True):
                    continue
                cb = t1_cb_bytes(*pkey, cb_mask, nb=cand_nb, split=True, il=cand_il, fg=True,
                                 ln_batch=fg_lnb, fgd=cand_fgd, zpre=cand_zpre, b8=fg_b8, g8=fg_g8)
                share = -(-(C * S * S // 1024) // (cand_grid[0] * cand_grid[1])) * tile_b
                if fg_gl1 and fg_ab and fg_b8 and fg_g8 and cb + 3 * share <= free:
                    l1_out, il, grid, nb, split = "abg", cand_il, cand_grid, cand_nb, True
                    b8, fg, gm = fg_b8, True, (mask is not None)
                    t1_opts = (fg_lnb, True, False, 4, False, 1, True, cand_zil, True, True, cand_fgd, cand_zpre)
                    planned = True
                    break
                if fg_ab and fg_b8 and cb + 2 * share <= free:
                    l1_out, il, grid, nb, split = "ab", cand_il, cand_grid, cand_nb, True
                    b8, fg, gm = fg_b8, True, (mask is not None)
                    t1_opts = (fg_lnb, True, False, 4, False, 1, True, cand_zil, True, True, cand_fgd, cand_zpre)
                    planned = True
                    break
                if cb + share <= free:
                    l1_out, il, grid, nb, split = "a", cand_il, cand_grid, cand_nb, True
                    b8, fg, gm = fg_b8, True, (mask is not None)
                    t1_opts = (fg_lnb, True, False, 4, False, 1, True, cand_zil, True, True, cand_fgd, cand_zpre)
                    planned = True
                    break
        if not planned and cand_sp:
            il = dram_il
            grid = t1_grid(base_grid, B * (S // TILE) ** 2 * (32 // il))
            l1_out, nb, split, b8, fg, gm = "", 4, True, fg_b8, True, (mask is not None)
            t1_opts = (fg_lnb, True, False, 4, False, 1, True, dram_zil, True, True, dram_fgd, dram_zpre)
            planned = True
        _lut2z_pipe = os.environ["TT_BIO_T1_LUT2Z_PIPE"] == "1" if "TT_BIO_T1_LUT2Z_PIPE" in os.environ else T1_LUT2Z_PIPE
        if planned and (sp_sig == 2 or (sp_sig == 4 and _lut2z_pipe)):
            if not eff_zpipe and il >= 8:
                eff_zpipe = 2
            if not eff_gout_fl and il % 2 == 0:
                eff_gout_fl = 3
    if not planned and auto_l1:
        _free_l1 = _tq()._free_l1
        cand_sp = bool(sp or _t1_knob(T1_SPLIT, pkey, 0))
        # trimul_t1_hrr: the bit-exact half of T1's second pass, on the plan Boltz-2 already ships. Decoding a
        # core's unit with h outer makes the round-robin assignment collision free, so IL=8 at channel-tile
        # order 4 with the dual-cmd-buf write gather holds its 16-row units without the IL=4 plan's local
        # staging round trip: 0.7730 ms a call against 0.8487 at 512 tokens and 1284 MHz, byte for byte the
        # same a, b and g_out (perf/bzg_kl_t1/probe_wave9.py, state/bzg/KLT1.md). It carries no gate fusion
        # and no gather masking, so there is nothing in it for an accuracy grade to catch.
        want_b8b = bool(T1_B8_B or _lever("trimul_t1_b8b"))
        if want_b8b:
            if T1_B8_B == 8:
                cands = [(8, 4, False, 0, "b8b"), (16, 16, True, 0, "b8b"), (16, 8, True, 0, "b8b")]
            else:
                cands = [(16, 16, True, 0, "b8b"), (16, 8, True, 0, "b8b"), (8, 4, False, 0, "b8b")]
        elif T1_ROWS:
            cands = [(min(il, T1_ROWS), _t1_nb_pref(pkey) if T1_NB else 32, bool(T1_RR), int(T1_ZIL), False)]
        elif sp_sig == 2 and not g8 and _lever("trimul_t1_hrr"):
            cands = [(8, 4, True, 0, None), (4, 8, False, 1, True), (4, 16, False, 0, True), (4, 32, False, 0, False)]
        elif sp_sig == 3 and g8:
            cands = [(8, 16, True, 1, True), (4, 32, False, 0, False)]
        elif sp_sig == 3:
            cands = [(16, 8, True, 1, True), (8, 16, True, 1, True), (4, 32, False, 0, False)]
        elif sp_sig == 2:
            cands = [(4, 8, False, 1, True), (4, 16, False, 0, True), (4, 32, False, 0, False)]
        else:
            cands = [(4, 8, False, 0, True), (4, 16, False, 0, True), (4, 32, False, 0, False)]
        free = _free_l1(device)
        b8b = False
        for cand_il, cand_nb, cand_rr, cand_zil, use_fast in cands:
            is_b8b = use_fast == "b8b"
            cand_grid = t1_grid(base_grid, B * (S // TILE) ** 2 * (32 // cand_il))
            cand_opts = ((True, cand_rr, True, 1, True, 1, True, cand_zil, cand_rr, True, T1_FGD, 2) if is_b8b
                         else (True, True, False, 4, True, 1, True, cand_zil, True, True, T1_FGD, 2) if use_fast is None
                         else (True, cand_rr, True, 1, True, 1, True, cand_zil, False, False, T1_FGD, T1_ZPRE)
                         if use_fast else t1_opts)
            skip_rd = bool(cand_opts[2] and cand_sp and cand_opts[3] == 1)
            cb = t1_cb_bytes(*pkey, mask is not None, nb=cand_nb, split=cand_sp, il=cand_il, fg=False,
                             skip_rd_stage=skip_rd, dbl_out=cand_opts[4], ln_batch=cand_opts[0], b8b=is_b8b)
            share = -(-(C * S * S // 1024) // (cand_grid[0] * cand_grid[1])) * BF16_TILE
            if cand_sp and cb + share <= free:
                l1_out, il, grid, nb, split = "a", cand_il, cand_grid, cand_nb, True
                b8, b8b, fg, gm, t1_opts, planned = False, is_b8b, False, False, cand_opts, True
                break
    if not planned:
        b8b = False
        grid = base_grid
        il = il if wstream else t1_rows(il, B * (S // TILE) ** 2, grid[0] * grid[1])
        grid = t1_grid(grid, B * (S // TILE) ** 2 * (32 // il))
        # `il` is t1_rows' number, not the plan's: a (1, 32) plan whose units balance_split halves runs 16-row items.
        # Until trimul_t1b8_il16 that width had no form in the gather, so b8 went quietly off and nothing counted the
        # decline. Boltz-2 at 512 tokens on a 110-core p300c is exactly that case (256 units at 78 % balance, 512
        # halves at 93 %, il 32 -> 16) and trimul_t1b8 folds a byte-identical CIF there; it does engage at 256 and 640
        # tokens, split 1. A 16-row item owns two whole faces of the output tile, so it needs neither the IL 8 path's
        # exponent hold nor its face pairing (kernels/trimul_in_t1/gather.hpp): it is eligible wherever it is planned.
        b8 = bool(b8 or T1_B8) and (il == 32 or il == 16 and bool(b8_il16 or T1_B8_IL16)
                                    or il == 8 and t1_pair_free(B * (S // TILE) ** 2 * 4, grid[0] * grid[1], b8_near))
        fg = t1_fgate(pkey, mask, fg, mask01) and groups == 1
        l1_out = "" if T1_L1_OUTPUT == "auto" else T1_L1_OUTPUT
        # A binary mask may be folded after the multiply even with separate p and g.
        # Require explicit caller knowledge and the one-group layout for this probe.
        if T1_GMASK and mask is not None and (not mask01 or groups != 1 or pair or l1_out not in ("a", "b")):
            raise ValueError("gather mask probe requires binary mask and single-group b placement")
        gm = mask is not None and (fg or T1_GMASK)
        if int(os.environ.get("TT_BIO_T1_FORCE_IL", "0") or 0) in (8, 16, 32):
            _fnb = int(os.environ.get("TT_BIO_T1_FORCE_NB", "0") or 0)
            _l1_dm = float(os.environ.get("TT_BIO_T1_L1_FRAC", "0.85") or 0.85) * _tt()._l1_bank_bytes()
            nb, split = _fnb or _t1_nb_pref(pkey), False
            for _n in ((_fnb,) if _fnb else (_t1_nb_pref(pkey), _t1_nb_pref(pkey) // 2, 4, 2)):
                if _n >= 2 and t1_cb_bytes(*pkey, "gather" if gm else mask is not None, nb=_n, w8=w8, split=True,
                                           b8=b8, il=il, fg=fg, fgd=t1_opts[10], zpre=t1_opts[11],
                                           no_gb=1 if (T1_LN_NO_GB or no_gb) else 0, xn8=bool(xn8 or T1_XN8),
                                           g8=g8, x8=x.dtype == ttnn.bfloat8_b) <= _l1_dm:
                    nb, split = _n, True
                    break
        else:
            nb, split = t1_dm(pkey, mask is not None and not gm, w8, b8, sp, wstream=wstream, il=il, xn8=ws_xn8 if wstream else False)
        if l1_out:
            _free_l1 = _tq()._free_l1
            if (pkey != (4, 8, 4) or (B, S) != (1, 512) or groups != 1 or pair or stats is not None
                    or b8 or w8 or (fg and l1_out not in ("a", "b")) or T1_ABL or l1_out not in ("a", "b", "g", "ab")
                    or (l1_out == "ab" and (split or il != 4))):
                raise ValueError("unsupported T1 placement experiment")
            cb_mask = "gather" if gm else mask is not None
            skip_rd = bool(t1_opts[2] and split and t1_opts[3] == 1 and l1_out == "a")
            cb = t1_cb_bytes(*pkey, cb_mask, nb=nb, split=split, il=il, fg=fg,
                             skip_rd_stage=skip_rd, dbl_out=t1_opts[4], ln_batch=t1_opts[0])
            cores = grid[0] * grid[1]
            share = -(-(C * S * S // 1024) // cores) * BF16_TILE
            if cb + share * len(l1_out) > _free_l1(device):
                raise ValueError(f"T1 placement exceeds free L1: {cb=} {share=}")
    mc = _t1_knob(T1_MCAST, pkey, 0)
    mcast = (grid[0] > 1) if wstream else (
        bool(mc) and (mc != 2 or split) and grid[0] * grid[1] > 1 and S <= T1_MCAST_SMAX.get(pkey, S))

    no_gb_or = 1 if (T1_LN_NO_GB or no_gb) else 0
    xn8_or = bool(xn8 or T1_XN8)
    want_wpair = int(T1_WPAIR) if T1_WPAIR else (2 if wpair else 0)
    want_gwrp4 = bool(gwrp4)
    want_pair4 = bool(T1_PAIR4 or want_gwrp4)
    want_wpt = (int(os.environ["TT_BIO_T1_WPAIR4_TILE"]) if "TT_BIO_T1_WPAIR4_TILE" in os.environ else int(T1_WPAIR4_TILE)) if want_pair4 else 0
    use_or = False
    or_cfg = None
    if outer_res is not None:
        pi, pj = outer_res
        kt_or = int(x.padded_shape[-1]) // TILE
        gout_dt = ttnn.bfloat8_b if g8 else ttnn.bfloat16
        _l1_frac_or = (
            float(os.environ["TT_BIO_T1_L1_FRAC"])
            if "TT_BIO_T1_L1_FRAC" in os.environ
            else (0.87 if (T1_PAIR4 and T1_ALLOW_PAIR4_L1) else 0.85)
        )
        l1_gate_or = _l1_frac_or * _tt()._l1_bank_bytes()
        mask_tag = "gather" if gm else mask is not None
        ok_base = (
            stats is None and groups == 1 and not wstream and not pair
            and int(T1_GOUT_FL) < 4 and no_gb_or == 1
            and pkey[2] >= kt_or and kt_or >= 2 and kt_or % 2 == 0 and kt_or * 64 <= 2048
            and x.dtype in (ttnn.bfloat8_b, ttnn.bfloat16) and x.dtype == gout_dt
            and pi.dtype == ttnn.bfloat16 and pj.dtype == ttnn.bfloat16
            and tuple(pi.padded_shape) == (B, S, int(x.padded_shape[-1]))
            and tuple(pj.padded_shape) == (B, S, int(x.padded_shape[-1]))
        )
        if ok_base:
            # Prefer keeping pair4=True (gwrp4) if L1 allows, else fall back to pair4=False.
            or_p4_try = (True, False) if want_pair4 else (False,)
            for p4_try in or_p4_try:
                or_cfg = _t1_or_select_cfg(
                    pkey, mask_tag, nb=nb, w8=w8, split=split, b8=b8, il=il, fg=fg,
                    dbl_out=t1_opts[4], fgd=t1_opts[10], zpre=t1_opts[11], no_gb=no_gb_or,
                    xn8=xn8_or, b8b=b8b, wpair=want_wpair, g8=gout_dt == ttnn.bfloat8_b,
                    x8=x.dtype == ttnn.bfloat8_b, pair4=p4_try, l1_gate=l1_gate_or)
                if or_cfg is not None:
                    break
        if or_cfg is None:
            T1_OR_STATS[1] += 1
            return
        use_or = True
    def alloc(s, dt=ttnn.bfloat16, role=None):
        mc = ttnn.L1_MEMORY_CONFIG if role and role in l1_out else ttnn.DRAM_MEMORY_CONFIG
        return ttnn.allocate_tensor_on_device(ttnn.Shape(s), dt, ttnn.TILE_LAYOUT, device, mc)

    ab_a = ttnn.bfloat8_b if b8 else ttnn.bfloat16
    ab_b = ttnn.bfloat8_b if (b8 or b8b) else ttnn.bfloat16
    cg = C // groups if pair else C
    a_b = lambda: [alloc([B, cg, S, S], ab_a if role == "a" else ab_b, role) for role in "ab"]  # noqa: E731
    is_alloc_refusal = _is_alloc_refusal
    whole, gout, z_out = None, None, None
    try:
        whole = None if pair else a_b()   # the incumbent's allocation order: a, b, then g_out
        gout = alloc(shp[:-1] + [int(wgo.shape[-1])], ttnn.bfloat8_b if g8 else ttnn.bfloat16, "g")
        if use_or:
            z_out = alloc(shp, x.dtype)
    except RuntimeError as exc:
        if not is_alloc_refusal(exc):
            raise
        for o in (whole or []) + ([gout] if gout is not None else []) + ([z_out] if z_out is not None else []):
            ttnn.deallocate(o)
        T1_REFUSED.add(rkey)
        T1_STATS[1] += 1
        REJECTS[("t1:dram", rkey)] = REJECTS.get(("t1:dram", rkey), 0) + 1
        return
    if use_or and z_out_box is not None:
        z_out_box.append(z_out)
    yield gout
    outs = (whole or a_b()) + [gout]
    no_gb = no_gb_or
    xn8 = xn8_or
    eff_wpair_trid = int(T1_WPAIR_TRID)
    use_bh_v3 = (not is_wormhole()) and _lever("trimul_t1_v3") and not bh_fg and sp_sig == 4 and want_wpair
    if (not is_wormhole()) and (_lever("trimul_t1_lut2z_c4") or _lever("trimul_t1_v3")) and not bh_fg and sp_sig == 4 and want_wpair:
        # rfn-bh-t1-sweep Stage 2b winner (opt-in BH-only): common nostall + wfl=1 + wpair_trid=1 on both legs.
        # Non-OR tri_in adds c4 (pair4=0 while keeping T1_GATH_WR=2, zpre=3, fgd=4, gout_fl=4, q_order=2);
        # T1OR tri_out keeps pair4=1 and zpre=2 (zpre=3 hangs T1OR, gout_fl>=4 disallowed on T1OR).
        eff_wpair_trid = 1
        if use_or:
            t1_opts = t1_opts[:5] + (1, True) + t1_opts[7:]
        else:
            eff_gout_fl = 4
            gwr_in = 2 if (want_gwrp4 or t1_opts[9]) else t1_opts[9]
            want_pair4 = False
            want_gwrp4 = False
            t1_opts = t1_opts[:3] + (2, t1_opts[4], 1, True, t1_opts[7], t1_opts[8], gwr_in, 4, 3)
    or_opts = _t1_or_eff_opts() if use_or else None
    lut2z_ns_req = bool(
        is_wormhole() and not use_or and stats is None and not pair and not wstream
        and fg and not (RNE & 2) and x.dtype == ttnn.bfloat8_b
        and want_wpair and want_pair4 and SIGPOLY and SIGPOLY_OV is None and _lever("t1_lut2z_ns"))
    ln_fid_eff = (
        (4, 2, 2)
        if (use_bh_v3 and T1_LN_RFID is None and T1_LN_QFID is None and T1_LN_CFID is None)
        else (T1_LN_RFID, T1_LN_QFID, T1_LN_CFID)
    )
    key = ("t1", l1_out, tuple(x.padded_shape), x.dtype, tuple(wpT.padded_shape), tuple(wgo.padded_shape), tuple(grid),
           ckc, mask is not None, float(eps), sp_sig, RNE, nb,
           T1_RB, T1_SBW, T1_ABL, _t1_psig(), bool(T1_PSIG_FIRST), t1_opts,
           b8, b8b, il, w8, split, mcast, g8, gm, fg,
           _t1_ln_blk(), 0 if use_or else _t1_ln_fused(B, stats, 0), bool(T1_LN_HIFI4), bool(T1_LN_FAST), bool(T1_HIFI2), bool(T1_LOFI), no_gb, xn8,
           ln_fid_eff,
           pair, stats is not None, T1_STATS_RND, wstream, want_wpair,
           int(T1_WPAIR_OP), int(want_pair4), int(want_gwrp4), eff_zpipe, eff_gout_fl,
           eff_wpair_trid, int(want_wpt), T1_PROF is not None, use_or, lut2z_ns_req,
           _t1_exp_swar(),
           _t1_il32_one_pkt(),
           int(os.environ.get("TT_BIO_T1_FORCE_IL", "0") or 0),
           or_cfg if use_or else None,
           (int(or_opts["wr_mode"]), int(bool(or_opts["zo_op"])), int(or_opts["pfid"]), int(or_opts["qfid"]),
            int(bool(or_opts["no_pre"])), _t1_or_ln_mb_eff(or_cfg[0], or_cfg[2], ln_mb_opt=or_opts["ln_mb"]),
            int(bool(or_opts["drop_eps"])), int(bool(or_opts["fast_copy"])),
            int(bool(or_opts["ovlp"])), int(or_opts["pre_defer"]) if or_opts["ovlp"] else 0) if use_or else None)
    lay = [(0, pkey[1], 0, pkey[2])] if wstream else t1_layout(
        pkey, w8, not pair and (T1_LNPASS or _lever("trimul_t1_lnpass")), il, mask is not None, nb,
        None if pair else t1_regroup(pkey, w8, il, mask is not None, nb))
    if T1_NOG:
        lay = [tuple(l[:3]) + (0,) for l in lay]
    groups = len(lay)
    xn = None
    if T1_LN1 and groups > 1 and not use_or:
        try:
            xn = alloc(shp)
        except RuntimeError as exc:
            if not is_alloc_refusal(exc):
                raise
            # DRAM fragmented: fall back to recomputing layer_norm per group (ln1=0) without lnpass widening.
            lay = t1_layout(pkey, w8, False, il, mask is not None, nb,
                            None if pair else t1_regroup(pkey, w8, il, mask is not None, nb))
            if T1_NOG:
                lay = [tuple(l[:3]) + (0,) for l in lay]
            groups = len(lay)
    for g in range(groups):
        ln1 = 0 if xn is None else 1 if g == 0 else 2
        # Accessor locations are compile-time, buffer addresses are refreshed below.
        # Never retain a live statistics tensor in the descriptor cache.
        row_stats = stats if ln1 != 2 else None
        _dl1b8 = (os.environ["TT_BIO_T1_DL1_B8"] == "1" if "TT_BIO_T1_DL1_B8" in os.environ else T1_DIRECT_L1_B8)
        _l2zf = int(p_half) if (p_half and fg and mask is None and sp_sig == 4) else 0
        _fb = bool(fold_bias and no_gb)
        _ws_qc = int(os.environ.get("TT_BIO_T1_WS_QC", str(T1_WS_QC)) or T1_WS_QC) if wstream else 1
        _ws_wo_res = bool(T1_WS_WO_RES or env_flag("TT_BIO_T1_WS_WO_RES", False)) if wstream else False
        _t1_ln_fids = (os.environ.get("TT_BIO_T1_LN_FID", "").strip() or T1_LN_FID,)
        launch_key = key + (_dl1b8, _l2zf, _fb, _ws_qc, _ws_wo_res, _t1_ln_fids, g, ln1, lay[g], ln_w.memory_config().buffer_type, ln_b.memory_config().buffer_type,
                            row_stats.memory_config() if row_stats is not None else None,
                            device.id() if (mcast and device is not None) else None)
        entry = _CACHE.get(launch_key)
        if pair and g:
            outs[:2] = a_b()
        if entry is None:
            wp_g = 0
            p4_g = False
            wpt_g = 0
            sp_sig_g = None
            opts_g = t1_opts
            if want_wpair and b8 and il == 8 and split and not wstream:
                _l1_bank_bytes = _tt()._l1_bank_bytes
                t1_lnf_g = _t1_ln_fused(B, row_stats, ln1)
                q_g, ng_g = lay[g][1], lay[g][3]
                l1_gate = (0.87 if (T1_PAIR4 and T1_ALLOW_PAIR4_L1) else 0.85) * _l1_bank_bytes()
                cb_kw = dict(nb=nb, w8=w8, split=split, b8=b8, il=il, ng=ng_g, qn=q_g, pre=ln1 == 2, fg=fg,
                             dbl_out=t1_opts[4], ln_batch=False if use_or else t1_opts[0], fgd=t1_opts[10], zpre=t1_opts[11],
                             no_gb=no_gb, t1_lnf=0 if use_or else t1_lnf_g, xn8=xn8 and ln1 == 0, b8b=b8b, wpair=want_wpair,
                             stats=row_stats is not None, g8=outs[2].dtype == ttnn.bfloat8_b,
                             x8=x.dtype == ttnn.bfloat8_b, t1_or=use_or,
                             t1_or_rb=or_cfg[0] if use_or else 1,
                             t1_or_pj_dbl=or_cfg[1] if use_or else 0,
                             t1_or_xc_bfp8=or_cfg[2] if use_or else 0,
                             t1_or_ln_mb=_t1_or_ln_mb_eff(or_cfg[0], or_cfg[2], ln_mb_opt=or_opts["ln_mb"]) if use_or else None,
                             t1_or_drop_eps=int(bool(or_opts["drop_eps"])) if use_or else 0)
                if want_pair4 and t1_cb_bytes(*pkey, "gather" if gm else mask is not None, pair4=True, **cb_kw) <= l1_gate:
                    wp_g, p4_g = want_wpair, True
                    if want_gwrp4 and opts_g[9] == 0:
                        opts_g = opts_g[:9] + (2,) + opts_g[10:]
                    if lut2z_ns_req and row_stats is None:
                        cb_kw_lut = dict(cb_kw, fgd=3)
                        if t1_cb_bytes(*pkey, "gather" if gm else mask is not None, pair4=True, **cb_kw_lut) <= l1_gate:
                            sp_sig_g = 4
                            opts_g = opts_g[:6] + (True,) + opts_g[7:10] + (3,) + opts_g[11:]
                    if want_wpt > 0:
                        _wpt_l1 = (float(os.environ["TT_BIO_T1_L1_FRAC"]) * _l1_bank_bytes()
                                   if "TT_BIO_T1_L1_FRAC" in os.environ else l1_gate)
                        _wpt_fgd = opts_g[10]
                        _cb_kw_wpt = dict(cb_kw, fgd=_wpt_fgd)
                        for _wt in range(min(want_wpt, -(-q_g // 2)), 0, -1):
                            if t1_cb_bytes(*pkey, "gather" if gm else mask is not None, pair4=True, wpair4_tile=_wt, **_cb_kw_wpt) <= _wpt_l1:
                                wpt_g = _wt
                                break
                elif t1_cb_bytes(*pkey, "gather" if gm else mask is not None, pair4=False, **cb_kw) <= l1_gate:
                    wp_g = want_wpair
            entry = _CACHE[launch_key] = _build_t1(
                x, ln_w, ln_b, wpT, wgT, wgo, outs, grid, ckc, mask, eps, il, nb, b8, g, ln1, xn,
                split, mcast, fg, pair, lay[g], row_stats, gm, opts=opts_g, no_gb=no_gb, xn8=xn8, b8b=b8b,
                wstream=wstream, wpair=wp_g, pair4=p4_g, zpipe=eff_zpipe, gout_fl=eff_gout_fl,
                outer_res=outer_res if use_or else None, z_out=z_out if use_or else None,
                t1_or_cfg=or_cfg if use_or else None, fold_bias=_fb, p_half=_l2zf,
                sigpoly_ov=sp_sig_g, wpair_trid=eff_wpair_trid, ln_fid=ln_fid_eff, wpair4_tile=wpt_g)
        src = xn if ln1 == 2 else x
        r_addrs = (src.buffer_address(), wpT.buffer_address(), wgT.buffer_address(),
                   wgo.buffer_address(), ln_w.buffer_address(), ln_b.buffer_address(),
                   (mask if mask is not None else x).buffer_address()) + (
                   (outs[0].buffer_address(), outs[1].buffer_address()) if split else ()) + (
                   (stats.buffer_address(),) if stats is not None and ln1 != 2 else ()) + (
                   (outer_res[0].buffer_address(), outer_res[1].buffer_address()) if use_or else ())
        w_addrs = tuple(o.buffer_address() for o in outs) + (
            (xn.buffer_address(),) if ln1 == 1 else (mask.buffer_address(),) if gm else ()) + (
            (z_out.buffer_address(),) if use_or else ())
        prof = [] if T1_PROF is None else [T1_PROF]
        if prof:
            pa = T1_PROF.buffer_address()
            r_addrs = r_addrs + (pa,)
            w_addrs = w_addrs + (pa,)
        addrs = (r_addrs, w_addrs)
        mpd = MG.bound_mpd(entry, device, addrs)
        if mpd is None:
            pd, pks = MG.descriptor(entry)
            pks[0].common_runtime_args = list(r_addrs) + entry["mc"]
            pks[1].common_runtime_args = list(w_addrs)
            mpd = MG.remember_bound_mpd(entry, device, addrs, pd)
        ttnn.generic_op([src, wpT, wgT, wgo, ln_w, ln_b] + ([mask] if mask is not None else []) + outs
                        + ([xn] if ln1 == 1 else []) + ([stats] if stats is not None and ln1 != 2 else [])
                        + ([outer_res[0], outer_res[1], z_out] if use_or else []) + prof, mpd)
        if xn is not None and g == groups - 1:
            ttnn.deallocate(xn)
        if pair or g == groups - 1:
            if g == groups - 1:
                T1_STATS[0] += 1
                T1_FG_STATS[0] += fg
                T1_FG_STATS[1] += split
                T1_MC_STATS[0] += mcast
                T1_WS_STATS[0] += wstream
                T1_GMASK_STATS[0] += gm
                MASK_STATS[0] += mask is not None
                if use_or:
                    T1_OR_STATS[0] += 1
            yield tuple(outs[:2])


def fused_in_ln(x, ln_w, ln_b, wpT, wgT, wgo, ckc, grid, mask=None, eps=1e-5, b8=False, g8=False, fg=False,
                sp=False, stats=None, mask01=False, b8_near=False, b8_il16=False, no_gb=0, xn8=False, wpair=False,
                gwrp4=False, fold_bias=False, p_half=0):
    """`[a, b, g_out]` of the trimul input side from the raw pair `x`, one kernel:
    xn = layer_norm(x; ln_w, ln_b, eps), [a | b] = (xn @ wpT^T) * sigmoid(xn @ wgT^T), `a` times
    the pair mask when `mask` is given, both [B, C, S, S] (gin_moved's layout), and
    g_out = xn @ wgo as [*x.shape[:-1], N]. None when T1 is off or does not cover the call;
    nothing is allocated then. `x` is not touched. `b8` (or T1_B8) writes a and b as bfp8 (8-row items only where
    `t1_pair_free` says so, `b8_near` its wider form; 16-row items only under `b8_il16` / T1_B8_IL16), `g8` (or T1_G8) g_out
    at the T1_G8_KEYS (whole tiles: compute packs c_19 as bfp8, the writer moves 1088-byte pages), `fg` (or T1_FG)
    the gate fused in DST (t1_fgate; with a mask only under `mask01`, the caller's word that the mask holds nothing
    but 0 and 1), `sp` both data-movement cores gathering wherever it fits (T1_SPLIT).
    `stats`: x's row statistics from the kernel that wrote it, ROW_MAJOR float32 [B, S, S/32, 64] (per 32-row tile of
    x the 32 row means, then the 32 rsqrt(var + eps), biased variance at this `eps`); the layer_norm then only centres
    and scales. `no_gb` (or T1_LN_NO_GB): gamma is folded into the weights on host (zero-bias LN). `xn8` (or T1_XN8):
    pack single-group `xn_cb` (c_1) as bfp8. `wpair` (or T1_WPAIR): pair-combined mantissa hold (bit-exact).
    `gwrp4`: write-based local gather with flushed `hl == 0` (`T1_GATH_WR=2`) + 4-item tile order coalescing
    64 B exponent writes (`T1_PAIR4=1`), bit-exact, gated by the L1 budget."""
    run = _t1_launches(x, ln_w, ln_b, wpT, wgT, wgo, ckc, grid, mask, eps, b8, g8, fg, sp, False, stats, mask01,
                       b8_near, b8_il16, no_gb=no_gb, xn8=xn8, wpair=wpair, gwrp4=gwrp4, fold_bias=fold_bias, p_half=p_half)
    gout = next(run, None)
    if gout is None:
        return None
    a, b = next(run)
    return [a, b, gout]


def fused_in_ln_or(x, ln_w, ln_b, wpT, wgT, wgo, ckc, grid, pi, pj, mask=None, eps=1e-5, b8=False, g8=False,
                   fg=False, sp=False, mask01=False, b8_near=False, b8_il16=False, no_gb=0, xn8=False,
                   wpair=False, gwrp4=False):
    """Fused `outer_residual` + T1 (`trimul_t1_or`): returns `[a, b, g_out, z_out]` where
    `z_out[b, i, j, :] = x[b, i, j, :] + pj[b, i, :] * pi[b, j, :]`, and `a, b, g_out` are
    computed from `layer_norm(z_out; eps)` (zero-GB folded weights). None when ineligible;
    nothing is allocated then. Input `x` is never mutated."""
    z_out_box = []
    run = _t1_launches(x, ln_w, ln_b, wpT, wgT, wgo, ckc, grid, mask, eps, b8, g8, fg, sp, False, None, mask01,
                       b8_near, b8_il16, no_gb=no_gb, xn8=xn8, wpair=wpair, gwrp4=gwrp4,
                       outer_res=(pi, pj), z_out_box=z_out_box)
    gout = next(run, None)
    if gout is None or not z_out_box:
        return None
    a, b = next(run)
    return [a, b, gout, z_out_box[0]]


def fused_in_ln_pairs(x, ln_w, ln_b, wpT, wgT, wgo, ckc, grid, mask=None, eps=1e-5, b8=False, g8=False, fg=False,
                      sp=False, stats=None, mask01=False, b8_near=False, b8_il16=False, no_gb=0, xn8=False,
                      wpair=False, gwrp4=False):
    """T1 one channel group at a time (lever trimul_t1_gx): `(g_out, groups)` or None. `wpT` / `wgT` must be in
    t1_pair_rows order for this call's plan (`t1_plan(...)[0]` groups). `groups` yields each group's (a, b),
    [B, hidden / groups, S, S], in channel order; `g_out` is complete once the generator is exhausted. Each group
    computes exactly the tiles the whole-hidden launches compute for those channels, so a, b and g_out are
    bit-identical to fused_in_ln's, sliced. The point is DRAM: only one group's a and b need be live."""
    run = _t1_launches(x, ln_w, ln_b, wpT, wgT, wgo, ckc, grid, mask, eps, b8, g8, fg, sp, True, stats, mask01,
                       b8_near, b8_il16, no_gb=no_gb, xn8=xn8, wpair=wpair, gwrp4=gwrp4)
    gout = next(run, None)
    return None if gout is None else (gout, run)
