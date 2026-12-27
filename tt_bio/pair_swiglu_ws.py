"""``fc3(silu(x @ w1) * (x @ w2))`` over a pair tensor, weights resident in L1, one Tensix program.

RFD3's token pair Transition (c_z 128, hidden 256 or 512) runs as fc1, fc2, a gate multiply and fc3 over 64-row
chunks: about 6.3 ms a call in fast mode against ~2 ms of work at the roof. Every core here holds `[w1 | w2]` and
`w3` in L1 for the whole call and takes whole 32-row tiles of the flattened pair tensor: x is read once, the
output written once, and fc1, fc2 and their product never leave the core (kernels/pair_swiglu_ws).

The engine's shared `_transition_swiglu_sharded` does not serve this shape: it needs the output width to split
over 8 core columns, and 128 channels are 4 tiles.

The output is bfloat16; x bfloat16 or bfloat8_b; the weights bfloat16, or bfloat8_b where bf16 weights would not fit L1 (c_z 256,
hidden 1024: 768 weight tiles are 1.5 MB in bf16, 0.8 MB in bfp8). The norm is the caller's op, or with `ln` the
kernel's prologue (kernels/common/ln_prologue.hpp, as trimul T1/T2), so the normalised x never reaches DRAM.

`pair_relu` is the same program for AF2's Transition, ``fc2(relu(x @ w1 + b1)) + b2``: one weight matrix in front of
the activation instead of two, and each bias seeds its matmul's dest.
"""

from __future__ import annotations
from tt_bio.envflags import env_flag

from pathlib import Path

import math
import os
import struct

import torch
import ttnn

from . import core_split
from . import ops

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "pair_swiglu_ws"
X_CB, W12_CB, W3_CB, GATE_CB, HID_CB, OUT_CB = 0, 1, 2, 3, 4, 16
XRAW_CB, GAMMA_CB, BETA_CB, SCALER_CB = 5, 8, 9, 10     # the LayerNorm prologue's bf16 CBs
LN_F32_CBS = ((11, 1), (12, 1), (13, 1), (14, 1), (17, None), (18, None))   # eps, mean, var, rstd, xc, tmp (None: kt)
ACC_CB = 19               # fp32, _SW tiles: a matmul's K chunks summed by the packer (`l1acc`)
RES_CB = 20               # bf16, 2 row tiles of the residual fc3 adds into (`resid`)
B1_CB, B3_CB = 21, 22     # bf16, `pair_relu`'s biases as row-replicated tiles
DY_CB = 23                # bf16, 2 row tiles of `pair_relu_bw`'s cotangent
ZB_CB, PW_CB, ONE_CB, SQ_CB, PB_CB = 6, 7, 15, 28, 30   # `pb`: z', W^T, ones, z'^2, the head-row tiles
PB_STAGE_CB = 29   # `pb` on Blackhole: the writer's half-written 64 B bias rows
RES2_CB = 24              # bf16, the second residual (`resid2`), as deep as RES_CB
OUTB_CB = 25              # bf16, `pair_relu`'s copy of its float32 residual sum (`resid` float32)
GRES_CB = 31              # fp32, one row tile of `pair_swiglu`'s residual gate (`gres`); c_30 is `pb`'s
LIST_CB_R, LIST_CB_W = 26, 27   # uint32, a core's page of the `rows` work list (reader, writer)
_NUM_CBS = 64             # unpack_to_dest_mode is indexed by CB id
_TILE = 32 * 32 * 2
_SW = 4                   # hidden tiles per dest pass (one fp32 dest half)
# Bytes of a core's L1 the program may take: weights plus its streaming CBs. A Wormhole core has 1464 KiB,
# a Blackhole core 1536 KiB; the rest is the firmware, the kernel binaries and ttnn's own reserve.
_L1_BUDGET = 1100 * 1024


def _ln_budget(t1=False) -> int:
    """The budget a plan with the LayerNorm prologue checks against. On Blackhole it is T1's rule, 0.85 of the
    allocator's bank (1242496 B on a p150a), which T1 holds in the same trunk: ESMFold2's c_z 256 bfp8 transition
    with the prologue and its residual takes 1230848 B. Wormhole takes the same rule under `ws_ln_t1l1` (1186110 B of
    a Galaxy chip's 1395424 B bank), where Protenix-v2's --fast c_z 256 bfp8 plan takes 1181696 B; else it keeps
    `_L1_BUDGET`. Plans without the prologue keep `_L1_BUDGET` on both arches, so no other chunking or routing moves.
    `t1`: T1's rule on Wormhole too (`pair_swiglu_hsplit`'s roles, a plan no shipped set runs)."""
    from .tenstorrent import _l1_bank_bytes, is_wormhole, lever
    if is_wormhole() and not (t1 or lever("ws_ln_t1l1")):
        return _L1_BUDGET
    return max(_L1_BUDGET, int(0.85 * _l1_bank_bytes()))


# One core reads the weights from DRAM and multicasts them to the grid, where every core would otherwise read all of them
# (110 x 256 KB a call for AF2's c_z 128 transition: 0.069 of its 0.33 ms on a p300c). Same bytes in the same CBs.
# Only where the program fills the whole grid rectangle. torch.equal to the per-core read on both arches (Blackhole:
# perf/bc4_swiglu/mcast_ab.py on wk/bc4-bet-swiglu; Wormhole: perf/spd_m_opendde/wmc_ab.py, OpenDDE's c_z 384 transition
# 20.95 -> 20.05 ms at 640 tokens, 6.18 -> 5.26 ms at 320, 1000 MHz). False forces the per-core read, for A/B.
WEIGHTS_MCAST = True
WFL = True  # writer uses noc_async_writes_flushed() per row + one final barrier (bit-exact)
WS_LN_BLK = 1
WS_LN_FAST = False
HS_LUT2 = False
HS_X8 = False
HS_LNFID = ""
HS_MUL_LOFI = False
HS_TAIL_WMC = False
HS_WBLK = 1
HS_PIPE = 0
HS_LN_FAST = False  # opt-in: LN_FAST_MEAN + LN_FAST_VAR + LN_FUSE_RSTD (-0.192 ms/call, PCC=0.999987)  # opt-in: pre-post P_READY before X_VALID/relay + stream WS_HS_LAST writes
WS_ACT8 = False
WS_OPT = True  # BH I/O + scheduling opts (nostall/stagger/merge_rd/rd_pace); False for A/B
WH_PSILU_NOSTALL = False  # opt-in WH B0 test of WS_PSILU_NOSTALL
WH_STAGGER = False        # opt-in WH B0 test of WS_STAGGER
WH_MERGE_RD = False       # opt-in WH B0 test of WS_MERGE_RD
WH_RD_PACE = 0            # opt-in WH B0 test of WS_RD_PACE (e.g. 2)


SILU_POLY = 2  # ws5 on WH 1000 MHz: c_z 128 fast 5.64 -> 4.77 ms, c_z 256 13.08 -> 11.28, rel_rms to float64 unchanged


def _tile_bytes(dtype) -> int:
    return 1088 if dtype == ttnn.bfloat8_b else 2 * _TILE if dtype == ttnn.float32 else _TILE
_CACHE: dict = {}


HSPLIT_EQUAL_H = int(os.environ.get("TT_BIO_HSPLIT_EQUAL_H", "0") or 0)


def equal_hsplit_chunks(kt, nh, ct, dtype, h_ov=None):
    """Equal hidden chunks for `pair_swiglu_hsplit` when `hidden_chunks` is ragged (e.g. Mol-1 c_z=448 bfp8:
    [16, 16, 12, 12] -> [8]*7 exact, or [20]*3 / [12]*5 / [16]*4 zero-padded). Returns None if disabled or invalid."""
    h = int(HSPLIT_EQUAL_H if h_ov is None else h_ov)
    if h <= 0 or h % _SW != 0 or kt != ct:
        return None
    p = (nh + h - 1) // h
    from .tenstorrent import unpack_to_dest_fp32_ok
    if p < 2 or _hs_plan(kt, h, ct, dtype, bf16_part=not unpack_to_dest_fp32_ok()) is None:
        return None
    return [h] * p


def weights(w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor, device, dtype=ttnn.bfloat16):
    """`[w1 | w2]` ([C, 2H]) and `w3` ([H, C]) as `dtype` TILE tensors, from torch [in, out] matrices, in as few
    hidden chunks as keep each chunk's weights inside the L1 budget: a list of (w12, w3) pairs whose
    `pair_swiglu` outputs sum to the whole. One pair wherever the weights fit (c_z 128; c_z 256 in bfp8); c_z 256
    in bf16 and OpenDDE's c_z 384 take two or more, each re-reading x."""
    up = lambda t: ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT,  # noqa: E731
                                   device=device)
    kt, nh, ct = w1.shape[0] // 32, w1.shape[1] // 32, w3.shape[1] // 32
    chunks = hidden_chunks(kt, nh, ct, dtype)
    if len(set(chunks)) > 1:
        eq = equal_hsplit_chunks(kt, nh, ct, dtype)
        if eq is not None:
            chunks = eq
    tot = sum(chunks) * 32
    if tot > w1.shape[1]:
        pad = tot - w1.shape[1]
        w1 = torch.nn.functional.pad(w1, (0, pad))
        w2 = torch.nn.functional.pad(w2, (0, pad))
        w3 = torch.nn.functional.pad(w3, (0, 0, 0, pad))
    out, i = [], 0
    for h in chunks:
        j = i + 32 * h
        out.append((up(torch.cat([w1[:, i:j], w2[:, i:j]], 1)), up(w3[i:j])))
        i = j
    return out


def hidden_chunks(kt, nh, ct, dtype) -> list[int]:
    """Hidden tiles per chunk: the fewest chunks whose largest fits `_L1_BUDGET`, each a multiple of `_SW` and the
    larger ones first. Ragged where `_SW` units do not divide evenly: Mol-1's c_z 448 in bfp8 takes 16, 16, 12, 12
    tiles where equal chunks need seven of 8, and every chunk re-reads x and the running partial."""
    units = nh // _SW
    for p in range(1, units + 1):
        q, r = divmod(units, p)
        sizes = [(q + (n < r)) * _SW for n in range(p)]
        if _l1_bytes(kt, sizes[0], ct, dtype) <= _L1_BUDGET:
            return sizes
    return [nh]


def ln_bytes(kt) -> int:
    """The LayerNorm prologue's extra L1: raw x (2 kt), gamma, beta (kt each), the scaler and the fp32 CBs, less the
    normed x going single-buffered (kt of `_l1_bytes`' 2 kt): compute alone fills and drains it."""
    return (3 * kt + 1) * _TILE + (4 + 2 * kt) * 2 * _TILE


def _ln_vec_ok(v, k) -> bool:
    """gamma / beta as `torch_to_tt` leaves a bf16 norm parameter: TILE, interleaved, k values in row 0."""
    return (v.dtype == ttnn.bfloat16 and v.layout == ttnn.TILE_LAYOUT and int(v.shape[-1]) == k
            and all(int(d) == 1 for d in list(v.shape)[:-1])
            and v.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED)


def _res_depth(base, ct, n_res) -> int:
    """Row tiles each residual CB holds: 2 (read ahead) where both fit beside `base` bytes, else 1. OpenDDE's normal
    c_z 384 chunk takes two residuals only single-buffered (1.163 MB against the 1.100 MB budget)."""
    return 2 if base + n_res * 2 * ct * _TILE <= _L1_BUDGET else 1


# WS_RES_X on; False runs `x + f(LN(x))` with the residual re-read into c_20 (perf/spd_m_protenix6/resx_parity.py's
# bit-identity reference only).
RES_X = True
RES_X_Z8 = True
#: Use OG=4 FPU seed_res on WS_Z8 (bfloat8_b x + resid is x) instead of WS_RES32 OG=2 SFPU add.
Z8_SEED = os.environ.get('TT_BIO_WS_Z8_SEED', '1') == '1'


def _res_x(x, ln, resid, resid2) -> bool:
    """The prologue's raw x row is the residual (`x + f(LN(x))`): fc3 seeds from it in c_5 (WS_RES_X), no c_20."""
    return (RES_X and bool(ln) and resid is x and resid2 is None
            and (x.dtype == ttnn.bfloat16 or (RES_X_Z8 and x.dtype == ttnn.bfloat8_b)))


def gres_eligible(x, w12, w3, resid, gate, l1acc=False) -> bool:
    """`pair_swiglu(..., resid=resid, gres=gate)`: `eligible` without `ln`, `resid` and `gate` float32 TILE interleaved
    DRAM tensors, `resid` of the output's padded shape and `gate` of it or broadcast over its leading dims (the atom
    transformer's gate is one sample's, shared by all M). Budgeted as `out32` (the res32 CBs are single-buffered, so
    they fit where its double-buffered fp32 output does). Declines on Wormhole (`unpack_to_dest_fp32_ok`), where
    `UnpackToDestFp32` on RES_CB/GRES_CB corrupts the fp32 residual update."""
    from .tenstorrent import unpack_to_dest_fp32_ok
    if not unpack_to_dest_fp32_ok() or not eligible(x, w12, w3, l1acc=l1acc, out32=True) or gate is None:
        return False
    ct = int(w3.shape[-1]) // 32
    shape = [int(d) for d in x.padded_shape][:-1] + [32 * ct]
    gs = [int(d) for d in gate.padded_shape]
    return (all(t is not None and t.dtype == ttnn.float32 and t.layout == ttnn.TILE_LAYOUT
                and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
                and t.memory_config().buffer_type == ttnn.BufferType.DRAM for t in (resid, gate))
            and [int(d) for d in resid.padded_shape] == shape
            and (gs == shape or (gs[-2:] == shape[-2:] and math.prod(gs[:-2]) == 1)))


def eligible(x, w12, w3, ln=(), l1acc=False, resid=None, resid2=None, out32=False) -> bool:
    """bfloat16 TILE interleaved x, bf16/bfp8 TILE interleaved weights, hidden a multiple of 4 tiles, output
    width at most 4 tiles or a multiple of 2, and the weights plus the streaming CBs inside `_L1_BUDGET`. With
    `ln` = (gamma, beta) also the LayerNorm prologue (beta None: RMSNorm): bf16 x, bf16 [1, C] gamma / beta, and its
    CBs in budget. `l1acc` adds its fp32 accumulator CB; `resid` (bf16, TILE, interleaved DRAM, the output's padded
    shape) its two row tiles; `resid2` (same form, needs `resid`) one or two row tiles beside it. `out32` (no
    `resid`) doubles the output CB's tile size."""
    if not _form_ok(x, w12, w3, ln, resid, resid2) or (out32 and resid is not None):
        return False
    kt, ct, nh = int(x.padded_shape[-1]) // 32, int(w3.shape[-1]) // 32, int(w3.shape[0]) // 32
    base = (_l1_bytes(kt, nh, ct, w12.dtype, x.dtype) + (ln_bytes(kt) if ln else 0)
            + (_SW * 2 * _TILE if l1acc else 0) + (2 * ct * _TILE if out32 else 0))
    n_res = (resid is not None and not _res_x(x, ln, resid, resid2)) + (resid2 is not None)
    return base + n_res * _res_depth(base, ct, n_res) * ct * _TILE <= (_ln_budget() if ln else _L1_BUDGET)


def _form_ok(x, w12, w3, ln=(), resid=None, resid2=None) -> bool:
    """`eligible` without the L1 budget: dtypes, layouts and shapes only (`hsplit_eligible` budgets its own roles)."""
    if resid2 is not None and resid is None:
        return False
    if x.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b) or w12.dtype != w3.dtype \
            or w12.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b):
        return False
    for t in (x, w12, w3):
        if t.layout != ttnn.TILE_LAYOUT or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            return False
    kt, ct = int(x.padded_shape[-1]) // 32, int(w3.shape[-1]) // 32
    nh = int(w3.shape[0]) // 32
    if not (kt == int(w12.shape[0]) // 32 and int(w12.shape[1]) == 2 * int(w3.shape[0])
            and nh % _SW == 0 and (ct <= 4 or ct % 2 == 0)):
        return False
    if ln and (not (x.dtype == ttnn.bfloat16 or (x.dtype == ttnn.bfloat8_b and resid is x and resid2 is None))
               or not all(_ln_vec_ok(v, 32 * kt) for v in ln if v is not None)):
        return False
    for r in (resid, resid2):
        if r is not None and not (
                (r.dtype == ttnn.bfloat16 or (r is x and x.dtype == ttnn.bfloat8_b and bool(ln) and resid2 is None))
                and r.layout == ttnn.TILE_LAYOUT
                and r.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
                and r.memory_config().buffer_type == ttnn.BufferType.DRAM
                and [int(d) for d in r.padded_shape] == [int(d) for d in x.padded_shape][:-1] + [32 * ct]):
            return False
    return True


def _l1_bytes(kt, nh, ct, wdtype, xdtype=ttnn.bfloat16) -> int:
    return ((kt * 2 * nh + nh * ct) * _tile_bytes(wdtype) + 2 * kt * _tile_bytes(xdtype)
            + (2 * _SW + 2 * nh + 2 * ct) * _TILE)


def _build(x, w12, w3, out, device, mt, kt, nh, ct, fidelity, defines, silu_poly, ln, bias=None, bw=False,
           resid2=None, rows=None, pb=None, gres=None, stats=None):
    g = device.compute_with_storage_grid_size()
    unit = 2 if ("WS_PB_PAIR", "1") in defines else 1   # a core takes both rows of a pair
    num_cores, grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(g, mt // unit, 0)
    work1, work2 = work1 * unit, work2 * unit

    def cb(idx, tiles, dtype=ttnn.bfloat16):
        size = _tile_bytes(dtype)
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=size)
        return ttnn.CBDescriptor(total_size=tiles * size, core_ranges=grid, format_descriptors=[fmt])

    act_dt = ttnn.bfloat8_b if ("WS_ACT8", "1") in defines else ttnn.bfloat16
    hid_depth = nh if (bias is not None and not bw) else 2 * nh
    cbs = [cb(X_CB, 2 * kt, x.dtype), cb(W3_CB, nh * ct, w3.dtype), cb(HID_CB, hid_depth, act_dt),
           cb(OUT_CB, 2 * ct, out.dtype)]
    if bias is None or bw:
        cbs += [cb(W12_CB, kt * 2 * nh, w12.dtype), cb(GATE_CB, 2 * _SW)]
    b1_same = ("WS_B1_SAME_CB", "1") in defines
    if bw:
        cbs += [cb(B1_CB, nh), cb(DY_CB, 2 * kt)]
        defines = tuple(defines) + (("WS_RELU_BW", "1"),)
    elif bias is not None:
        if b1_same:
            cbs += [cb(W12_CB, (kt + 1) * nh, w12.dtype), cb(B3_CB, ct, bias[1].dtype)]
        else:
            cbs += [cb(W12_CB, kt * nh, w12.dtype), cb(B1_CB, nh, bias[0].dtype), cb(B3_CB, ct, bias[1].dtype)]
        defines = tuple(defines) + (("WS_RELU", "1"),)
    if rows is None and (not b1_same and ("WS_B1_MM", "1") in defines or ("WS_B3_MM", "1") in defines):
        cbs.append(cb(26, 1, ttnn.bfloat8_b))
    if rows is None and ("WS_B3_MM", "1") in defines:
        cbs.append(cb(27, 1, ttnn.bfloat8_b))
    if ("WS_L1ACC", "1") in defines:
        cbs.append(cb(ACC_CB, _SW, ttnn.float32))
    res32 = ("WS_RES32", "1") in defines
    nocopy = ("WS_RES_NOCOPY", "1") in defines
    z8_nocopy = ("WS_Z8", "1") in defines and nocopy
    if res32 or z8_nocopy:
        # One row tile deep each: the float32 residual, the float32 sum and its bf16 copy. The normed x and the hidden,
        # which compute alone fills and drains, go single-buffered to pay for them (same L1 as without). NOCOPY: the
        # residual is x and the sum bf16, no copy. `gres`: the float32 gate beside the residual, the sum over z only.
        rd = x.dtype if nocopy else ttnn.float32       # bfloat8_b under pair_bfp8z (WS_Z8)
        no_zb_pack = ("WS_PB_NO_ZB_PACK", "1") in defines
        cbs = ([cb(X_CB, kt, x.dtype), cb(W3_CB, nh * ct, w3.dtype), cb(HID_CB, nh, act_dt),
                cb(OUT_CB, 2 * ct if no_zb_pack else ct, rd)]
               + ([] if nocopy or gres is not None else [cb(OUTB_CB, ct)])
               + ([] if ("WS_RES_X", "1") in defines else [cb(RES_CB, ct, rd)])
               + ([] if gres is None else [cb(GRES_CB, ct, ttnn.float32)]) + cbs[4:])
    elif ("WS_RESID", "1") in defines and ("WS_RES_X", "1") not in defines:
        base = (_l1_bytes(kt, nh, ct, w12.dtype, x.dtype) + (ln_bytes(kt) if ln is not None else 0)
                + (_SW * 2 * _TILE if ("WS_L1ACC", "1") in defines else 0))
        depth = _res_depth(base, ct, 1 + (resid2 is not None)) * ct
        cbs += [cb(RES_CB, depth)] + ([] if resid2 is None else [cb(RES2_CB, depth)])
    scaler = eps_bits = 0
    if ln is not None:
        import struct
        # The normalised x the matmuls read (bf16, or bfp8 under WS_ACT8). One row deep: the packer writes it only after
        # the unpacker has popped the last row, and the math thread cannot start that row's norm earlier anyway.
        cbs[0] = cb(X_CB, kt + (1 if b1_same else 0), act_dt)
        no_gb = ("LN_NO_GB", "1") in defines
        fast_var = ("LN_FAST_VAR", "1") in defines
        onepass = ("LN_ONEPASS", "1") in defines
        fuse_rstd = ("LN_FUSE_RSTD", "1") in defines
        xc_bf16 = ("LN_XC_BF16", "1") in defines
        tmp_bf16 = ("LN_TMP_BF16", "1") in defines
        var_bf16 = ("LN_VAR_BF16", "1") in defines
        rstd_bf16 = ("LN_RSTD_BF16", "1") in defines
        mean_bf16 = ("LN_MEAN_BF16", "1") in defines
        cbs += [cb(XRAW_CB, 2 * kt, x.dtype)] + ([] if no_gb else [cb(GAMMA_CB, kt), cb(BETA_CB, kt)]) + [cb(SCALER_CB, 1)]
        for i, n in LN_F32_CBS:
            if (onepass and i == 17) or (fuse_rstd and i == 13):
                continue
            d = 2 if (onepass and i == 18) else (1 if (i == 18 and no_gb and fast_var) else (kt if n is None else n))
            is_bf16 = (
                (mean_bf16 and i == 12) or (var_bf16 and i == 13) or (rstd_bf16 and i == 14)
                or (xc_bf16 and i == 17) or (tmp_bf16 and i == 18)
            )
            dt = ttnn.bfloat16 if is_bf16 else ttnn.float32
            cbs.append(cb(i, d, dt))
        inv = struct.unpack("<I", struct.pack("<f", 1.0 / (32 * kt)))[0] >> 16
        scaler = (inv << 16) | inv          # 1/K as a packed bf16 pair, exact for K a power of two
        eps_bits = struct.unpack("<I", struct.pack("<f", float(ln[2])))[0]
        defines = (tuple(defines) + (("WS_LN", "1"),)
                   + ((("LN_EPS_BITS", f"0x{eps_bits:08x}"),) if (onepass or fuse_rstd) else ()))
    mcast = WEIGHTS_MCAST and num_cores == g.x * g.y and num_cores > 1
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    first = ordinal = 0
    for group, per in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    f = ordinal if rows is not None else first   # under `rows`: the core's page of the list
                    cp[cx][cy] = wr[cx][cy] = [f, per]
                    rd[cx][cy] = [f, per, int(cx == 0 and cy == 0)]
                    first += per
                    ordinal += 1
    assert first == mt, (first, mt)
    assert rows is None or int(rows.shape[0]) == num_cores, (rows.shape, num_cores)
    mc_args, sems = [], []
    if mcast:
        phys = lambda x, y: device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
        lo, hi = phys(0, 0), phys(g.x - 1, g.y - 1)
        mc_args = [lo.x, lo.y, hi.x, hi.y, num_cores, (lo.x << 16) | lo.y]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in (0, 1)]
        defines = tuple(defines) + (("WS_MCAST", "1"),)
    rct = [kt, nh, ct, scaler, eps_bits]
    for t in ((x, w12, w3) + (() if ln is None else ln[:2]) + ((out,) if ("WS_RESID", "1") in defines else ())
              + (() if resid2 is None else (resid2,)) + (() if gres is None else (gres,))
              + (() if bias is None else bias)):
        rct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    wct = [ct] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    if res32 and not nocopy and gres is None:
        wct += list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    rdef = wdef = cdef = list(defines)
    if stats is not None:
        cbs += [cb(ZB_CB, ct, out.dtype), cb(28, 2, ttnn.float32)]
        sp_fmt = ttnn.CBFormatDescriptor(buffer_index=29, data_format=ttnn.float32, page_size=256)
        cbs.append(ttnn.CBDescriptor(total_size=256, core_ranges=grid, format_descriptors=[sp_fmt]))
        wdef = wdef + [("WS_STATS", "1"), ("WS_STATS_ARGS", str(len(wct)))]
        cdef = cdef + [("WS_STATS", "1")]
        wct = wct + list(ttnn.TensorAccessorArgs(stats).get_compile_time_args())
    if pb is not None:
        # WS_PB: z' again in c_16's format, W^T, ones, z'^2, a row tile's [heads, 32] tile for the writer to scatter
        sq1 = ("WS_PB_SQ1", "1") in defines
        sq_bf16 = ("WS_PB_SQ_BF16", "1") in defines
        no_zb_pack = ("WS_PB_NO_ZB_PACK", "1") in defines
        if no_zb_pack:
            assert resid2 is None and gres is None
            cbs += [cb(ZB_CB, 1, out.dtype), cb(RES2_CB, 1, ttnn.bfloat16)]
        else:
            cbs += [cb(ZB_CB, ct, out.dtype)]
        cbs += [cb(PW_CB, kt), cb(ONE_CB, 1),
                cb(SQ_CB, 1 if sq1 else kt, ttnn.float32 if (sq1 and not sq_bf16) else ttnn.bfloat16), cb(PB_CB, 2)]
        if unit == 2:   # 32 heads x 2 face rows x 64 B, and 64 B to align it
            cbs.append(cb(PB_STAGE_CB, 3))
        dd = dict(defines)
        rdef = rdef + [("WS_PB_ARGS", str(len(rct))), ("WS_PB_WSLOT", str(9 + len(mc_args)))]
        rct = rct + list(ttnn.TensorAccessorArgs(pb[0]).get_compile_time_args())
        wdef = wdef + [("WS_PB_ARGS", str(len(wct)))]
        wct = wct + [int(dd["WS_PB_NT"]), int(dd["WS_PB_HO"]), int(dd["WS_PB_HV"])] + list(
            ttnn.TensorAccessorArgs(pb[1][0]).get_compile_time_args())
    if rows is not None:
        page = int(rows.shape[1]) * 4
        lfmt = lambda i: ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=page)  # noqa: E731
        cbs += [ttnn.CBDescriptor(total_size=page, core_ranges=grid, format_descriptors=[lfmt(i)])
                for i in (LIST_CB_R, LIST_CB_W)]
        lb = [("WS_LIST_BYTES", str(page))]
        rdef = rdef + lb + [("WS_ROWLIST", str(len(rct)))]
        wdef = wdef + lb + [("WS_ROWLIST", str(len(wct)))]
        cdef = cdef + [("WS_ROWLIST", "1")]
        rct.extend(ttnn.TensorAccessorArgs(rows).get_compile_time_args())
        wct.extend(ttnn.TensorAccessorArgs(rows).get_compile_time_args())
        mc_args = mc_args or [0] * 6        # the list's common args sit at fixed slots after them
    src = lambda n: str(KERNEL_DIR / n)  # noqa: E731
    path = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(kernel_source=src("reader.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=rct, runtime_args=rd,
                                   common_runtime_args=[0] * 9 + mc_args + ([] if pb is None else [0]),
                                   defines=rdef, config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(kernel_source=src("writer.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=wct, runtime_args=wr,
                                   common_runtime_args=[0, 0] + ([0] if stats is not None else []) + ([] if pb is None else [0] * len(pb[1])),
                                   defines=wdef, config=ttnn.WriterConfigDescriptor())
    ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True,
                                        bfp8_pack_precise=("WS_Z8", "1") in defines)
    if res32 and not nocopy:   # the float32 residual straight to dest: through srcA it would lose 13 mantissa bits
        modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
        modes[RES_CB] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if gres is not None:
            modes[GRES_CB] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=src("compute.cpp"), source_type=path, core_ranges=grid, compile_time_args=[kt, nh, ct, silu_poly],
        runtime_args=cp, common_runtime_args=[0, 0] if rows is not None else [], defines=cdef, config=ccfg)
    return [reader, writer, compute], cbs, sems, mc_args


def pair_swiglu(x, w12, w3, fidelity=ttnn.MathFidelity.HiFi4, defines=(), silu_poly=None, ln=None, l1acc=False,
                resid=None, resid2=None, pack_silu=False, rows=None, resid_src=None, out32=False, rne=False, gres=None,
                stats=None):
    """`fc3(silu(x @ w1) * (x @ w2))` for a TILE `x` [..., C]; a new bfloat16 DRAM tensor [..., C_out], float32
    with `out32` (fc3's fp32 dest packed unrounded, WS_HS_OUT32's pack; not with `resid`).

    Accumulation is fp32 in dest at every fidelity; `fidelity` is the caller's matmul fidelity. `defines` are
    the kernels' WS_NO_* time-attribution switches (perf/spd_fastmode/ws_attr.py), empty in production.
    `silu_poly` picks the silu: 0 metal's silu_tile, whose fp32-dest exp + reciprocal was ~85 % of the kernel on WH
    (c_z 128: 8.97 ms with it, 1.37 ms without), 1 sigmoid_poly.hpp's degree-8 polynomial (sigmoid within 3e-4),
    2 its degree-6 one with fp16 coefficients (7.4e-4, a third fewer SFPU instructions). None takes `SILU_POLY`.
    `ln` = (gamma, beta, eps) runs the LayerNorm over the raw bf16 `x` in the kernel first; gamma / beta bf16 TILE
    [1, C] as `torch_to_tt` leaves a norm parameter. beta None makes it an RMSNorm, as ttnn.rms_norm.
    `l1acc`: every matmul sums at most 2 K tiles in dest and the packer adds the chunks in an fp32 CB. On Wormhole an
    fp32 dest summing all of K writes exact +-1 / 2 / 4 into ~1e-8 of the outputs (tt_bio/dest_guard.py).
    `resid`: fc3's result is added to `resid` in the fp32 dest and written back over it, one bf16 rounding, and
    `resid` is returned; no new tensor. `resid` may be `x` itself (`x + f(x)`, with `ln` reading the raw x): each
    core's reader takes a row tile's x and residual pages before the writer can put that row tile back, and no row
    tile is read by two cores. With hidden chunks (`weights` returning more than one pair) only the last call may
    take `resid is x`, the others would read the updated rows.
    `resid2` (with `resid`): fc3 accumulates onto `resid + resid2`, both added exactly into the fp32 dest, and the sum
    is written over `resid`: one rounding for `z + partial + t`. The last hidden chunk of a chained transition takes
    z as `resid` and the chain's partial sum as `resid2`, so the residual add is not a pass of its own.
    `pack_silu`: the polynomial silu runs from the packer thread and fc1 of the next hidden group is issued before fc2,
    so the FPU's matmuls overlap the SFPU's silu (WS_PACK_SILU in the compute kernel); bit-identical. Also with `ln`
    and `l1acc`; ignored with metal's silu.
    `rows` = `row_list(...)`: only those row tiles are computed and written, every other row tile of the output keeps
    what it held. Each row tile's result is the one the full call writes, bit for bit.
    `resid_src` (with `resid`): the residual is read from `resid_src`, a tensor of `resid`'s form, and `resid` is only
    written: `resid = resid_src + f(x)` out of place.
    `rne`: fc2's result is rounded to bf16 nearest-even before the gate multiply, which reads it truncated otherwise
    (WS_RNE); not with `pack_silu`. Off by default, so every existing caller is unchanged.
    `gres` (with a float32 `resid` of the output's padded shape, the gate of it or broadcast over its leading dims,
    `gres_eligible`): the gated residual
    `resid + f(x) * gres`, the product and the sum each one float32 rounding on the SFPU (WS_GRES), written over
    `resid`, which is returned. Not with `ln`, `resid2`, `rows`, `resid_src` or `out32`."""
    if resid is not None:
        defines = tuple(defines) + (("WS_RESID", "1"),)
    if resid2 is not None:
        assert resid is not None
        defines = tuple(defines) + (("WS_RESID2", "1"),)
    silu_poly = SILU_POLY if silu_poly is None else silu_poly
    from .tenstorrent import is_wormhole
    wh = is_wormhole()
    ws_opt = WS_OPT and not wh
    if silu_poly == 3:
        # WH B0 uses ADDR_MOD_3 + set_addr_mod_base()/clear_addr_mod_base() in sigmoid_poly.hpp.
        defines = tuple(defines) + (("WS_SILU_LUT2", "1"),)
    if pack_silu and silu_poly in (1, 2, 3):
        defines = tuple(defines) + (("WS_PACK_SILU", "1"),)
        if ws_opt or (wh and WH_PSILU_NOSTALL):
            defines = defines + (("WS_PSILU_NOSTALL", "1"),)
    if (ws_opt or (wh and WH_STAGGER)) and rows is None and not any(k == "WS_PB_PAIR" for k, _ in defines):
        defines = tuple(defines) + (("WS_STAGGER", "1"),)
    if resid is not None and (ws_opt or (wh and (WH_MERGE_RD or WH_RD_PACE > 0))):
        if ws_opt or (wh and WH_MERGE_RD):
            defines = tuple(defines) + (("WS_MERGE_RD", "1"),)
        pace = 2 if ws_opt else int(WH_RD_PACE)
        if pace > 0:
            defines = tuple(defines) + (("WS_RD_PACE", str(pace)),)
    if WFL:
        defines = tuple(defines) + (("WS_WFL", "1"),)
    if l1acc:
        defines = tuple(defines) + (("WS_L1ACC", "1"),)
    if ln is not None and ln[1] is None:
        ln = (ln[0], ln[0], ln[2])   # the reader loads a beta either way; the RMS prologue never reads it
        defines = tuple(defines) + (("WS_RMS", "1"),)
    assert resid_src is None or resid is not None
    if rne:
        assert not pack_silu, "WS_RNE needs the math thread's SFPU"
        defines = tuple(defines) + (("WS_RNE", "1"),)
    if out32:
        assert resid is None
        defines = tuple(defines) + (("WS_HS_OUT32", "1"),)
    if gres is not None:
        assert resid is not None and resid.dtype == ttnn.float32 and ln is None and resid2 is None \
            and rows is None and resid_src is None and not out32
        rows_g = math.prod([int(d) for d in gres.padded_shape][:-1]) // 32
        defines = tuple(defines) + (("WS_RES32", "1"), ("WS_GRES", "1"), ("WS_GRES_ROWS", str(rows_g)))
    elif resid_src is None and resid is x and x.dtype == ttnn.bfloat8_b and ln is not None:
        if Z8_SEED and _res_x(x, ln, resid, resid2):
            defines = tuple(defines) + (("WS_RES_NOCOPY", "1"), ("WS_Z8", "1"), ("WS_RES_X", "1"))
        else:
            defines = tuple(defines) + (("WS_RES32", "1"), ("WS_RES_NOCOPY", "1"), ("WS_Z8", "1"))
            if _res_x(x, ln, resid, resid2):
                defines = defines + (("WS_RES_X", "1"),)
    elif resid_src is None and _res_x(x, ln, resid, resid2):
        defines = tuple(defines) + (("WS_RES_X", "1"),)
    if ln is not None:
        kt = int(x.padded_shape[-1]) // 32
        if WS_LN_BLK > 1:
            defines = tuple(defines) + (("LN_BLK", str(min(WS_LN_BLK, kt))),)
        if WS_LN_FAST:
            defines = tuple(defines) + (("LN_FAST_VAR", "1"), ("LN_FAST_MEAN", "1"))
    if WS_ACT8:
        defines = tuple(defines) + (("WS_ACT8", "1"),)
    return _run(x, w12, w3, fidelity, defines, silu_poly, ln, resid, resid2=resid2, rows=rows, resid_src=resid_src,
                gres=gres, stats=stats)


def row_list(device, x, rows):
    """`pair_swiglu`'s `rows` over `x` (a tensor, or its padded shape): the row tiles `rows` (flattened row tile indices, 32 rows of x's flattened
    leading dims each), sorted and dealt round-robin to the cores the program splits over, as a uint32 ROW_MAJOR
    [ncores, P] DRAM tensor (P a multiple of 16, so each core's page is 64-byte aligned). Returns (tensor, n)."""
    mt = 1
    for d in list(x if isinstance(x, (list, tuple)) else x.padded_shape)[:-1]:
        mt *= int(d)
    mt //= 32
    ncores = core_split.split_work_to_cores(device.compute_with_storage_grid_size(), mt, 0)[0]
    rows = torch.as_tensor(rows, dtype=torch.int64).sort().values
    n = int(rows.numel())
    p = -(-mt // ncores)
    p += -p % 16
    tab = torch.zeros(ncores * p, dtype=torch.int64)
    k = torch.arange(n)
    tab[(k % ncores) * p + k // ncores] = rows
    return ttnn.from_torch(tab.view(ncores, p).to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                           device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG), n


_FID_CPP = {
    ttnn.MathFidelity.LoFi: "MathFidelity::LoFi",
    ttnn.MathFidelity.HiFi2: "MathFidelity::HiFi2",
    ttnn.MathFidelity.HiFi3: "MathFidelity::HiFi3",
    ttnn.MathFidelity.HiFi4: "MathFidelity::HiFi4",
}


def _pws_fcr_mm(flag: str) -> bool:
    """`TT_BIO_PWS_<flag>`, defaulting to RFD4's Wormhole lever `pws_fcr_mm`.

    The six flags of the graded `stack_mm_fcr` (`LN_FCR`, `B1_MM`, `B3_MM`, `PB_FCR`, `PB_FCR_1NR`,
    `PB_FCR_NC`) move together, so they read one lever. The lever is in RFD4's Wormhole sets only
    (`rfd4.trunk.WH_PWS_T1_LEVERS`), so every other model and Blackhole see what they saw before, and
    each env var still overrides its own flag in both directions for an A/B or a bisect.
    """
    from .tenstorrent import lever
    return env_flag("TT_BIO_PWS_" + flag, lever("pws_fcr_mm"))


@ops.fused_kernel("pair_relu")
def pair_relu(x, w1, b1, w2, b2, fidelity=ttnn.MathFidelity.HiFi4, ln=None, bw_weights=None, resid=None, pb=None,
              keep_x=False, *, fast=False, folded=False, act8=False, aux_fidelity=None, ln_pb_fast=False):
    """AF2's Transition after its norm, `relu(x @ w1 + b1) @ w2 + b2`, for a bf16 TILE `x` [..., C]; a new bf16 DRAM
    tensor [..., C_out]. Weights as `relu_weights` returns them. `ln` = (gamma, beta, eps) runs the LayerNorm in the
    kernel first, as `pair_swiglu`. Same fp32 dest accumulation, the bias summed into it before the products.

    `resid` (float32, x's shape): the residual stream x is the bf16 copy of. The result is added to it in the fp32 dest
    (one float32 rounding, the update never rounded to bf16) and written back over `resid`, and the sum's bf16 copy
    over `x`; returns `(resid, x)`. Each row tile of x is read before its sum is written, by the same core.
    `resid` may also be `x` itself (bf16, RFD4's `pair_bf16z` stream): the sum is rounded once to bf16 and written over
    `x`; returns `(x, x)`. `keep_x` with it (bf16 x): the same sum into a new bf16 DRAM tensor, which is returned, and x
    is left as it is. That is the form a tape takes, whose backward reads x again.

    `pb` = (wt, eps, heads, n_out), with `resid is x` (the bf16 / bfp8 pair stream, square [B, n, n, C], n a tile
    multiple, no padding): the program
    also returns `dit_pair_bias.rms_pair_bias(z', wt, eps, heads, n_out)` of the z' it writes, computed on the core
    from the tiles it just made, so that call's read of z' goes. Each row tile's 32 head values land as 32 B rows of
    the bias tiles, so the core split and row order stay the default. Blackhole's DRAM takes 64 B writes, so there
    (`WS_PB_PAIR`) a core walks pair rows two at a time and writes both rows of a bias tile at once. Returns `(x, x, biases)`, biases a list of n_out [B, heads, n, n].

    `fast`: reuses the LN raw-x buffer as the in-place residual (`WS_RES_X`, OG=4), runs ReLU on the packer
    (`WS_PACK_RELU`), and enables 4-tile LN + FPU 1-tile variance/mean/pb-sq reductions (`LN_BLK`, `LN_MMRED`,
    `LN_FAST_VAR`, `LN_FAST_MEAN`, `WS_PB_SQ1`, `WS_WFL`). `folded`: weights were built with `relu_weights_folded`
    so the LN prologue skips gamma/beta (`LN_NO_GB`). `act8`: packs the normed x and ReLU hidden as bfp8 (`WS_ACT8`).
    `aux_fidelity`: separate MathFidelity for the LN prologue and `pb` matmul (`LN_FIDELITY`, `WS_PB_FID`).

    Under a tape it runs only through its entry in `taped_ttnn` (`pair_relu`), which needs `bw_weights`
    (`relu_bw_weights`) and `ln`, and takes a residual only with `keep_x`; otherwise it returns None and the caller's composed ops run."""
    if ops.declines_under_tape("pair_relu"):
        return None
    fast_defs = ()
    if fast:
        fast_defs += (("WS_PACK_RELU", "1"),)
        if WFL:
            fast_defs += (("WS_WFL", "1"),)
        if ln is not None:
            kt = int(x.padded_shape[-1]) // 32
            fast_defs += (("LN_BLK", str(min(4, kt))), ("LN_MMRED", "1"),
                          ("LN_FAST_VAR", "1"), ("LN_FAST_MEAN", "1"))
    if folded and ln is not None:
        fast_defs += (("LN_NO_GB", "1"),)
    if act8:
        fast_defs += (("WS_ACT8", "1"),)
    if aux_fidelity is not None and aux_fidelity != fidelity:
        cname = _FID_CPP[aux_fidelity]
        if ln is not None:
            fast_defs += (("LN_FIDELITY", cname),)
        if pb is not None:
            fast_defs += (("WS_PB_FID", cname),)
    if ln_pb_fast and ln is not None:
        fast_defs += (("LN_XC_BF16", "1"), ("LN_TMP_BF16", "1"), ("LN_VAR_BF16", "1"), ("LN_RSTD_BF16", "1"))
        if fast:
            fast_defs += (("LN_FUSE_RSTD", "1"), ("WS_FC1_SRCAREG", "1"))
    if _pws_fcr_mm("LN_FCR") and ln_pb_fast and fast and ln is not None:
        fast_defs += (("LN_FAST_COL_RSQRT", "1"),)
    if env_flag("TT_BIO_PWS_STAGGER", False):
        fast_defs += (("WS_STAGGER", "1"),)
    if (b1 is not None and b2 is not None and b1.dtype == ttnn.bfloat8_b and b2.dtype == ttnn.bfloat8_b
            and w1 is not None and w1.dtype == ttnn.bfloat8_b and act8
            and _pws_fcr_mm("B1_MM")):
        fast_defs += (("WS_B1_MM", "1"),)
    if (b1 is not None and b2 is not None and b1.dtype == ttnn.bfloat8_b and b2.dtype == ttnn.bfloat8_b
            and w2 is not None and w2.dtype == ttnn.bfloat8_b and x.dtype == ttnn.bfloat8_b and act8
            and _pws_fcr_mm("B3_MM")):
        fast_defs += (("WS_B3_MM", "1"),)
    res_x = fast and resid is x and ln is not None
    if pb is not None:
        assert pb_eligible(x) and resid is x, "pb needs pb_eligible(x) and the in-place pair stream"
        wt, eps, heads, n_out = pb
        bits = lambda f: "0x%08x" % struct.unpack("<I", struct.pack("<f", f))[0]  # noqa: E731
        ho = 32 // n_out
        assert heads <= ho, (heads, n_out)
        B, n = int(x.padded_shape[0]), int(x.padded_shape[1])
        outs = [ttnn.allocate_tensor_on_device(ttnn.Shape([B, heads, n, n]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                               x.device(), ttnn.DRAM_MEMORY_CONFIG) for _ in range(n_out)]
        pbd = (("WS_PB", "1"), ("WS_PB_NT", str(n // 32)), ("WS_PB_HO", str(ho)), ("WS_PB_HV", str(heads)),
                     ("WS_PB_INVC", bits(1.0 / int(x.padded_shape[-1]))), ("WS_PB_EPS", bits(float(eps))))
        if fast:
            pbd += (("WS_PB_SQ1", "1"),)
        if _pws_fcr_mm("PB_FCR"):
            pbd += (("WS_PB_FAST_COL_RSQRT", "1"),)
            if _pws_fcr_mm("PB_FCR_1NR"):
                pbd += (("WS_PB_FCR_1NR", "1"),)
            if _pws_fcr_mm("PB_FCR_NC"):
                pbd += (("WS_PB_FCR_NOCLAMP", "1"),)
        if ln_pb_fast:
            pbd += (("WS_PB_INVC_TILE", "1"), ("WS_PB_SQ_BF16", "1"))
            if fast:
                pbd += (("WS_PB_NO_ZB_PACK", "1"),)
            if x.dtype == ttnn.bfloat16:
                pbd += (("WS_PB_NO_RECFG", "1"),)
            elif x.dtype == ttnn.bfloat8_b:
                pbd += (("WS_PB_MIN_RECFG", "1"),)
        from .tenstorrent import is_wormhole
        if not is_wormhole() or env_flag("TT_BIO_PWS_PB_PAIR", False):
            pbd += (("WS_PB_PAIR", "1"),)
        res_defs = (("WS_RESID", "1"), ("WS_RES_X", "1")) if res_x else (
            ("WS_RESID", "1"), ("WS_RES32", "1"), ("WS_RES_NOCOPY", "1"))
        defines = res_defs + ((("WS_Z8", "1"),) if x.dtype == ttnn.bfloat8_b else ()) + pbd + fast_defs
        _run(x, w1, w2, fidelity, defines, SILU_POLY, ln, resid, (b1, b2), pb=(wt, outs))
        return resid, x, outs
    if keep_x:
        assert resid is x and x.dtype == ttnn.bfloat16, "keep_x is x + f(x) for the bf16 pair stream"
        out = ttnn.allocate_tensor_on_device(x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, x.device(),
                                             ttnn.DRAM_MEMORY_CONFIG)
        res_defs = (("WS_RESID", "1"), ("WS_RES_X", "1")) if res_x else (
            ("WS_RESID", "1"), ("WS_RES32", "1"), ("WS_RES_NOCOPY", "1"))
        defines = res_defs + fast_defs
        return _run(x, w1, w2, fidelity, defines, SILU_POLY, ln, out, (b1, b2), resid_src=x)
    if resid is not None:
        # generic_op hands back a new handle over resid's buffer; the caller keeps its own two
        res_defs = (("WS_RESID", "1"), ("WS_RES_X", "1")) if res_x else (
            (("WS_RESID", "1"), ("WS_RES32", "1")) + ((("WS_RES_NOCOPY", "1"),) if resid is x else ()))
        defines = res_defs + ((("WS_Z8", "1"),) if x.dtype == ttnn.bfloat8_b else ()) + fast_defs
        _run(x, w1, w2, fidelity, defines, SILU_POLY, ln, resid, (b1, b2))
        return resid, x
    return _run(x, w1, w2, fidelity, fast_defs, SILU_POLY, ln, None, (b1, b2))


def pb_eligible(x) -> bool:
    """`pair_relu(pb=...)` takes x: [B, n, n, C] with n a tile multiple and no padding."""
    ps, ls = [int(d) for d in x.padded_shape], [int(d) for d in x.shape]
    return len(ps) == 4 and ps == ls and ps[1] == ps[2] and ps[2] % 32 == 0


def relu_weights(w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor, device,
                 dtype=ttnn.bfloat16):
    """(w1, b1, w2, b2) for `pair_relu` from torch [in, out] matrices and [out] biases: TILE tensors, the matrices in
    `dtype` (bfloat16, or bfloat8_b where bf16 would not fit L1: RFD4's c_z 384, hidden 768), the biases bf16 and
    repeated over the 32 rows of their tiles (dest is seeded with whole tiles)."""
    up = lambda t, d=ttnn.bfloat16: ttnn.from_torch(t.contiguous(), dtype=d, layout=ttnn.TILE_LAYOUT,  # noqa: E731
                                                    device=device)
    return up(w1, dtype), up(b1.reshape(1, -1).expand(32, -1)), up(w2, dtype), up(b2.reshape(1, -1).expand(32, -1))


def relu_weights_folded(w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor,
                        ln_w: torch.Tensor, ln_b: torch.Tensor, device, dtype=ttnn.bfloat16):
    """`relu_weights` with LayerNorm's affine `(ln_w, ln_b)` folded into `(w1, b1)` in float64:
    `w1' = diag(ln_w) @ w1`, `b1' = ln_b @ w1 + b1`, so the kernel's LN prologue skips `* gamma` and `+ beta`."""
    w1_64 = w1.double()
    w1_f = (ln_w.double().reshape(-1, 1) * w1_64).float()
    b1_f = (ln_b.double() @ w1_64 + b1.double()).float()
    return relu_weights(w1_f, b1_f, w2, b2, device, dtype=dtype)


def relu_eligible(x, w1, w2, ln=(), resid=None) -> bool:
    """What `pair_relu` serves: bf16 TILE interleaved x, bf16 or bfp8 weights (both the same), hidden a multiple of 4
    tiles, output width at most 4 tiles or a multiple of 4, and everything resident inside `_L1_BUDGET`. `resid` (float32
    TILE interleaved DRAM, x's padded shape, or `x` itself) as `pair_relu` takes it, in the same L1."""
    # a bfp8 x only as pair_bfp8z's z, its own residual under the LayerNorm
    if not (x.dtype == ttnn.bfloat16 or x.dtype == ttnn.bfloat8_b and resid is x and ln) or w1.dtype != w2.dtype or w1.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b):
        return False
    for t in (x, w1, w2):
        if t.layout != ttnn.TILE_LAYOUT or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            return False
    kt, nh, ct = int(x.padded_shape[-1]) // 32, int(w2.shape[0]) // 32, int(w2.shape[-1]) // 32
    if not (kt == int(w1.shape[0]) // 32 and int(w1.shape[1]) == 32 * nh and nh % _SW == 0
            and (ct <= 4 or ct % 4 == 0)):
        return False
    if ln and not all(_ln_vec_ok(v, 32 * kt) for v in ln):
        return False
    if resid is not None and not (
            (resid.dtype == ttnn.float32 or resid is x) and resid.layout == ttnn.TILE_LAYOUT and ct == kt
            and resid.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
            and resid.memory_config().buffer_type == ttnn.BufferType.DRAM
            and x.memory_config().buffer_type == ttnn.BufferType.DRAM
            and [int(d) for d in resid.padded_shape] == [int(d) for d in x.padded_shape]):
        return False
    return ((kt * nh + nh * ct) * _tile_bytes(w1.dtype) + (nh + ct + 2 * kt + 2 * nh + 2 * ct) * _TILE
            + (ln_bytes(kt) if ln else 0) <= _L1_BUDGET)


def pair_relu_bw(x, dy, w12, b1, w3, fidelity=ttnn.MathFidelity.HiFi4, ln=None):
    """The cotangent of `pair_relu`'s normed input: `((xn @ w1 + b1 > 0) * (dy @ w2^T)) @ w1^T`, xn the LayerNorm of x
    under `ln` (else x itself), from `relu_bw_weights`. The pre-activation is recomputed from x, never stored. The
    LayerNorm's own backward is the caller's (`lnbw.layer_norm_bw`)."""
    return _run(x, w12, w3, fidelity, (), SILU_POLY, ln, None, (b1, dy), bw=True)


def relu_bw_weights(w1: torch.Tensor, w2: torch.Tensor, device):
    """(w12, w3) for `pair_relu_bw` from the torch [in, out] matrices: `[w1 | w2^T]` and `w1^T`, bf16 TILE."""
    up = lambda t: ttnn.from_torch(t.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,  # noqa: E731
                                   device=device)
    return up(torch.cat([w1, w2.t()], 1)), up(w1.t())


def _run(x, w12, w3, fidelity, defines, silu_poly, ln, resid, bias=None, bw=False, resid2=None, rows=None,
         resid_src=None, pb=None, gres=None, stats=None):
    device = x.device()
    xs = [int(d) for d in x.padded_shape]
    mt = 1
    for d in xs[:-1]:
        mt *= d
    mt //= 32
    kt, nh, ct = xs[-1] // 32, int(w3.shape[0]) // 32, int(w3.shape[-1]) // 32
    out = resid if resid is not None else ttnn.allocate_tensor_on_device(
        ttnn.Shape([int(d) for d in x.shape][:-1] + [int(w3.shape[-1])]),
        ttnn.float32 if ("WS_HS_OUT32", "1") in defines else ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
        ttnn.DRAM_MEMORY_CONFIG)
    if stats is not None and (pb is not None or rows is not None or ln is None or kt != ct
                              or stats.layout != ttnn.ROW_MAJOR_LAYOUT or stats.dtype != ttnn.float32
                              or int(x.shape[0]) != 1 or any(k in ("LN_ONEPASS", "LN_FUSE_RSTD", "LN_VAR_BF16", "LN_MEAN_BF16", "LN_RSTD_BF16", "LN_XC_BF16", "LN_TMP_BF16") for k, _ in defines)):
        stats = None
    key = (device.id(), tuple(xs), nh, ct, x.memory_config().buffer_type, fidelity, w12.dtype, w3.dtype, x.dtype,
           tuple(defines), silu_poly, None if ln is None else float(ln[2]), bias is not None, bw, WEIGHTS_MCAST,
           None if rows is None else tuple(rows[0].shape), stats is not None)
    if key not in _CACHE:
        ks, cs, ss, mc = _build(x, w12, w3, out, device, mt, kt, nh, ct, fidelity, defines, silu_poly, ln, bias, bw,
                                resid2, None if rows is None else rows[0], pb, gres, stats=stats)
        _CACHE[key] = {"kernels": ks, "cbs": cs, "sems": ss, "mc_args": mc}
    ent = _CACHE[key]
    kernels, cbs, sems, mc_args = ent["kernels"], ent["cbs"], ent["sems"], ent["mc_args"]
    g, b = (0, 0) if ln is None else (ln[0].buffer_address(), ln[1].buffer_address())
    b1, b3 = (0, 0) if bias is None else (bias[0].buffer_address(), bias[1].buffer_address())
    src = out if resid_src is None else resid_src
    extra = [] if resid_src is None else [resid_src]
    tail = []
    if rows is not None:
        lst, n = rows
        tail = [lst.buffer_address(), n, int(lst.shape[0])]
        kernels[2].common_runtime_args = tail[1:]
        extra.append(lst)
    kernels[0].common_runtime_args = [x.buffer_address(), w12.buffer_address(), w3.buffer_address(), g, b,
                                      src.buffer_address(), b1, b3,
                                      (resid2 if gres is None else gres).buffer_address() if resid2 is not None
                                      or gres is not None else 0
                                      ] + mc_args + tail + ([] if pb is None else [pb[0].buffer_address()])
    kernels[1].common_runtime_args = [out.buffer_address(), x.buffer_address()] + (
        [stats.buffer_address()] if stats is not None else []) + tail + (
        [] if pb is None else [o.buffer_address() for o in pb[1]])
    if stats is not None:
        extra += [stats]
    if pb is not None:
        extra += [pb[0]] + list(pb[1])
    r_args = tuple(kernels[0].common_runtime_args)
    w_args = tuple(kernels[1].common_runtime_args)
    c_args = tuple(kernels[2].common_runtime_args) if rows is not None else ()
    from . import mm_generic as _MMG
    addrs = (r_args, w_args, c_args)
    mpd = _MMG.bound_mpd(ent, device, addrs)
    if mpd is None:
        pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        mpd = _MMG.remember_bound_mpd(ent, device, addrs, pd)
    return ttnn.generic_op([x, w12, w3] + ([] if ln is None else list(ln[:2])) + ([] if bias is None else list(bias))
                           + ([] if resid2 is None else [resid2]) + ([] if gres is None else [gres]) + extra + [out], mpd)


# `pair_swiglu_hsplit`: the whole hidden width of a chunked transition as ONE program. Groups of n cores (n = the
# chunk count `weights` returns), core j holding chunk j for the call; per row tile the first core reads and LayerNorms
# x, the normed row is relayed core to core, and fc3's float32 partial is passed on to the next core's dest, the
# residual x seeding the first and the last packing bf16 over x. x is read once and z written once, where the chunked
# path reads LN(x) n times and adds the partials and the residual in n bf16 passes over the pair; and the transition is
# rounded once instead of n times, so the lever moves numerics (GATED). Kernels: hs_reader.cpp, hs_writer.cpp and
# compute.cpp's WS_HS_* paths.
_HS_SEMS = 6          # x ready / valid, partial ready / valid, the next core's c_0 and c_20 addresses
_HS_TOK_CB = 29


def _hs_role_bytes(role, kt, h, ct, wdtype, dx, dp, dr=2, seed=False, bf16_part=False) -> int:
    """L1 a core of `role` ("first", "mid", "last") takes in a hidden-split group (`seed`: ws_hsplit_seed's 4-tile
    fc3 pass, a mid core's float32 out two passes deep; `bf16_part`: bf16 partials between cores, for Wormhole where
    UnpackToDestFp32 corrupts fp32 tiles)."""
    tw, T, pm = _tile_bytes(wdtype), _TILE, (1 if bf16_part else 2)
    b = (kt * 2 * h + h * ct) * tw + 2 * _SW * T                     # weights, gate
    if role == "first":   # hidden one row deep (compute fills and drains it), c_0 one row, LN (c_5 dr rows), out, token
        return b + h * T + kt * T + ln_bytes(kt) + (dr - 1) * kt * T + 4 * pm * T + T
    b += 2 * h * T + dx * kt * T + dp * ct * pm * T                   # hidden, c_0 ring, partial ring
    return b + (4 * pm * T * (1 + (seed and not bf16_part)) if role == "mid" else 2 * ct * T)   # out, or bf16 row drained


def _hs_plan(kt, h, ct, wdtype, seed=False, bf16_part=False):
    """(dx, dp, dr): the c_0 and partial ring depths and the first core's raw x depth, in rows; 2 where it fits the
    LayerNorm budget, else 1 (the first core's raw x read ahead goes first). None if nothing fits."""
    budget = _ln_budget(t1=True)      # ws_hsplit is its own lever: T1's rule moves no other plan
    for dr in (2, 1):
        if _hs_role_bytes("first", kt, h, ct, wdtype, 1, 1, dr, bf16_part=bf16_part) <= budget:
            break
    else:
        return None
    for dx, dp in ((2, 2), (1, 2), (2, 1), (1, 1)):
        if all(_hs_role_bytes(r, kt, h, ct, wdtype, dx, dp, seed=seed, bf16_part=bf16_part) <= budget
               for r in ("mid", "last")):
            return dx, dp, dr
    return None


def hsplit_eligible(x, parts, ln, out_dtype=None) -> bool:
    """bf16 (or bfloat8_b under pair_bfp8z, or bf16->bfp8) TILE interleaved DRAM x [..., C], a c -> c transition in 2..ncores
    equal hidden chunks of one weight dtype, a LayerNorm (gamma, beta[, eps]) the prologue takes, and every role inside the budget.
    On Wormhole (no UnpackToDestFp32), partials travel in bfloat16 between cores (`bf16_part=True`)."""
    from .tenstorrent import lever
    out_dt = x.dtype if out_dtype is None else out_dtype
    x_ok = ((x.dtype == ttnn.bfloat16 and out_dt == ttnn.bfloat16)
            or (lever("pair_bfp8z") and out_dt == ttnn.bfloat8_b and x.dtype in (ttnn.bfloat16, ttnn.bfloat8_b)))
    if len(parts) < 2 or ln is None or ln[1] is None or not x_ok:
        return False
    if (x.layout != ttnn.TILE_LAYOUT or x.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
            or x.memory_config().buffer_type != ttnn.BufferType.DRAM):
        return False
    shapes = {(tuple(w12.shape), tuple(w3.shape), w12.dtype, w3.dtype) for w12, w3 in parts}
    if len(shapes) != 1:
        return False
    w12, w3 = parts[0]
    kt, ct, h = int(x.padded_shape[-1]) // 32, int(w3.shape[-1]) // 32, int(w3.shape[0]) // 32
    # The single-chunk kernel's budget does not apply: each role holds one chunk, budgeted by `_hs_plan`.
    if kt != ct or not _form_ok(x, w12, w3, ln=ln[:2], resid=x):
        return False
    from .tenstorrent import lever, unpack_to_dest_fp32_ok
    bf16_part = not unpack_to_dest_fp32_ok()
    g = x.device().compute_with_storage_grid_size()
    return g.x * g.y >= len(parts) and _hs_plan(
        kt, h, ct, w12.dtype, lever("ws_hsplit_seed") and not bf16_part, bf16_part=bf16_part) is not None


def hs_layout(gx, gy, n, wmc=False):
    """Logical (x, y) cores of `pair_swiglu_hsplit`: (groups, idle). Groups of n cores, core j holding chunk j. Raster
    order by default. Under `wmc` the grid's first n * (gy // n) rows are bands of n rows, each column of a band one
    group, so band b's row b * n + j holds chunk j on every core and takes it as one multicast; the remaining rows
    group in raster order. Where that would lose a group, the raster layout."""
    raster = [(cx, cy) for cy in range(gy) for cx in range(gx)]
    total = len(raster) // n
    if wmc and gy >= n:
        nb = gy // n
        tail = [(cx, cy) for cy in range(nb * n, gy) for cx in range(gx)]
        groups = [[(cx, b * n + j) for j in range(n)] for b in range(nb) for cx in range(gx)]
        if (HS_TAIL_WMC or env_flag("TT_BIO_HS_TAIL_WMC", False)) and gx >= n and gx % n == 0 and gy > nb * n:
            tw = gx // n
            groups += [[(j * tw + k, nb * n + r) for j in range(n)] for r in range(gy - nb * n) for k in range(tw)]
            if len(groups) == total:
                return groups, []
        groups += [tail[k * n:(k + 1) * n] for k in range(len(tail) // n)]
        if len(groups) == total:
            return groups, tail[len(tail) // n * n:]
    return [raster[k * n:(k + 1) * n] for k in range(total)], raster[total * n:]


def _hs_wmc_args(device, c, gx, gy, n, nb, tail_wmc=False):
    """hs_reader.cpp's WS_HS_WMC args for logical core c: [1, 1, x0, y0, x1, y1, gx - 1] for the first core of a band
    row (it reads the chunk and multicasts it along the row), [2, sender] for the row's other cores, [0] (read
    alone) outside the bands. All seven long: the program cache holds every core of a kernel at its longest args."""
    phys = lambda x, y: device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
    if c[1] >= nb * n:
        if not (tail_wmc and gx >= n and gx % n == 0 and gy > nb * n):
            return [0] * 7
        tw = gx // n
        j = c[0] // tw
        x0l, x1l = j * tw, (j + 1) * tw - 1
        y0l, y1l = nb * n, gy - 1
        nd = tw * (gy - nb * n) - 1
        if nd <= 0:
            return [0] * 7
        ps = [phys(lx, ly) for ly in range(y0l, y1l + 1) for lx in range(x0l, x1l + 1)]
        xs = [p.x for p in ps]; ys = [p.y for p in ps]
        s = phys(x0l, y0l); e = phys(x1l, y1l)
        if not (s.x == min(xs) and s.y == min(ys) and e.x == max(xs) and e.y == max(ys)):
            return [0] * 7
        if (e.x - s.x + 1) * (e.y - s.y + 1) != nd + 1:
            return [0] * 7
        if c[0] == x0l and c[1] == y0l:
            return [1, 1, s.x, s.y, e.x, e.y, nd]
        return [2, (s.x << 16) | s.y] + [0] * 5
    if gx == 1:
        return [0] * 7
    s = phys(0, c[1])
    if c[0]:
        return [2, (s.x << 16) | s.y] + [0] * 5
    e = phys(gx - 1, c[1])
    return [1, 1, s.x, s.y, e.x, e.y, gx - 1]


def _build_hs(x, parts, device, mt, kt, h, ct, fidelity, silu_poly, ln, pack_silu, wmc=False, seed=False, defines=(),
              rings=None, mmred=False, out_dt=None, out=None, bf16_part=False, x8=False, wblk=1, tail_wmc=False, pipe=0):
    import struct
    n = len(parts)
    wdtype = parts[0][0].dtype
    seed = seed and not bf16_part
    dx, dp, dr = _hs_plan(kt, h, ct, wdtype, seed, bf16_part=bf16_part)
    if rings is not None:   # attribution: deeper relay rings, same ops (perf/opendde_v2/hsplit2/attr.py --ring)
        dx, dp = rings
        assert all(_hs_role_bytes(r, kt, h, ct, wdtype, dx, dp, seed=seed, bf16_part=bf16_part) <= _ln_budget(t1=True)
                   for r in ("mid", "last")), f"rings {rings} over the L1 budget"
    g = device.compute_with_storage_grid_size()
    layout, idle = hs_layout(g.x, g.y, n, wmc)
    groups = len(layout)
    # Every band core must reach the multicast handshake: a group without rows returns early, so wmc needs rows for all.
    wmc = wmc and mt >= groups and layout[0][1] == (0, 1)
    nb = g.y // n if wmc else 0
    cores = [ttnn.CoreCoord(cx, cy) for cy in range(g.y) for cx in range(g.x)]
    per, extra = divmod(mt, groups)
    noc = lambda c: (lambda p: (p.x << 16) | p.y)(device.worker_core_from_logical_core(c))  # noqa: E731
    roles = {"first": [], "mid": [], "last": []}
    args = {r: (ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()) for r in roles}   # reader, compute, writer
    first = 0
    for k in range(groups):
        cnt = per + (k < extra)
        grp = [ttnn.CoreCoord(*c) for c in layout[k]]
        for j, c in enumerate(grp):
            role = "first" if j == 0 else "last" if j == n - 1 else "mid"
            roles[role].append(c)
            prev = noc(grp[j - 1]) if j else 0
            nxt = noc(grp[j + 1]) if j < n - 1 else 0
            rd, cp, wr = args[role]
            rd[c.x][c.y] = [first, cnt, j, prev, nxt] + (_hs_wmc_args(device, layout[k][j], g.x, g.y, n, nb, tail_wmc=tail_wmc) if wmc else [])
            cp[c.x][c.y] = [first, cnt]
            wr[c.x][c.y] = [first, cnt, nxt]
        first += cnt
    assert first == mt, (first, mt)
    rd, cp, wr = args["mid"]
    for c in [ttnn.CoreCoord(*c) for c in idle]:      # idle cores: the kernels return on count 0
        roles["mid"].append(c)
        rd[c.x][c.y] = [0, 0, 0, 0, 0] + ([0] * 7 if wmc else [])
        cp[c.x][c.y] = [0, 0]
        wr[c.x][c.y] = [0, 0, 0]
    crs = {r: ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs]) for r, cs in roles.items() if cs}
    allc = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])

    def cb(idx, tiles, dtype, where):
        size = _tile_bytes(dtype)
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=size)
        return ttnn.CBDescriptor(total_size=tiles * size, core_ranges=where, format_descriptors=[fmt])

    f32, b16, xdt = ttnn.float32, ttnn.bfloat16, x.dtype
    odt = xdt if out_dt is None else out_dt
    pdt = b16 if bf16_part else f32
    cbs = [cb(W12_CB, kt * 2 * h, wdtype, allc), cb(W3_CB, h * ct, wdtype, allc), cb(GATE_CB, 2 * _SW, b16, allc)]
    fr = crs["first"]
    cbs += [cb(X_CB, kt, ttnn.bfloat8_b if x8 else b16, fr), cb(XRAW_CB, dr * kt, xdt, fr), cb(GAMMA_CB, kt, b16, fr), cb(BETA_CB, kt, b16, fr),
            cb(SCALER_CB, 1, b16, fr), cb(OUT_CB, 4, pdt, fr), cb(_HS_TOK_CB, 1, b16, fr), cb(HID_CB, h, b16, fr)]
    cbs += [cb(i, kt if m is None else m, f32, fr) for i, m in LN_F32_CBS]
    for r in ("mid", "last"):
        if r in crs:
            cbs += [cb(HID_CB, 2 * h, b16, crs[r]), cb(X_CB, dx * kt, ttnn.bfloat8_b if x8 else b16, crs[r]), cb(RES_CB, dp * ct, pdt, crs[r]),
                    cb(OUT_CB, 4 * (1 + seed), pdt, crs[r]) if r == "mid" else cb(OUT_CB, 2 * ct, odt, crs[r])]
    inv = struct.unpack("<I", struct.pack("<f", 1.0 / (32 * kt)))[0] >> 16
    scaler = (inv << 16) | inv
    eps_bits = struct.unpack("<I", struct.pack("<f", float(ln[2])))[0]
    w12, w3 = parts[0]
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    rct = [kt, ct, scaler, eps_bits, dx, h] + acc(x) + acc(w12) + acc(w3)
    wct = [kt, ct, dx, dp] + acc(x if out is None else out)
    src = lambda name: str(KERNEL_DIR / name)  # noqa: E731
    path = ttnn.KernelDescriptor.SourceType.FILE_PATH
    base = ([] if not pack_silu else [("WS_PACK_SILU", "1")]) + ([("WS_HS_X8", "1")] if x8 else []) + ([("WS_HS_WBLK", str(wblk))] if wblk > 1 else []) + list(defines)
    # LN_FIDELITY: the prologue's multiplies at HiFi4 whatever the matmuls run at (ln_prologue.hpp); at HiFi2 the
    # hsplit's update error vs float64 was 1.6x the separate ttnn.layer_norm's, at HiFi4 below it. The two row
    # reductions run at HiFi2 (LN_RFID): their srcB is the 1/K scaler, a power of two, so the low passes add zero and
    # the output is torch.equal at 256/512/1024 tokens, 3 % faster a call. LN_BLK 4 is the same ops in other dest slots.
    # ws_hsplit_mmred (GATED) computes the two means as x @ a whole 1/K tile instead: another summation order.
    if bf16_part:
        cdefs = {"first": [("WS_LN", "1"), ("WS_RESID", "1"), ("WS_RES_X", "1"), ("WS_HS_FIRST", "1"),
                           ("LN_FIDELITY", "MathFidelity::HiFi4"), ("LN_RFID", "MathFidelity::HiFi2"), ("LN_BLK", "4")]
                          + ([("LN_MMRED", "1")] if mmred else []),
                 "mid": [("WS_RESID", "1")],
                 "last": [("WS_RESID", "1")] + ([("WS_Z8", "1")] if odt == ttnn.bfloat8_b else [])}
    else:
        cdefs = {"first": [("WS_LN", "1"), ("WS_RESID", "1"), ("WS_RES_X", "1"), ("WS_HS_FIRST", "1"), ("WS_HS_OUT32", "1"),
                           ("LN_FIDELITY", "MathFidelity::HiFi4"), ("LN_RFID", "MathFidelity::HiFi2"), ("LN_BLK", "4")]
                          + ([("LN_MMRED", "1")] if mmred else []),
                 "mid": [("WS_RESID", "1"), ("WS_RES32", "1"), ("WS_RES_NOCOPY", "1"), ("WS_HS_OUT32", "1")],
                 "last": [("WS_RESID", "1"), ("WS_RES32", "1"), ("WS_RES_NOCOPY", "1")] + ([("WS_Z8", "1")] if odt == ttnn.bfloat8_b else [])}
    over = {k for k, _ in defines}   # a caller's define (attribution: LN_FIDELITY) replaces the role default
    cdefs = {r: [d for d in v if d[0] not in over] for r, v in cdefs.items()}
    if seed:   # the partial seeds fc3's dest (one fp32 copy), so fc3 runs four output tiles a pass and no SFPU add
        for r in ("mid", "last"):
            cdefs[r] = [d for d in cdefs[r] if d[0] != "WS_RES32"] + [("WS_HS_SEED", "1")]
    kernels = []
    for r, where in crs.items():
        tag = [("WS_HS_" + r.upper(), "1")] + ([("WS_HS_WMC", "1")] if wmc else []) + ([("HS_PIPE", str(pipe))] if pipe else []) + ([("WS_HS_WBLK", str(wblk))] if (pipe and wblk > 1) else [])
        tag += [d for d in defines if d[0] == "LN_MMRED"] + ([("LN_MMRED", "1")] if mmred else [])   # whole 1/K tile
        rd, cp, wr = args[r]
        rct_r = rct + (acc(ln[0]) + acc(ln[1]) if r == "first" else [])
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=src("hs_reader.cpp"), source_type=path, core_ranges=where, compile_time_args=rct_r,
            runtime_args=rd, common_runtime_args=[0] * (3 + 2 * n), defines=tag,
            config=ttnn.ReaderConfigDescriptor()))
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=src("hs_writer.cpp"), source_type=path, core_ranges=where, compile_time_args=wct,
            runtime_args=wr, common_runtime_args=[0], defines=tag, config=ttnn.WriterConfigDescriptor()))
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True,
                                            bfp8_pack_precise=(r == "last" and odt == ttnn.bfloat8_b))
        if r != "first" and not bf16_part:
            modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
            modes[RES_CB] = ttnn.UnpackToDestMode.UnpackToDestFp32
            ccfg.unpack_to_dest_mode = modes
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=src("compute.cpp"), source_type=path, core_ranges=where,
            compile_time_args=[kt, h, ct, silu_poly], runtime_args=cp, defines=cdefs[r] + base, config=ccfg))
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=allc, initial_value=0) for i in range(_HS_SEMS + 2 * wmc)]
    return kernels, cbs, sems


def pair_swiglu_hsplit(x, parts, ln, fidelity=ttnn.MathFidelity.HiFi4, silu_poly=None, pack_silu=False, defines=(),
                       rings=None, out_dtype=None):
    """`x + fc3(silu(LN(x) w1) * (LN(x) w2))` over all hidden chunks `parts` (`weights`) as one program, written over x
    and returned (x itself). `ln` = (gamma, beta, eps) as `pair_swiglu`'s. Check `hsplit_eligible` first.
    The partial sums and the residual stay float32 until the one bf16 rounding at the end. `defines`: extra compute
    defines for every role (the WS_NO_* phase drops of perf/opendde_v2/hsplit2/attr.py); no production call sets them.
    `rings`: (dx, dp) relay ring depths in rows in place of `_hs_plan`'s (attribution only)."""
    device = x.device()
    xs = [int(d) for d in x.padded_shape]
    mt = 1
    for d in xs[:-1]:
        mt *= d
    mt //= 32
    w12, w3 = parts[0]
    kt, h, ct = xs[-1] // 32, int(w3.shape[0]) // 32, int(w3.shape[-1]) // 32
    silu_poly = SILU_POLY if silu_poly is None else silu_poly
    pack_silu = pack_silu and silu_poly in (1, 2)
    from .tenstorrent import lever, unpack_to_dest_fp32_ok
    bf16_part = not unpack_to_dest_fp32_ok()
    wmc, seed, mmred = lever("ws_hsplit_wmc"), lever("ws_hsplit_seed") and not bf16_part, lever("ws_hsplit_mmred")
    x8 = HS_X8 or env_flag("TT_BIO_HS_X8", False)
    wblk = int(os.environ.get("TT_BIO_HS_WBLK", str(HS_WBLK)) or HS_WBLK)
    while wblk > 1 and ct % wblk != 0:
        wblk -= 1
    tail_wmc = HS_TAIL_WMC or env_flag("TT_BIO_HS_TAIL_WMC", False)
    pipe = int(os.environ.get("TT_BIO_HS_PIPE", str(HS_PIPE)) or HS_PIPE)
    extra = list(defines)
    if (HS_LUT2 or env_flag("TT_BIO_HS_LUT2", False)) and not any(k == "WS_SILU_LUT2" for k, _ in extra):
        extra.append(("WS_SILU_LUT2", "1"))
    if (HS_MUL_LOFI or env_flag("TT_BIO_HS_MUL_LOFI", False)) and not any(k == "WS_MUL_LOFI" for k, _ in extra):
        extra.append(("WS_MUL_LOFI", "1"))
    lnf = os.environ.get("TT_BIO_HS_LNFID", HS_LNFID)
    if lnf and not any(k == "LN_FIDELITY" for k, _ in extra):
        extra.append(("LN_FIDELITY", f"MathFidelity::{lnf}"))
    if (HS_LN_FAST or env_flag("TT_BIO_HS_LN_FAST", False)) and mmred:
        import struct as _st
        _eb = _st.unpack("<I", _st.pack("<f", float(ln[2])))[0]
        for _k, _v in (("LN_FAST_MEAN", "1"), ("LN_FAST_VAR", "1"), ("LN_FUSE_RSTD", "1"), ("LN_EPS_BITS", f"0x{_eb:08x}")):
            if not any(k == _k for k, _ in extra):
                extra.append((_k, _v))
    defines = tuple(extra)
    odt = x.dtype if out_dtype is None else out_dtype
    out = x if odt == x.dtype else ttnn.allocate_tensor_on_device(
        x.shape, odt, x.layout, device, x.memory_config())
    key = ("hs", device.id(), tuple(xs), len(parts), h, ct, fidelity, w12.dtype, x.dtype, odt, silu_poly, float(ln[2]), pack_silu, wmc,
           seed, defines, rings, mmred, bf16_part, x8, wblk, tail_wmc, pipe)
    if key not in _CACHE:
        _CACHE[key] = _build_hs(x, parts, device, mt, kt, h, ct, fidelity, silu_poly, ln, pack_silu, wmc, seed,
                                defines, rings, mmred, out_dt=odt, out=out, bf16_part=bf16_part,
                                x8=x8, wblk=wblk, tail_wmc=tail_wmc, pipe=pipe)
    kernels, cbs, sems = _CACHE[key]
    waddr = [t.buffer_address() for pair in parts for t in pair]
    for k in kernels[0::3]:
        k.common_runtime_args = [x.buffer_address(), ln[0].buffer_address(), ln[1].buffer_address()] + waddr
    for k in kernels[1::3]:
        k.common_runtime_args = [out.buffer_address()]
    pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
    ttnn.generic_op([x] + [t for pair in parts for t in pair] + list(ln[:2]) + [out], pd)
    return out
