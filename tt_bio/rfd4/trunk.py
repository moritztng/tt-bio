"""RFD4-Proteina flow-transformer trunk blocks on ttnn.

Upstream pin `state/rfd4/UPSTREAM.json` (2db07bb4), `rfproteina/nn/modules/`:
`MultiheadAttnAndTransition` is the trunk block -- pair-biased multi-head attention wrapped in an
adaptive norm and an adaptive output scale, then a SwiGLU transition wrapped the same way. The
released flow model stacks 24 of them at token_dim 1024, 16 heads, pair 384, cond 256, with
`norm_type: rmsnorm_torch_fused` (so every norm here is an RMSNorm, eps 1e-5) and `use_qkln: true`.

Masks. The caller passes `mask` as a [b, n, 1] 0/1 tensor and `pair_bias_mask` as a [b, 1, n, n]
additive mask (0 where both tokens are real, -1e4 elsewhere, upstream's NEG_INF). Padding the token
axis to a multiple of 32 (`tt_bio.token_axis`) is the caller's job: the pad tokens are masked
tokens, which is exactly what upstream does to a short sequence in a batch.

Every residual stream is kept masked: `Trunk` masks s and z once on entry and every update is
masked before it is added, so (x + u) * mask, upstream's form, is x + u * mask here. With a 0/1
mask the two are the same numbers, and the second never touches the fp32 residual twice. A block
or pair update called on its own expects masked s and z, as the trunk hands it.

A mask of all ones (no padded token, which is every design whose length is a multiple of 32) is
passed as None and every multiply by it is skipped: x * 1 is x, bit for bit (`trunk_masks`).
"""

from __future__ import annotations

import atexit
import json
import logging
import math
import os

import ttnn

import torch

from .. import account_state
from .. import dit_pair_bias
from .. import ops
from .. import outer_residual
from .. import pair_recycle
from .. import rne_add
from . import attn_fused as _attn_fused
from . import rope_qkv_fused as _rope_qkv
from ..envflags import env_flag
from ..tenstorrent import (CORE_GRID_MAIN, Module, TriangleMultiplication, WeightScope, _pair_proj_minimal_matmul,
                           TraceScratch, _sdpa_program_config_for_lengths, bfp8_fidelity, device_generation,
                           download, dram_rise, fused_sdpa,
                           lever, lever_scope, mm_sigmoid, model_levers, refusals_learned, trace_region_size,
                           under_lever_scope, upload)

_log = logging.getLogger(__name__)

EPS = 1e-5
NEG_INF = -1e4

#: `trunk_masks` hands back None for the masks of a call with no padded token. Bit-identical: every
#: one of them multiplies by 1.0 or adds 0.0. `TT_BIO_RFD4_ELIDE_MASKS=0` builds them anyway.
ELIDE_FULL_MASKS = env_flag("TT_BIO_RFD4_ELIDE_MASKS", True)

#: Under a tape, `_taped_linear` cannot fuse `activation="sigmoid"` into the matmul epilogue;
#: fusing it into the following `ttnn.multiply(..., input_tensor_b_activations=[SIGMOID])` saves
#: a standalone sigmoid op in forward AND routes the backward through `gate_bw` (1 kernel vs 7 ops).
GATE_FUSE_TAPED = env_flag("TT_BIO_RFD4_GATE_FUSE_TAPED", True)
#: Arm `reblock_permute`, `reblock_permute_back`, and `reblock_permute_gated` during taped RFD4 trunk passes.
REBLOCK_TAPED = env_flag("TT_BIO_RFD4_REBLOCK_TAPED", True)
#: Use fused `dit_pair_bias.rms_pair_bias` with custom autograd VJP during taped RFD4 trunk passes.
BIAS_RMS_TAPED = env_flag("TT_BIO_RFD4_BIAS_RMS_TAPED", True)


def _mul_sigmoid(x, g_pre):
    u = getattr(ttnn, "UnaryOpType", None)
    if u is not None and hasattr(u, "SIGMOID"):
        return ttnn.multiply(x, g_pre, input_tensor_b_activations=[u.SIGMOID])
    g = ttnn.sigmoid(g_pre)
    out = ttnn.multiply(x, g)
    ttnn.deallocate(g)
    return out


def _mul_silu(x, g_pre):
    u = getattr(ttnn, "UnaryOpType", None)
    if u is not None and hasattr(u, "SILU"):
        return ttnn.multiply(x, g_pre, input_tensor_b_activations=[u.SILU])
    g = ttnn.silu(g_pre)
    out = ttnn.multiply(x, g)
    ttnn.deallocate(g)
    return out

def _rms(x, w, ckc):
    """RMSNorm, with or without the elementwise weight (`elementwise_affine=False` upstream)."""
    if w is None:
        return ttnn.rms_norm(x, epsilon=EPS, compute_kernel_config=ckc)
    return ttnn.rms_norm(x, weight=w, epsilon=EPS, compute_kernel_config=ckc)


def _as(x, dtype):
    """`x` in `dtype`: the same handle when it already is, else a typecast copy the caller frees."""
    return x if x.dtype == dtype else ttnn.typecast(x, dtype)


def _mul_mask(x, mask):
    """x * mask as a new tensor, or `x` itself when the mask is None (all ones)."""
    return x if mask is None else ttnn.multiply(x, mask)


def _residual(x, update, res_dtype, mask=None, low=None):
    """x + update * mask in the residual stream's dtype, freeing the update. `mask` is in the
    update's dtype, so the masking runs at the sublayer's width; None when the sublayer masked its
    own output already. With `low` (the sublayers' dtype) it returns `(out, _as(out, low))`, the
    residual and the copy the next sublayer reads; for a float32 stream and a bfloat16 update that
    is one kernel writing both (`rne_add.residual_dual`, bit-identical to add then cast)."""
    if mask is not None:
        if x.dtype == res_dtype:
            from . import trunk_bias_fused as _tbf
            fused = _tbf.masked_residual_dual(x, update, mask, low=low)
            if fused is not None:
                ttnn.deallocate(update)
                return fused if low is not None else fused[0]
        masked = ttnn.multiply(update, mask)
        ttnn.deallocate(update)
        update = masked
    if low is not None:
        both = rne_add.residual_dual(x, update) if low == ttnn.bfloat16 else None
        if both is not None:
            ttnn.deallocate(update)
            return both
    if res_dtype == ttnn.bfloat16 and rne_add.eligible(x, update, None):
        # A bfloat16 stream: the sum rounded once to even, which ttnn.add does not do.
        out = rne_add.rne_add(x, update)
        ttnn.deallocate(update)
        return out if low is None else (out, out)
    u = _as(update, res_dtype)
    if u is not update:
        ttnn.deallocate(update)
    out = ttnn.add(x, u)
    ttnn.deallocate(u)
    return out if low is None else (out, _as(out, low))


def _masked_copy(x, mask, dtype, alias=False):
    """x * mask in `dtype`, a new tensor; `x` survives. With `alias`, `x` itself when there is nothing to do,
    for a caller that only reads the result and frees it only if it is not `x`."""
    if mask is None:
        if x.dtype == dtype:
            return x if alias else ttnn.clone(x)
        return ttnn.typecast(x, dtype)
    # Operand and mask in one dtype. A float32 trunk keeps a bfloat16 pair stream under `pair_bf16z`, and
    # ttnn.multiply of a bf16 [b, n, n, c] by an fp32 [b, n, n, 1] mask wrote wrong values into ~0.4 % of the
    # real entries, different ones each call (r4t net6, `perf/r4t_tape/mask_dtype.py`). Served calls match.
    xd, md = _as(x, dtype), _as(mask, dtype)
    out = ttnn.multiply(xd, md)
    for t, given in ((xd, x), (md, mask)):
        if t is not given:
            ttnn.deallocate(t)
    return out


def _with_fidelity(ckc, fidelity: str | None, *, fp32_acc: bool | None = None, approx: bool | None = None):
    """Clone `ckc` with a different `MathFidelity` ('hifi4'|'hifi2'|'lofi'), optionally toggling fp32 dest / approx."""
    if fidelity in (None, "", "hifi4") and fp32_acc is None and approx is None:
        return ckc
    fid = str(fidelity or "hifi4").lower()
    if fid == "hifi4":
        mf = ttnn.MathFidelity.HiFi4
    elif fid == "hifi2":
        mf = ttnn.MathFidelity.HiFi2
    elif fid == "lofi":
        mf = ttnn.MathFidelity.LoFi
    else:
        raise ValueError(f"unknown matmul fidelity {fidelity!r}")
    return type(ckc)(
        math_fidelity=mf,
        math_approx_mode=ckc.math_approx_mode if approx is None else bool(approx),
        fp32_dest_acc_en=ckc.fp32_dest_acc_en if fp32_acc is None else bool(fp32_acc),
        packer_l1_acc=ckc.packer_l1_acc,
    )


#: `[served, declined]` counters for `tok_mm2d` (2D multicast `fuse_batch=True` on token linears).
TOK_MM2D_STATS = [0, 0]
_TOK_MM2D_PC_CACHE: dict = {}


def _tok_mm2d_subblock(h_tiles: int, w_tiles: int, cap: int = 4) -> tuple[int, int]:
    # ttnn's 2D multicast matmul rejects out_subblock_h > 1 unless out_subblock_w == out_block_w.
    return max(
        ((sh, sw) for sh in range(1, min(h_tiles, cap) + 1)
         for sw in range(1, min(w_tiles, cap) + 1)
         if h_tiles % sh == 0 and w_tiles % sw == 0 and sh * sw <= cap
         and (sh == 1 or sw == w_tiles)),
        key=lambda hw: (hw[0] * hw[1], hw[1]),
    )


def _tok_mm2d_plan(
    mt: int, kt: int, nt: int, max_gx: int, max_gy: int, *,
    in0_tb: int = 2048, in1_tb: int = 2048, out_tb: int = 2048,
    fp32_acc: bool = True, has_bias: bool = False, budget: int = 850_000,
) -> tuple[int, int, int, int, int, int, int, int, int] | None:
    """Analytic 2D multicast (`fuse_batch=True`) plan `(gx, gy, pm, pn, kb, sh, sw, oh, ow)`."""
    if mt < 8 or nt < 8 or kt < 1 or max_gx < 1 or max_gy < 1:
        return None
    gx = min(max_gx, nt)
    gy = min(range(1, min(max_gy, mt) + 1), key=lambda g: (math.ceil(mt / g), g))
    pm = math.ceil(mt / gy)
    pn = math.ceil(nt / gx)
    cap = 4 if fp32_acc else 8

    def _fit_kb(oh: int, ow: int):
        sh, sw = _tok_mm2d_subblock(oh, ow, cap)
        for kb in (32, 24, 16, 12, 8, 6, 4, 2, 1):
            if kt % kb != 0:
                continue
            inter_tb = (4096 if fp32_acc else out_tb) if kt > kb else 0
            bias_b = ow * out_tb if has_bias else 0
            l1 = 2 * oh * kb * in0_tb + 2 * ow * kb * in1_tb + oh * ow * (out_tb + inter_tb) + bias_b
            if l1 <= budget:
                return (gx, gy, pm, pn, kb, sh, sw, oh, ow)
        return None

    oh_cands = [pm]
    if pm > 16:
        for d in range(2, pm // 2 + 1):
            if pm % d == 0 and pm // d >= 4:
                oh_cands.append(pm // d)
    ow_cands = [pn]
    if not has_bias and pn >= 8:
        for d in (2, 3, 4):
            if pn % d == 0 and pn // d >= 4:
                ow_cands.append(pn // d)
    best = None
    for oh in oh_cands:
        for ow in ow_cands:
            cand = _fit_kb(oh, ow)
            if cand is not None and (best is None or (cand[7] == pm, cand[4], cand[7] * cand[8], cand[5] * cand[6]) > (best[7] == pm, best[4], best[7] * best[8], best[5] * best[6])):
                best = cand
    return best


def _tok_mm2d_linear(mod, x, w, bias=None, dtype=None, **kw):
    """Run an untaped token-track linear with explicit 2D multicast (`fuse_batch=True`), or return None."""
    if not lever("tok_mm2d") or ops.taping():
        return None
    if kw.get("memory_config") is not None:
        TOK_MM2D_STATS[1] += 1
        return None
    if (x.layout != ttnn.TILE_LAYOUT or w.layout != ttnn.TILE_LAYOUT
            or x.is_sharded() or w.is_sharded() or len(w.shape) != 2):
        TOK_MM2D_STATS[1] += 1
        return None
    dt = ttnn.bfloat16 if dtype is None else dtype
    allowed = (ttnn.bfloat16, ttnn.bfloat8_b)
    if x.dtype not in allowed or w.dtype not in allowed or dt not in allowed:
        TOK_MM2D_STATS[1] += 1
        return None
    x_ps = [int(d) for d in x.padded_shape]
    w_ps = [int(d) for d in w.padded_shape]
    if [int(d) for d in x.shape] != x_ps or [int(d) for d in w.shape] != w_ps:
        TOK_MM2D_STATS[1] += 1
        return None
    m = math.prod(x_ps[:-1])
    k = x_ps[-1]
    n = w_ps[-1]
    if m % 32 or k % 32 or n % 32:
        TOK_MM2D_STATS[1] += 1
        return None
    ckc = kw.get("compute_kernel_config", mod.compute_kernel_config)
    act = kw.get("activation")
    if act is None:
        fused_act = None
        act_key = None
    elif act == "sigmoid":
        sig = mm_sigmoid(ckc)
        fused_act = sig if isinstance(sig, ttnn.UnaryWithParam) else ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID)
        act_key = ("sig", isinstance(sig, ttnn.UnaryWithParam))
    elif isinstance(act, ttnn.UnaryWithParam):
        fused_act = act
        act_key = ("uwp", repr(act))
    elif act == "silu":
        fused_act = ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)
        act_key = "silu"
    elif act == "relu":
        fused_act = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)
        act_key = "relu"
    else:
        TOK_MM2D_STATS[1] += 1
        return None

    dev = x.device()
    g = dev.compute_with_storage_grid_size()
    max_gx, max_gy = int(g.x), int(g.y)
    in0_tb = 1088 if x.dtype == ttnn.bfloat8_b else 2048
    in1_tb = 1088 if w.dtype == ttnn.bfloat8_b else 2048
    out_tb = 1088 if dt == ttnn.bfloat8_b else 2048
    fp32_acc = bool(getattr(ckc, "fp32_dest_acc_en", True))
    budget = 850_000 if max_gx <= 8 else 1_150_000
    key = (m // 32, k // 32, n // 32, max_gx, max_gy, in0_tb, in1_tb, out_tb,
           fp32_acc, bias is not None, act_key, budget)
    pc = _TOK_MM2D_PC_CACHE.get(key)
    if pc is None:
        plan = _tok_mm2d_plan(
            m // 32, k // 32, n // 32, max_gx, max_gy,
            in0_tb=in0_tb, in1_tb=in1_tb, out_tb=out_tb,
            fp32_acc=fp32_acc, has_bias=(bias is not None), budget=budget,
        )
        if plan is None:
            _TOK_MM2D_PC_CACHE[key] = False
            TOK_MM2D_STATS[1] += 1
            return None
        gx, gy, pm, pn, kb, sh, sw, oh, ow = plan
        pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
            in0_block_w=kb,
            out_subblock_h=sh,
            out_subblock_w=sw,
            out_block_h=oh,
            out_block_w=ow,
            per_core_M=pm,
            per_core_N=pn,
            transpose_mcast=False,
            fused_activation=fused_act,
            fuse_batch=True,
        )
        _TOK_MM2D_PC_CACHE[key] = pc
    elif pc is False:
        TOK_MM2D_STATS[1] += 1
        return None

    TOK_MM2D_STATS[0] += 1
    return ttnn.linear(x, w, bias=bias, dtype=dt, program_config=pc, compute_kernel_config=ckc)


#: `[served, declined]` counters for `tok_min_mm` (WH per-shape minimal_matmul on token linears).
TOK_MIN_MM_STATS = [0, 0]
_TOK_MIN_MM_CFG_CACHE: dict = {}

#: Token-linear shape census, for asking a real design run which shapes it actually matmuls and which
#: config table served them. `TT_BIO_TOKMM_DIAG=<path>` turns it on and dumps `{"<mt>x<kt>x<nt> <tag>":
#: count, "trunk_calls": n}` at exit. Off by default: one env read at import, one dict bump per linear.
TOK_LIN_DIAG_PATH = os.environ.get("TT_BIO_TOKMM_DIAG") or None
TOK_LIN_DIAG: dict = {"trunk_calls": 0}


def _diag_bump(mt, kt, nt, tag):
    k = f"{mt}x{kt}x{nt} {tag}"
    TOK_LIN_DIAG[k] = TOK_LIN_DIAG.get(k, 0) + 1


def _diag_shape(x, w, tag):
    try:
        xs = [int(d) for d in x.padded_shape]
        ws = [int(d) for d in w.padded_shape]
        _diag_bump(math.prod(xs[:-1]) // 32, xs[-1] // 32, ws[-1] // 32, tag)
    except Exception:
        _diag_bump("?", "?", "?", tag)


if TOK_LIN_DIAG_PATH:
    atexit.register(
        lambda: open(TOK_LIN_DIAG_PATH, "w").write(json.dumps(TOK_LIN_DIAG, indent=2, sort_keys=True) + "\n")
    )

# Measured fastest WH (8x9, 72 cores) minimal_matmul blocks from c9_micro (336 b4 + 128 b8):
# (kt, nt) -> (M_block, K_block, N_block, subblock_h, subblock_w, allow_f16_acc)
_TOK_MIN_MM_WH = {
    (24, 24): (8, 4, 4, 2, 2, False),   # attn_768 (o_proj / g_proj / s_proj): f32 acc fastest (1.20x)
    (24, 72): (4, 4, 6, 2, 2, True),    # qkv_2304 (tok_qkv_packed)
    (24, 96): (4, 4, 6, 2, 2, True),    # qkvg_3072: 1.065x (1.35x vs split qkv + g)
    (24, 128): (4, 4, 8, 2, 2, True),   # trans_up (768 -> 4096): 1.114x
    (24, 192): (4, 4, 8, 2, 2, True),   # trans_up (768 -> 6144, RFD4 exp=4)
    (64, 24): (8, 4, 4, 2, 2, True),    # trans_dn (2048 -> 768): 1.126x
    (96, 24): (8, 4, 4, 2, 2, True),    # trans_dn (3072 -> 768, RFD4 exp=4)
    (8, 24): (4, 4, 4, 2, 2, True),     # scale (256 -> 768) fallback when tok_cond_bcast off
    (8, 48): (4, 4, 6, 2, 2, True),     # adaln_pk (256 -> 1536) fallback when tok_cond_bcast off
}

# Measured fastest BH (11x10 / 10x10) minimal_matmul blocks from Run 9 micro (mt=256 = 128 b64 / 256 b32).
# (kt, nt) -> (M_block, K_block, N_block, subblock_h, subblock_w, allow_f16_acc)
_TOK_MIN_MM_BH = {
    (24, 12): (8, 12, 2, 4, 2, True),   # PairUpdate pi/pj (768 -> 384): 81-83 us vs 312 us ops.linear
    (24, 24): (8, 12, 4, 2, 4, True),   # attn_768 (o_proj / g_proj / s_proj): 103 us vs 112 us WH cfg
    (24, 72): (8, 8, 6, 2, 4, True),    # qkv_2304
    (24, 96): (8, 8, 8, 2, 4, True),    # qkvg_3072: 295 us vs 339 us WH cfg
    (24, 128): (8, 8, 8, 2, 4, True),   # trans_up (768 -> 4096)
    (24, 192): (8, 8, 8, 2, 4, True),   # trans_up (768 -> 6144): 558-578 us vs 660 us WH cfg
    (64, 24): (4, 16, 4, 2, 4, True),   # trans_dn (2048 -> 768)
    (96, 24): (4, 16, 4, 2, 4, True),   # trans_dn (3072 -> 768): 247 us vs 274 us WH cfg
    (8, 24): (4, 4, 4, 2, 2, True),     # scale (256 -> 768) fallback
    (8, 48): (4, 4, 6, 2, 2, True),     # adaln_pk (256 -> 1536) fallback
}
# Grade 2 failed `Rg` at 128 with the BH table on, so the question became what survives when every
# shape keeps the accumulation precision today's default already uses. That is not the BH table with
# one field flipped: DEST holds half as many tiles under fp32 accumulation, so the f16 blocks are
# not even legal there, and Run 9's micro measured the fp32 candidates separately. Only two shapes
# are faster than the default under fp32 accumulation, and the rest fall back to the WH table:
#   (24, 12)  108.3 us vs 312 us `ops.linear` -- WH never routed this shape through minimal_matmul
#   (24, 96)  320.2 us vs 339.2 us WH blocks
#   (96, 24)  382.1 us vs 273.6 us WH blocks -> WH wins, no entry
#   (24, 24)  the WH blocks ARE the fastest fp32 config (112.3 us) -> no entry
#   (24, 192) every fp32 candidate failed to build at nb=16 -> no entry, WH keeps it
# Worth about `-9.6 ms/step` at 128 (`~1.1 %`), all of it from `(24, 12)`.
_TOK_MIN_MM_BH_KEEPACC = {
    (24, 12): (8, 12, 1, 4, 1, False),   # PairUpdate pi/pj (768 -> 384): 108.3 us vs 312 us
    (24, 96): (8, 12, 8, 2, 2, False),   # qkvg_3072: 320.2 us vs 339.2 us
}
# `tok_mm_wide`: exact-shape (mt, kt, nt) blocks, consulted before `_TOK_MIN_MM_WH`. A minimal_matmul block reads
# its full-K in0 rows and in1 columns from DRAM, so fewer, larger blocks move less data even at a lower core fill:
# fc_xg's (4, 4, 8) moves 93 MB a call and (11, 4, 12) 55 MB. K_block is unchanged, so every output tile sums K
# in the same order and the result is bit-identical. Standalone at 336 b4 on one WH chip, AICLK 1000 MHz
# (state/rfn/WH-TOKMM.md): fc_xg 382.5 -> 307.1 us, qkvg 229.0 -> 169.4 us. trans_dn and out keep their blocks.
# Standalone at 336 b1 on one WH chip, AICLK 1000 MHz (s1_tok_bfp8_352_b1 / s1_tok_bf16_352_b1, max_abs=0.0):
# qkvg bfp8 128.9 -> 112.6 us (-12.6%), trans_dn bfp8 116.4 -> 114.8 us, attn_768 bf16 84.5 -> 76.3 us (bfp8 76.0 -> 75.1 us).
_TOK_MIN_MM_WH_EXACT = {
    (44, 24, 192): (11, 4, 12, 1, 4, True),   # fc_xg 1408 x 768 x 6144 (336 b4)
    (44, 24, 96): (11, 4, 12, 1, 4, True),    # qkvg 1408 x 768 x 3072 (336 b4)
    (11, 24, 96): (11, 4, 6, 1, 3, True),     # qkvg 352 x 768 x 3072 (336 b1)
    (11, 96, 24): (11, 4, 3, 1, 3, True),     # trans_dn 352 x 3072 x 768 (336 b1)
    (11, 24, 24): (11, 4, 4, 1, 4, False),    # attn_768 352 x 768 x 768 (336 b1)
}

#: What `TT_BIO_TOK_MIN_MM_BH_KEEPACC` actually dispatches on: WH blocks plus the measured
#: fp32-accumulation overrides above.
_TOK_MIN_MM_BH_KEEPACC_TBL = {**_TOK_MIN_MM_WH, **_TOK_MIN_MM_BH_KEEPACC}

#: Take a Blackhole-specific block table at all. Off by default (D-rfn-263): both p150a (qb1)
#: and p300c (qb2) report grid (11, 10), and keepacc lost to the Wormhole block table at
#: 256 b32 l16 on both (-0.46% on qb2, -0.70% clock-scaled / -1.07% dps on qb1) and tied/lost
#: at 128 b64 (-1.12% on qb2, -0.02% design_s on qb1). Set `TT_BIO_TOK_MIN_MM_BH=1` to opt in
#: for measurement.
_TOK_MIN_MM_USE_BH = env_flag("TT_BIO_TOK_MIN_MM_BH", False)
#: Which Blackhole table: the measured fp32-accumulation overrides (default) or the f16-accumulation
#: one, which is a graded NO (Grade 2, `Rg` KS p=0.0038 at 128) and stays for measurement only.
#: keepacc is worth +1.90 % at 128 b128 l64 (Run 12, one-cell ABBA) and passed Grade 4 against the
#: shippable arm (n=64, 5 metrics, `Rg` d=0.156 p=0.413, inside the arm's own seed-split envelope).
_TOK_MIN_MM_BH_KEEPACC_ON = env_flag("TT_BIO_TOK_MIN_MM_BH_KEEPACC", True)


def _dest_subblock(h_tiles: int, w_tiles: int, cap: int) -> tuple[int, int]:
    """Largest sub-block that divides `(h_tiles, w_tiles)` and fits `cap` tiles of DEST.

    DEST holds half as many tiles when the destination accumulates in fp32, so a block pair
    measured under f16 accumulation is illegal the moment the same shape keeps fp32
    (`TT_FATAL: subblock_h * subblock_w must be <= max_dest_volume`). Ties go to the taller
    sub-block, which is what the 1D multicast planner below already picks.
    """
    best = (1, 1)
    for sh in range(min(h_tiles, cap), 0, -1):
        if h_tiles % sh:
            continue
        for sw in range(min(w_tiles, cap // sh), 0, -1):
            if w_tiles % sw == 0 and sh * sw > best[0] * best[1]:
                best = (sh, sw)
    return best

def _tok_min_mm_plan(x, w, ckc, *, use_f16: bool = False):
    """`((M, K, N, subblock_h, subblock_w), (gx, gy), ckc)` for a token-track matmul `x @ w` from the
    measured block table of this grid, or None for a shape or layout the table does not cover.

    `_tok_min_mm_linear` and the fused gated-residual projection (`_tok_out_mm_gres`) both read it,
    so a table entry, the Blackhole switch and the DEST repair reach every token matmul at once."""
    if (x.layout != ttnn.TILE_LAYOUT or w.layout != ttnn.TILE_LAYOUT
            or x.is_sharded() or w.is_sharded() or len(w.shape) != 2):
        return None
    if x.dtype != ttnn.bfloat16 or w.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b):
        return None
    x_ps = [int(d) for d in x.padded_shape]
    w_ps = [int(d) for d in w.padded_shape]
    if [int(d) for d in x.shape] != x_ps or [int(d) for d in w.shape] != w_ps:
        return None
    m = math.prod(x_ps[:-1])
    k = x_ps[-1]
    n = w_ps[-1]
    if m % 32 or k % 32 or n % 32:
        return None
    mt, kt, nt = m // 32, k // 32, n // 32
    if mt < 8:
        return None
    g = x.device().compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    if gx * gy > 80:
        if _TOK_MIN_MM_USE_BH:
            # keepacc overrides only the shapes it measured faster; the rest keep the WH blocks.
            tbl = _TOK_MIN_MM_BH_KEEPACC_TBL if _TOK_MIN_MM_BH_KEEPACC_ON else _TOK_MIN_MM_BH
        else:
            tbl = _TOK_MIN_MM_WH
        exact = None
        spec = tbl.get((kt, nt))
    else:
        exact = _TOK_MIN_MM_WH_EXACT.get((mt, kt, nt)) if lever("tok_mm_wide") else None
        spec = exact or _TOK_MIN_MM_WH.get((kt, nt))
    if TOK_LIN_DIAG_PATH:
        _diag_bump(mt, kt, nt, "exact" if exact else ("table" if spec else "no_spec"))
    if spec is None:
        return None
    mb, kb, nb, sh, sw, allow_f16 = spec
    if mt < mb:
        mb = 4 if mt >= 4 else 2
    if use_f16 and allow_f16 and getattr(ckc, "fp32_dest_acc_en", True):
        ckc = type(ckc)(
            math_fidelity=ckc.math_fidelity,
            math_approx_mode=ckc.math_approx_mode,
            fp32_dest_acc_en=False,
            packer_l1_acc=ckc.packer_l1_acc,
        )
    # The block table is measured per shape, but a sub-block is only legal if it tiles the block
    # and fits DEST, and DEST capacity is a property of the accumulation precision this call ends
    # up with. So the one repair runs here, after that precision is decided and after `mb` has
    # taken the short-`M` fallback above.
    cap = 4 if getattr(ckc, "fp32_dest_acc_en", True) else 8
    if sh * sw > cap or mb % sh or nb % sw:
        sh, sw = _dest_subblock(mb, nb, cap)
    return (mb, kb, nb, sh, sw), (gx, gy), ckc


def _tok_min_mm_linear(mod, x, w, bias=None, dtype=None, **kw):
    """Run an untaped token-track linear on `minimal_matmul` for measured shapes, or return None."""
    use_f16 = lever("tok_min_mm_f16")
    if not (use_f16 or lever("tok_min_mm")) or ops.taping():
        return None
    if kw.get("activation") is not None or kw.get("memory_config") is not None:
        return None
    dt = ttnn.bfloat16 if dtype is None else dtype
    if dt != ttnn.bfloat16:
        return None
    if bias is not None and (bias.layout != ttnn.TILE_LAYOUT or bias.is_sharded()
                             or bias.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b)):
        return None
    plan = _tok_min_mm_plan(x, w, kw.get("compute_kernel_config", mod.compute_kernel_config), use_f16=use_f16)
    if plan is None:
        TOK_MIN_MM_STATS[1] += 1
        return None
    (mb, kb, nb, sh, sw), (gx, gy), ckc = plan
    key = (mb, kb, nb, sh, sw, gx, gy)
    cfg = _TOK_MIN_MM_CFG_CACHE.get(key)
    if cfg is None:
        cfg = _TOK_MIN_MM_CFG_CACHE[key] = ttnn.MinimalMatmulConfig(
            M_block_size=mb, K_block_size=kb, N_block_size=nb,
            subblock_h=sh, subblock_w=sw,
            compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
        )
    own_b = bias is not None and len(bias.shape) < 2
    b2d = ttnn.reshape(bias, (1, int(bias.shape[-1]))) if own_b else bias
    try:
        out = ttnn.experimental.minimal_matmul(
            x, w, bias_tensor=b2d, dtype=dt, compute_kernel_config=ckc, config=cfg,
        )
    finally:
        if own_b:
            ttnn.deallocate(b2d)
    TOK_MIN_MM_STATS[0] += 1
    return out


def _tok_out_mm_gres(x, w, bias, ckc, residual, res_dtype, low_dtype, packed_g):
    """`residual + gate * (x @ w + bias)` as ONE program (`mm_gres`), the gate read per design from the
    pass's packed adaLN-zero gates: the output projection and `gate_res_packed` of an untaped token block
    without the [b, n, c] round trip between them. Same tuple contract as `gate_res_packed`. None when
    the lever is off or the shape, dtypes or gate layout are outside what the epilogue takes."""
    if (not lever("tok_out_mm_gres") or ops.taping() or packed_g is None or residual is None
            or (res_dtype is not None and residual.dtype != res_dtype) or residual.layout != ttnn.TILE_LAYOUT
            or len(x.shape) < 2):
        return None
    dual = residual.dtype == ttnn.float32 and low_dtype == ttnn.bfloat16
    if not dual and low_dtype is not None and low_dtype != residual.dtype:
        return None
    plan = None
    g_sz = x.device().compute_with_storage_grid_size()
    gx, gy = int(g_sz.x), int(g_sz.y)
    mmgr_opt = lever("tok_mmgres_bh_opt") and gx * gy > 80 and not dual and residual.dtype == ttnn.bfloat16
    x_b8 = x.dtype == ttnn.bfloat8_b
    if (mmgr_opt or (x_b8 and lever("tok_mmgate_lofi_b8") and gx * gy > 80 and not dual and residual.dtype == ttnn.bfloat16)):
        if (x.layout == ttnn.TILE_LAYOUT and w.layout == ttnn.TILE_LAYOUT
                and not x.is_sharded() and not w.is_sharded() and len(w.shape) == 2
                and x.dtype in (ttnn.bfloat16, ttnn.bfloat8_b)
                and w.dtype in (ttnn.bfloat16, ttnn.bfloat8_b)):
            x_ps = [int(d) for d in x.padded_shape]
            w_ps = [int(d) for d in w.padded_shape]
            if [int(d) for d in x.shape] == x_ps and [int(d) for d in w.shape] == w_ps:
                mt, kt, nt = math.prod(x_ps[:-1]) // 32, x_ps[-1] // 32, w_ps[-1] // 32
                if mmgr_opt:
                    keepacc = env_flag("TT_BIO_TOK_MMGRES_KEEPACC", False)
                    if (kt, nt) == (96, 24):
                        if mt >= 512:
                            cfg = (12, 16, 3, 4, 1) if keepacc else ((12, 32, 3, 2, 3) if x_b8 else (12, 16, 3, 2, 3))
                        elif mt >= 256:
                            cfg = (12, 16, 3, 4, 1) if keepacc else ((8, 24, 3, 2, 3) if x_b8 else (12, 16, 3, 2, 3))
                        else:
                            cfg = None
                        if cfg is not None:
                            ckc = type(ckc)(
                                math_fidelity=ttnn.MathFidelity.HiFi2 if keepacc else ttnn.MathFidelity.LoFi,
                                math_approx_mode=ckc.math_approx_mode,
                                fp32_dest_acc_en=keepacc,
                                packer_l1_acc=ckc.packer_l1_acc,
                            )
                            plan = (cfg, (gx, gy), ckc)
                    elif (kt, nt) == (24, 24):
                        if mt >= 512:
                            cfg = (16, 12, 3, 2, 3) if x_b8 else (16, 8, 3, 4, 1)
                            fid = ttnn.MathFidelity.LoFi
                            f32d = False if x_b8 else True
                        elif mt >= 256:
                            cfg = (8, 4, 4, 2, 2) if x_b8 else (8, 4, 4, 2, 4)
                            fid = ttnn.MathFidelity.HiFi2 if x_b8 else ttnn.MathFidelity.LoFi
                            f32d = True if x_b8 else False
                        else:
                            cfg = None
                        if cfg is not None:
                            ckc = type(ckc)(
                                math_fidelity=fid,
                                math_approx_mode=ckc.math_approx_mode,
                                fp32_dest_acc_en=f32d,
                                packer_l1_acc=ckc.packer_l1_acc,
                            )
                            plan = (cfg, (gx, gy), ckc)
                elif x_b8 and mt >= 8:
                    # Accept bfloat8_b input from tok_mmgate_lofi_b8 using WH block table fallback.
                    spec = _TOK_MIN_MM_WH.get((kt, nt))
                    if spec is not None:
                        mb, kb, nb, sh, sw, _ = spec
                        if mt < mb:
                            mb = 4 if mt >= 4 else 2
                        cap = 4 if getattr(ckc, "fp32_dest_acc_en", True) else 8
                        if sh * sw > cap or mb % sh or nb % sw:
                            sh, sw = _dest_subblock(mb, nb, cap)
                        plan = ((mb, kb, nb, sh, sw), (gx, gy), ckc)
    if plan is None:
        plan = _tok_min_mm_plan(x, w, ckc)
    if plan is None:
        return None
    cfg, grid, ckc = plan
    all_g, row_base, row_stride, col_off = packed_g
    from .. import mm_gres as _MGR
    out = _MGR.matmul_gate_add(
        x, w, bias, None, residual, cfg, grid, ckc, out_dtype=residual.dtype, transpose=True,
        low_dtype=ttnn.bfloat16 if dual else None,
        bcast_packed=(all_g, row_base, row_stride, col_off, int(x.padded_shape[-2]) // 32),
    )
    if out is None or dual:
        return out
    return (out, out) if low_dtype is not None else out


class _TokLinMixin:
    """Routes untaped token-track linears through `tok_min_mm` / `tok_mm2d` when enabled."""

    def _lin(self, x, w, bias=None, dtype=None, **kw):
        out = _tok_min_mm_linear(self, x, w, bias=bias, dtype=dtype, **kw)
        route = "min_mm"
        if out is None:
            out = _tok_mm2d_linear(self, x, w, bias=bias, dtype=dtype, **kw)
            route = "mm2d"
        if out is None:
            out = super()._lin(x, w, bias=bias, dtype=dtype, **kw)
            route = "linear"
        if TOK_LIN_DIAG_PATH:
            _diag_shape(x, w, route)
        return out


class _SeqLinMixin(_TokLinMixin):
    """Routes eligible 3D token-sequence linears through BH 12x10 `seq_mm` (fwd/dX/dW+db)."""

    def _lin(self, x, w, bias=None, dtype=None, **kw):
        from . import trunk_bias_fused as _tbf
        if _tbf.SEQ_MM_FUSED:
            out = _tbf.seq_linear(
                x,
                w,
                bias=bias,
                dtype=dtype,
                activation=kw.get("activation"),
                memory_config=kw.get("memory_config"),
                compute_kernel_config=kw.get("compute_kernel_config", self.compute_kernel_config),
            )
            if out is not None:
                return out
        return super()._lin(x, w, bias=bias, dtype=dtype, **kw)


class AdaptiveNorm(_TokLinMixin, Module):
    """`AdaptiveLayerNorm`: norm(x) * sigmoid(W_g norm_c(c) + b_g) + W_b norm_c(c), then mask.

    `self.norm` has no elementwise weight; `norm_cond` does, and it is folded into both
    projections: W (w * rms0(c)) = (W diag(w)) rms0(c), where rms0 is the RMSNorm without a weight.
    So every adaptive norm of a pass reads the same rms0(cond), which the trunk computes once
    (`cn`) instead of 28 times (two per block).
    """

    def __init__(self, state_dict, ckc, dtype=None, *, mm_ckc=None):
        super().__init__(state_dict, ckc)
        self.dtype = dtype or ttnn.bfloat16
        self.mm_ckc = mm_ckc or ckc
        w8 = lever("tok_adaln_w8")
        wd = ttnn.bfloat8_b if w8 else self.dtype
        if w8:
            self.mm_ckc = _with_fidelity(self.mm_ckc, "hifi2")
        w = self.weights["norm_cond.weight"].to(torch.float32)
        self.gamma_b = self.torch_to_tt("to_gamma.0.bias", transform=lambda x: x, dtype=self.dtype)
        from . import trunk_bias_fused as _tbf
        c_out = int(self.weights["to_gamma.0.weight"].shape[0])
        self._rms_adaln_packed = bool(
            lever("tok_rms_adaln_packed") and not ops.taping()
            and self.dtype == ttnn.bfloat16 and c_out % 32 == 0 and c_out <= 1024
        )
        if self._rms_adaln_packed:
            self.gb_w = self.torch_to_tt(
                "to_gamma.0.weight",
                transform=lambda m: torch.cat(
                    [(m.float() * w).t(), (self.weights["to_beta.weight"].float() * w).t()],
                    dim=1,
                ),
                dtype=wd,
            )
            self.gb_b = self.torch_to_tt(
                "to_gamma.0.bias",
                transform=lambda b: torch.cat([b.float(), torch.zeros_like(b.float())], dim=0),
                dtype=self.dtype,
            )
            self.gamma_w = None
            self.beta_w = None
        elif ((_tbf.ADALN_PACKED_FUSED or lever("tok_adaln_packed"))
                and self.dtype == ttnn.bfloat16 and c_out % 32 == 0 and c_out <= 1536):
            self.gb_w = self.torch_to_tt(
                "to_gamma.0.weight",
                transform=lambda m: torch.cat(
                    [(m.float() * w).t(), (self.weights["to_beta.weight"].float() * w).t()],
                    dim=1,
                ),
                dtype=wd,
            )
            self.gb_b = None
            self.gamma_w = None
            self.beta_w = None
        else:
            self.gb_w = None
            self.gb_b = None
            self.gamma_w = self.torch_to_tt("to_gamma.0.weight", transform=lambda m: (m.float() * w).t(),
                                            dtype=wd)
            self.beta_w = self.torch_to_tt("to_beta.weight", transform=lambda m: (m.float() * w).t(), dtype=wd)

    def will_post_rms(self, x, mask, packed_gb) -> bool:
        """True when a call with these arguments runs the fused adaln program, the only path that can
        apply the second RMSNorm (`post_rms`). The attention folds `node_norm.weight` into `qkvg_w` and
        skips its own norm on exactly this predicate, so a declined shape keeps the norm."""
        if packed_gb is None or mask is not None or ops.taping():
            return False
        from .. import rms_adaln as _RA
        all_ad_g, all_ad_b, _, _, col_off = packed_gb
        return _RA.eligible_fwd_bcast_sep(x, all_ad_g, all_ad_b, col_off=col_off)

    def __call__(self, x, cond, mask, cn=None, *, packed_gb=None, post_rms: bool = False):
        """`cn` is rms0(cond) when the caller already has it. `post_rms` (only where `will_post_rms`)
        returns `rms_norm(adaln(x))`, unweighted, from the same program."""
        if packed_gb is not None:
            from .. import rms_adaln as _RA
            all_ad_g, all_ad_b, row_base, row_stride, col_off = packed_gb
            out_dt = None
            if (lever("tok_adaln_b8") and mask is None and not ops.taping()
                    and ((post_rms and lever("tok_qkvg_bh_opt")) or (not post_rms and lever("tok_mmgate_lofi_b8")))):
                _gs = x.device().compute_with_storage_grid_size()
                if int(_gs.x) * int(_gs.y) > 80:
                    out_dt = ttnn.bfloat8_b
            out = _RA.rms_adaln_bcast_sep(
                x, all_ad_g, all_ad_b, EPS, row_base=row_base, row_stride=row_stride, col_off=col_off,
                pre_sigmoid=True, post_rms=post_rms, out_dtype=out_dt,
            )
            if out is not None:
                return _mul_mask(out, mask)
        if post_rms:
            raise RuntimeError("rms_adaln_bcast_sep declined a post_rms call will_post_rms accepted")
        ckc = self.compute_kernel_config
        own = cn is None
        if own:
            cn = _rms(cond, None, ckc)
        if self._rms_adaln_packed:
            from .. import rms_adaln as _RA
            gb = self._lin(cn, self.gb_w, bias=self.gb_b, dtype=self.dtype,
                           compute_kernel_config=self.mm_ckc)
            if own:
                ttnn.deallocate(cn)
            out = _RA.rms_adaln_packed(x, gb, EPS)
            if out is not None:
                ttnn.deallocate(gb)
                return _mul_mask(out, mask)
            sx = [int(d) for d in gb.shape]
            c = sx[-1] // 2
            beg0, end0 = [0] * len(sx), list(sx); end0[-1] = c
            beg1, end1 = [0] * len(sx), list(sx); beg1[-1] = c
            g_pre = ttnn.slice(gb, beg0, end0)
            beta = ttnn.slice(gb, beg1, end1)
            ttnn.deallocate(gb)
            xn = _rms(x, None, ckc)
            gamma = ttnn.sigmoid(g_pre)
            ttnn.deallocate(g_pre)
            prod = ttnn.multiply(xn, gamma)
            ttnn.deallocate(xn)
            ttnn.deallocate(gamma)
            out = ttnn.add(prod, beta)
            ttnn.deallocate(prod)
            ttnn.deallocate(beta)
            return _mul_mask(out, mask)
        if self.gb_w is not None:
            from . import trunk_bias_fused as _tbf
            gb = self._lin(cn, self.gb_w, dtype=self.dtype, compute_kernel_config=self.mm_ckc)
            if own:
                ttnn.deallocate(cn)
            fused = _tbf.rms_adaln_packed(x, gb, self.gamma_b, mask, EPS, force=True)
            if fused is not None:
                ttnn.deallocate(gb)
                return fused
            # Fallback if shape/layout is ineligible
            sx = [int(d) for d in gb.shape]
            c = sx[-1] // 2
            beg0, end0 = [0] * len(sx), list(sx)
            end0[-1] = c
            beg1, end1 = [0] * len(sx), list(sx)
            beg1[-1] = c
            g0 = ttnn.slice(gb, beg0, end0)
            beta = ttnn.slice(gb, beg1, end1)
            ttnn.deallocate(gb)
            g_pre = ttnn.add(g0, self.gamma_b)
            ttnn.deallocate(g0)
            xn = _rms(x, None, ckc)
            if GATE_FUSE_TAPED and ops.taping():
                prod = _mul_sigmoid(xn, g_pre)
                ttnn.deallocate(g_pre)
            else:
                gamma = ttnn.sigmoid(g_pre)
                ttnn.deallocate(g_pre)
                prod = ttnn.multiply(xn, gamma)
                ttnn.deallocate(gamma)
            out = ttnn.add(prod, beta)
            ttnn.deallocate(xn)
            ttnn.deallocate(prod)
            ttnn.deallocate(beta)
            return _mul_mask(out, mask)
        if GATE_FUSE_TAPED and ops.taping():
            from .. import rms_adaln as _RA
            g_pre = self._lin(cn, self.gamma_w, bias=self.gamma_b, dtype=self.dtype,
                              compute_kernel_config=self.mm_ckc)
            beta = self._lin(cn, self.beta_w, dtype=self.dtype, compute_kernel_config=self.mm_ckc)
            if own:
                ttnn.deallocate(cn)
            out = None
            if _RA.RMS_ADALN_FUSED:
                import sys as _sys; _TT = _sys.modules["tt_bio.taped_ttnn"]
                prev_k = None
                if "rms_adaln" not in ops._KERNEL_ENTRIES and "rms_adaln" in _TT.KERNELS:
                    merged = dict(ops._KERNEL_ENTRIES)
                    merged["rms_adaln"] = _TT.KERNELS["rms_adaln"]
                    prev_k = ops.set_kernel_entries(merged)
                try:
                    out = _RA.rms_adaln(x, g_pre, beta, EPS)
                finally:
                    if prev_k is not None:
                        ops.set_kernel_entries(prev_k)
            if out is not None:
                ttnn.deallocate(g_pre)
                ttnn.deallocate(beta)
                return _mul_mask(out, mask)
            xn = _rms(x, None, ckc)
            prod = _mul_sigmoid(xn, g_pre)
            ttnn.deallocate(g_pre)
            out = ttnn.add(prod, beta)
            ttnn.deallocate(xn)
            ttnn.deallocate(prod)
            ttnn.deallocate(beta)
            return _mul_mask(out, mask)
        if lever("tok_rms_adaln") and not ops.taping():
            from .. import rms_adaln as _RA
            g_pre = self._lin(cn, self.gamma_w, bias=self.gamma_b, dtype=self.dtype,
                              compute_kernel_config=self.mm_ckc)
            beta = self._lin(cn, self.beta_w, dtype=self.dtype, compute_kernel_config=self.mm_ckc)
            if own:
                ttnn.deallocate(cn)
            out = _RA.rms_adaln(x, g_pre, beta, EPS)
            if out is not None:
                ttnn.deallocate(g_pre)
                ttnn.deallocate(beta)
                return _mul_mask(out, mask)
            xn = _rms(x, None, ckc)
            gamma = ttnn.sigmoid(g_pre)
            ttnn.deallocate(g_pre)
            prod = ttnn.multiply(xn, gamma)
            ttnn.deallocate(xn)
            ttnn.deallocate(gamma)
            out = ttnn.add(prod, beta)
            ttnn.deallocate(prod)
            ttnn.deallocate(beta)
            return _mul_mask(out, mask)
        xn = _rms(x, None, ckc)
        gamma = self._lin(cn, self.gamma_w, bias=self.gamma_b, dtype=self.dtype, activation="sigmoid",
                          compute_kernel_config=self.mm_ckc)
        prod = ttnn.multiply(xn, gamma)
        ttnn.deallocate(gamma)
        beta = self._lin(cn, self.beta_w, dtype=self.dtype, compute_kernel_config=self.mm_ckc)
        if own:
            ttnn.deallocate(cn)
        out = ttnn.add(prod, beta)
        ttnn.deallocate(xn)
        ttnn.deallocate(prod)
        ttnn.deallocate(beta)
        return _mul_mask(out, mask)


class AdaptiveScale(_TokLinMixin, Module):
    """`AdaptiveOutputScale`: x * sigmoid(W c + b) * mask. The bias trains to -2, so this gates
    a freshly initialised block almost shut; at inference it is an ordinary per-channel gate. The
    sigmoid runs in the matmul's epilogue."""

    def __init__(self, state_dict, ckc, dtype=None, *, mm_ckc=None):
        super().__init__(state_dict, ckc)
        self.dtype = dtype or ttnn.bfloat16
        self.mm_ckc = mm_ckc or ckc
        w8 = lever("tok_adaln_w8")
        wd = ttnn.bfloat8_b if w8 else self.dtype
        if w8:
            self.mm_ckc = _with_fidelity(self.mm_ckc, "hifi2")
        self.w = self.torch_to_tt("to_adaln_zero_gamma.0.weight", dtype=wd)
        self.b = self.torch_to_tt("to_adaln_zero_gamma.0.bias", transform=lambda x: x, dtype=self.dtype)

    def __call__(self, x, cond, mask, *, residual=None, res_dtype=None, low_dtype=None, packed_g=None,
                 proj=None):
        """`proj=(w, bias, ckc, project)` makes `x` the INPUT of the projection whose output this gates. The gated
        residual then runs in that projection's epilogue when `_tok_out_mm_gres` takes the call (`tok_out_mm_gres`),
        else `project(x)` runs first and the scale follows as before."""
        if proj is not None:
            w, b, pckc, project = proj
            if mask is None:
                fused = _tok_out_mm_gres(x, w, b, pckc, residual, res_dtype, low_dtype, packed_g)
                if fused is not None:
                    return fused
            y = project(x)
            out = self(y, cond, mask, residual=residual, res_dtype=res_dtype, low_dtype=low_dtype, packed_g=packed_g)
            ttnn.deallocate(y)
            return out
        from . import gate_res_fused as _GR
        if packed_g is not None and mask is None:
            all_g, row_base, row_stride, col_off = packed_g
            fused = _GR.gate_res_packed(
                residual, x, all_g, row_base=row_base, row_stride=row_stride, col_off=col_off,
                use_sigmoid=False, res_dtype=res_dtype, low_dtype=low_dtype,
            )
            if fused is not None:
                return fused
        use_sig = GATE_FUSE_TAPED and ops.taping()
        g = self._lin(cond, self.w, bias=self.b, dtype=self.dtype,
                      activation=None if use_sig else "sigmoid",
                      compute_kernel_config=self.mm_ckc)
        fused = _GR.gate_res(residual, x, g, mask=mask, use_sigmoid=use_sig,
                             res_dtype=res_dtype, low_dtype=low_dtype)
        if fused is not None:
            ttnn.deallocate(g)
            return fused
        prod = _mul_sigmoid(x, g) if use_sig else ttnn.multiply(x, g)
        ttnn.deallocate(g)
        out = _mul_mask(prod, mask)
        if out is not prod:
            ttnn.deallocate(prod)
        if residual is not None:
            return _residual(residual, out, res_dtype, low=low_dtype)
        return out


def _token_weights(mod):
    """(weight dtype, matmul config) of a token-side linear: bfp8 at HiFi2 under `tok_w8` (HiFi2 covers every
    mantissa bit a bfp8 weight carries, the bf16 activation loses its low half), else the module's own."""
    ckc = mod.compute_kernel_config
    if not lever("tok_w8"):
        return mod.dtype, ckc
    w8 = type(ckc)(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=ckc.math_approx_mode,
                   fp32_dest_acc_en=ckc.fp32_dest_acc_en, packer_l1_acc=ckc.packer_l1_acc)
    return ttnn.bfloat8_b, w8


class Transition(_SeqLinMixin, Module):
    """`Transition` with `layer_norm=False`: linear_out(silu(gates) * x), where x and gates
    are the two halves of one [dim -> 2 * dim_inner] projection. Upstream masks the output; here
    the adaptive scale after it does, which multiplies by the same 0/1 mask.

    The projection is loaded as its two halves. Splitting a matmul over its OUTPUT columns gives
    each output element the same dot product in the same order, so this is the same arithmetic,
    and it saves slicing a [b, n, 2 * dim_inner] tensor in DRAM on every call. The silu runs in the
    gate matmul's epilogue. The output is not masked (see `AdaptiveScale`).
    """

    def __init__(self, state_dict, ckc, dtype=None, *, mm_ckc=None, bfp8: bool = False):
        super().__init__(state_dict, ckc)
        self.dtype = dtype or ttnn.bfloat16
        inner = self.weights["swish_linear.0.weight"].shape[0] // 2
        if bfp8:
            wd = ttnn.bfloat8_b
            self.wckc = mm_ckc or ckc
        else:
            wd, wckc = _token_weights(self)
            self.wckc = mm_ckc if (mm_ckc is not None and not lever("tok_w8")) else wckc
        from . import swiglu_fused as _SW
        _SW.init_transition_weights(self, inner, wd)
        self.out_w = self.torch_to_tt("linear_out.weight", dtype=wd)

    def __call__(self, x):
        h = self.hidden(x)
        out = self.project(h)
        ttnn.deallocate(h)
        return out

    def hidden(self, x):
        """silu(gates) * x, [b, n, dim_inner]: everything before `linear_out`."""
        from . import swiglu_fused as _SW
        return _SW.transition_hidden(self, x, GATE_FUSE_TAPED, _mul_silu)

    def project(self, h):
        """`linear_out` on what `hidden` returns."""
        return self._lin(h, self.out_w, dtype=self.dtype, compute_kernel_config=self.wckc)


class TransitionADALN(Module):
    """`TransitionADALN`: adaptive norm, transition, adaptive scale. The output is masked once, by
    the scale; upstream's second mask on it multiplies by the same 0/1 values."""

    def __init__(self, state_dict, ckc, dtype=None, *, mm_ckc=None, bfp8: bool = False):
        super().__init__(state_dict, ckc)
        self.dtype = dtype or ttnn.bfloat16
        self.adaln = AdaptiveNorm(self.scope("adaln"), ckc, dtype=self.dtype, mm_ckc=mm_ckc)
        self.transition = Transition(self.scope("transition"), ckc, dtype=self.dtype, mm_ckc=mm_ckc, bfp8=bfp8)
        self.scale_output = AdaptiveScale(self.scope("scale_output"), ckc, dtype=self.dtype, mm_ckc=mm_ckc)

    def __call__(self, x, cond, mask, cn=None, *, residual=None, res_dtype=None, low_dtype=None,
                 packed_gb=None, packed_g=None):
        h = self.adaln(x, cond, mask, cn, packed_gb=packed_gb)
        t = self.transition.hidden(h)
        ttnn.deallocate(h)
        tr = self.transition
        out = self.scale_output(t, cond, mask, residual=residual, res_dtype=res_dtype, low_dtype=low_dtype,
                                packed_g=packed_g, proj=(tr.out_w, None, tr.wckc, tr.project))
        ttnn.deallocate(t)
        return out


def pair_biases(zb, w, mask_scaled, ckc, dtype):
    """[b, H, n, n] attention biases from the bf16 pair `zb` for every head whose folded projection
    is a column of `w` ([pair, H], see `PairBiasAttention.bias_w_host`), plus `mask_scaled`, the
    additive pair mask already times sqrt(head_dim) (or None).

    One call serves every block that reads the same z: the trunk stacks the two blocks between
    pair updates into one [pair, 2 * heads] projection, so the RMSNorm over the whole pair tensor
    and the permute run once per z instead of once per block."""
    zn = _rms(zb, None, ckc)
    bias = ttnn.linear(zn, w, compute_kernel_config=ckc, dtype=dtype, core_grid=CORE_GRID_MAIN)
    ttnn.deallocate(zn)
    out = ttnn.permute(bias, (0, 3, 1, 2))
    ttnn.deallocate(bias)
    if mask_scaled is not None:
        masked = ttnn.add(out, mask_scaled)
        ttnn.deallocate(out)
        out = masked
    return out


class PairBiasAttention(_TokLinMixin, Module):
    """`PairBiasAttention`: RMSNorm, packed QKV with bias, optional QK norm over the packed head
    axis, pair-bias from RMSNorm(z), sigmoid gate, output projection.

    The QK norms run on the packed [b, n, heads * dim_head] tensor, before the head split, which is
    what upstream does -- normalising per head instead would be a different model. The normed q, k
    and v are then concatenated and split into heads by one tile-aware op, and the heads merged
    back by another, instead of a reshape and a permute each.

    Pair bias. ttnn's fused SDPA computes softmax((q.k + attn_mask) * scale), not
    q.k * scale + attn_mask: the mask goes through the scale as well. A bias handed over unscaled
    is silently shrunk by 1/sqrt(head_dim), which here costs rel_rms 0.69 against float64 and still
    looks like a plausible attention. RFD3's atom attention pre-scales for the same reason
    (`rfd3/model.py::_sdpa_bias`). Here the pre-scale and the pair norm's weight are both folded
    into the bias projection (`bias_w_host`), so the bias is one matmul on rms0(z); the mask's
    -1e4 fill is scaled with it by the caller and stays far below every real score.
    """

    def __init__(self, state_dict, ckc, n_heads: int, dtype=None, attn_dtype=None, *, mm_ckc=None, bfp8: bool = False):
        super().__init__(state_dict, ckc)
        self.dtype = dtype or ttnn.bfloat16
        #: q/k/v, their norms and the attention: `dtype` unless the trunk runs `attn_fp32` (see `Trunk`)
        self.attn_dtype = attn_dtype or self.dtype
        self.n_heads = n_heads
        inner = self.weights["to_qkv.weight"].shape[0] // 3
        self.inner = inner
        self.head_dim = inner // n_heads
        self.node_norm_w = self.torch_to_tt("node_norm.weight", transform=lambda x: x, dtype=self.dtype)
        if bfp8:
            wd = ttnn.bfloat8_b
            self.wckc = mm_ckc or ckc
        else:
            wd, wckc = _token_weights(self)
            self.wckc = mm_ckc if (mm_ckc is not None and not lever("tok_w8")) else wckc
        ad = self.attn_dtype
        # Keep float32 Q/K/V projections on the precise HiFi4 config when attn_fp32 is on.
        self.qkv_ckc = ckc if ad == ttnn.float32 else self.wckc
        qd = wd if ad == self.dtype else ad
        self.qkvg_w = self.qkvg_b = None
        #: `node_norm.weight` lives in `qkvg_w` (`tok_adaln_node_norm`), so the norm here is unweighted.
        self.node_norm_folded = False
        if lever("tok_qkvg_packed") and not ops.taping() and ad == self.dtype:
            qkvg_w = torch.cat([
                self.weights["to_qkv.weight"].to(torch.float32),
                self.weights["to_g.weight"].to(torch.float32),
            ], dim=0).t().contiguous()
            if lever("tok_adaln_node_norm"):
                # rms(a) * w @ W == rms(a) @ (diag(w) W): the fold happens once, in float64.
                nw = self.weights["node_norm.weight"].to(torch.float64)
                qkvg_w = (qkvg_w.to(torch.float64) * nw[:, None]).to(torch.float32).contiguous()
                self.node_norm_folded = True
            qkvg_b = torch.cat([
                self.weights["to_qkv.bias"].to(torch.float32),
                self.weights["to_g.bias"].to(torch.float32),
            ], dim=0).reshape(1, -1).contiguous()
            self.qkvg_w = ttnn.from_torch(qkvg_w, dtype=qd, layout=ttnn.TILE_LAYOUT, device=self.device)
            self.qkvg_b = ttnn.from_torch(qkvg_b, dtype=ad, layout=ttnn.TILE_LAYOUT, device=self.device)
            self.qkv_w = self.qkv_b = None
            self.q_w = self.k_w = self.v_w = None
            self.q_b = self.k_b = self.v_b = None
            self.g_w = self.g_b = None
        elif lever("tok_qkv_packed") and not ops.taping():
            self.qkv_w = self.torch_to_tt("to_qkv.weight", transform=lambda w: w.t(), dtype=qd)
            self.qkv_b = self.torch_to_tt("to_qkv.bias", transform=lambda b: b.reshape(1, -1), dtype=ad)
            self.q_w = self.k_w = self.v_w = None
            self.q_b = self.k_b = self.v_b = None
            self.g_w = self.torch_to_tt("to_g.weight", dtype=wd)
            self.g_b = self.torch_to_tt("to_g.bias", transform=lambda x: x, dtype=self.dtype)
        else:
            self.qkv_w = self.qkv_b = None
            self.q_w = self.torch_to_tt("to_qkv.weight", transform=lambda w: w[:inner].t(), dtype=qd)
            self.k_w = self.torch_to_tt("to_qkv.weight", transform=lambda w: w[inner:2 * inner].t(), dtype=qd)
            self.v_w = self.torch_to_tt("to_qkv.weight", transform=lambda w: w[2 * inner:].t(), dtype=qd)
            self.q_b = self.torch_to_tt("to_qkv.bias", transform=lambda b: b[:inner], dtype=ad)
            self.k_b = self.torch_to_tt("to_qkv.bias", transform=lambda b: b[inner:2 * inner], dtype=ad)
            self.v_b = self.torch_to_tt("to_qkv.bias", transform=lambda b: b[2 * inner:], dtype=ad)
            self.g_w = self.torch_to_tt("to_g.weight", dtype=wd)
            self.g_b = self.torch_to_tt("to_g.bias", transform=lambda x: x, dtype=self.dtype)
        self.out_w = self.torch_to_tt("to_out_node.weight", dtype=wd)
        self.out_b = self.torch_to_tt(
            "to_out_node.bias",
            transform=(lambda x: x) if ops.taping() else (lambda x: x.reshape(1, -1)),
            dtype=self.dtype,
        )
        self.qk_norm = "q_layer_norm.weight" in self.weights
        if self.qk_norm:
            self.q_norm_w = self.torch_to_tt("q_layer_norm.weight", transform=lambda x: x, dtype=ad)
            self.k_norm_w = self.torch_to_tt("k_layer_norm.weight", transform=lambda x: x, dtype=ad)
        #: [pair, heads] fp32: sqrt(head_dim) * diag(pair_norm.weight) to_bias.weight^T.
        self.bias_w_host = (self.weights["to_bias.weight"].float().t()
                            * self.weights["pair_norm.weight"].float()[:, None] * self.head_dim ** 0.5)
        self._bias_w = None

    def pair_bias(self, z, pair_bias_mask):
        """This block's [b, heads, n, n] bias, pre-scaled, from the pair `z` and the unscaled
        additive mask. The trunk does not call this; it batches blocks through `pair_biases`."""
        if self._bias_w is None:
            self._bias_w = ttnn.from_torch(self.bias_w_host, dtype=self.dtype, layout=ttnn.TILE_LAYOUT,
                                           device=self.device)
        ms = None if pair_bias_mask is None else ttnn.multiply(pair_bias_mask, self.head_dim ** 0.5)
        out = pair_biases(z, self._bias_w, ms, self.compute_kernel_config, self.dtype)
        if ms is not None:
            ttnn.deallocate(ms)
        return out

    def __call__(self, x, z, pair_bias_mask, bias=None, *, attn_mask=None):
        gated = self.gated(x, z, pair_bias_mask, bias, attn_mask=attn_mask)
        out = self.project(gated)
        ttnn.deallocate(gated)
        return out

    def project(self, gated):
        """The output projection `to_out_node`, on what `gated` returns."""
        return self._lin(gated, self.out_w, bias=self.out_b, dtype=self.dtype, compute_kernel_config=self.wckc)

    def gated(self, x, z, pair_bias_mask, bias=None, *, attn_mask=None, normed: bool = False):
        """The attention up to its output projection: heads merged and gated, [b, n, inner].
        `bias` is this block's pre-scaled pair bias when the caller has it (it is then neither
        recomputed nor freed); otherwise it is built from `z` and `pair_bias_mask`. `attn_mask`,
        when given, is the unscaled [b, 1, n, n] additive mask fused directly into `pair_bias_attn`.
        `normed=True` means `x` is already `rms_norm(x)` (unweighted, `node_norm_folded` only): the call
        then takes ownership of `x` and frees it."""
        ckc = self.compute_kernel_config
        if normed:
            assert self.node_norm_folded
            a = x
        else:
            a = _rms(x, None if self.node_norm_folded else self.node_norm_w, ckc)
        c, cq = self.wckc, self.qkv_ckc
        untaped_bf16 = (not ops.taping()) and getattr(self, "_untaped_bf16_attn", False) and self.attn_dtype == ttnn.float32
        ad = self.dtype if untaped_bf16 else self.attn_dtype
        # ttnn.linear(bf16, fp32, dtype=fp32) is bit-exact (0.00e+00) vs casting input to fp32 first
        # and avoids 2x input DRAM traffic plus forward/backward typecasts.
        keep_b8_aq = a.dtype == ttnn.bfloat8_b and ad == ttnn.bfloat16 and lever("tok_qkvg_bh_opt") and not ops.taping()
        aq = a if (untaped_bf16 or keep_b8_aq or (a.dtype == ttnn.bfloat16 and ad == ttnn.float32)) else _as(a, ad)
        fuse_g = GATE_FUSE_TAPED and ops.taping()
        qkvg_stride = 0
        if self.qkvg_w is not None:
            qkvg = None
            if (lever("tok_qkvg_bh_opt") and not ops.taping() and ad == ttnn.bfloat16
                    and self.qkvg_w.dtype == ttnn.bfloat8_b and self.qkvg_b is not None
                    and aq.dtype in (ttnn.bfloat16, ttnn.bfloat8_b) and aq.layout == ttnn.TILE_LAYOUT):
                _gs = aq.device().compute_with_storage_grid_size()
                _gx, _gy = int(_gs.x), int(_gs.y)
                if _gx * _gy > 80:
                    _ps = [int(d) for d in aq.padded_shape]
                    _wps = [int(d) for d in self.qkvg_w.padded_shape]
                    if [int(d) for d in aq.shape] == _ps and [int(d) for d in self.qkvg_w.shape] == _wps:
                        _mt, _kt, _nt = math.prod(_ps[:-1]) // 32, _wps[0] // 32, _wps[1] // 32
                        if (_kt, _nt) == (24, 96) and _mt >= 256:
                            _bf16_out = env_flag("TT_BIO_TOK_QKVG_BF16_OUT", False)
                            if _mt >= 512:
                                _spec = ((12, 4, 10, 4, 2) if _bf16_out
                                         else ((24, 4, 10, 4, 2) if aq.dtype == ttnn.bfloat8_b else (16, 4, 10, 4, 2)))
                            else:
                                _spec = ((24, 4, 10, 4, 2)
                                         if (not _bf16_out and aq.dtype == ttnn.bfloat8_b)
                                         else (12, 6, 10, 4, 2))
                            _key = (*_spec, _gx, _gy)
                            _cfg = _TOK_MIN_MM_CFG_CACHE.get(_key)
                            if _cfg is None:
                                _cfg = _TOK_MIN_MM_CFG_CACHE[_key] = ttnn.MinimalMatmulConfig(
                                    M_block_size=_spec[0], K_block_size=_spec[1], N_block_size=_spec[2],
                                    subblock_h=_spec[3], subblock_w=_spec[4],
                                    compute_with_storage_grid_size=ttnn.CoreCoord(_gx, _gy),
                                )
                            _qckc = type(cq)(
                                math_fidelity=ttnn.MathFidelity.LoFi,
                                math_approx_mode=cq.math_approx_mode,
                                fp32_dest_acc_en=False,
                                packer_l1_acc=cq.packer_l1_acc,
                            )
                            _qdt = ttnn.bfloat16 if _bf16_out else ttnn.bfloat8_b
                            qkvg = ttnn.experimental.minimal_matmul(
                                aq, self.qkvg_w, bias_tensor=self.qkvg_b, dtype=_qdt,
                                compute_kernel_config=_qckc, config=_cfg,
                            )
                            TOK_MIN_MM_STATS[0] += 1
            if qkvg is None:
                qkvg = self._lin(aq, self.qkvg_w, bias=self.qkvg_b, dtype=ad, compute_kernel_config=cq)
            if aq is not a:
                ttnn.deallocate(aq)
            ttnn.deallocate(a)
            qkv_heads = _rope_qkv.qkv_qk_rms_heads_packed(
                qkvg, self.q_norm_w if self.qk_norm else None,
                self.k_norm_w if self.qk_norm else None, self.n_heads, EPS, packed_chunks=4,
            )
            if qkv_heads is not None:
                q, k, v = qkv_heads
                g = qkvg
                qkvg_stride = 4 * (self.inner // 32)
                fuse_g = True
            else:
                sx = [int(d) for d in qkvg.shape]
                c_dim = sx[-1] // 4
                b0, e0 = [0] * len(sx), list(sx); e0[-1] = c_dim
                b1, e1 = [0] * len(sx), list(sx); b1[-1] = c_dim; e1[-1] = 2 * c_dim
                b2, e2 = [0] * len(sx), list(sx); b2[-1] = 2 * c_dim; e2[-1] = 3 * c_dim
                b3, e3 = [0] * len(sx), list(sx); b3[-1] = 3 * c_dim
                q = ttnn.slice(qkvg, b0, e0)
                k = ttnn.slice(qkvg, b1, e1)
                v = ttnn.slice(qkvg, b2, e2)
                g = ttnn.slice(qkvg, b3, e3)
                ttnn.deallocate(qkvg)
                fuse_g = True
        elif self.qkv_w is not None:
            qkv = self._lin(aq, self.qkv_w, bias=self.qkv_b, dtype=ad, compute_kernel_config=cq)
            g = self._lin(a, self.g_w, bias=self.g_b, dtype=self.dtype,
                          activation=None if fuse_g else "sigmoid", compute_kernel_config=c)
            if aq is not a:
                ttnn.deallocate(aq)
            ttnn.deallocate(a)
            qkv_heads = _rope_qkv.qkv_qk_rms_heads_packed(
                qkv, self.q_norm_w if self.qk_norm else None,
                self.k_norm_w if self.qk_norm else None, self.n_heads, EPS,
            )
            if qkv_heads is not None:
                ttnn.deallocate(qkv)
                q, k, v = qkv_heads
            else:
                sx = [int(d) for d in qkv.shape]
                c_dim = sx[-1] // 3
                b0, e0 = [0] * len(sx), list(sx); e0[-1] = c_dim
                b1, e1 = [0] * len(sx), list(sx); b1[-1] = c_dim; e1[-1] = 2 * c_dim
                b2, e2 = [0] * len(sx), list(sx); b2[-1] = 2 * c_dim
                q = ttnn.slice(qkv, b0, e0)
                k = ttnn.slice(qkv, b1, e1)
                v = ttnn.slice(qkv, b2, e2)
                ttnn.deallocate(qkv)
        else:
            q = self._lin(aq, self.q_w, bias=self.q_b, dtype=ad, compute_kernel_config=cq)
            k = self._lin(aq, self.k_w, bias=self.k_b, dtype=ad, compute_kernel_config=cq)
            v = self._lin(aq, self.v_w, bias=self.v_b, dtype=ad, compute_kernel_config=cq)
            g = self._lin(a, self.g_w, bias=self.g_b, dtype=self.dtype,
                          activation=None if fuse_g else "sigmoid", compute_kernel_config=c)
            if aq is not a:
                ttnn.deallocate(aq)
            ttnn.deallocate(a)
            qkv_heads = _rope_qkv.qkv_qk_rms_heads(
                q, k, v, self.q_norm_w if self.qk_norm else None,
                self.k_norm_w if self.qk_norm else None, self.n_heads, EPS,
            )
            if qkv_heads is not None:
                for t in (q, k, v):
                    ttnn.deallocate(t)
                q, k, v = qkv_heads
        if qkv_heads is None and self.qk_norm:
            qnw = _as(self.q_norm_w, ad) if untaped_bf16 else self.q_norm_w
            knw = _as(self.k_norm_w, ad) if untaped_bf16 else self.k_norm_w
            qn, kn = _rms(q, qnw, ckc), _rms(k, knw, ckc)
            if qnw is not self.q_norm_w:
                ttnn.deallocate(qnw)
            if knw is not self.k_norm_w:
                ttnn.deallocate(knw)
            ttnn.deallocate(q)
            ttnn.deallocate(k)
            q, k = qn, kn
        own = bias is None
        if own:
            bias = self.pair_bias(z, pair_bias_mask)
        o = _attn_fused.pair_bias_attn(q, k, v, bias, n_heads=self.n_heads,
                                       scale=self.head_dim ** -0.5, out_dtype=self.dtype,
                                       attn_mask=attn_mask)
        if o is not None:
            for t in (q, k, v) + ((bias,) if own else ()):
                ttnn.deallocate(t)
        else:
            if attn_mask is not None:
                am_t = pair_bias_mask if isinstance(attn_mask, int) else attn_mask
                ms = ttnn.multiply(am_t, self.head_dim ** 0.5)
                bias_m = ttnn.add(bias, ms)
                ttnn.deallocate(ms)
                if own:
                    ttnn.deallocate(bias)
                bias, own = bias_m, True
            if qkv_heads is None:
                qkv = ttnn.concat([q, k, v], dim=-1)
                for t in (q, k, v):
                    ttnn.deallocate(t)
                q, k, v = self._split_heads(qkv, self.n_heads)
            # The kernel config and the exact exponential are worth 3.19e-2 -> 2.05e-2 rel_rms against
            # float64 on the parity case: the default call runs the scores at a lower fidelity and an
            # approximate exp, and this attention's output is a near-cancelling average over the whole
            # token axis, which magnifies both.
            # `work` (batch x heads, SDPA_FILL) lets the q chunk narrow until the grid is full.
            n = int(q.shape[2])
            work = int(q.shape[0]) * self.n_heads if SDPA_FILL else 0
            sdpa_ckc = getattr(self, "_untaped_sdpa_ckc", None) if not ops.taping() else None
            o = fused_sdpa(q, k, v, attn_mask=bias, scale=self.head_dim ** -0.5,
                           compute_kernel_config=sdpa_ckc or ckc,
                           program_config=_sdpa_program_config_for_lengths(n, n, work, site="rfd4_trunk",
                                                                          d=self.head_dim))
            for t in (q, k, v) + ((bias,) if own else ()):
                ttnn.deallocate(t)
        if len(o.shape) == 3:
            if qkvg_stride:
                sx = [int(d) for d in g.shape]
                b3, e3 = [0] * len(sx), list(sx); b3[-1] = 3 * (sx[-1] // 4)
                g_sl = ttnn.slice(g, b3, e3)
                ttnn.deallocate(g)
                g = g_sl
            gated = _mul_sigmoid(o, g) if fuse_g else ttnn.multiply(o, g)
            ttnn.deallocate(o)
            ttnn.deallocate(g)
        else:
            kt = self.inner // 32
            gated = _rope_qkv.merge_heads_gate(
                o, g, gate_sigmoid=fuse_g, out_dtype=self.dtype,
                g_row_stride=qkvg_stride, g_col_off=(3 * kt if qkvg_stride else 0),
            )
            if gated is not None:
                ttnn.deallocate(o)
                ttnn.deallocate(g)
            else:
                om = self._merge_heads(o)
                ttnn.deallocate(o)
                if om.dtype != self.dtype:
                    o32, om = om, ttnn.typecast(om, self.dtype)
                    ttnn.deallocate(o32)
                if qkvg_stride:
                    sx = [int(d) for d in g.shape]
                    b3, e3 = [0] * len(sx), list(sx); b3[-1] = 3 * (sx[-1] // 4)
                    g_sl = ttnn.slice(g, b3, e3)
                    ttnn.deallocate(g)
                    g = g_sl
                gated = _mul_sigmoid(om, g) if fuse_g else ttnn.multiply(om, g)
                ttnn.deallocate(om)
                ttnn.deallocate(g)
        return gated


class AttnADALN(Module):
    """`MultiHeadBiasedAttentionADALN_MM`: adaptive norm, pair-bias attention, adaptive scale. The
    scale masks the output, so upstream's second mask is not repeated."""

    def __init__(self, state_dict, ckc, n_heads: int, dtype=None, attn_dtype=None, *, mm_ckc=None, bfp8: bool = False):
        super().__init__(state_dict, ckc)
        self.dtype = dtype or ttnn.bfloat16
        self.adaln = AdaptiveNorm(self.scope("adaln"), ckc, dtype=self.dtype, mm_ckc=mm_ckc)
        self.mha = PairBiasAttention(self.scope("mha"), ckc, n_heads, dtype=self.dtype, attn_dtype=attn_dtype,
                                     mm_ckc=mm_ckc, bfp8=bfp8)
        self.scale_output = AdaptiveScale(self.scope("scale_output"), ckc, dtype=self.dtype, mm_ckc=mm_ckc)

    def __call__(self, x, z, cond, mask, pair_bias_mask, cn=None, bias=None,
                 *, residual=None, res_dtype=None, low_dtype=None, attn_mask=None,
                 packed_gb=None, packed_g=None):
        """`cn` and `bias` are the trunk's per-pass shares (see `TrunkBlock`)."""
        m = self.mha
        normed = m.node_norm_folded and self.adaln.will_post_rms(x, mask, packed_gb)
        h = self.adaln(x, cond, mask, cn, packed_gb=packed_gb, post_rms=normed)
        a = m.gated(h, z, pair_bias_mask, bias, attn_mask=attn_mask, normed=normed)
        if not normed:
            ttnn.deallocate(h)
        out = self.scale_output(a, cond, mask, residual=residual, res_dtype=res_dtype, low_dtype=low_dtype,
                                packed_g=packed_g, proj=(m.out_w, m.out_b, m.wckc, m.project))
        ttnn.deallocate(a)
        return out


class TrunkBlock(Module):
    """`MultiheadAttnAndTransition` with the release settings: sequential (not parallel) attention
    and transition, both residual, both masked."""

    def __init__(self, state_dict, ckc, n_heads: int = 16, dtype=None, residual_dtype=None, attn_dtype=None,
                 *, mm_ckc=None, bfp8_mode: str = "none"):
        super().__init__(state_dict, ckc)
        self.dtype = dtype or ttnn.bfloat16
        self.residual_dtype = residual_dtype or self.dtype
        self.mhba = AttnADALN(self.scope("mhba"), ckc, n_heads, dtype=self.dtype, attn_dtype=attn_dtype,
                              mm_ckc=mm_ckc, bfp8=(bfp8_mode in ("trunk", "trunk_act")))
        self.transition = TransitionADALN(self.scope("transition"), ckc, dtype=self.dtype,
                                          mm_ckc=mm_ckc, bfp8=(bfp8_mode in ("mlp", "trunk", "mlp_act", "trunk_act")))

    def __call__(self, x, z, cond, mask, pair_bias_mask, res_mask=None, cn=None, bias=None, low=None, carry=False,
                 *, attn_mask=None, cond_ctx=None):
        """`x` is the masked residual stream in `residual_dtype`; the sublayers read a `dtype` copy
        of it, as autocast hands a matmul bf16 inputs. Both sublayers mask their own output, so the
        residual adds need no mask (`res_mask` is accepted for the old call shape and unused).
        `cn` (rms0(cond)) and `bias` (this block's pre-scaled pair bias) are the trunk's per-pass
        shares; without them the block builds its own. `low` is x's `dtype` copy when the block before
        made it (consumed here); with `carry` the block returns `(x, its dtype copy)` for the next one.
        Does not free `x`."""
        given, h = x, _as(x, self.dtype) if low is None else low
        if cond_ctx is not None:
            all_ad_g, all_ad_b, all_g, row_base, row_stride, mod0, wt = cond_ctx
            mhba_gb = (all_ad_g, all_ad_b, row_base, row_stride, mod0 * wt)
            mhba_g = (all_g, row_base, row_stride, mod0 * wt)
            tr_gb = (all_ad_g, all_ad_b, row_base, row_stride, (mod0 + 1) * wt)
            tr_g = (all_g, row_base, row_stride, (mod0 + 1) * wt)
        else:
            mhba_gb = mhba_g = tr_gb = tr_g = None
        subs = (lambda h, **kw: self.mhba(h, z, cond, mask, pair_bias_mask, cn, bias,
                                          attn_mask=attn_mask, packed_gb=mhba_gb, packed_g=mhba_g, **kw),
                lambda h, **kw: self.transition(h, cond, mask, cn, packed_gb=tr_gb, packed_g=tr_g, **kw))
        for k, sub in enumerate(subs):
            want_low = self.dtype if (k + 1 < len(subs) or carry) else None
            res = sub(h, residual=x, res_dtype=self.residual_dtype, low_dtype=want_low)
            if h is not x:
                ttnn.deallocate(h)
            x_new, h = res if want_low is not None else (res, h)
            if x is not given:
                ttnn.deallocate(x)
            x = x_new
        return (x, h) if carry else x



def _trimul_weights(scope) -> WeightScope:
    """An openfold triangle multiplication's weights under the keys tt-bio's
    `TriangleMultiplication` reads (Boltz's layout: packed [a; b] in-projections, norm_in/out,
    p_out/g_out). The release checkpoint has no biases (`tri_mult_bias: false`); its LayerNorms
    get zero biases, which is what a bias-free LayerNorm computes."""
    w = scope
    cat = lambda a, b: torch.cat([w[a], w[b]])  # noqa: E731
    out = {
        "norm_in.weight": w["layer_norm_in.weight"],
        "norm_in.bias": w.get("layer_norm_in.bias", torch.zeros_like(w["layer_norm_in.weight"])),
        "norm_out.weight": w["layer_norm_out.weight"],
        "norm_out.bias": w.get("layer_norm_out.bias", torch.zeros_like(w["layer_norm_out.weight"])),
        "p_in.weight": cat("linear_a_p.weight", "linear_b_p.weight"),
        "g_in.weight": cat("linear_a_g.weight", "linear_b_g.weight"),
        "p_out.weight": w["linear_z.weight"],
        "g_out.weight": w["linear_g.weight"],
    }
    if "linear_a_p.bias" in w:
        out["p_in.bias"] = cat("linear_a_p.bias", "linear_b_p.bias")
        out["g_in.bias"] = cat("linear_a_g.bias", "linear_b_g.bias")
    for src, dst in (("linear_z.bias", "p_out.bias"), ("linear_g.bias", "g_out.bias")):
        if src in w:
            out[dst] = w[src]
    return WeightScope(out)


def _per_design(tri, z, pair_mask):
    """A triangle multiplication on each design of a [b, n, n, c] pair stack in turn.

    The op prices its fused path (T1) on the whole leading axis, so at n = 128 a batch of four is
    refused it and runs the chunked channel loop instead: 42 ops for 10, slower, and a different
    rounding, so a design came out depending on its batch. One design at a time keeps every design
    on the path it takes alone, bit for bit."""
    b = int(z.shape[0])
    if b == 1:
        return tri(z, pair_mask)
    n, c = int(z.shape[1]), int(z.shape[-1])
    outs = []
    for k in range(b):
        zk = ttnn.slice(z, [k, 0, 0, 0], [k + 1, n, n, c])
        mk = None if pair_mask is None else ttnn.slice(pair_mask, [k, 0, 0], [k + 1, n, n])
        out = tri(zk, mk)
        ttnn.deallocate(zk)
        if mk is not None:
            ttnn.deallocate(mk)
        if out.memory_config().buffer_type == ttnn.BufferType.L1:
            # An L1 result left there would sit under the next design's circular buffers: the
            # trimul would clash, retry narrower and stay on the slower path for every design.
            out_dram = ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(out)
            out = out_dram
        outs.append(out)
    out = ttnn.concat(outs, dim=0)
    for t in outs:
        ttnn.deallocate(t)
    return out

class PairUpdate(_TokLinMixin, Module):
    """`PairReprUpdate` with the release settings: a Hadamard single-to-pair write, both triangle
    multiplications (tt-bio's `TriangleMultiplication`, the one Boltz-2, OpenFold3 and AF2 run) and
    the ReLU pair transition, each a masked residual.

    `pair_mask` is the [b, n, n] outer product of the token mask, which the triangle
    multiplication takes; `pair_mask_c` is the same mask as [b, n, n, 1] for the residual masks.
    Build both once per stack call.
    """

    def __init__(self, state_dict, ckc, dtype=None, pair_write="hadamard", residual_dtype=None,
                 *, mm_ckc=None, bfp8_mode: str = "none"):
        super().__init__(state_dict, ckc)
        self.dtype = dtype or ttnn.bfloat16
        self.residual_dtype = residual_dtype or self.dtype
        self.mm_ckc = mm_ckc or ckc
        self.pair_write = pair_write
        # pair_block: the transition's weights for one `pair_relu` program, bfp8 (in bf16 they would not fit L1)
        self.tr_ws = None
        self.tr_ws_folded = False
        if lever("pair_block"):
            from .. import pair_swiglu_ws
            g = lambda k: self.weights[f"transition_out.{k}"].float()  # noqa: E731
            if lever("pair_block_fast") or lever("pair_block_lofi") or lever("pair_block_lofi_h2"):
                self.tr_ws = pair_swiglu_ws.relu_weights_folded(
                    g("linear_1.weight").t(), g("linear_1.bias"),
                    g("linear_2.weight").t(), g("linear_2.bias"),
                    g("layer_norm.weight"), g("layer_norm.bias"),
                    self.device, dtype=ttnn.bfloat8_b,
                )
                self.tr_ws_folded = True
            else:
                self.tr_ws = pair_swiglu_ws.relu_weights(g("linear_1.weight").t(), g("linear_1.bias"),
                                                         g("linear_2.weight").t(), g("linear_2.bias"), self.device,
                                                         dtype=ttnn.bfloat8_b)
        ident = lambda x: x  # noqa: E731
        self.ln_w = self.torch_to_tt("layer_norm_in.weight", transform=ident, dtype=self.dtype)
        self.ln_b = self.torch_to_tt("layer_norm_in.bias", transform=ident, dtype=self.dtype)
        p = self.weights["linear_x.weight"].shape[0] // 2
        x_wd = ttnn.bfloat8_b if bfp8_mode in ("trunk", "trunk_act") else self.dtype
        from . import trunk_bias_fused as _tbf
        if _tbf.OPM_FUSED and self.pair_write == "hadamard" and p % 32 == 0:
            self.xij_w = self.torch_to_tt("linear_x.weight", transform=lambda w: w.t(), dtype=x_wd)
            self.xi_w = None
            self.xj_w = None
        else:
            self.xij_w = None
            self.xi_w = self.torch_to_tt("linear_x.weight", transform=lambda w: w[:p].t(), dtype=x_wd)
            self.xj_w = self.torch_to_tt("linear_x.weight", transform=lambda w: w[p:].t(), dtype=x_wd)
        self.tri_out = TriangleMultiplication(False, _trimul_weights(self.scope("tri_mult_out")), self.mm_ckc)
        self.tri_in = TriangleMultiplication(True, _trimul_weights(self.scope("tri_mult_in")), self.mm_ckc)
        self.tri_out.mask01 = self.tri_in.mask01 = True   # the pair mask is the outer product of a 0/1 token mask
        t = "transition_out"
        # transition_b8: both weights and the hidden activation in bfp8. The linears write their
        # output, so the hidden's bytes are most of their time (fc1 at 128 tokens 0.407 -> 0.240 ms,
        # perf/rfd4/bfp8/sites.py); fc2 then reads two bfp8 operands at HiFi2, the same bits.
        b8 = lever("transition_b8")
        self.tr_hidden_dtype = ttnn.bfloat8_b if (b8 or bfp8_mode in ("mlp_act", "trunk_act")) else self.dtype
        tr_wd = ttnn.bfloat8_b if (b8 or bfp8_mode in ("mlp", "trunk", "mlp_act", "trunk_act")) else self.dtype
        self.tr_ln_w = self.torch_to_tt(f"{t}.layer_norm.weight", transform=ident, dtype=self.dtype)
        self.tr_ln_b = self.torch_to_tt(f"{t}.layer_norm.bias", transform=ident, dtype=self.dtype)
        self.tr_w1 = self.torch_to_tt(f"{t}.linear_1.weight", dtype=tr_wd)
        self.tr_b1 = self.torch_to_tt(f"{t}.linear_1.bias", transform=ident, dtype=self.dtype)
        self.tr_w2 = self.torch_to_tt(f"{t}.linear_2.weight", dtype=tr_wd)
        self.tr_b2 = self.torch_to_tt(f"{t}.linear_2.bias", transform=ident, dtype=self.dtype)

    def _factors(self, x, mask):
        """The write's per-token factors pi, pj [b, n, pair], masked per token for the Hadamard write."""
        ckc = self.compute_kernel_config
        xm = _mul_mask(x, mask)
        h = ttnn.layer_norm(xm, weight=self.ln_w, bias=self.ln_b, epsilon=EPS,
                            compute_kernel_config=ckc)
        if xm is not x:
            ttnn.deallocate(xm)
        if self.xij_w is not None:
            xij = self._lin(h, self.xij_w, dtype=self.dtype, compute_kernel_config=self.mm_ckc)
            ttnn.deallocate(h)
            b, n, w2 = (int(d) for d in xij.shape)
            c = w2 // 2
            pi = ttnn.slice(xij, [0, 0, 0], [b, n, c])
            pj = ttnn.slice(xij, [0, 0, c], [b, n, w2])
            ttnn.deallocate(xij)
        else:
            pi = self._lin(h, self.xi_w, dtype=self.dtype, compute_kernel_config=self.mm_ckc)
            pj = self._lin(h, self.xj_w, dtype=self.dtype, compute_kernel_config=self.mm_ckc)
            ttnn.deallocate(h)
        if self.pair_write == "hadamard" and mask is not None:
            pi, pj = ttnn.multiply(pi, mask), ttnn.multiply(pj, mask)
        return pi, pj

    def _write(self, x, mask):
        """pi[b, j] * pj[b, i] (or pi[b, j] + pj[b, i]) for every pair (i, j): [b, n, n, pair].

        The Hadamard write comes back masked: its factors are masked per token, which is the pair
        mask's mi * mj, so the [n, n, pair] product never needs a mask of its own. Returns
        `(update, masked)`."""
        if self.xij_w is not None and self.pair_write == "hadamard":
            ckc = self.compute_kernel_config
            xm = _mul_mask(x, mask)
            h = ttnn.layer_norm(xm, weight=self.ln_w, bias=self.ln_b, epsilon=EPS,
                                compute_kernel_config=ckc)
            if xm is not x:
                ttnn.deallocate(xm)
            xij = self._lin(h, self.xij_w, dtype=self.dtype, compute_kernel_config=self.mm_ckc)
            ttnn.deallocate(h)
            from . import trunk_bias_fused as _tbf
            out = _tbf.pair_outer_hadamard(xij, None, mask)
            if out is not None:
                ttnn.deallocate(xij)
                return out, True
            b, n, w2 = (int(d) for d in xij.shape)
            c = w2 // 2
            pi = ttnn.slice(xij, [0, 0, 0], [b, n, c])
            pj = ttnn.slice(xij, [0, 0, c], [b, n, w2])
            ttnn.deallocate(xij)
            if mask is not None:
                pi, pj = ttnn.multiply(pi, mask), ttnn.multiply(pj, mask)
            pi4 = ttnn.reshape(pi, (b, 1, n, c))
            pj4 = ttnn.reshape(pj, (b, n, 1, c))
            return ttnn.multiply(pj4, pi4), True
        pi, pj = self._factors(x, mask)
        hadamard = self.pair_write == "hadamard"
        b, n, c = (int(d) for d in pi.shape)
        pi4 = ttnn.reshape(pi, (b, 1, n, c))
        pj4 = ttnn.reshape(pj, (b, n, 1, c))
        op = ttnn.multiply if hadamard else ttnn.add
        return op(pj4, pi4), hadamard

    def _transition_block(self, z, resid=None, pb=None):
        """`pair_block`: LayerNorm, fc1 + bias, ReLU, fc2 + bias as one program, unmasked; None where it does not
        serve. The hidden stays in the core's L1 and no normalised copy of z is written. With `resid` (the float32
        stream `z` is the bf16 copy of, or under `pair_bf16z` z itself) the update is added to it in the same
        program, both written in place: returns `(resid, z)`. `pb` (`pair_bias_fuse`, with resid z itself): the same
        program also computes the next group's pair biases into `self.biases`, where `pb_eligible`."""
        from .. import pair_swiglu_ws
        w1, b1, w2, b2 = self.tr_ws
        ln = (self.tr_ln_w, self.tr_ln_b)
        if not pair_swiglu_ws.relu_eligible(z, w1, w2, ln, resid=resid):
            return None
        lofi_h2 = lever("pair_block_lofi_h2")
        lofi = lever("pair_block_lofi") or lofi_h2
        fast = lever("pair_block_fast") or lofi
        ufid = None if ops.taping() else getattr(self, "_untaped_relu_fid", None)
        if ufid is not None:
            fid, aux_fid, act8, ln_pb_fast = ufid, None, False, False
        elif lofi_h2:
            fid, aux_fid, act8, ln_pb_fast = ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2, True, True
        elif lofi:
            fid, aux_fid, act8, ln_pb_fast = ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi4, True, False
        else:
            fid = ttnn.MathFidelity.HiFi2 if lever("pair_block_hifi2") else self.compute_kernel_config.math_fidelity
            aux_fid, act8, ln_pb_fast = None, False, False
        kw = dict(fidelity=fid, ln=ln + (EPS,), resid=resid,
                  fast=fast, folded=self.tr_ws_folded, act8=act8, aux_fidelity=aux_fid, ln_pb_fast=ln_pb_fast)
        if pb is not None and resid is z and pair_swiglu_ws.pb_eligible(z):
            z, zb, self.biases = pair_swiglu_ws.pair_relu(z, w1, b1, w2, b2, pb=pb, **kw)
            return z, zb
        return pair_swiglu_ws.pair_relu(z, w1, b1, w2, b2, **kw)

    def _transition(self, z, pair_mask_c):
        """The masked transition update."""
        ckc = self.compute_kernel_config
        out = None if self.tr_ws is None else self._transition_block(z)
        if out is None:
            from .pair_transition import pair_transition
            out = pair_transition(
                z, self.tr_ln_w, self.tr_ln_b, self.tr_w1, self.tr_b1, self.tr_w2, self.tr_b2,
                eps=EPS, ckc=ckc, mm_ckc=self.mm_ckc, dtype=self.dtype, hidden_dtype=self.tr_hidden_dtype,
            )
        if out is not None:
            masked = _mul_mask(out, pair_mask_c)
            if masked is not out:
                ttnn.deallocate(out)
            return masked
        zn = ttnn.layer_norm(z, weight=self.tr_ln_w, bias=self.tr_ln_b, epsilon=EPS, compute_kernel_config=ckc)
        h = self._lin(zn, self.tr_w1, bias=self.tr_b1, dtype=self.tr_hidden_dtype, activation="relu",
                      compute_kernel_config=self.mm_ckc)
        ttnn.deallocate(zn)
        out = ops.linear(h, self.tr_w2, bias=self.tr_b2, compute_kernel_config=bfp8_fidelity(self.mm_ckc, h, self.tr_w2),
                         dtype=self.dtype, core_grid=CORE_GRID_MAIN)
        ttnn.deallocate(h)
        return _mul_mask(out, pair_mask_c)

    def __call__(self, x, z, mask, pair_mask, pair_mask_c, res_mask_c=None):
        """`z` is the masked pair stream in `residual_dtype` (not freed); the triangle
        multiplications and the transition read a `dtype` copy of it, the write reads only x.
        The triangle updates are masked with `pair_mask_c` before they are added; the write and the
        transition come back masked. `res_mask_c` is accepted for the old call shape and unused."""
        z, zb = self.run(x, z, mask, pair_mask, pair_mask_c)
        if zb is not z:
            ttnn.deallocate(zb)
        return z

    def run(self, x, z, mask, pair_mask, pair_mask_c, pb=None, xs=None):
        """`__call__`, returning `(z, zb)`: the new pair and its `dtype` copy, which every residual
        write produces alongside the pair and the trunk's next pair bias reads. `pb` = (W^T, eps, heads, n_out) of
        the next bias group (`pair_bias_fuse`): `self.biases` is then that group's biases if the transition made
        them, else None."""
        self.biases = None
        own_xs = xs is None
        if own_xs:
            xs = _as(x, self.dtype)
        rd = z.dtype if self.residual_dtype == ttnn.bfloat8_b else self.residual_dtype   # `Trunk.pair_dtype`
        both, stats, pending_or = None, None, None
        from . import pair_opm_fused as _popm
        if _popm.can_fuse(z, rd, self.dtype, self.pair_write, mask, taping=ops.taping()):
            both = _popm.pair_opm_residual(z, *self._factors(xs, mask), mode=self.pair_write)
        elif (lever("pair_write_res") and self.pair_write == "hadamard" and mask is None
                and (z.dtype == ttnn.float32 or lever("pair_bf16z"))):
            # no padded token: the Hadamard product is formed and added to the pair stream in one program;
            # `trimul_t1_or`: fuse outer_residual into tri_out's T1 prologue (skips z's DRAM round-trip + stats);
            # `trimul_t1_stats`: else outer_residual writes the row statistics of zb that tri_out's T1 reads
            pi, pj = self._factors(xs, mask)
            _unmasked = pair_mask is None or pair_mask_c is None
            _whole = int(z.shape[0]) == 1 or lever("pair_batch")
            if (lever("trimul_t1_or") and lever("pair_tail") and _unmasked and _whole
                    and z.dtype in (ttnn.bfloat8_b, ttnn.bfloat16) and not ops.taping()):
                pending_or = (pi, pj)
                zb = z
            else:
                both = outer_residual.outer_residual(z, pi, pj, stats_eps=1e-5 if lever("trimul_t1_stats") else None)
        if both is not None:
            if len(both) == 3:
                z, zb, stats = both
            else:
                z, zb = both
        elif pending_or is None:
            write, write_masked = self._write(xs, mask)
            z, zb = _residual(z, write, rd, None if write_masked else pair_mask_c,
                              low=self.dtype)
        if own_xs and xs is not x:
            ttnn.deallocate(xs)
        # pair_batch: the triangle multiplication takes the sample batch whole and picks its route on the batch's rows
        whole = int(z.shape[0]) == 1 or lever("pair_batch")
        run_tri = (lambda t, h: t(h, pair_mask)) if whole else (lambda t, h: _per_design(t, h, pair_mask))  # noqa: E731
        subs = ((lambda h: run_tri(self.tri_out, h), False),
                (lambda h: run_tri(self.tri_in, h), False),
                (lambda h: self._transition(h, pair_mask_c), True))
        # `pair_bf16z`: a bf16 stream is its own copy (zb is z), which the fused programs below write in place
        fused = zb is not z or lever("pair_bf16z")
        # no residual mask to apply: no padded token (the triangle mask is None), or `mask_at_mix` dropped it
        unmasked = pair_mask is None or pair_mask_c is None
        prev_k = None
        if REBLOCK_TAPED and ops.taping():
            import sys as _sys; _tt = _sys.modules["tt_bio.taped_ttnn"]
            merged = dict(ops._KERNEL_ENTRIES)
            need = False
            for kn in ("reblock_permute", "reblock_permute_back", "reblock_permute_gated"):
                if kn not in merged and kn in _tt.KERNELS:
                    merged[kn] = _tt.KERNELS[kn]
                    need = True
            if need:
                prev_k = ops.set_kernel_entries(merged)
        try:
            for sub, own_mask in subs:
                u = None
                if not own_mask and unmasked and fused and whole and lever("pair_tail"):
                    # no residual mask: the triangle's output tail adds into the pair stream in the same program,
                    # z and zb written in place. `trimul_t1_stats2`: tri_out's tail also writes the row statistics of
                    # the z tri_in's T1 then reads (zb is z on the bf16 stream), as outer_residual does for tri_out
                    tri = self.tri_out if sub is subs[0][0] else self.tri_in
                    st_out = None
                    if tri is self.tri_out and zb is z and lever("trimul_t1_stats2"):
                        B, n = int(z.shape[0]), int(z.shape[1])
                        st_out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n // 32, 64]), ttnn.float32,
                                                                ttnn.ROW_MAJOR_LAYOUT, z.device(), ttnn.DRAM_MEMORY_CONFIG)
                    if tri is self.tri_out and pending_or is not None:
                        u = tri(zb, pair_mask, stream32=z, stats=None, stats_out=st_out, outer_res=pending_or)
                        if tri.took_outer_res:
                            z_new = tri.outer_res_z
                            tri.outer_res_z = None
                            ttnn.deallocate(pending_or[0])
                            ttnn.deallocate(pending_or[1])
                            pending_or = None
                            z = zb = z_new
                        else:
                            # T1OR declined cleanly before allocating: run standalone outer_residual and retry tri_out.
                            if st_out is not None:
                                ttnn.deallocate(st_out)
                                st_out = None
                            pi, pj = pending_or
                            pending_or = None
                            both = outer_residual.outer_residual(z, pi, pj, stats_eps=1e-5 if lever("trimul_t1_stats") else None)
                            if both is not None:
                                if len(both) == 3:
                                    z, zb, stats = both
                                else:
                                    z, zb = both
                            else:
                                write, write_masked = self._write(xs, mask)
                                z, zb = _residual(z, write, rd, None if write_masked else pair_mask_c, low=self.dtype)
                            if zb is z and lever("trimul_t1_stats2"):
                                B, n = int(z.shape[0]), int(z.shape[1])
                                st_out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n // 32, 64]), ttnn.float32,
                                                                        ttnn.ROW_MAJOR_LAYOUT, z.device(), ttnn.DRAM_MEMORY_CONFIG)
                            u = tri(zb, pair_mask, stream32=z, stats=stats, stats_out=st_out)
                    else:
                        u = tri(zb, pair_mask, stream32=z, stats=stats, stats_out=st_out)
                    if stats is not None:
                        ttnn.deallocate(stats)   # read by this call alone: z moves on
                        stats = None
                    if st_out is not None:
                        if tri.took_residual and tri.stats_written:
                            stats = st_out
                        else:
                            ttnn.deallocate(st_out)
                    if tri.took_residual:
                        continue
                if stats is not None:
                    ttnn.deallocate(stats)   # z moves on without a reader of these
                    stats = None
                if own_mask and unmasked and self.tr_ws is not None and fused:
                    # the transition with no residual mask: its residual write rides the same program, in place
                    both = self._transition_block(zb, resid=z, pb=pb)
                    if both is not None:
                        z, zb = both
                        continue
                if u is None:
                    u = sub(zb)
                if zb is not z:
                    ttnn.deallocate(zb)
                z_new, zb = _residual(z, u, rd, None if own_mask else pair_mask_c,
                                      low=self.dtype)
                ttnn.deallocate(z)
                z = z_new
        finally:
            if prev_k is not None:
                ops.set_kernel_entries(prev_k)
        return z, zb


class _TrunkMasks(tuple):
    """6-tuple of device masks carrying optional uniform tail-padding width `tail_valid` (1..31)."""

    def __new__(cls, items, tail_valid: int | None = None):
        obj = super().__new__(cls, items)
        obj.tail_valid = tail_valid
        return obj


def _uniform_tail_valid(mask_host) -> int | None:
    """If every row in `[B, N]` is `[1..1, 0..0]` with `0 < N - real < 32`, return `real % 32` (1..31)."""
    if mask_host is None or mask_host.ndim != 2:
        return None
    n = int(mask_host.shape[1])
    if n < 32 or n % 32 != 0:
        return None
    m = mask_host.bool()
    counts = m.sum(dim=1)
    real = int(counts[0].item())
    if not (0 < n - real < 32) or not bool((counts == real).all()):
        return None
    if bool(m[:, :real].all()) and not bool(m[:, real:].any()):
        return real % 32
    return None


def trunk_masks(mask, device, dtype=ttnn.bfloat16, residual_dtype=None, elide=None, *, sharded: bool = False):
    """The device masks one trunk call reads, from a host [b, n] 0/1 token mask: the token mask
    [b, n, 1], the attention's additive [b, 1, n, n] pair mask, the pair mask as [b, n, n]
    (triangle multiplication) and [b, n, n, 1], then the token and [b, n, n, 1] pair masks again in
    `residual_dtype` for the residual streams (the same handles when that is `dtype`). Built once
    per stack call.

    With no padded token (`elide`, default `ELIDE_FULL_MASKS`) every mask is None: multiplying by
    ones and adding zeros changes no bit, and at 512 tokens those ops are ~20 ms of a 441 ms pass. The
    triangle multiplication's alone is 0.76 ms a call at 512 tokens (perf/rfd4/tri2/bench.py
    `mask:none`, bit-identical)."""
    m = mask.to(torch.float32)
    pair = m[:, :, None] * m[:, None, :]
    mm = (ttnn.ShardTensorToMesh(device, dim=0)
          if (sharded and getattr(device, "get_num_devices", lambda: 1)() > 1) else None)
    up = lambda t: ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT,  # noqa: E731
                                   device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                   **({"mesh_mapper": mm} if mm is not None else {}))
    if (ELIDE_FULL_MASKS if elide is None else elide) and bool((m == 1).all()):
        return _TrunkMasks((None, None, None, None, None, None), None)
    tok, pair_c = up(m[..., None]), up(pair[..., None])
    res = residual_dtype or dtype
    if res == dtype:
        res_tok, res_pair_c = tok, pair_c
    else:
        res_tok, res_pair_c = ttnn.typecast(tok, res), ttnn.typecast(pair_c, res)
    return _TrunkMasks(
        (tok, up(torch.where(pair.bool(), 0.0, NEG_INF)[:, None]), None if bool(m.all()) else up(pair),
         pair_c, res_tok, res_pair_c),
        _uniform_tail_valid(mask),
    )


#: The pair-biased SDPA's q chunk narrows until batch x heads x chunks fills the grid: at 512 tokens, batch 1, the
#: capped chunk of 256 ran 24 work units on 110 cores, 98.3 -> 64.8 us a call. q chunks split independent query rows,
#: so the output is bit-identical (torch.equal at every rung, perf/rfd4/tok512/sdpa_sweep.py).
SDPA_FILL = True

#: RFD4's levers per mode (`tenstorrent.model_levers`); TT_BIO_LEVERS overrides both when a harness grades a
#: set. `trimul_t1` runs the triangle multiplication's input layer_norm, gated projections and channel moves as
#: one kernel from 160 tokens (it declines below, where the trimul runs from L1): 15.0 -> 11.3 ms a call at 512
#: tokens, same float64 error (state/rfd4/bets/tri2.md).
#: `pair_mm` + `pair_mm_tr` put the pair transition on minimal_matmul (bf16, same float64 error, not the same
#: bits); `transition_b8` makes its weights and hidden bfp8; `trimul_gin` + `trimul_gin_w8` give the triangle
#: multiplication's in-projection bfp8 resident weights (state/rfd4/bets/bfp8.md). Default since a 30-design grade
#: at 512 tokens: designed-chain CA RMSD 2.1 A median (max 11.4) against a 52.5 A seed floor, oracle-free binder
#: grade PASS (state/rfd4/LAND4.md). `pair_block` runs the pair transition and its residual write as one program with
#: bfp8 weights where it serves (the composed levers are its fallback): 6.20 -> 3.85 ms a call at 512 tokens, error vs
#: float64 0.0116 -> 0.0101. `pair_tail` runs the triangle multiplication's output layer_norm, p_out, gate and residual
#: add into the float32 pair stream as one program from 160 tokens (needs trimul_t1; state/rfd4/bets/pairblock.md).
#: Default since the whole stack (these levers plus the pair built on the card) was graded as one at 512 tokens
#: (state/rfd4/LAND6.md). `trimul_t1_dram`: from 160 to 352 tokens the trimul ran from L1, where T1 and pair_tail
#: decline; on the DRAM path they serve. Paired trunk pass at 1350 MHz: 192 tokens 67.6 -> 61.2 ms, 224 105.3 -> 62.9,
#: 320 182.4 -> 109.8; 256 already ran on DRAM, 128 is below T1's floor (state/rfd4/bets/small.md).
#: `trimul_t1_psig` + `trimul_gin_hifi2` + `trimul_t1w8` run T1 as one launch at c_z 384 (bfp8 resident weights,
#: HiFi2, the gate sigmoid on the packer): paired trunk 40.6 -> 37.2 s a design at 512 tokens, 1.08-1.13x from 160
#: to 640 tokens (state/rfd4/bets/tri4.md). `pair_tail_small` brings pair_tail below 160 tokens, where T1 declines:
#: the chain keeps the input side and pair_tail reads its two operands from L1. Paired trunk pass at 1350 MHz: 128
#: tokens 28.58 -> 27.19 ms, 96 tokens 20.83 -> 20.34 ms; 30 designs at 128 PASS the binder grade (state/rfd4/bets/tri128.md).
#: `trimul_bres` + `trimul_bres_hifi2` run the triangle contraction on bmm_res (b[c] resident, whole channels per core)
#: at HiFi2 where ttnn's plan is the 2D multicast one (from 288 tokens on Blackhole; nothing changes at 256). Paired
#: on one chip at 1331 MHz: 31 designs at 512 tokens 41.30 -> 39.77 s (1.039x), trunk pass 1.087x at 384; the
#: designed chain moves 2.2 A median against a 38.1 A seed floor, binder grade PASS (state/rfd4/bets/tri5.md).
#: `pair_bf16z` carries the pair stream in bf16 between sublayers: outer_residual, pair_tail and pair_block read it and
#: write it in place, accumulating in fp32 and rounding once on the write, so z is half the bytes on every DRAM-bound
#: pair op. Paired traced trunk at 1325-1350 MHz: 512 tokens 1.20x, 256 tokens 1.14x; 31 designs at 512 tokens 40.66 ->
#: 34.85 s; the designed chain moves 3.3 A median against a 38.1 A seed floor, binder grade PASS (state/rfd4/bets/bf16z.md).
#: `trimul_t1b8`: T1 writes a and b as bfp8, so the contraction reads half the bytes. Paired traced trunk at 1350 MHz:
#: 512 tokens 26.48 -> 25.76 s a design (1.028x), 384 1.018x; at 256 pairing 8-row items would unbalance the cores,
#: so T1 keeps bf16 there (trimul_tail.t1_pair_free, bit-identical). 31 designs at 512: designed chain 2.24 A median
#: against a 38.8 A seed floor, binder grade PASS (state/rfd4/bets/t1s.md).
#: `pair_batch` runs the triangle multiplication on a sample batch as one call routed on the batch's pair rows (128
#: tokens at width 16 takes 512's route) where it ran one call per design; at width 1 it changes nothing. 128 tokens
#: at width 16: 4.34 -> 2.27 s/design on whole designs; the designed chain moves 0.07 A median against a 5.4 A seed
#: floor, binder grade PASS (state/rfd4/bets/b128.md).
#: `pair_block_hifi2` runs pair_block's two matmuls at HiFi2: the bfp8 weights keep every bit, the bf16 activation
#: loses its last mantissa bit. Paired traced trunk at 1350 MHz: 512 tokens 25.87 -> 24.32 s a design (1.064x), 256
#: tokens 1.041x. 31 designs at 512: designed chain 5.1 A median against a 38.8 A seed floor, binder grade PASS
#: (state/rfd4/bets/relu.md).
#: `trimul_t1g8` + `trimul_tail_hifi2`: T1 writes the gate g_out as bfp8 and the triangle tail reads it so, and the
#: tail's p GEMM runs at HiFi2 (its LayerNorm and epilogue keep the trunk's fidelity). Paired traced trunk at 1350 MHz:
#: 512 tokens 23.84 -> 23.17 s a design (1.029x), 384 1.024x, 256 1.032x. 31 designs at 512: designed chain 2.45 A
#: median against a 37.7 A seed floor, binder grade PASS (state/rfd4/bets/tri7.md).
#: `pair_bfp8z` (with `pair_bf16z`): the pair stream as bfloat8_b, each write packed (rounded to nearest) from the fp32
#: dest sum into 16-value blocks, so every z read or write is 1088 B a tile instead of 2048. Paired traced trunk:
#: 512 tokens 23.30 -> 22.09 s a design (1.055x, 1318 MHz), 384 1.047x, 256 1.073x. z rel RMS vs float64 0.053 (0.029
#: with a bf16 stream). 31 designs at 512: designed chain 8.9 A median against a 37.5 A seed floor, binder grade PASS
#: (state/rfd4/bets/z8.md). Unpadded calls only (`Trunk.pair_dtype`): a padded call keeps the bf16 stream.
#: `trimul_t1_fgate`: T1's gate a = p * sigmoid(g) fused in DST, p and g of a channel tile in one 2 x 2 matmul block and
#: never rounded to bf16 (unmasked calls at c_z 384). Paired traced trunk with pair_bfp8z: 512 tokens 22.15 -> 21.71 s
#: a design (1.021x, 1350 MHz, two readings), 384 1.022x, 256 1.036x. z rel RMS vs float64 unchanged (0.053 at 512).
#: 31 designs at 512: designed chain 2.50 A median against a 39.1 A seed floor, binder grade PASS (state/rfd4/bets/t1dm.md).
#: The token side: `tok_w8` runs the token transition and attention projections on bfp8 weights at HiFi2,
#: `tok_recycle_mm` the pair recycle projection on minimal_matmul (2072 -> 1416 us at 512), `dit_sigf32` every fused
#: sigmoid on the fp32-dest one. With SDPA_FILL, paired traced trunk at 1300-1350 MHz: 512 tokens 1.0147x, 224 1.025x,
#: 256 1.023x, 128 1.033x; whole design at 512 1.012x. z rel RMS vs float64 0.050 -> 0.052 at 512 and 224. 31 designs:
#: designed chain 5.7 A median against a 40.0 A seed floor at 512, 3.1 against 21.4 at 224, binder grade PASS at both
#: (state/rfd4/bets/tok512.md).
#: `mask_at_mix`: a padded call masks only where tokens mix (the attention keys, the triangle multiplication's a and
#: b), drops every per-token and per-pair residual mask and zeroes the pads once on the way out, so it runs the
#: unpadded call's fused programs. 620 real tokens in the 640 bucket: traced trunk 382.2 -> 202.2 ms a design a pass
#: (1.89x), whole design 71.8 -> 39.5 s (1.82x, 1250-1331 MHz). A no-op on an unpadded call. z rel RMS vs float64
#: 0.0175 -> 0.0195 padded. 31 designs at 620: designed chain 3.93 A median against a 25.7 A seed floor, binder grade
#: PASS (state/bat-lever.md).
#: `trimul_sig6`: the trimul kernels' gate sigmoid as a degree-6 polynomial instead of degree 8 (max |error| 7.4e-4
#: against 3.0e-4, about a third fewer SFPU instructions a gate), already default on four other models. On RFD4 at
#: PopVax's shape (9TH6-A + 120-mer, 620 tokens, thinking_medium): -1.26 s a design, WH paired A/B on one Galaxy
#: chip at 1000 MHz. 35 paired seeds, binder grade PASS on all five oracle-free columns, designed-chain CA RMSD
#: median 2.73 A against a two-seed floor of 27.28 A, ratio 0.100 against a 0.5 kill line (state/rfd4-3x.md).
#: `mask_at_mix_z8` is in both Wormhole sets: `--fast` has carried it since the 620-token grade below, and normal
#: takes it on the 336 b4 structural grade (state/rfn/WH-TAIL2.md, state/rfn/whtail2/abz_grade.json): 336 real
#: tokens in the 352 bucket at batch 4, counterbalanced ABBA on .108 at AICLK median 1000 MHz, 16.465 -> 15.679 s
#: a design (-0.786 s, 1.0501x, every cand cell 15.64-15.70 against every base cell 16.43-16.50), official
#: quality.py n=32 binder grade PASS (Rg KS d=0.125 p=0.9669 with a median delta of 0.148 A inside the 0.617 A
#: seed floor, ca_bond_outlier p=0.609, ca_clash p=1.0, 0 nonfinite, 32/32 unique both arms), designed-chain CA
#: RMSD median 5.498 A against a 28.035 A seed floor, ratio 0.196 against the 0.5 kill line, 32/32 under.
#: With `mask_at_mix` it lets a padded call
#: carry the bfloat8_b pair stream that `pair_bfp8z` otherwise gives an unpadded call only. 620 real tokens in the
#: 640 bucket:
#: whole design 82.923 -> 78.404 s (-4.52 s, 5.45 %), WH paired A/B back to back on one Galaxy chip
#: (UF-EV-A4-GWH02 card 15), AICLK median 1000 on every design. 35 paired seeds, binder grade PASS: radius of
#: gyration KS p 0.693 with a median delta of 0.222 A inside the 0.354 A two-seed floor, designed-chain CA RMSD
#: median 5.92 A against a 27.83 A floor, ratio 0.213 against a 0.5 kill line (state/rfd4-3x.md). An earlier grade
#: read this lever's RoG at p 0.040 before the two-seed floor existed; the regrade at 35 paired seeds is what stands.
#: What kept it out of normal until 2026-12-19 is that the trunk parity suite rejects it: at 100 real tokens in a 128 bucket the z
#: stream lands 4.632e-02 from the float64 reference against a bf16-mixed floor of 8.066e-03, 5.7x its floor, and
#: five more cases breach by 3.7-5.7x. The absolute bar passes in every one; it is the floor that is left behind,
#: which is the signal that the stream is no longer running the precision recipe the floor models.
#: The obvious guess -- a bfp8 tile shares an exponent across its block, so more pad should serve the real lanes
#: worse -- is WRONG, and a pad-fraction sweep on one chip says so. z error over its bf16-mixed floor, lever off
#: then on, bucket 128: 0.0 % pad 5.765 / 5.765, 3.1 % 1.955 / 5.776, 6.2 % 1.946 / 5.778, 12.5 % 1.922 / 5.741,
#: 21.9 % 1.899 / 5.743. One pad token costs what 28 cost. So the lever CANNOT be scoped by a pad-fraction
#: threshold, and PopVax's 620-in-640 is not a safe shape for it -- only a shape whose structural grade was not
#: sensitive to the loss. The cause is not located here and was not located by state/rfd4/bets/z8.md either,
#: which reached the same action from a different metric: gate a bfp8 pair stream off padded calls.
#: Note for whoever next touches this: at 0 % pad the two arms are identical at 5.765, because `pair_bfp8z`
#: already makes the stream bfp8 when nothing is padded. Main therefore ships ~5.77x this floor on every unpadded
#: call while the suite rejects the same 5.77x on a padded one. That asymmetry is unexplained. It is NOT a reason
#: to widen a floor or a bar -- the bar is what caught this lever -- but it is where the next look should start.
NORMAL_LEVERS = frozenset({"trimul_t1", "pair_mm", "pair_mm_tr", "transition_b8", "trimul_gin", "trimul_gin_w8",
                           "pair_block", "pair_tail", "trimul_t1_dram", "pair_bias_rms",
                           "pair_write_res", "trimul_t1_psig", "trimul_gin_hifi2", "trimul_t1w8", "pair_tail_small",
                           "trimul_bres", "trimul_bres_hifi2", "pair_bf16z",
                           "pair_tail_cm", "trimul_t1b8", "pair_batch", "pair_block_hifi2",
                           "trimul_t1g8", "trimul_tail_hifi2", "pair_bfp8z", "trimul_t1_fgate", "pair_x8", "pair_x8t",
                           "tok_recycle_mm", "dit_sigf32", "tok_w8", "mask_at_mix", "trimul_sig6", "pair_recycle",
                           "pair_bias_fuse"})
#: `pair_recycle` (graded on Wormhole below) on Blackhole: 512 tokens on one card, the default set with and without it,
#: 32 designs a side: binder grade PASS (Rg KS p 1.00), 20.75-20.83 -> 20.49 s a design at 1200-1206 MHz, 1.013x
#: (state/rfn/GRADE2.md 11).
#: `pair_bias_fuse` on Blackhole (`WS_PB_PAIR`, 64 B bias rows): 512 tokens batch 4 on one card, 32 designs a side:
#: binder grade PASS (Rg KS p 0.999), 20.046 -> 19.857 s a design (1.010x) at 1212-1225 vs 1231-1237 MHz
#: (state/rfn/GRADE2.md 14).
#: `--fast` on Blackhole runs the same set: its two extra levers were graded into the default (bet 23).
FAST_LEVERS = NORMAL_LEVERS
#: Blackhole default promotion (rfn-bh-promote, state/rfn/BH-PROMOTE.md): the 16 already-landed levers that
#: passed Blackhole binder grades in `rfn-bh-land` (V6 `ship`: Grade 5 n=64 p=0.8381) and `rfn-tokblock` (S3:
#: n=64 p=0.5518 vs `ship`). `tok_min_mm` stays OFF on Blackhole per D-rfn-263; `trimul_t1_stats` and
#: `trimul_t1_fgmask` stay Wormhole-only (regressed on Blackhole). `NORMAL_LEVERS` remains the arch-neutral
#: base set so Wormhole (`WH_NORMAL_LEVERS`, `WH_FAST_LEVERS`) and `test_rfd4_trunk_parity.py` do not drift.
BH_TOKEN_LEVERS = frozenset({
    "tok_exact_clean", "tok_cond_bcast", "tok_qkvg_packed", "tok_attn_mask_fused",
    "tok_rms_adaln_packed", "tok_min_mm_f16", "tok_mm2d",
    "tok_out_mm_gres", "tok_adaln_node_norm", "tok_fc_mm_gate",
})
BH_PROMOTE_LEVERS = frozenset({
    "pair_block_lofi", "trimul_t2pk", "trimul_t2_psig", "trimul_ln_fused",
    "trimul_t1b8_near", "trimul_t1_lofi",
}) | BH_TOKEN_LEVERS
#: Blackhole T1 stack (rfn-bh-t1, state/rfn/BH-T1.md): `t1_ln_nogb` and `trimul_t1_xn8` free 141,312 B of L1
#: on Blackhole (`1102336 -> 961024 B` unmasked), which unlocks `trimul_t1_wpair` (`T1_WPAIR=2`, bit-exact) and
#: `trimul_t1_gwrp4` (`T1_GATH_WR=2` + `T1_PAIR4=1`, bit-exact) inside the 0.85 L1 gate (`1204736 <= 1242496 B`
#: unmasked; masked 352 falls back cleanly to `wpair=2, pair4=0` at `1230336 B`). All four stay in `TRAIN_DROPS`.
BH_T1_LEVERS = frozenset({"t1_ln_nogb", "trimul_t1_xn8", "trimul_t1_wpair", "trimul_t1_gwrp4"})
#: Blackhole `pair_swiglu_ws` promotion (rfn-bh-pair-ws, state/rfn/BH-PAIR-WS.md): `pair_block_lofi_h2` (HiFi2
#: LN/PB, bf16 LN/PB temporaries with mean kept in fp32, fused var+rstd, baked 1/C tile, in-place cb_out aliasing,
#: and minimal srcA/srcB reconfigs). Overrides `pair_block_lofi` when both are present and stays in `TRAIN_DROPS`.
BH_PAIR_WS_LEVERS = frozenset({"pair_block_lofi_h2"})
#: Blackhole DRAM split-B `bmm_res` promotion (rfn-bh-bmm-res, state/rfn/BH-BMM-RES.md): `trimul_bres_bh_dram`
#: (balanced-NOC split-B kernels for `[4, 256, 512, 512]` `bfloat8_b`, bit-exact digest `dd62fed92c0e`,
#: `+2.06%` raw / `+2.90% @1350` mean on `qb2:0`). Scoped to `512 b4` `bfloat8_b`; stays in `TRAIN_DROPS`.
BH_BRES_DRAM_LEVERS = frozenset({"trimul_bres_bh_dram"})
#: Blackhole `trimul_t2pk` promotion (rfn-bh-t2 / rfn-bh-t2-promote, state/rfn/BH-T2-PROMOTE.md): `t2_ln_nogb`,
#: `t2_pk_mb4`, `t2_rt_alias`, `t2_pk_in1`. `t2_retile_batch` stays Wormhole-only (hurt BH 512 b4: 5.2195 vs
#: 4.9689 ms). `trimul_tail._t2_bh_retile_ok` gates all four levers to `retile > 8` (`S > 256`, i.e., `352 b4`
#: and `512 b4`) on Blackhole because clean `qb2:0` ABBA (`AICLK 1231..1275 MHz`) failed `>= 1.0%` on `256 b32`
#: (`-0.22% @1350`) and `128 b128` (`-0.45% @1350`), leaving `retile <= 8` on the exact `OLD_56` path.
BH_T2_LEVERS = frozenset({"t2_ln_nogb", "t2_pk_mb4", "t2_rt_alias", "t2_pk_in1"})
#: Blackhole `trimul_t2pk` v2 promotion (rfn-bh-t2-v2 / rfn-bh-t2-v2-promote, D-rfn-365, state/rfn/BH-T2-V2.md):
#: shape-scoped via `trimul_tail._t2_bh_retile_ok` and `_t2_bh_v2_hi_ok`. `t2_pk_all` removes the `retile > 8`
#: gate so `BH_T2_LEVERS` (`m4_pk1_lnb1`, `pk_in=1`, `T2_Z8_FP32=1`) run on `256 b32` (`+2.72% @1350`) and
#: `128 b128` (`+3.05% @1350`); `t2_pk_in2` + `t2_z8_fpu` (`m4_pk2_lnb1_z8off`) are gated to `retile > 8` (`512 b4`
#: `+2.63% @1350`, `352 b4`). Stays in `TRAIN_DROPS`, `UNGRADED_LEVERS`, and off Wormhole / arch-neutral sets.
BH_T2_V2_LEVERS = frozenset({"t2_pk_all", "t2_pk_in2", "t2_z8_fpu"})
#: Blackhole T1OR promotion (rfn-bh-t1-or-promote, D-rfn-341, state/rfn/BH-T1-OR.md): `trimul_t1_or` fuses
#: `outer_residual` into `tri_out`'s T1 prologue (auto-selecting `rb=2, pj_dbl=0, xc_bfp8=0` inside the 0.85 L1
#: gate). Stage 4 ABBA `@1350`: `512 b4 +2.81%`, `256 b32 +3.14%`, `128 b128 +2.72%`; `n=64` binder grade PASS.
#: Stays in `TRAIN_DROPS` and off Wormhole / arch-neutral sets.
BH_T1_OR_LEVERS = frozenset({"trimul_t1_or"})
#: Blackhole T1 v3 promotion (rfn-bh-t1-v3 / rfn-bh-t1-v3-promote, D-rfn-388, state/rfn/BH-T1-V3.md):
#: `trimul_t1_v3` adds `r4q2c2` (`ln_rfid=4, ln_qfid=2, ln_cfid=2`) and T1OR `wr_mode=2, zo_op=1` on top of
#: `trimul_t1_lut2z_c4`. `grade128 n=64` PASS 5/5 whole and chain B; ABBA `@1350`: `512 b4 +1.66%`,
#: `256 b32 +1.18%`, `128 b128 +0.83%`. Stays in `TRAIN_DROPS`, `UNGRADED_LEVERS`, and off Wormhole / arch-neutral sets.
BH_T1_V3_LEVERS = frozenset({"trimul_t1_v3"})
#: Blackhole token-track W8/bfp8/LoFi promotion (rfn-bh-tok-w8 / rfn-bh-tok-w8-promote, D-rfn-355,
#: state/rfn/BH-TOK-W8.md): `tok_mmgate_lofi_b8`, `tok_mmgres_bh_opt`, `tok_qkvg_bh_opt`, `tok_adaln_b8`.
#: `128 b128 l64` 3-pair ABBA `+2.05%` raw / `+1.70% @1350`, `n=64` & `n=128` binder grades PASS.
#: Stays in `TRAIN_DROPS` and off Wormhole / arch-neutral sets.
BH_TOK_W8_LEVERS = frozenset({
    "tok_mmgate_lofi_b8", "tok_mmgres_bh_opt", "tok_qkvg_bh_opt", "tok_adaln_b8",
})
BH_NORMAL_LEVERS = (
    NORMAL_LEVERS
    | BH_PROMOTE_LEVERS
    | BH_T1_LEVERS
    | BH_PAIR_WS_LEVERS
    | BH_T2_LEVERS
    | BH_T2_V2_LEVERS
    | BH_T1_OR_LEVERS
    | BH_T1_V3_LEVERS
    | BH_BRES_DRAM_LEVERS
    | BH_TOK_W8_LEVERS
)
BH_FAST_LEVERS = BH_NORMAL_LEVERS
#: The Wormhole token track (rfn-wh-token, state/rfn/WH-TOKEN2.md). Five levers that leave every step, recycle and
#: trunk pass the model does alone and cut what the token track spends around them. Tracing the step is not one of
#: them: host dispatch enqueues the ~3,568 ops of a depth-3 trunk call in 77-81 ms behind 381-1259 ms of device
#: work, so it is already hidden, and a captured trace only adds its input copy (measured +0.042 s a design at
#: 336 b4, +0.003 at 128 b8 -- both killed).
#: `tok_exact_clean`: a serving call that needs no pair output stops cloning and masking one, and the capture and
#: replay paths pass the same `need_pair=False`. -7.245 ms a trunk call at 336 b4, bit-exact.
#: `tok_qkvg_packed`: q, k, v and the gate come from one packed projection instead of four. Bit-exact.
#: `tok_attn_mask_fused`: the attention mask is applied inside the attention kernel from the tail-valid row, so the
#: 21 mask programs a call and their DRAM round trip disappear. -5.456 ms at 336 b4.
#: `tok_cond_bcast`: the 252 per-block adaLN and scale linears become 3 one-dimensional multicast linears over the
#: whole stack, with the gamma fold and the pre-sigmoid done once at load. -14.253 ms at 336 b4, -11.540 at 128 b8.
#: `tok_min_mm`: every token-track linear takes a per-shape minimal matmul program, no reshape. 170/170 linears a
#: trunk call served.
#: Together on one Galaxy chip at AICLK 1000 MHz, warm, synced, instrument off: trunk call 1257.8 -> 1226.3 ms at
#: 336 b4 (-0.473 s a design) and 380.4 -> 363.7 ms at 128 b8 (-0.126 s a design), rel L2 0.00182 / 0.00215 against
#: the same tree with the five off, cos 0.9999983 / 0.9999977. Whole design, counterbalanced ABBA on one chip at
#: 1000 MHz, 336 tokens batch 4: 19.390 against 19.920 s a design, -0.530 s (-2.66 %), base drift +0.025 s across
#: the hour. Binder grade at 336 tokens, 32 designs a side (state/rfn/WH-TOKEN2.md).
#: All five are inert while the tape is on (`ops.taping()`, or `training` for `tok_cond_bcast`), so training
#: numerics do not move and none of them belongs in TRAIN_DROPS.
WH_TOKEN_LEVERS = frozenset({"tok_exact_clean", "tok_qkvg_packed", "tok_attn_mask_fused",
                             "tok_cond_bcast", "tok_min_mm"})
#: The T1 stack, graded and timed as one stack (state/rfn/WH-T1.md). `trimul_t1_lofi`: T1's projection matmuls at
#: LoFi, LayerNorm held at HiFi4. `t1_ln_nogb`: T1's LayerNorm gamma is folded in float64 into the three projection
#: weights on host, so the kernel drops the gamma and beta circular buffers (48 KB of L1), their DRAM reads, the
#: row-0 broadcast and multicast, and the `* gamma` / `+ beta` in both halves of the triangle multiplication. It
#: applies only where the checkpoint's T1 LayerNorm bias is zero (`_t1_zero_ln_b`), which `nvidia/RFD4-Proteina`'s
#: is; a checkpoint with a bias keeps the old path. `trimul_t1_xn8`: the single-group `xn` circular buffer is
#: block-fp8 (192 -> 102 KB), halving its pack and unpack traffic across the 17 matmuls of a unit.
#: 336 tokens in the 352 bucket at AICLK 1000 MHz on `.108`, counterbalanced ABBA over 4 parts and 8 chips,
#: 32 designs an arm, no discarded batch: 16.477 -> 16.115 s a design (-0.362 s, 1.0224x). Official binder grade
#: PASS at n=32 (Rg KS d 0.094 p 0.999, CA bond outliers and clashes identical at 0, no non-finite coordinate,
#: CA RMSD median 5.03 A against a 27.19 A seed floor, 32/32 under). T1 itself goes 5.44 -> 5.08 s a design.
#: Against float64 the stack is 0.0228 rel RMS on T1's own outputs where HiFi2 base is 0.0156; `t1_ln_nogb` alone
#: is better than base (0.0130) because the fold happens in float64. `trimul_t1_wpair` (`T1_WPAIR=2`) replaces T1's
#: gather staging buffers with a pair-combined mantissa hold (gated by the L1 budget so `bfp8` 336/352 runs it and
#: `bf16` falls back): 336 b4 -0.440 s a design (1.030x, same-chip ABBA, 28/28 design digests bit-identical).
#: `trimul_t1_gwrp4` (`T1_GATH_WR=2` + `T1_PAIR4=1`, rfn-wh-t1rw, state/rfn/WH-T1RW.md): 336 b4 -0.2767 s a design
#: (1.0196x, AICLK 1000 MHz, 4/4 same-chip pairs, 36/36 design digests bit-identical).
WH_T1_LEVERS = frozenset({"trimul_t1_lofi", "t1_ln_nogb", "trimul_t1_xn8", "trimul_t1_wpair", "trimul_t1_gwrp4"})
#: Token-block fusion stack (S3, rfn-tokblock, state/rfn/TOKBLOCK.md): merges gated-residual epilogues into the
#: attention/transition output matmuls (`tok_out_mm_gres`), folds `node_norm` into the preceding adaLN program
#: (`tok_adaln_node_norm`), and fuses the transition's first matmul with the SwiGLU gate (`tok_fc_mm_gate`).
#: WH 336 b4 -0.1499 s a design (1.0102x, AICLK 1000 MHz, cross-chip digests identical, n=32 binder grade PASS).
#: Dropped in R4T training via `TRAIN_DROPS`.
WH_TOKBLOCK_LEVERS = frozenset({"tok_out_mm_gres", "tok_adaln_node_norm", "tok_fc_mm_gate"})
#: Wormhole `--fast` matches `WH_NORMAL_LEVERS` (mirroring `FAST_LEVERS = NORMAL_LEVERS` and
#: `BH_FAST_LEVERS = BH_NORMAL_LEVERS`). Previously it omitted `trimul_t1_stats`, `trimul_t1_fgmask`,
#: `trimul_t2_psig`, `trimul_t1b8_near`, and `pair_bias_fuse`, leaving `--fast` +4.25 s/d slower than normal at
#: 352 b4 (`17.3655` vs `13.1173 s/d`, `state/rfn/WH-PROMOTE.md`). All five are graded in `WH_NORMAL_LEVERS`
#: alongside `mask_at_mix_z8` (n=32 binder grade PASS, `state/rfn/WH-TAIL2.md`, `state/rfn/WH-PROMOTE.md`).
#: `rfd4_pair_init` (rfn-pair-init / rfn-wh-pair-init, state/rfn/WH-PAIR-INIT.md): single-pass on-card initial pair
#: kernel + static `PairPalette`, 336 b4 13.4307 -> 13.0065 s/d (-0.4242 s/d, 1.0326x, AICLK 1000 MHz, n=32 binder
#: grade PASS). Kept off Blackhole default (-0.52% at 512 b16 l2) and isolated from training via `TRAIN_DROPS` and
#: `not ops.taping()`.
#: `WH_NORMAL_LEVERS` adds `trimul_t1_stats`: outer_residual writes the LayerNorm row mean and
#: rstd of the z it emits, so the outgoing triangle multiplication's T1 skips its own reduction. `pair_bias_fuse`
#: (also in `NORMAL_LEVERS` for Blackhole, 64 B rows via `WS_PB_PAIR`): the pair transition also computes the next
#: group's pair biases from the z it writes (`pair_swiglu_ws.pb_eligible`). At the gapboard shape (336 tokens in the 352 bucket, thinking_medium,
#: b1): 28.505 -> 27.706 s a design (-2.8 %), WH paired A/B on one Galaxy chip at AICLK 1000, two rounds of 6 per
#: arm, every pair -0.76 to -0.78 s. T1's g vs float64: rel RMS 0.0129 against 0.0131 computing the stats in place.
#: The bias fusion is bit-equal to the separate bias program. 12 paired seeds: designed-chain CA RMSD median 2.33 A
#: against a 28.51 A seed floor, ratio 0.082 against the 0.5 kill line, no oracle-free column failed
#: (state/spd-m-rfd4-2.md).
#: `trimul_t1_fgmask`: a padded T1 keeps the folded gate, its gathers zero `a` where the 0/1 mask does. 336 tokens in
#: the 352 bucket on one Galaxy chip at 1000 MHz, same chip A/B: 27.75 -> 27.32 s a design at batch 1, trunk call
#: 1444.4 -> 1421.9 ms at batch 4. Masked `a` equals the unpadded fold with the mask's zeros, bit for bit. Graded as
#: a stack with the batched contraction, 32 designs at batch 4 against the batch 1 recipe: binder grade PASS, radius
#: of gyration KS p 0.97, CA RMSD median 2.51 A against a 28.1 A seed floor (state/rfn/WH-PAIR.md). Blackhole is
#: unmeasured.
#: `trimul_t2_psig`: the triangle tail's gate sigmoid runs on the packer thread beside the p GEMM. 336 tokens at
#: batch 4 on one Galaxy chip at 1000 MHz: 23.25 -> 22.52 s a design, tail kernel 7.32 -> 6.26 ms a call. Not
#: bit-identical; the tail's update against float64 moves from 0.0094 to 0.0070 rel RMS (state/rfn/WH-TAIL.md).
#: `trimul_t1b8_near`: T1 pairs its 8-row items, so a and b are bfp8, also where that costs the busiest core one item
#: in seven or more. On a Wormhole chip that is batch 1 at 352 and from 448 up, and most batched shapes from 224.
#: One Galaxy chip at 1000 MHz, same chip A/B: 336 tokens 22.22 -> 21.01 s a design at batch 4 and 25.81 -> 25.65 at
#: batch 1; one-seed smokes at 512 b1 (48.2 -> 44.8 s), 448 b1, 256 b4 and 224 b4 all run and win. Rounds a and b as
#: `trimul_t1b8` does. Binder grade PASS at 336, 32 designs a side at batch 1 and batch 4 (state/rfn/GRADE2.md 5, 6,
#: 8). Blackhole is unmeasured.
#: `pair_recycle`: a recycle's pair input (RMSNorm of the last z, its projection, the add into z_init) is one
#: program. Not bit-identical: nothing is rounded before the add. Graded as a stack with `trimul_t1b8_near`, 336
#: tokens, 32 designs a side: binder grade PASS at batch 1 and batch 4. Same chip at 1000 MHz, both levers: 25.29 ->
#: 24.89 s a design at batch 1, 21.43-21.62 -> 19.95-20.17 at batch 4 in four pairs (state/rfn/GRADE2.md 7, 9).
#: It is in `NORMAL_LEVERS`, so every set here carries it.
#: `trimul_t2pk` (bit-exact): T2 reads the contraction's channel-major output directly and re-tiles it with the
#: packer, skipping `permute_back_pk` where Mb >= 2 and unit balance >= 0.85 (352 b4). `trimul_ln_fused`: fuses
#: T1 and T2 LayerNorm reductions (`acc_to_dest` mean/var + `var+eps->rsqrt`) and in-DEST affine (state/rfn/WH-FUSE.md).
#: `pair_block_lofi`: `pair_block` with f64-folded LN affine (`LN_NO_GB`), `WS_RES_X` (`OG=4`, drops the extra `z`
#: read and fp32 residual unpack), packer hardware ReLU (`WS_PACK_RELU`), 4-tile LN and FPU 1-tile reductions
#: (`LN_BLK=4`, `LN_MMRED`, `LN_FAST_VAR`, `LN_FAST_MEAN`, `WS_PB_SQ1`, `WS_WFL`), LoFi `fc1`/`fc3` with bfp8 internal
#: activations (`WS_ACT8`), and HiFi4 kept on LN and pair bias. 336 tokens in the 352 bucket at 1000 MHz: counterbalanced
#: batch 4 19.570 -> 17.979 s a design (-1.591 s, 1.0885x), batch 1 24.027 -> 22.361 (-1.665 s, 1.0745x), cross-chip
#: determinism 4/4 bit-identical, 128 b8 / 256 b4 / 512 b1 smokes finite. Official n=32 binder grade PASS (Rg KS d=0.125
#: p=0.967, CA RMSD median 5.13 A against a 28.38 A seed floor, 32/32 under; state/rfn/WH-TRANSITION.md). `pair_block_fast`
#: (HiFi2 bf16, -1.116 s at b4, n=32 PASS) remains opt-in. Blackhole is graded separately.
#: `WH_T1_LEVERS` is the T1 stack above (-0.362 s a design at 336 b4, n=32 grade PASS, state/rfn/WH-T1.md).
#: `WH_T2_LEVERS` promotes the n=32-graded Wormhole `trimul_t2pk` stack (`t2_ln_nogb`, `t2_retile_batch`, `t2_sbw4`,
#: `t2_sig_lut2`, `t2_wh_h3_m4`; `t2_lofi` stays opt-in because it loses to HiFi4). On Wormhole, all five are scoped to
#: `bfloat8_b` residual `z` on RFD4's `(kt, nt) == (8, 12)` (`trimul_tail._t2_wh_z8_lever` / `_t2_wh_h3_m4_ok`) because
#: `bf16 z` regressed +0.5688 ms under `t2_ln_nogb` (screen v2, `state/rfn/WH-T2.md`), +0.3321 ms under
#: `t2_retile_batch`+`t2_sbw4` (`bf16_guard_check`), and +0.9409 ms under `t2_sig_lut2` (`state/rfn/WH-T2-V2.md`).
#: `t2_sig_lut2` and `t2_wh_h3_m4` are also scoped to `retile is not None` (`t2pk` only) because non-`t2pk` `512 b1`
#: regressed +1.2795 s/d (+4.00%) under `t2_sig_lut2`. `t2_wh_h3_m4` (`Mb=4` + `rt_alias`/`drop_var`/`mr_alias`/
#: `xc_p_alias` + `HiFi3` on `p` GEMM + `gpace=4/wpace=4`) cuts `336 b4` alternating ABBA `11.4757 -> 11.1532 s/d`
#: (-0.3225 s/d, 1.0289x, AICLK 1000 MHz), n=32 binder grade PASS 5/5 (`state/rfn/WH-T2-POST-LUT2.md`).
WH_T2_LEVERS = frozenset({"t2_ln_nogb", "t2_retile_batch", "t2_sbw4", "t2_sig_lut2", "t2_wh_h3_m4"})
#: Wormhole T1OR promotion (rfn-wh-t1-or-v2-promote, D-rfn-357, state/rfn/WH-T1-OR-V2.md): `trimul_t1_or` with
#: `T1_OR_WH_V2=True` (`r1_pj1_ov1_pd0_zo1`) cuts `336 b4` alternating ABBA `12.0239 -> 11.7613 s/d` (-0.2626 s/d,
#: 1.0223x, AICLK 1000 MHz), n=32 binder grade PASS whole + chain B. Stays in `TRAIN_DROPS` and `UNGRADED_LEVERS`.
WH_T1_OR_LEVERS = frozenset({"trimul_t1_or"})
#: Wormhole `tri_in` LUT2Z promotion (rfn-wh-t1-lut2z-triin-promote, D-rfn-369, state/rfn/WH-T1-LUT2Z-TRIIN.md):
#: `t1_lut2z_ns` enables pipelined `_gate_lut2z_rows_`, `sigpoly=4`, `nostall=True`, and `fgd=3` on WH `tri_in`
#: (`not use_or`, `stats is None`, `bfp8`, `wpair + pair4` within the 0.85 L1 gate). `336 b4` 3-pair alternating ABBA:
#: `design_s -0.1177 s/d` (`1.0103x`, wall `-0.1365 s/d`, `AICLK 1000 MHz`), `n=32` binder grade PASS whole + chain B.
#: Stays in `TRAIN_DROPS` and `UNGRADED_LEVERS` and off Blackhole / arch-neutral sets.
WH_T1_LUT2Z_LEVERS = frozenset({"t1_lut2z_ns"})
#: Wormhole pair-transition + T1 gather promotion (whx-rfd4-wh-default, the option-A ruling in
#: `state/whx/RULING-ASK-rfd4-target.md`): `pws_fcr_mm` (the graded `stack_mm_fcr`) and `t1_exp_swar`.
#: Measured together at `336 b8` on `.110` card 22, shared box, AICLK set 1000 MHz and sampled 888 to 933 MHz
#: (`state/whx/RFD4-W2.md` p40): `11.196 -> 10.907 s/design`. Accuracy, n=32 on the same tree: CA RMSD median
#: `9.186 A` against a `28.075 A` seed floor, 32/32 under floor, binder KS PASS, against `9.203 A` for the banked
#: arm. `pws_fcr_mm` is not bit-exact (fast rsqrt), so it is graded rather than digest-checked; `t1_exp_swar` is
#: bit-exact. Stays in `TRAIN_DROPS` and `UNGRADED_LEVERS` and off Blackhole / arch-neutral sets: the grade covers
#: RFD4 on Wormhole only, and both read sites sit in kernels every other model shares.
WH_PWS_T1_LEVERS = frozenset({"pws_fcr_mm", "t1_exp_swar"})
WH_NORMAL_LEVERS = (NORMAL_LEVERS | {"trimul_t1_stats", "trimul_t1_fgmask", "trimul_t2_psig", "trimul_t1b8_near",
                                     "pair_block_lofi", "pair_block_lofi_h2", "trimul_t2pk", "trimul_ln_fused",
                                     "mask_at_mix_z8", "rfd4_pair_init", "trimul_bres_wh_dram"}
                    | WH_TOKEN_LEVERS | WH_T1_LEVERS | WH_TOKBLOCK_LEVERS | WH_T2_LEVERS | WH_T1_OR_LEVERS
                    | WH_T1_LUT2Z_LEVERS | WH_PWS_T1_LEVERS)
WH_FAST_LEVERS = WH_NORMAL_LEVERS


#: Levers training leaves out (D43, state/r4t/rows/perf.md): every lever that serves at crop 256. With all on, the
#: no-update loss-parity arm put bb_ca over its D37 allowance on batches 00 and 07. Over 9 batches, every single
#: serving lever off and every pair with `transition_b8` still misses bb_ca or sequence_prediction somewhere; only
#: all five off passes both terms on all 9. The other 28 are digest-neutral at crop 256 and stay. Inference keeps
#: the full set: its grade is the design RMSD above.
#: B1 (r4t-bwd, default off): run non-final recycle cycles under `ops.suspend_tape()` ("fp32" or "bf16").
RECYCLE_SERVE = ""

TRAIN_DROPS = frozenset({"dit_sigf32", "pair_bf16z", "tok_recycle_mm", "tok_w8", "transition_b8",
                         "pair_block_fast", "pair_block_lofi", "pair_block_lofi_h2",
                         "trimul_t1_lofi", "t1_ln_nogb", "trimul_t1_xn8",
                         "trimul_t1_wpair", "trimul_t1_gwrp4", "trimul_t1_lut2z_c4", "trimul_t1_v3", "trimul_t1_or", "t1_lut2z_ns", "pws_fcr_mm", "t1_exp_swar", "trimul_bres_bh_dram", "trimul_bres_wh_dram", "rfd4_pair_init", "ae_fast_decoder", "cond_b1",
                         "trimul_t2pk", "trimul_t2_psig", "trimul_ln_fused", "trimul_t1b8_near",
                         "t2_ln_nogb", "t2_lofi", "t2_retile_batch", "t2_sbw4", "t2_pk_mb4", "t2_rt_alias", "t2_pk_in1", "t2_pk_in2", "t2_z8_fpu", "t2_pk_all", "t2_bh_v3", "t2_sig_lut2", "t2_wh_h3_m4", "trimul_bres_t2_fuse",
                         "tok_rms_adaln_packed", "tok_min_mm_f16", "tok_mm2d",
                         "tok_out_mm_gres", "tok_adaln_node_norm", "tok_fc_mm_gate",
                         "tok_mmgate_lofi_b8", "tok_mmgres_bh_opt", "tok_qkvg_bh_opt", "tok_adaln_b8"})


def mode_levers(training: bool = False) -> frozenset:
    """This process's RFD4 trunk lever set: the mode's set for this card's arch (less TRAIN_DROPS when
    `training`), or TT_BIO_LEVERS."""
    from ..tenstorrent import is_wormhole
    wh = is_wormhole()
    normal, fast = (WH_NORMAL_LEVERS, WH_FAST_LEVERS) if wh else (BH_NORMAL_LEVERS, BH_FAST_LEVERS)
    if training:
        normal, fast = normal - TRAIN_DROPS, fast - TRAIN_DROPS
    return model_levers(normal=normal, fast=fast)


#: A pass that starts on a bfloat8_b pair hands it to the first pair-bias program as it is. Off, the pass makes a
#: bfloat16 copy first (0.9 ms at 512 tokens), which only the composed bias path needs. Same bits either way.
BIAS_Z8 = True
#: A block's last residual write also makes the `dtype` copy the next block's sublayers read (`_residual` with
#: `low`), instead of a cast, an add and a second cast, and the pair update between them reads that copy instead
#: of casting its own: 33 programs fewer a pass. Same bits either way: the same sum, cast once.
CARRY_LOW = True
#: The pair recycle's projection reads the bfloat8_b norm output as it is. Off, it reads a bfloat16 copy made first
#: (0.9 ms at 512 tokens, 120 times a design). Same bits either way.
RECYCLE_Z8 = True


class Trunk(_TokLinMixin, Module):
    """`LocalLatentsTransformer._run_trunk` in inference: `nlayers` trunk blocks with a pair update
    after every `every_n`-th one but the last, run once per recycle.

    Each cycle starts from the initial states plus a projection of the previous cycle's,
    s_init + W_s rms(s) and z_init + W_z rms(z). On the first cycle the previous states are zero, so
    the projection is exactly zero (rms(0) = 0) and the cycle starts from the initial states as
    they are; nothing the model computes is skipped.

    `residual_dtype=ttnn.float32` keeps s and z in fp32 between sublayers, as the release
    inference config's `precision: bf16-mixed` does on a GPU (autocast runs the matmuls in bf16
    and leaves the residual adds in fp32). Over 6 recycles x 12 pair updates an all-bf16 pair stream
    drifts far from float64 even when every op is at its bf16 floor; see the parity test.

    `attn_fp32` is a training precision option (r4t D59): every block's q/k/v projections, q/k norms and
    attention run in float32 on float32 weights, and the attention output returns to `dtype` before the
    gate. Off, the build is the served one bit for bit.
    """

    #: What ran, counted rather than derived from the recycle schedule: per design, the trunk passes and
    #: trunk-block forwards of every call whose output `collect` read back. A call rerun after a device refusal
    #: counts once, a call that raised not at all. Host integers only: no device sync, nothing on the critical
    #: path. Replaced, never mutated in place, so the class default serves a stand-in trunk that never runs
    #: `__call__` and a bench that calls `run_pass` directly.
    _ran = (0, 0)
    #: Activation checkpointing under an autograd tape: ``None`` (auto) enables per-group
    #: ``ops.checkpoint_segment`` for all bias groups whenever ``batch > 1`` so multi-example
    #: micro-batches fit inside Blackhole 32 GB DRAM; ``True`` checkpoints all groups at any batch
    #: size; ``False`` or ``0`` disables it; ``"pair"`` checkpoints only the 7 ``PairUpdate``
    #: sublayers (keeping all ``TrunkBlock`` activations in DRAM to avoid ~61% of recompute);
    #: a positive ``int`` ``K`` checkpoints only the first ``K`` bias groups.
    grad_checkpoint: bool | int | str | None = None

    def __init__(self, state_dict, ckc, nlayers: int = 24, n_heads: int = 16, every_n: int = 2,
                 dtype=None, residual_dtype=None, pair_residual_dtype=None, training: bool = False,
                 attn_fp32: bool = False, matmul_fidelity: str | None = None, bfp8_mode: str = "none"):
        super().__init__(state_dict, ckc)
        if bfp8_mode not in ("none", "mlp", "trunk", "mlp_act", "trunk_act"):
            raise ValueError(f"unknown bfp8_mode {bfp8_mode!r}")
        self.dtype = dtype or ttnn.bfloat16
        self.residual_dtype = residual_dtype or self.dtype
        self.nlayers = nlayers
        self.mm_ckc = _with_fidelity(ckc, matmul_fidelity)
        self.bfp8_mode = bfp8_mode
        account_state.register(self.drop)
        self._levers = mode_levers(training)
        self.pair_residual_dtype = pair_residual_dtype or (
            (ttnn.bfloat8_b if "pair_bfp8z" in self._levers else ttnn.bfloat16) if "pair_bf16z" in self._levers
            else self.residual_dtype)
        with lever_scope(self._levers):   # a lever that picks a stored dtype is read at build
            self.blocks = [TrunkBlock(self.scope(f"transformer_layers.{i}"), ckc, n_heads, dtype=self.dtype,
                                      residual_dtype=self.residual_dtype,
                                      attn_dtype=ttnn.float32 if attn_fp32 else None,
                                      mm_ckc=self.mm_ckc, bfp8_mode=bfp8_mode)
                           for i in range(nlayers)]
            self.pair_updates = {i: PairUpdate(self.scope(f"pair_update_layers.{i}"), ckc, dtype=self.dtype,
                                               residual_dtype=self.pair_residual_dtype,
                                               mm_ckc=self.mm_ckc, bfp8_mode=bfp8_mode)
                                 for i in range(nlayers - 1) if i % every_n == 0}
        ident = lambda x: x  # noqa: E731
        self.s_norm = self.torch_to_tt("s_cycle_norm.weight", transform=ident, dtype=self.dtype)
        self.s_proj = self.torch_to_tt("s_cycle_proj.weight", dtype=self.dtype)
        self.z_norm = self.torch_to_tt("z_cycle_norm.weight", transform=ident, dtype=self.dtype)
        self.z_proj = self.torch_to_tt("z_cycle_proj.weight", dtype=self.dtype)
        #: `pair_recycle`: the z norm weight folded into the z projection, for the one-program recycle
        self.z_fused = (pair_recycle.weight(self.weights["z_cycle_norm.weight"], self.weights["z_cycle_proj.weight"],
                                            self.device) if "pair_recycle" in self._levers else None)
        # The blocks between two pair updates read the same z, so their pair biases are one
        # stacked projection: [[0], [1, 2], [3, 4], ..., [23]] at every_n 2.
        self.bias_groups, group = [], []
        for i in range(nlayers):
            group.append(i)
            if i in self.pair_updates or i == nlayers - 1:
                self.bias_groups.append(group)
                group = []
        mhas = [blk.mhba.mha for blk in self.blocks]
        self.n_heads, self.head_dim = n_heads, mhas[0].head_dim
        self.bias_ws = [ttnn.from_torch(torch.cat([mhas[i].bias_w_host for i in g], dim=1), dtype=self.dtype,
                                        layout=ttnn.TILE_LAYOUT, device=self.device)
                        for g in self.bias_groups]
        self._group_at = {g[0]: k for k, g in enumerate(self.bias_groups)}
        # pair_bias_rms: each group's biases as one program from zb (RMSNorm, projection, head-first layout, split)
        self.bias_wts = None
        if "pair_bias_rms" in self._levers:
            self.bias_wts = [dit_pair_bias.rms_weight([mhas[i].bias_w_host for i in g], self.device)
                             for g in self.bias_groups]
        self._all_adaln_gw = self._all_adaln_gb = self._all_adaln_bw = None
        self._all_scale_w = self._all_scale_b = None
        self._cond_wt = 0
        if "tok_cond_bcast" in self._levers and not training and self.dtype == ttnn.bfloat16:
            adaln_gws, adaln_gbs, adaln_bws, scale_ws, scale_bs = [], [], [], [], []
            c_out = int(self.blocks[0].mhba.adaln.weights["to_gamma.0.weight"].shape[0])
            if c_out % 32 == 0 and c_out <= 1024:
                for blk in self.blocks:
                    for sub in (blk.mhba, blk.transition):
                        ad = sub.adaln
                        w = ad.weights["norm_cond.weight"].to(torch.float32)
                        gw = (ad.weights["to_gamma.0.weight"].to(torch.float32) * w).t()
                        bw = (ad.weights["to_beta.weight"].to(torch.float32) * w).t()
                        gb = ad.weights["to_gamma.0.bias"].to(torch.float32)
                        adaln_gws.append(gw)
                        adaln_gbs.append(gb)
                        adaln_bws.append(bw)
                        sc = sub.scale_output
                        scale_ws.append(sc.weights["to_adaln_zero_gamma.0.weight"].to(torch.float32).t())
                        scale_bs.append(sc.weights["to_adaln_zero_gamma.0.bias"].to(torch.float32))
                self._all_adaln_gw = ttnn.from_torch(
                    torch.cat(adaln_gws, dim=1).contiguous(),
                    dtype=self.dtype, layout=ttnn.TILE_LAYOUT, device=self.device,
                )
                self._all_adaln_gb = ttnn.from_torch(
                    torch.cat(adaln_gbs, dim=0).contiguous(),
                    dtype=self.dtype, layout=ttnn.TILE_LAYOUT, device=self.device,
                )
                self._all_adaln_bw = ttnn.from_torch(
                    torch.cat(adaln_bws, dim=1).contiguous(),
                    dtype=self.dtype, layout=ttnn.TILE_LAYOUT, device=self.device,
                )
                self._all_scale_w = ttnn.from_torch(
                    torch.cat(scale_ws, dim=1).contiguous(),
                    dtype=self.dtype, layout=ttnn.TILE_LAYOUT, device=self.device,
                )
                self._all_scale_b = ttnn.from_torch(
                    torch.cat(scale_bs, dim=0).contiguous(),
                    dtype=self.dtype, layout=ttnn.TILE_LAYOUT, device=self.device,
                )
                self._cond_wt = c_out // 32

    def _cond_lin(self, x, w, b, *, activation=None):
        """Packed conditioning projection `[U, 32, K] @ [K, total_D]` via 1D `mcast_in0=True` across all cores."""
        u = int(x.shape[0])
        k = int(x.shape[-1])
        n = int(w.shape[-1])
        x2 = ttnn.reshape(x, (1, 1, u * 32, k))
        dev = x.device()
        gs = dev.compute_with_storage_grid_size()
        gx, gy = int(gs.x), int(gs.y)
        ncores = gx * gy
        kt = k // 32
        nt = n // 32
        pm = u
        pn = math.ceil(nt / ncores)
        kb = 4 if (kt % 4 == 0 and pm <= 4) else (2 if kt % 2 == 0 else 1)
        l1_est = (2 * pm * kb + 2 * kb * pn + pm * pn + pn) * 2048
        ckc = self.mm_ckc
        if l1_est <= 780_000:
            cap = 4 if getattr(ckc, "fp32_dest_acc_en", True) else 8
            sh, sw = _dest_subblock(pm, pn, cap)
            if activation == "sigmoid":
                sig = mm_sigmoid(ckc)
                fused_act = sig if isinstance(sig, ttnn.UnaryWithParam) else ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID)
            else:
                fused_act = None
            pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                in0_block_w=kb,
                out_subblock_h=sh,
                out_subblock_w=sw,
                out_block_h=pm,
                out_block_w=pn,
                per_core_M=pm,
                per_core_N=pn,
                fuse_batch=True,
                fused_activation=fused_act,
                mcast_in0=True,
            )
            return ttnn.linear(x2, w, bias=b, dtype=self.dtype, program_config=pc, compute_kernel_config=ckc)
        return ttnn.linear(x2, w, bias=b, dtype=self.dtype, activation=activation,
                           core_grid=ttnn.CoreGrid(y=gy, x=gx), compute_kernel_config=ckc)

    def pack_conds_host(self, conds, mask, device, *, padded: bool = False):
        """If every unmasked token in each batch item shares the same conditioning row, upload ONE
        packed `[depth * B_eff, 32, dim_cond]` bf16 tensor instead of `depth` full `[B, N, dim_cond]`
        tensors. Returns `(c_tt, (depth, b_eff))` or `None` if any residue varies."""
        if getattr(self, "_all_adaln_gw", None) is None or ops.taping() or not conds:
            return None
        mb = mask.bool()
        mb_bcast = mb.ndim == 2 and mb.stride(0) == 0
        mb_all = bool((mb[:1] if mb_bcast else mb).all())
        if (padded or not mb_all) and "mask_at_mix" not in getattr(self, "_levers", ()):
            return None
        if not bool((mb[:1, 0] if mb_bcast else mb[:, 0]).all()):
            return None
        same_b = True
        for c in conds:
            if c.ndim != 3 or int(c.shape[1]) < 1:
                return None
            if c.shape[0] > 1 and c.stride(0) == 0 and (mb_all or mb_bcast):
                c_chk = c[:1]
                mb_chk = mb[:1] if mb_bcast else mb
            else:
                c_chk = c
                mb_chk = mb
            ref = c_chk[:, :1, :]
            if mb_all:
                if not bool(torch.equal(c_chk, ref.expand_as(c_chk))):
                    return None
            else:
                if not bool(((c_chk == ref) | (~mb_chk[..., None])).all()):
                    return None
            if same_b and int(c_chk.shape[0]) > 1 and not bool(torch.equal(ref, ref[:1].expand_as(ref))):
                same_b = False
        b_eff = 1 if same_b else int(conds[0].shape[0])
        rows = [c[:1, :1, :] if same_b else c[:, :1, :] for c in conds]
        c_pack = torch.cat(rows, dim=0).expand(-1, 32, -1).contiguous()
        c_tt = upload(c_pack.to(torch.float32), dtype=self.dtype, device=device)
        return c_tt, (len(conds), b_eff)

    @staticmethod
    def _masked(out, mask_scaled):
        masked = [ttnn.add(t, mask_scaled) for t in out]
        for t in out:
            ttnn.deallocate(t)
        return masked

    def _bias_fused(self, k, zb, mask_scaled) -> bool:
        """Whether group `k`'s biases come from `zb` as one `rms_pair_bias` program."""
        return (self.bias_wts is not None and (mask_scaled is None or lever("mask_at_mix"))
                and dit_pair_bias.rms_eligible(zb, self.bias_wts[k]))

    def _group_biases_taped_rms(self, k, zb, mask_scaled):
        """Taped `dit_pair_bias.rms_pair_bias` for group `k`: 4.3x faster fwd/ckpt than unfused
        `rms_norm + linear + permute + slice`, with exact VJP routed to `(zb, self.bias_ws[k])`."""
        import sys as _sys; ag = _sys.modules["tt_bio.autograd"]; from .. import lnbw as _lnbw
        g = self.bias_groups[k]
        n_out = len(g)
        zb_t = ag._wrap(zb)
        w_t = ag._wrap(self.bias_ws[k])
        zb_v = zb_t.value
        wt_v = getattr(self.bias_wts[k], "value", self.bias_wts[k])
        ckc = self.compute_kernel_config
        with ops.suspend_tape():
            outs_v = dit_pair_bias.rms_pair_bias(
                zb_v, wt_v, EPS, self.n_heads, n_out=n_out, fidelity=ckc.math_fidelity,
            )
            if mask_scaled is not None:
                ms_v = getattr(mask_scaled, "value", mask_scaled)
                masked_v = [ttnn.add(t, ms_v) for t in outs_v]
                for t in outs_v:
                    ttnn.deallocate(t)
                outs_v = masked_v
        if not (zb_t.requires_grad or w_t.requires_grad):
            return [ag.Tensor(o, requires_grad=False) for o in outs_v]

        grads = [None] * n_out
        rem = [n_out]
        bwcfg = ag.precise_config()

        def _make_for(idx):
            def make():
                def bw(g_in):
                    rem[0] -= 1
                    if rem[0] > 0:
                        grads[idx] = ttnn.clone(g_in)
                        return
                    grads[idx] = g_in
                    if n_out == 1:
                        db_hn = grads[0]
                        own_hn = False
                    else:
                        db_hn = ttnn.concat(grads, dim=1)
                        own_hn = True
                        for j, gt in enumerate(grads):
                            if j != idx and gt is not None and gt.is_allocated():
                                ttnn.deallocate(gt)
                    grads[:] = [None] * n_out
                    mid = ttnn.transpose(db_hn, -3, -2)
                    db = ttnn.transpose(mid, -2, -1)
                    ttnn.deallocate(mid)
                    if own_hn:
                        ttnn.deallocate(db_hn)
                    zn = ttnn.rms_norm(zb_v, epsilon=EPS, compute_kernel_config=bwcfg)
                    if w_t.requires_grad:
                        dw = ag._matmul(ag._flat2d(zn), ag._flat2d(db),
                                        transpose_a=True, compute_kernel_config=bwcfg)
                        w_t.add_grad(dw)
                    ttnn.deallocate(zn)
                    if zb_t.requires_grad:
                        w_v = w_t.value
                        dzn = ag._via2d(db, lambda v: ag._matmul(v, w_v, transpose_b=True,
                                                                 compute_kernel_config=bwcfg))
                        dzb = _lnbw.layer_norm_bw(zb_v, dzn, None, EPS, center=False)
                        ttnn.deallocate(dzn)
                        zb_t.add_grad(dzb)
                    ttnn.deallocate(db)
                return bw
            return make

        return [ag._tape(outs_v[j], [zb_t, w_t], _make_for(j), reads=(0, 1)) for j in range(n_out)]

    def _group_biases(self, k, zb, mask_scaled):
        """The pre-scaled [b, heads, n, n] pair bias of every block in `bias_groups[k]`."""
        g = self.bias_groups[k]
        fid = self.compute_kernel_config.math_fidelity
        if not ops.taping() and mask_scaled is None and self._bias_fused(k, zb, mask_scaled):
            return dit_pair_bias.rms_pair_bias(zb, self.bias_wts[k], EPS, self.n_heads, n_out=len(g),
                                               fidelity=fid)
        from . import trunk_bias_fused as _tbf
        if _tbf.GB_FUSED and getattr(self, "bias_ws", None) is not None and (BIAS_RMS_TAPED or not ops.taping()):
            out = _tbf.group_biases(zb, self.bias_ws[k], self.n_heads, len(g), EPS,
                                    mask_scaled=mask_scaled, fidelity=fid)
            if out is not None:
                return out
        if self._bias_fused(k, zb, mask_scaled):
            out = dit_pair_bias.rms_pair_bias(zb, self.bias_wts[k], EPS, self.n_heads, n_out=len(g),
                                              fidelity=fid)
            return out if mask_scaled is None else self._masked(out, mask_scaled)
        if (BIAS_RMS_TAPED and ops.taping() and self.bias_wts is not None
                and (mask_scaled is None or lever("mask_at_mix"))):
            zb_raw = getattr(zb, "value", zb)
            wt_raw = getattr(self.bias_wts[k], "value", self.bias_wts[k])
            with ops.untaped_kernel():
                ok = dit_pair_bias.rms_eligible(zb_raw, wt_raw)
            if ok:
                return self._group_biases_taped_rms(k, zb, mask_scaled)
        both = pair_biases(zb, self.bias_ws[k], mask_scaled, self.compute_kernel_config, self.dtype)
        if len(g) == 1:
            return [both]
        b, _, n, m = (int(d) for d in both.shape)
        h = self.n_heads
        out = [ttnn.slice(both, (0, j * h, 0, 0), (b, (j + 1) * h, n, m)) for j in range(len(g))]
        ttnn.deallocate(both)
        return out

    def _recycle(self, init, prev, norm_w, proj_w, res_dtype, low=None):
        """init + proj(norm(prev)) in `res_dtype`. With `low` (a float32 stream) it returns `(out, out in low)`
        from one residual write, the copy the next pass's pair bias reads, instead of an add and a cast."""
        if (proj_w is self.z_proj and self.z_fused is not None and low is None and prev.dtype == res_dtype
                and lever("pair_recycle") and pair_recycle.eligible(prev, init, self.z_fused)):
            return pair_recycle.pair_recycle(prev, init, self.z_fused, EPS, self.compute_kernel_config.math_fidelity)
        pv = ttnn.typecast(prev, self.dtype) if (ops.taping() and prev.dtype == ttnn.bfloat8_b) else prev
        h = _rms(pv, norm_w, self.compute_kernel_config)
        if pv is not prev:
            ttnn.deallocate(pv)
        mm = lever("tok_recycle_mm")   # None where the contraction is not one K block (the 768-wide single recycle)
        p = None
        if mm and RECYCLE_Z8 and h.dtype == ttnn.bfloat8_b:   # the projection unpacks the norm output itself
            p = _pair_proj_minimal_matmul(h, proj_w, self.compute_kernel_config, self.dtype, x8=True)
        if p is None:
            hb = _as(h, self.dtype)
            if hb is not h:
                ttnn.deallocate(h)
            h = hb
            p = _pair_proj_minimal_matmul(h, proj_w, self.compute_kernel_config, self.dtype) if mm else None
            if p is None:
                p = self._lin(h, proj_w, dtype=self.dtype)
        ttnn.deallocate(h)
        if low is not None or (res_dtype == ttnn.bfloat16 and lever("pair_bf16z")):   # rounded to even
            return _residual(init, p, res_dtype, low=low)
        if res_dtype == ttnn.bfloat8_b:   # pair_bfp8z: the sum rounded once into the blocks, not p first
            out = ttnn.add(init, p, dtype=res_dtype)
            ttnn.deallocate(p)
            return out
        pr = _as(p, res_dtype)
        if pr is not p:
            ttnn.deallocate(p)
        out = ttnn.add(init, pr)
        ttnn.deallocate(pr)
        return out

    def run_pass(self, s, z, cond, masks, zb=None, *, keep_inputs: bool = False, cond_ctx=None):
        """One trunk pass. Consumes `s` and `z` (frees them unless `keep_inputs`) and returns the new pair. `zb`, when given, is
        z's `dtype` copy, made by whoever wrote z, and is consumed too."""
        s_keep = s if keep_inputs else None
        z_keep = z if keep_inputs else None
        mask, bias_mask, pair_mask, pair_mask_c, res_mask, res_pair_mask_c = masks
        if mask is not None and lever("mask_at_mix"):
            # Only the attention (over keys) and the triangle multiplication (over the third token) mix tokens; both
            # keep their masks. Every other op is per token or per pair, so a padded token cannot reach a real one
            # through it, and the residual masks go: the pass runs the unpadded path's fused programs.
            mask = pair_mask_c = res_mask = None
        ckc = self.compute_kernel_config
        cn = None if cond_ctx is not None else _rms(cond, None, ckc)  # every adaptive norm of the pass reads rms0(cond)
        n_groups = len(self.bias_groups)
        ckpt_count = 0
        pair_ckpt = False
        pair_full_groups = 0
        if ops.taping():
            gc = self.grad_checkpoint
            if isinstance(gc, str) and (gc.lower() == "pair" or gc.lower().startswith(("pair:", "pair_"))):
                from . import trunk_ckpt as _tc
                plan = _tc.parse_pair_ckpt_spec(
                    gc, n_groups=n_groups, n_pu=len(self.pair_updates), micro_bs=int(s.shape[0]),
                )
                if plan is not None:
                    return _tc.run_pass_pair_plan(self, s, z, cond, cn, masks, zb, plan)
                pair_ckpt = True
            elif gc is None:
                ckpt_count = n_groups if int(s.shape[0]) > 1 else 0
            elif isinstance(gc, bool):
                ckpt_count = n_groups if gc else 0
            else:
                ckpt_count = max(0, min(int(gc), n_groups))
        if ckpt_count > 0 or pair_ckpt:
            if zb is not None and zb is not z:
                ttnn.deallocate(zb)
            full_groups = ckpt_count if ckpt_count > 0 else pair_full_groups
            for k, g in enumerate(self.bias_groups):
                pu = self.pair_updates.get(g[-1])
                if k < full_groups or not pair_ckpt:
                    def _run_group(s_in, z_in, cond_in, cn_in, *, _k=k, _g=g, _pu=pu):
                        ms_ = None if bias_mask is None else ttnn.multiply(bias_mask, self.head_dim ** 0.5)
                        direct_ = BIAS_Z8 and z_in.dtype == ttnn.bfloat8_b and self._bias_fused(_k, z_in, ms_)
                        zb_ = z_in if direct_ else _as(z_in, self.dtype)
                        biases_ = self._group_biases(_k, zb_, ms_)
                        s_cur, low_ = s_in, None
                        for j_idx, bi in enumerate(_g):
                            bias_ = biases_.pop(0)
                            carry_ = CARRY_LOW and (j_idx + 1 < len(_g) or _pu is not None)
                            s_next = self.blocks[bi](
                                s_cur, zb_, cond_in, mask, bias_mask, res_mask,
                                cn=cn_in, bias=bias_, low=low_, carry=carry_,
                            )
                            s_next, low_ = s_next if carry_ else (s_next, None)
                            ttnn.deallocate(bias_)
                            if s_cur is not s_in:
                                ttnn.deallocate(s_cur)
                            s_cur = s_next
                        if _pu is not None:
                            z_next, zb_next = _pu.run(s_cur, z_in, mask, pair_mask, pair_mask_c, pb=None, xs=low_)
                            if zb_next is not z_next:
                                ttnn.deallocate(zb_next)
                            if zb_ is not z_in:
                                ttnn.deallocate(zb_)
                            if low_ is not None:
                                ttnn.deallocate(low_)
                            if ms_ is not None:
                                ttnn.deallocate(ms_)
                            return s_cur, z_next
                        if zb_ is not z_in:
                            ttnn.deallocate(zb_)
                        if low_ is not None:
                            ttnn.deallocate(low_)
                        if ms_ is not None:
                            ttnn.deallocate(ms_)
                        return s_cur

                    if k < full_groups:
                        out_g = ops.checkpoint_segment(_run_group, s, z, cond, cn)
                    else:
                        out_g = _run_group(s, z, cond, cn)
                        ttnn.deallocate(s)
                        if pu is not None:
                            ttnn.deallocate(z)
                    if pu is not None:
                        s, z = out_g
                    else:
                        s = out_g
                else:
                    # Pair-only checkpointing for group k: checkpoint _group_biases + PairUpdate
                    # (the large [B, N, N, C] pair activations), keeping TrunkBlocks un-checkpointed
                    # in DRAM (~0.12 GB/block) to avoid recomputing ~61% of trunk forward.
                    def _run_biases(z_in, *, _k=k):
                        ms_ = None if bias_mask is None else ttnn.multiply(bias_mask, self.head_dim ** 0.5)
                        direct_ = BIAS_Z8 and z_in.dtype == ttnn.bfloat8_b and self._bias_fused(_k, z_in, ms_)
                        zb_ = z_in if direct_ else _as(z_in, self.dtype)
                        biases_ = self._group_biases(_k, zb_, ms_)
                        if zb_ is not z_in:
                            ttnn.deallocate(zb_)
                        if ms_ is not None:
                            ttnn.deallocate(ms_)
                        return tuple(biases_) if len(biases_) > 1 else biases_[0]

                    b_out = ops.checkpoint_segment(_run_biases, z)
                    biases_ = list(b_out) if len(g) > 1 else [b_out]
                    low_ = None
                    for j_idx, bi in enumerate(g):
                        bias_ = biases_.pop(0)
                        carry_ = CARRY_LOW and (j_idx + 1 < len(g))
                        s_next = self.blocks[bi](
                            s, None, cond, mask, bias_mask, res_mask,
                            cn=cn, bias=bias_, low=low_, carry=carry_,
                        )
                        s_next, low_ = s_next if carry_ else (s_next, None)
                        ttnn.deallocate(bias_)
                        ttnn.deallocate(s)
                        s = s_next
                    if low_ is not None:
                        ttnn.deallocate(low_)
                    if pu is not None:
                        def _run_pu(s_in, z_in, *, _pu=pu):
                            z_next, zb_next = _pu.run(s_in, z_in, mask, pair_mask, pair_mask_c, pb=None, xs=None)
                            if zb_next is not z_next:
                                ttnn.deallocate(zb_next)
                            return z_next

                        z_next = ops.checkpoint_segment(_run_pu, s, z)
                        ttnn.deallocate(z)
                        z = z_next
                self._ran = (self._ran[0], self._ran[1] + len(g))
            self._ran = (self._ran[0] + 1, self._ran[1])
            return s, z
        attn_mask_fused = (
            bias_mask is not None
            and lever("tok_attn_mask_fused")
            and not ops.taping()
            and _attn_fused.ATTN_FUSED
        )
        tail_valid = getattr(masks, "tail_valid", getattr(self, "_tail_valid", None)) if attn_mask_fused else None
        mha_mask = (tail_valid if tail_valid is not None else bias_mask) if attn_mask_fused else None
        mask_scaled = None if (bias_mask is None or attn_mask_fused) else ttnn.multiply(bias_mask, self.head_dim ** 0.5)
        if zb is None:
            # The first group's pair bias reads z. The fused bias program unpacks a bfloat8_b pair (`pair_bfp8z`)
            # itself, as it does for every later group, so only the composed path needs the `dtype` copy.
            direct = BIAS_Z8 and z.dtype == ttnn.bfloat8_b and self._bias_fused(0, z, mask_scaled)
            zb = z if direct else _as(z, self.dtype)
        biases, made, low = [], None, None
        fuse = (self.bias_wts is not None and lever("pair_bias_fuse")
                and (mask_scaled is None or lever("mask_at_mix")))
        for i, block in enumerate(self.blocks):
            if i in self._group_at:
                if made is not None:   # `pair_bias_fuse`: the transition before this block made them
                    biases = made if mask_scaled is None else self._masked(made, mask_scaled)
                    made = None
                else:
                    biases = self._group_biases(self._group_at[i], zb, mask_scaled)
            bias = biases.pop(0)
            carry = CARRY_LOW and i + 1 < len(self.blocks)
            blk_ctx = (*cond_ctx, 2 * i, self._cond_wt) if cond_ctx is not None else None
            s_new = block(s, zb, cond, mask, bias_mask, res_mask, cn=cn, bias=bias, low=low, carry=carry,
                          attn_mask=mha_mask, cond_ctx=blk_ctx)
            s_new, low = s_new if carry else (s_new, None)
            self._ran = (self._ran[0], self._ran[1] + 1)
            ttnn.deallocate(bias)
            if s is not s_keep:
                ttnn.deallocate(s)
            s = s_new
            pu = self.pair_updates.get(i)
            if pu is not None:
                k = self._group_at.get(i + 1)
                pb = None if not fuse or k is None else (self.bias_wts[k], EPS, self.n_heads, len(self.bias_groups[k]))
                z_new, zb_new = pu.run(s, z, mask, pair_mask, pair_mask_c, pb=pb, xs=low)
                made = pu.biases
                if zb is not z and zb is not z_keep:
                    ttnn.deallocate(zb)
                if z is not z_keep:
                    ttnn.deallocate(z)
                z, zb = z_new, zb_new
        if zb is not z and zb is not z_keep:
            ttnn.deallocate(zb)
        if cn is not None:
            ttnn.deallocate(cn)
        if mask_scaled is not None:
            ttnn.deallocate(mask_scaled)
        self._ran = (self._ran[0] + 1, self._ran[1])
        return s, z

    def pair_dtype(self, masks):
        """The pair stream's dtype for a call with these `trunk_masks`. `pair_bfp8z` stores it bfloat8_b only when no
        token is padded, where every z write is one of the fused programs; a padded call reads z far past the float64
        model of bfp8 storage (state/rfd4/bets/z8.md), so it keeps the bfloat16 stream, main's path bit for bit.
        `mask_at_mix_z8` is that decision re-opened for a padded call that now runs the fused programs: it is a
        precision trade with its own grade, so it is a lever of its own and `mask_at_mix` alone does not take it."""
        zd = self.pair_residual_dtype
        padded_ok = "mask_at_mix" in self._levers and "mask_at_mix_z8" in self._levers
        return ttnn.bfloat16 if zd == ttnn.bfloat8_b and masks[0] is not None and not padded_ok else zd

    @under_lever_scope
    def __call__(self, s_init, z_init, conds, masks, *, prev=None, return_penultimate=False, need_pair=True,
                 cond_packed=None, z_masked=False):
        """`conds[k]` is cycle k's conditioning ([b, n, dim_cond]); upstream recomputes it each cycle
        because it carries the remaining-pass count. `masks` is `trunk_masks(...)` built with this
        trunk's residual dtype. Returns the final (s, z) in the residual dtype; the inputs survive.

        `prev=(s_prev, z_prev)`: detached state entering `conds[0]` (caller retains ownership).
        `return_penultimate=True`: returns `(s, z, (s_prev, z_prev))` with the state entering the
        final cycle (`(None, None)` when `len(conds) == 1`). Both default off so inference is untouched."""
        if TOK_LIN_DIAG_PATH:
            TOK_LIN_DIAG["trunk_calls"] += 1
        res_mask = masks[4]
        zd = self.pair_dtype(masks)
        res_pair_mask_c = masks[5] if zd == self.residual_dtype else masks[3]
        # Masked once here, in the residual dtype; every update after this keeps them masked. With no mask
        # and the right dtype the input is read as it is: nothing writes to it, so no copy is needed.
        inputs = s_init, z_init
        s_init = _masked_copy(s_init, res_mask, self.residual_dtype, alias=True)
        z_init = _masked_copy(z_init, None if z_masked else res_pair_mask_c, zd, alias=True)
        # a float32 pair stream takes its recycle as one dual write, which also gives the next pass its bf16 copy
        low = self.dtype if zd == ttnn.float32 and self.dtype == ttnn.bfloat16 else None
        borrowed = prev if prev is not None else (None, None)
        s, z = borrowed
        penult = (None, None)
        self._ran = (0, 0)
        all_ad_g = all_ad_b = all_g = None
        if cond_packed is not None and getattr(self, "_all_adaln_gw", None) is not None and not ops.taping():
            n_depth, b_eff = cond_packed
            c_pack = conds[0]
            cn_pack = _rms(c_pack, None, self.compute_kernel_config)
            all_ad_g = self._cond_lin(cn_pack, self._all_adaln_gw, self._all_adaln_gb, activation="sigmoid")
            all_ad_b = self._cond_lin(cn_pack, self._all_adaln_bw, None, activation=None)
            ttnn.deallocate(cn_pack)
            all_g = self._cond_lin(c_pack, self._all_scale_w, self._all_scale_b, activation="sigmoid")
            cond_seq = [None] * n_depth
        else:
            b_eff = 0
            cond_seq = conds
        # Under a tape every cycle but the last runs under no_grad, as upstream trains it (only the last
        # pass is differentiated); all cycles still run. With no tape `recycle_region` is a null context.
        # B1 (`RECYCLE_SERVE` = "fp32" or "bf16"): suspend the tape on non-final cycles so shipped serving
        # fused kernels (trimul_t1, pair_tail_cm, outer_residual, pair_relu, rms_pair_bias) serve cycle 0..d-2.
        last = len(cond_seq) - 1
        for cyc, c in enumerate(cond_seq):
            if cyc < last and RECYCLE_SERVE and ops.taping():
                raw = lambda t: getattr(t, "value", t)  # noqa: E731
                rmasks = tuple(None if m is None else raw(m) for m in masks)
                rc = raw(c)
                rs_init, rz_init = raw(s_init), raw(z_init)
                bf16_cyc = RECYCLE_SERVE == "bf16"
                mods = [self] + list(self.pair_updates.values()) if bf16_cyc else ()
                saved_d = [(m, m.pair_residual_dtype if m is self else m.residual_dtype) for m in mods]
                saved_levs = self._levers
                zd_c = ttnn.bfloat16 if bf16_cyc else zd
                low_c = self.dtype if zd_c == ttnn.float32 and self.dtype == ttnn.bfloat16 else None
                try:
                    if bf16_cyc:
                        self.pair_residual_dtype = ttnn.bfloat16
                        for m in mods[1:]:
                            m.residual_dtype = ttnn.bfloat16
                        self._levers = saved_levs | {"pair_bf16z", "dit_sigf32", "tok_recycle_mm"}
                    with ops.suspend_tape(), lever_scope(self._levers):
                        zb = None
                        if s is None:
                            s_in = ttnn.clone(rs_init)
                            z_in = ttnn.typecast(rz_init, zd_c) if rz_init.dtype != zd_c else ttnn.clone(rz_init)
                        else:
                            rs, rz = raw(s), raw(z)
                            s_in = self._recycle(rs_init, rs, self.s_norm, self.s_proj, self.residual_dtype)
                            rz_init_c = ttnn.typecast(rz_init, zd_c) if rz_init.dtype != zd_c else rz_init
                            z_in = self._recycle(rz_init_c, rz, self.z_norm, self.z_proj, zd_c, low=low_c)
                            if rz_init_c is not rz_init:
                                ttnn.deallocate(rz_init_c)
                            if low_c is not None:
                                z_in, zb = z_in
                            if s is not borrowed[0]:
                                ttnn.deallocate(rs)
                            if z is not borrowed[1]:
                                ttnn.deallocate(rz)
                        s_raw, z_raw = self.run_pass(s_in, z_in, rc, rmasks, zb=zb)
                        if bf16_cyc and cyc + 1 == last and z_raw.dtype != zd:
                            z_up = ttnn.typecast(z_raw, zd)
                            ttnn.deallocate(z_raw)
                            z_raw = z_up
                finally:
                    self._levers = saved_levs
                    for m, d in saved_d:
                        setattr(m, "pair_residual_dtype" if m is self else "residual_dtype", d)
                s = ops.wrap_untaped(s_raw) if cyc + 1 == last else s_raw
                z = ops.wrap_untaped(z_raw) if cyc + 1 == last else z_raw
                continue
            with ops.recycle_region(cyc, last):
                zb = None
                keep_in = False
                if s is None:
                    if lever("tok_exact_clean") and not ops.taping():
                        s_in, z_in, keep_in = s_init, z_init, True
                    else:
                        s_in, z_in = ttnn.clone(s_init), ttnn.clone(z_init)
                else:
                    s_in = self._recycle(s_init, s, self.s_norm, self.s_proj, self.residual_dtype)
                    z_in = self._recycle(z_init, z, self.z_norm, self.z_proj, zd, low=low)
                    if low is not None:
                        z_in, zb = z_in
                    if return_penultimate and cyc == last:
                        penult = (s, z)
                    else:
                        if s is not borrowed[0]:
                            ttnn.deallocate(s)
                        if z is not borrowed[1]:
                            ttnn.deallocate(z)
                prev_k = None
                if REBLOCK_TAPED and ops.taping():
                    import sys as _sys; _tt = _sys.modules["tt_bio.taped_ttnn"]
                    merged = dict(ops._KERNEL_ENTRIES)
                    for kn in ("reblock_permute", "reblock_permute_back", "reblock_permute_gated"):
                        if kn not in merged and kn in _tt.KERNELS:
                            merged[kn] = _tt.KERNELS[kn]
                    prev_k = ops.set_kernel_entries(merged)
                try:
                    c_ctx = (all_ad_g, all_ad_b, all_g, cyc * b_eff, 0 if b_eff == 1 else 1) if all_ad_g is not None else None
                    s, z = self.run_pass(s_in, z_in, c, masks, zb=zb, keep_inputs=keep_in, cond_ctx=c_ctx)
                finally:
                    if prev_k is not None:
                        ops.set_kernel_entries(prev_k)
        if all_ad_g is not None:
            ttnn.deallocate(all_ad_g)
        if all_ad_b is not None:
            ttnn.deallocate(all_ad_b)
        if all_g is not None:
            ttnn.deallocate(all_g)
        if res_mask is not None and lever("mask_at_mix"):
            # the passes left the padded tokens unmasked; the call hands them back as zeros, as upstream does
            ms = _masked_copy(s, res_mask, self.residual_dtype)
            ttnn.deallocate(s)
            s = ms
            if need_pair or not (lever("tok_exact_clean") and not ops.taping()):
                mz = _masked_copy(z, res_pair_mask_c, zd)
                ttnn.deallocate(z)
                z = mz
            if penult[0] is not None:
                pm = masks[5] if penult[1].dtype == self.residual_dtype else masks[3]
                ps = _masked_copy(penult[0], res_mask, penult[0].dtype)
                pz = _masked_copy(penult[1], pm, penult[1].dtype)
                if penult[0] is not borrowed[0]:
                    ttnn.deallocate(penult[0])
                if penult[1] is not borrowed[1]:
                    ttnn.deallocate(penult[1])
                penult = (ps, pz)
        for t, given in zip((s_init, z_init), inputs):
            if t is not given:
                ttnn.deallocate(t)
        return (s, z, penult) if return_penultimate else (s, z)

    def masks_for(self, mask, device):
        """`trunk_masks` for a padded host [b, n] mask, kept on the device while the mask stays the
        same: a design reads one mask on all of its sampler steps."""
        cached = getattr(self, "_masks", None)
        if cached is not None and cached[0] is device and torch.equal(cached[1], mask):
            return cached[2]
        if cached is not None and cached[0] is device:
            self.drop()
        masks = trunk_masks(mask, device, dtype=self.dtype, residual_dtype=self.residual_dtype)
        self._tail_valid = _uniform_tail_valid(mask)
        self._masks = (device, mask.clone(), masks)
        return masks

    def drop(self):
        """Free the kept masks and every capture: a capture's buffers hold the last design's activations
        (`tt_bio.account_state`), and it reads the mask tensors at the addresses they had when it was taken.
        A trace key is shapes and dtypes, which a different mask of the same shape matches, so the captures
        go with the masks they were taken against, before the masks are freed."""
        cached = self.__dict__.pop("_masks", None)
        self.__dict__.pop("_tail_valid", None)
        self.release_traces(cached[0] if cached is not None else self.device)
        if cached is not None:
            account_state.free(*{id(t): t for t in cached[2] if t is not None}.values())

    @property
    def counted(self) -> dict:
        return self.__dict__.setdefault("_counted", {"passes": 0, "blocks": 0})

    @counted.setter
    def counted(self, value: dict) -> None:
        self.__dict__["_counted"] = dict(value)

    def run_bucketed(self, s_init, z_init, conds, mask, device, pair=True):
        """Host entry: s_init [b, N, token], z_init [b, N, N, pair], conds [b, N, cond] per cycle and the
        [b, N] 0/1 token mask as torch tensors. Pads the token axis to the fleet bucket
        (`token_axis.bucket_multiple("rfd4")`, 32), masks the padding, runs and slices back to N.
        `pair=False` returns `(s, None)` and skips reading the [b, N, N, pair] fp32 pair back, which
        the flow network, reading only s, does not need.
        Padded tokens are masked tokens, which upstream does to a short sequence in a batch
        (tests/test_rfd4_trunk_parity.py::test_padding_does_not_touch_the_real_tokens). rfd4 gets
        its `token_axis.TOKEN_AXIS` row when it ships as a CLI model; that table admits shipped
        models only."""
        return self.collect(self.launch(s_init, z_init, conds, mask, device, pair=pair))

    def launch(self, s_init, z_init, conds, mask, device, pair=True, z_builder=None):
        """`run_bucketed` up to the readback: uploads the inputs and enqueues the trunk, without
        waiting for the card. `collect` reads the result. With `z_builder`, `z_init` is what it builds
        the padded fp32 pair from on the card (`tt_bio.rfd4.pair.PairOnCard`), not a host tensor."""
        from .. import token_axis
        n = int(mask.shape[1])
        npad = token_axis.pad_amount(n, token_axis.bucket_multiple("rfd4")) if token_axis.bucket_enabled() else 0

        def pad(t, dims):  # npad is 0 whenever N is already a multiple of 32: no copy then
            for d in dims if npad else ():
                t = torch.nn.functional.pad(t, [0, 0] * (t.dim() - 1 - d) + [0, npad])
            return t

        def up(t, dtype):
            return upload(t.to(torch.float32).contiguous(), dtype=dtype, device=device)

        m = pad(mask.to(torch.float32), [1])
        masks = self.masks_for(m, device)
        mc = m[..., None]
        s = up(pad(s_init.float(), [1]) * mc, self.residual_dtype)
        z_masked = False
        if z_builder is not None:
            if getattr(z_builder, "use_rfd4_pair_init", False):
                z = z_builder(z_init, npad, out_dtype=self.pair_dtype(masks), mask=m)
                z_masked = bool(getattr(z_builder, "last_masked", False))
            else:
                z = z_builder(z_init, npad)  # masked on entry to the trunk, like the uploaded one
        else:
            z = up(pad(z_init.float(), [1, 2]) * (mc[:, :, None] * mc[:, None, :]), self.pair_dtype(masks))
        packed = self.pack_conds_host(conds, mask, device, padded=(npad > 0))
        if packed is not None:
            c_tt, cond_packed = packed
            cs = [c_tt]
        else:
            cond_packed = None
            cs = [up(pad(c.float(), [1]), self.dtype) for c in conds]
        # A call during which a device refusal taught the process a new plan ran part of itself
        # on the old one; run it again, so a process's first design equals its repeats. Every
        # refusal site remembers its plan, so the count settles; the cap only bounds a site that
        # someday does not.
        replayed = self.replay(device, s, z, cs, masks, need_pair=pair, cond_packed=cond_packed)
        if replayed is not None:
            for t in (s, z, *cs):
                if t.is_allocated():
                    ttnn.deallocate(t)
            return n, pair, replayed, None, tuple(self._ran)
        call_kw = {}
        if not pair and "tok_exact_clean" in getattr(self, "_levers", ()):
            call_kw["need_pair"] = False
        if cond_packed is not None:
            call_kw["cond_packed"] = cond_packed
        if z_masked:
            call_kw["z_masked"] = True
        for _ in range(3):
            learned = refusals_learned()
            s_out, z_out = self(s, z, cs, masks, **call_kw)
            if refusals_learned() == learned:
                break
            ttnn.deallocate(s_out)
            ttnn.deallocate(z_out)
        self.after_pass(device, s, z, cs, masks, need_pair=pair, cond_packed=cond_packed, z_masked=z_masked)
        return n, pair, (s_out, z_out), (s, z, *cs), tuple(self._ran)

    @property
    def traces(self) -> dict:
        """A capture per recycle depth and input shape: `{key: {tid, s, z, cs, out, ran}}`."""
        return self.__dict__.setdefault("_traces", {})

    def traces_wanted(self) -> bool:
        """Whether this trunk replays its calls. The lever asks for it; the device has to have
        reserved a trace region at open (`engine.DesignEngine` does when the lever is in the set),
        and a run that reserved none simply stays eager."""
        # A trunk a caller built without `__init__` (a stand-in in the work-counting tests, a subclass
        # that never resolved a lever set) has no `_levers` and simply does not replay.
        # Never under a tape: a replay hands back raw outputs of a program the tape never saw, so the
        # graph would end at the trunk with no error, and a capture would record the tape's own verbs.
        return "trunk_trace" in getattr(self, "_levers", ()) and trace_region_size() > 0 and not ops.taping()

    @staticmethod
    def trace_key(s, z, cs, need_pair: bool = True, cond_packed=None):
        # The device generation is part of the key: `cleanup()` closes the device and a later open
        # gets a fresh one, so a capture taken on the old device names a program that no longer
        # exists. Keyed this way, a trunk that outlives its device captures again instead.
        base = (device_generation(), len(cs), tuple(s.shape), s.dtype, tuple(z.shape), z.dtype)
        if not need_pair:
            base = (*base, False)
        return base if cond_packed is None else (*base, "cp", cond_packed)

    def replay(self, device, s, z, cs, masks, *, need_pair: bool = True, cond_packed=None):
        """This call's `(s_out, z_out)` from its capture, or None if there is none to replay.

        The capture's own input buffers are what the program reads, so the step's tensors are copied
        into them and the replay writes the same output tensors every time: `collect` reads them and
        must not free them. `self` is unchanged by a replay, so `_ran` is restored from the captured
        call rather than counted again -- the work is the captured call's, pass for pass."""
        if not self.traces_wanted():
            return None
        tr = self.traces.get(self.trace_key(s, z, cs, need_pair, cond_packed))
        if tr is None:
            return None
        ttnn.copy(s, tr["s"])
        ttnn.copy(z, tr["z"])
        for c, buf in zip(cs, tr["cs"]):
            ttnn.copy(c, buf)
        ttnn.execute_trace(device, tr["tid"], cq_id=0, blocking=False)
        self._ran = tr["ran"]
        return tr["out"]

    def after_pass(self, device, s, z, cs, masks, *, need_pair: bool = True, cond_packed=None, z_masked: bool = False):
        """Capture this shape once the eager calls before it have settled every lazy cache.

        Two eager calls first, as esmfold2's diffusion step does: a capture that records a cache
        being filled replays the fill, and a program that allocates during capture is the one the
        fence exists for. A capture that throws leaves the shape eager for the rest of the run
        rather than taking the process down -- the trunk is correct either way, only slower."""
        if not self.traces_wanted():
            return
        key = self.trace_key(s, z, cs, need_pair, cond_packed)
        if key in self.traces or key in self.__dict__.setdefault("_trace_failed", set()):
            return
        warm = self.__dict__.setdefault("_trace_warm", {})
        warm[key] = warm.get(key, 0) + 1
        if warm[key] < 2:
            return
        bufs = ttnn.clone(s), ttnn.clone(z), [ttnn.clone(c) for c in cs]
        ttnn.synchronize_device(device)
        # The second eager call is measured, not just warmed: `need` is what this call allocates in
        # DRAM, and the capture must happen inside a hole at least that large.
        call_kw = {}
        if not need_pair and "tok_exact_clean" in getattr(self, "_levers", ()):
            call_kw["need_pair"] = False
        if cond_packed is not None:
            call_kw["cond_packed"] = cond_packed
        if z_masked:
            call_kw["z_masked"] = True
        rise = self.__dict__.setdefault("_trace_rise", {})
        if key not in rise:
            out, rise[key] = dram_rise(
                device, lambda: self(bufs[0], bufs[1], bufs[2], masks, **call_kw)
            )
            for tensor in out:
                if tensor.is_allocated():
                    ttnn.deallocate(tensor)
        scratch = self.__dict__.get("_trace_scratch")
        if scratch is None or scratch.dev is not device:
            scratch = self._trace_scratch = TraceScratch(device)
        need = rise[key] + rise[key] // 4 + scratch.CHUNK
        held = {}
        try:
            # A replay writes its intermediates at the addresses they had during capture, and the
            # allocator calls those free the moment the capture ends. Unfenced, the next eager
            # tensor -- the pair build, the decoder, the next step's upload -- lands there and the
            # following replay overwrites it: BC2 replayed exactly for 16 calls and then went wrong.
            # So every capture runs inside TraceScratch's hole, which nothing eager can enter.
            def run():
                held["out"] = self(bufs[0], bufs[1], bufs[2], masks, **call_kw)

            tids = scratch.capture(need, max(need, 6 * need // 4), [run])
            if tids is None:
                raise RuntimeError(f"no DRAM hole of {need >> 20} MiB for the capture")
            tid, out = tids[0], held["out"]
        except Exception as exc:  # noqa: BLE001 -- a trace region too small, a program that refuses
            # Said out loud, as autograd's recompute captures do: an arm whose captures were all
            # refused is an EAGER arm, and without this it reads in the numbers as "tracing bought
            # nothing" instead of "tracing never happened".
            print(f"[trace] rfd4 trunk: capture refused at depth {len(cs)}, staying eager: "
                  f"{str(exc).splitlines()[0][:200]}", flush=True)
            self._trace_failed.add(key)
            for buf in (bufs[0], bufs[1], *bufs[2]):
                if buf.is_allocated():
                    ttnn.deallocate(buf)
            return
        self.traces[key] = {"tid": tid, "s": bufs[0], "z": bufs[1], "cs": bufs[2], "out": out,
                            "ran": tuple(self._ran)}
        print(f"[trace] rfd4 trunk: captured depth {len(cs)} at {tuple(s.shape)}, "
              f"{len(self.traces)} live", flush=True)

    def release_traces(self, device):
        """Free every capture, the buffers it reads and writes, and the hole they were taken in."""
        for tr in self.traces.values():
            try:
                ttnn.release_trace(device, tr["tid"])
            except Exception:  # noqa: BLE001 -- a closed device has released them already
                pass
            for t in (tr["s"], tr["z"], *tr["cs"], *tr["out"]):
                if t.is_allocated():
                    ttnn.deallocate(t)
        self.traces.clear()
        scratch = self.__dict__.pop("_trace_scratch", None)
        if scratch is not None:
            # The hole outlives the captures; released, its bytes go back to ordinary allocation.
            scratch.release()
        self.__dict__.pop("_trace_rise", None)
        self.__dict__.pop("_trace_warm", None)

    def collect(self, pending, readout=None):
        """The `(s, z)` of a `launch`, back on the host, and its device tensors freed.

        `readout(s_out, n)` replaces s's download with whatever it reads off the card from it
        (`FlowNetwork` runs the heads there)."""
        n, pair, (s_out, z_out), inputs, (passes, blocks) = pending
        b = int(s_out.shape[0])
        self.counted["passes"] += passes * b
        self.counted["blocks"] += blocks * b
        s = readout(s_out, n) if readout is not None else download(s_out)[:, :n]
        out = s, download(z_out)[:, :n, :n] if pair else None
        # `inputs is None` is a replayed call: its tensors are the capture's own and the next
        # replay writes them again, so freeing them here would free the program's buffers.
        for t in (*inputs, s_out, z_out) if inputs is not None else ():
            if t.is_allocated():
                ttnn.deallocate(t)
        return out


def compute_kernel_config():
    """The config the rest of tt-bio's trunks run on: HiFi4, fp32 dest, packer L1 accumulate."""
    from ..rfd3.model import _default_compute_kernel_config
    return _default_compute_kernel_config()


def untaped_fast_scope(
    trunk,
    *,
    fidelity: str | None = "lofi",
    bf16_attn: bool = True,
    pair_bfp8z: bool = True,
    extra_levers: frozenset[str] = frozenset({"trimul_t1_stats", "trimul_t1_stats2", "trimul_t2_psig", "trimul_t1b8_near"}),
):
    """Context manager for inference-only untaped trunk cycles (e.g. ``win_pre`` d-1 passes).

    Applies inference-only speedups strictly while outside any autograd tape:
    - ``pair_bfp8z``: bfloat8_b pair residual stream (halves z DRAM traffic across PairUpdates)
    - ``bf16_attn``: runs PairBiasAttention Q/K/V, QK-norm, and SDPA in bfloat16 instead of float32
    - ``fidelity`` ('lofi' | 'hifi2' | None): lowers matmul fidelity on untaped linear projections,
      pair_relu, and TriMul while keeping SDPA and norms at HiFi4
    - ``extra_levers``: additional fused serving levers (e.g. T1 stats reuse, packer-thread sigmoid)
    Restores all module attributes on exit so taped ``win_last`` is completely untouched.
    """
    import contextlib

    @contextlib.contextmanager
    def _cm():
        saved: list[tuple[object, str, object]] = []
        _MISSING = object()

        def _set(obj, attr, val):
            saved.append((obj, attr, getattr(obj, attr, _MISSING)))
            setattr(obj, attr, val)

        f_ckc = _with_fidelity(trunk.compute_kernel_config, fidelity) if fidelity else None
        new_levs = set(trunk._levers) | set(extra_levers)
        if fidelity == "lofi":
            new_levs -= {"trimul_gin_hifi2", "trimul_bres_hifi2", "trimul_tail_hifi2", "pair_block_hifi2"}
        try:
            _set(trunk, "_levers", frozenset(new_levs))
            if pair_bfp8z and "pair_bfp8z" in new_levs:
                _set(trunk, "pair_residual_dtype", ttnn.bfloat8_b)
                for pu in trunk.pair_updates.values():
                    _set(pu, "residual_dtype", ttnn.bfloat8_b)
            if f_ckc is not None:
                for blk in trunk.blocks:
                    for sub in (blk.mhba.adaln, blk.mhba.scale_output,
                                blk.transition.adaln, blk.transition.scale_output):
                        _set(sub, "mm_ckc", f_ckc)
                    _set(blk.transition.transition, "wckc", f_ckc)
                    _set(blk.mhba.mha, "wckc", f_ckc)
                    _set(blk.mhba.mha, "qkv_ckc", f_ckc)
                for pu in trunk.pair_updates.values():
                    _set(pu, "mm_ckc", f_ckc)
                    _set(pu, "_untaped_relu_fid", f_ckc.math_fidelity)
                    _set(pu.tri_out, "compute_kernel_config", f_ckc)
                    _set(pu.tri_in, "compute_kernel_config", f_ckc)
            if bf16_attn:
                for blk in trunk.blocks:
                    _set(blk.mhba.mha, "_untaped_bf16_attn", True)
            with lever_scope(trunk._levers):
                yield
        finally:
            for obj, attr, old in reversed(saved):
                if old is _MISSING:
                    delattr(obj, attr)
                else:
                    setattr(obj, attr, old)

    return _cm()
