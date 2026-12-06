# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unified precision policy & fused TriMul BMM dispatch for RFD4 training.

Owns two complementary levers without modifying shared trunk/autograd/trimul files:
1. Wires `#22` (`tt_bio.rfd4.trimul_bmm_fused`) into `TriangleMultiplication` for batched
   `mbs >= 1` training (`trimul_gated_move_ab_bfp8` + `trimul_bmm_fwd`/`ttnn` +
   `trimul_move_back_bfp8`/`trimul_move_back_ln` + single-pass `trimul_move_fwd_bfp8` +
   `trimul_bmm_bwd` feeding `trimul_gated_move_bw` directly into `xw.grad_slab()`).
2. Exposes a structured `PrecisionPolicy` across `PairUpdate` (`TriMul` BMM/projections,
   `PairTransition` activations/weights) and `Trunk` (`PairBiasAttention` g/out weights,
   split forward / `dX` / `dW` / BFP8-pair `MathFidelity`), while unconditionally keeping
   `attn_fp32`, LayerNorm/RMSNorm, residuals, and fp32 master weights exact.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import threading
from typing import Any

import ttnn

from .. import autograd as ag
from .. import ops
from . import ln_fwd_fused as LNF
from . import trimul_bmm_fused as TBF

#: All supported `--train-bfp8` CLI choices (legacy modes preserved identically).
TRAIN_BFP8_CHOICES = (
    "none",
    "mlp",
    "trunk",
    "mlp_act",
    "trunk_act",
    "pair_bmm_bf16",
    "pair_bmm",
    "pair_act",
    "pair",
    "pair_wa",
    "pair_all",
    "trunk_pair_bmm",
)

#: All supported `--train-fidelity` CLI choices (legacy modes preserved identically).
TRAIN_FIDELITY_CHOICES = (
    "hifi4",
    "hifi2",
    "lofi",
    "hifi2_dw_lofi",
    "hifi2_bwd_lofi",
    "hifi2_pair_lofi",
    "hifi2_bfp8_lofi",
)

#: All supported `--trimul-bmm` CLI choices.
TRIMUL_BMM_CHOICES = (
    "auto",
    "off",
    "bf16",
    "bfp8_hifi2",
    "bfp8_dc_hifi2",
    "bfp8_lofi",
    "bfp8_hybrid",
)

_VALID_FIDS = ("hifi4", "hifi2", "lofi")
_VALID_TRIMUL_BMM = ("off", "bf16", "bfp8_hifi2", "bfp8_dc_hifi2", "bfp8_lofi", "bfp8_hybrid")
_VALID_TRIMUL_PROJ = ("off", "a", "w", "wa")
_VALID_PAIR_TRANS = ("off", "a", "w_h", "wa", "all")

#: Minimum flattened rows to dispatch `rfd4_ln_fwd` (measured crossover vs stock on BH 12x10).
_LN_MIN_ROWS_BF16 = 131072
_LN_MIN_ROWS_BFP8 = 32768

#: Live runtime telemetry counters (reset via `reset_stats()`).
STATS: dict[str, int] = {
    "ln_fwd_bf16": 0,
    "ln_fwd_bfp8": 0,
    "trimul_cycle_bfp8_fwd": 0,
    "trimul_cycle_bfp8_bwd": 0,
    "trimul_cycle_bf16_fwd": 0,
    "trimul_cycle_bf16_bwd": 0,
    "trimul_cycle_move_back_ln": 0,
    "trimul_cycle_fallback": 0,
    "trimul_v2_gout": 0,
    "trimul_v2_back_ln": 0,
    "trimul_proj_w_bfp8": 0,
    "trimul_proj_act_bfp8": 0,
    "trimul_compact_bfp8_in_norm": 0,
    "pair_trans_wa": 0,
    "pair_trans_ckpt": 0,
    "attn_go_bfp8": 0,
    "bw_dx_override": 0,
    "bw_dw_override": 0,
    "bfp8_pair_lofi": 0,
    "dw_mixed_bfp8_fixed": 0,
}


def reset_stats() -> None:
    """Zero all telemetry counters in `STATS`."""
    for k in STATS:
        STATS[k] = 0


def stats_snapshot() -> dict[str, int]:
    """Return a copy of non-zero telemetry counters."""
    return {k: v for k, v in STATS.items() if v}


@dataclass(frozen=True)
class PrecisionPolicy:
    """Declarative precision & TriMul BMM dispatch policy for RFD4 training."""

    trunk_fidelity: str = "hifi4"
    trunk_bfp8_mode: str = "none"
    trimul_bmm: str = "off"
    trimul_proj_bfp8: str = "off"
    pair_trans_bfp8: str = "off"
    attn_go_bfp8: bool = False
    bwd_dx_fidelity: str = "hifi4"
    bwd_dw_fidelity: str = "hifi4"
    pair_bwd_dx_fidelity: str | None = None
    pair_bwd_dw_fidelity: str | None = None
    bfp8_pair_lofi: bool = False
    trimul_move_back_ln_untaped: bool = True

    def __post_init__(self) -> None:
        if self.trunk_fidelity not in _VALID_FIDS:
            raise ValueError(f"invalid trunk_fidelity {self.trunk_fidelity!r}")
        if self.trunk_bfp8_mode not in ("none", "mlp", "trunk", "mlp_act", "trunk_act"):
            raise ValueError(f"invalid trunk_bfp8_mode {self.trunk_bfp8_mode!r}")
        if self.trimul_bmm not in _VALID_TRIMUL_BMM:
            raise ValueError(f"invalid trimul_bmm {self.trimul_bmm!r}")
        if self.trimul_proj_bfp8 not in _VALID_TRIMUL_PROJ:
            raise ValueError(f"invalid trimul_proj_bfp8 {self.trimul_proj_bfp8!r}")
        if self.pair_trans_bfp8 not in _VALID_PAIR_TRANS:
            raise ValueError(f"invalid pair_trans_bfp8 {self.pair_trans_bfp8!r}")
        if self.bwd_dx_fidelity not in _VALID_FIDS:
            raise ValueError(f"invalid bwd_dx_fidelity {self.bwd_dx_fidelity!r}")
        if self.bwd_dw_fidelity not in _VALID_FIDS:
            raise ValueError(f"invalid bwd_dw_fidelity {self.bwd_dw_fidelity!r}")
        if self.pair_bwd_dx_fidelity is not None and self.pair_bwd_dx_fidelity not in _VALID_FIDS:
            raise ValueError(f"invalid pair_bwd_dx_fidelity {self.pair_bwd_dx_fidelity!r}")
        if self.pair_bwd_dw_fidelity is not None and self.pair_bwd_dw_fidelity not in _VALID_FIDS:
            raise ValueError(f"invalid pair_bwd_dw_fidelity {self.pair_bwd_dw_fidelity!r}")

    @property
    def needs_hooks(self) -> bool:
        """True iff this policy requires any runtime dispatch hook beyond stock `Trunk`/`autograd`."""
        return (
            self.trimul_bmm != "off"
            or self.trimul_proj_bfp8 != "off"
            or self.pair_trans_bfp8 in ("a", "wa", "all")
            or self.attn_go_bfp8
            or self.bwd_dx_fidelity != self.trunk_fidelity
            or self.bwd_dw_fidelity != self.trunk_fidelity
            or self.pair_bwd_dx_fidelity is not None
            or self.pair_bwd_dw_fidelity is not None
            or self.bfp8_pair_lofi
        )


def resolve_policy(
    train_fidelity: str = "hifi4",
    train_bfp8: str = "none",
    trimul_bmm: str = "auto",
) -> PrecisionPolicy:
    """Resolve CLI flags into a validated `PrecisionPolicy`.

    Legacy flag combinations (`hifi4`/`hifi2`/`lofi` x `none`/`mlp`/`trunk`/`mlp_act`/`trunk_act`
    with `trimul_bmm="auto"`) produce `needs_hooks == False` and zero behavior change.
    """
    if train_fidelity not in TRAIN_FIDELITY_CHOICES:
        raise ValueError(f"unknown train_fidelity {train_fidelity!r}")
    if train_bfp8 not in TRAIN_BFP8_CHOICES:
        raise ValueError(f"unknown train_bfp8 {train_bfp8!r}")
    if trimul_bmm not in TRIMUL_BMM_CHOICES:
        raise ValueError(f"unknown trimul_bmm {trimul_bmm!r}")

    # 1. Fidelity mapping
    pair_bwd_dx = None
    pair_bwd_dw = None
    bfp8_pair_lofi = False
    if train_fidelity in _VALID_FIDS:
        fwd_fid = bwd_dx_fid = bwd_dw_fid = train_fidelity
    elif train_fidelity == "hifi2_dw_lofi":
        fwd_fid, bwd_dx_fid, bwd_dw_fid = "hifi2", "hifi2", "lofi"
    elif train_fidelity == "hifi2_bwd_lofi":
        fwd_fid, bwd_dx_fid, bwd_dw_fid = "hifi2", "lofi", "lofi"
    elif train_fidelity == "hifi2_pair_lofi":
        fwd_fid = bwd_dx_fid = bwd_dw_fid = "hifi2"
        pair_bwd_dx = pair_bwd_dw = "lofi"
    elif train_fidelity == "hifi2_bfp8_lofi":
        fwd_fid = bwd_dx_fid = bwd_dw_fid = "hifi2"
        bfp8_pair_lofi = True
    else:
        raise ValueError(f"unhandled train_fidelity {train_fidelity!r}")

    # 2. BFP8 preset mapping
    auto_bmm = "off"
    trimul_proj = "off"
    pair_trans = "off"
    attn_go = False
    if train_bfp8 in ("none", "mlp", "trunk", "mlp_act", "trunk_act"):
        trunk_bfp8 = train_bfp8
    elif train_bfp8 == "pair_bmm_bf16":
        trunk_bfp8 = "mlp_act"
        auto_bmm = "bf16"
    elif train_bfp8 == "pair_bmm":
        trunk_bfp8 = "mlp_act"
        auto_bmm = "bfp8_hifi2"
    elif train_bfp8 == "pair_act":
        trunk_bfp8 = "mlp_act"
        auto_bmm = "bfp8_hifi2"
        trimul_proj = "a"
        pair_trans = "a"
    elif train_bfp8 == "pair":
        trunk_bfp8 = "mlp_act"
        auto_bmm = "bfp8_hifi2"
        trimul_proj = "w"
        pair_trans = "w_h"
    elif train_bfp8 == "pair_wa":
        trunk_bfp8 = "mlp_act"
        auto_bmm = "bfp8_hifi2"
        trimul_proj = "wa"
        pair_trans = "wa"
    elif train_bfp8 == "pair_all":
        trunk_bfp8 = "mlp_act"
        auto_bmm = "bfp8_hifi2"
        trimul_proj = "wa"
        pair_trans = "all"
        attn_go = True
    elif train_bfp8 == "trunk_pair_bmm":
        trunk_bfp8 = "trunk_act"
        auto_bmm = "bfp8_hifi2"
    else:
        raise ValueError(f"unhandled train_bfp8 {train_bfp8!r}")

    eff_bmm = auto_bmm if trimul_bmm == "auto" else trimul_bmm
    return PrecisionPolicy(
        trunk_fidelity=fwd_fid,
        trunk_bfp8_mode=trunk_bfp8,
        trimul_bmm=eff_bmm,
        trimul_proj_bfp8=trimul_proj,
        pair_trans_bfp8=pair_trans,
        attn_go_bfp8=attn_go,
        bwd_dx_fidelity=bwd_dx_fid,
        bwd_dw_fidelity=bwd_dw_fid,
        pair_bwd_dx_fidelity=pair_bwd_dx,
        pair_bwd_dw_fidelity=pair_bwd_dw,
        bfp8_pair_lofi=bfp8_pair_lofi,
    )


# ---------------------------------------------------------------------------
# ComputeKernelConfig helpers
# ---------------------------------------------------------------------------

_CKC_CACHE: dict = {}


def _fid_enum(fid: str):
    if fid == "hifi4":
        return ttnn.MathFidelity.HiFi4
    if fid == "hifi2":
        return ttnn.MathFidelity.HiFi2
    if fid == "lofi":
        return ttnn.MathFidelity.LoFi
    raise ValueError(f"unknown fidelity {fid!r}")


def _ckc_with_fidelity(base, fid: str):
    """Return a ComputeKernelConfig preserving fp32_dest_acc_en/packer_l1_acc with `fid`."""
    mf = _fid_enum(fid)
    if base is not None and getattr(base, "math_fidelity", None) == mf:
        return base
    approx = bool(getattr(base, "math_approx_mode", False)) if base is not None else False
    fp32_acc = bool(getattr(base, "fp32_dest_acc_en", True)) if base is not None else True
    pack_acc = bool(getattr(base, "packer_l1_acc", True)) if base is not None else True
    cls = type(base) if base is not None else ttnn.WormholeComputeKernelConfig
    key = (cls, mf, approx, fp32_acc, pack_acc)
    out = _CKC_CACHE.get(key)
    if out is None:
        out = cls(
            math_fidelity=mf,
            math_approx_mode=approx,
            fp32_dest_acc_en=fp32_acc,
            packer_l1_acc=pack_acc,
        )
        if base is not None:
            for attr in ("dst_full_sync_en", "throttle_level"):
                if hasattr(base, attr):
                    try:
                        setattr(out, attr, getattr(base, attr))
                    except Exception:  # noqa: BLE001
                        pass
        _CKC_CACHE[key] = out
    return out


def _has_fp32(*tensors) -> bool:
    return any(getattr(t, "dtype", None) == ttnn.float32 for t in tensors if t is not None)


def _both_bfp8(a, b) -> bool:
    return (
        getattr(a, "dtype", None) == ttnn.bfloat8_b
        and getattr(b, "dtype", None) == ttnn.bfloat8_b
    )


def _select_ckc(base, a, b, *, fid: str, bfp8_pair_lofi: bool):
    """Select matmul compute config, preserving fp32 operands on HiFi4."""
    if _has_fp32(a, b):
        return _ckc_with_fidelity(base, "hifi4")
    if bfp8_pair_lofi and _both_bfp8(a, b):
        STATS["bfp8_pair_lofi"] += 1
        return _ckc_with_fidelity(base, "lofi")
    return _ckc_with_fidelity(base, fid)


def _direct_ln_row_ok(w, b, C: int) -> bool:
    """True when `w, b` are live on-device TILE BF16 [..., 1, C] rows readable by `move_back_ln`."""
    for t in (w, b):
        if t is None or not isinstance(t, ttnn.Tensor):
            return False
        if t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT:
            return False
        mc = t.memory_config()
        if (
            mc.buffer_type != ttnn.BufferType.DRAM
            or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
        ):
            return False
        ps = tuple(int(d) for d in t.padded_shape)
        if len(ps) < 2 or ps[-2] != TBF.TILE or ps[-1] != C:
            return False
        lead = 1
        for d in ps[:-2]:
            lead *= d
        if lead != 1:
            return False
    return True


# ---------------------------------------------------------------------------
# `#22` Taped + Untaped TriMul Contraction Cycle (`trimul_bmm_cycle`)
# ---------------------------------------------------------------------------

def _bmm_fwd_hybrid(a, b, *, incoming: bool, ckc, out_dtype):
    """Tuned `ttnn.matmul` per-channel BMM (hybrid forward option from #22)."""
    nt = int(a.shape[-1]) // TBF.TILE
    pc = ttnn.MatmulMultiCoreReuseProgramConfig(
        compute_with_storage_grid_size=a.device().compute_with_storage_grid_size(),
        in0_block_w=nt,
        out_subblock_h=2 if nt % 2 == 0 else 1,
        out_subblock_w=2 if nt % 2 == 0 else 1,
        per_core_M=nt,
        per_core_N=nt,
    )
    return ttnn.matmul(
        a, b,
        transpose_a=incoming,
        transpose_b=not incoming,
        compute_kernel_config=ckc,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        program_config=pc,
        dtype=out_dtype,
    )


def _run_trimul_bmm_cycle(
    gp_in_fused,
    p_a: int,
    g_a: int,
    p_b: int,
    g_b: int,
    slice_c: int,
    *,
    incoming: bool,
    mask,
    out_norm_w,
    out_norm_b,
    ckc_fwd,
    ckc_bwd,
    mode: str,
    fuse_untaped_ln: bool = True,
    return_channel_major: bool = False,
) -> tuple[Any, bool]:
    """Run `[gp_in_fused -> a, b -> (mask) -> BMM (-> move_back + optional untaped LN)]`.

    When `return_channel_major=True` (taped `#29 trimul-v2` `trimul_back_ln` path), returns
    `c_t [B, C, N, N]` in `bfloat16` directly so caller invokes `TF.trimul_back_ln` (fused
    `move_back + out_norm` forward AND backward) and feeds `dC [B, C, N, N]` straight into
    single-pass `trimul_bmm_bwd` + `TF.trimul_gated_move_bw(..., mask=..., out=slab)`.
    Returns `(None, False)` if ineligible so caller falls back cleanly.
    """
    from .. import trimul_fused as TF

    gp_v = gp_in_fused.value if isinstance(gp_in_fused, ag.Tensor) else gp_in_fused
    use_bfp8 = mode in ("bfp8_hifi2", "bfp8_dc_hifi2", "bfp8_lofi", "bfp8_hybrid")
    use_dc_bfp8 = mode == "bfp8_dc_hifi2"
    use_hybrid = mode == "bfp8_hybrid"

    if use_bfp8:
        if not TBF.eligible_pack_bfp8(gp_v, slice_c):
            STATS["trimul_cycle_fallback"] += 1
            return None, False
    else:
        if not TF.eligible_gated_move(gp_v, slice_c, ttnn.DRAM_MEMORY_CONFIG):
            STATS["trimul_cycle_fallback"] += 1
            return None, False

    taped = ops.taping() and ag.is_grad_enabled()
    if taped:
        gp_t = ag._wrap(gp_in_fused)
        if not gp_t.requires_grad:
            taped = False

    mask_v = mask.value if isinstance(mask, ag.Tensor) else mask
    mask_bwd = None

    def _make_ab(src_v, mv):
        if use_bfp8:
            fuse_m = bool(mv is not None and TBF.eligible_pack_bfp8_mask(src_v, mv))
            ab = TBF.trimul_gated_move_ab_bfp8(
                src_v, p_a, g_a, p_b, g_b, slice_c,
                mask=(mv if fuse_m else None),
            )
            if ab is None:
                return None
            a_v, b_v = ab
            if mv is not None and not fuse_m:
                m4_view = ttnn.unsqueeze(mv, 1)
                m4_b8 = ttnn.typecast(m4_view, ttnn.bfloat8_b)
                a_m = ttnn.multiply(a_v, m4_b8, dtype=ttnn.bfloat8_b)
                ttnn.deallocate(a_v)
                ttnn.deallocate(m4_b8)
                a_v = a_m
            return a_v, b_v
        fuse_m = bool(
            mv is not None
            and TF.FUSED_MASK
            and TF.eligible_gated_move(src_v, slice_c, ttnn.DRAM_MEMORY_CONFIG, mask=mv)
        )
        a_v = TF.trimul_gated_move(
            src_v, p_a, g_a, slice_c,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mask=(mv if fuse_m else None),
        )
        b_v = TF.trimul_gated_move(src_v, p_b, g_b, slice_c, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if mv is not None and not fuse_m:
            m4_view = ttnn.unsqueeze(mv, 1)
            a_v = ttnn.multiply_(a_v, m4_view)
        return a_v, b_v

    with ag._no_param_scan(), ops.untaped_kernel():
        # 1. Gated move [B, N, N, Cw] -> (a_t, b_t) [B, C, N, N] + optional 0/1 pair mask on `a_t`
        ab_fwd = _make_ab(gp_v, mask_v)
        if ab_fwd is None:
            STATS["trimul_cycle_fallback"] += 1
            return None, False
        a_t, b_t = ab_fwd
        if mask_v is not None and taped:
            mask_bwd = ttnn.clone(mask_v)

        # 2. Forward BMM contraction
        bmm_out_dt = ttnn.bfloat16 if (return_channel_major or not use_bfp8) else ttnn.bfloat8_b
        if use_hybrid:
            c_t = _bmm_fwd_hybrid(a_t, b_t, incoming=incoming, ckc=ckc_fwd, out_dtype=bmm_out_dt)
        else:
            c_t = TBF.trimul_bmm_fwd(
                a_t, b_t,
                transpose_a=incoming,
                transpose_b=not incoming,
                compute_kernel_config=ckc_fwd,
                out_dtype=bmm_out_dt,
            )
            if c_t is None:
                ttnn.deallocate(a_t)
                ttnn.deallocate(b_t)
                if mask_bwd is not None:
                    ttnn.deallocate(mask_bwd)
                STATS["trimul_cycle_fallback"] += 1
                return None, False

        if not taped:
            ttnn.deallocate(a_t)
            ttnn.deallocate(b_t)

        # 3. Return channel-major [B, C, N, N] BF16 for `#29` `trimul_back_ln`, or move back here
        out_normed = False
        if return_channel_major:
            out_v = c_t
        else:
            out_v = None
            if (
                not taped
                and fuse_untaped_ln
                and TBF.eligible_move_back_ln(c_t)
                and _direct_ln_row_ok(out_norm_w, out_norm_b, slice_c)
            ):
                out_v = TBF.trimul_move_back_ln(c_t, out_norm_w, out_norm_b, eps=1e-5)
                if out_v is not None:
                    out_normed = True
                    STATS["trimul_cycle_move_back_ln"] += 1
            if out_v is None:
                if use_bfp8:
                    out_v = TBF.trimul_move_back_bfp8(c_t)
                else:
                    out_v = TF.trimul_move_back(c_t, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(c_t)

        if out_v is None:
            if taped:
                ttnn.deallocate(a_t)
                ttnn.deallocate(b_t)
                if mask_bwd is not None:
                    ttnn.deallocate(mask_bwd)
            STATS["trimul_cycle_fallback"] += 1
            return None, False

    STATS["trimul_cycle_bfp8_fwd" if use_bfp8 else "trimul_cycle_bf16_fwd"] += 1

    if not taped:
        return (ag.Tensor(out_v) if isinstance(gp_in_fused, ag.Tensor) else out_v), out_normed

    ab_box: list[Any] = [a_t, b_t]
    mask_box = [mask_bwd]
    mask_shared: list[Any] = [None]

    def _compact_ab(shared_mask_state: dict[str, Any] | None = None) -> tuple[int, int]:
        evicted = 0
        saved = 0
        with ops.suspend_tape(), ag._no_param_scan():
            for idx in (0, 1):
                tv = ab_box[idx]
                if tv is not None:
                    try:
                        if tv.is_allocated():
                            el = 1
                            for d in tv.shape:
                                el *= int(d)
                            bpe = 1.0625 if tv.dtype == ttnn.bfloat8_b else (4 if tv.dtype == ttnn.float32 else 2)
                            saved += int(el * bpe)
                            ttnn.deallocate(tv)
                            evicted += 1
                    except Exception:
                        pass
                    ab_box[idx] = None
            if (
                mask_box[0] is not None
                and shared_mask_state is not None
                and shared_mask_state.get("val") is not None
            ):
                smv = shared_mask_state["val"]
                try:
                    if mask_box[0].shape == smv.shape and mask_box[0].dtype == smv.dtype:
                        if mask_box[0].is_allocated():
                            ttnn.deallocate(mask_box[0])
                        mask_box[0] = smv
                        shared_mask_state["refs"] += 1
                        mask_shared[0] = shared_mask_state
                except Exception:
                    pass
        return evicted, saved

    def make():
        def bw(g):
            mv = mask_box[0]
            mask_box[0] = None
            sms = mask_shared[0]
            mask_shared[0] = None
            a_cur, b_cur = ab_box[0], ab_box[1]
            ab_box[0] = ab_box[1] = None
            dc_t = None
            own_dc = False
            try:
                with ag._no_param_scan(), ops.untaped_kernel():
                    if a_cur is None or b_cur is None:
                        ab_rec = _make_ab(gp_t.value, mv)
                        if ab_rec is None:
                            raise RuntimeError("trimul_bmm_cycle recompute_ab failed")
                        a_cur, b_cur = ab_rec

                    # 1. Obtain channel-major dC [B, C, N, N]
                    if return_channel_major:
                        if use_dc_bfp8 and g.dtype != ttnn.bfloat8_b:
                            dc_t = ttnn.typecast(g, ttnn.bfloat8_b)
                            own_dc = True
                        else:
                            dc_t = g
                            own_dc = False
                    else:
                        if use_bfp8:
                            dc_t = TBF.trimul_move_fwd_bfp8(g)
                        else:
                            dc_t = TF.trimul_move_fwd(g, ttnn.DRAM_MEMORY_CONFIG)
                        own_dc = True

                    # 2. Single-pass fused BMM backward computing BOTH (dA, dB) in BF16
                    dadb = TBF.trimul_bmm_bwd(
                        dc_t, a_cur, b_cur,
                        incoming=incoming,
                        compute_kernel_config=ckc_bwd,
                        out_dtype=ttnn.bfloat16,
                    )
                    if own_dc and dc_t is not None:
                        ttnn.deallocate(dc_t)
                        dc_t = None
                    if dadb is None:
                        if incoming:
                            da_t = ag.bmm(b_cur, g, False, True, compute_kernel_config=ckc_bwd)
                            db_t = ag.bmm(a_cur, g, False, False, compute_kernel_config=ckc_bwd)
                        else:
                            da_t = ag.bmm(g, b_cur, False, False, compute_kernel_config=ckc_bwd)
                            db_t = ag.bmm(g, a_cur, True, False, compute_kernel_config=ckc_bwd)
                    else:
                        da_t, db_t = dadb
                    ttnn.deallocate(a_cur)
                    ttnn.deallocate(b_cur)
                    a_cur = b_cur = None

                    # 3. Gated-move backward directly into gp_t.grad_slab() with `#29` FUSED_MASK
                    xv = gp_t.value
                    B, N = int(xv.shape[0]), int(xv.shape[1])
                    fuse_bw_mask = bool(mv is not None and TF.FUSED_MASK and TF.eligible_gated_move_bw(da_t, xv, mask=mv))
                    if mv is not None and not fuse_bw_mask:
                        m4_v = ttnn.unsqueeze(mv, 1)
                        da_t = ttnn.multiply_(da_t, m4_v)
                    if TF.PACKED_GRAD and TF.eligible_gated_move_bw(da_t, xv, mask=(mv if fuse_bw_mask else None)):
                        slab = gp_t.grad_slab()
                        TF.trimul_gated_move_bw(da_t, xv, p_a, g_a, out=slab, mask=(mv if fuse_bw_mask else None))
                        gp_t.slab_written(p_a, p_a + slice_c)
                        gp_t.slab_written(g_a, g_a + slice_c)
                        ttnn.deallocate(da_t)
                        TF.trimul_gated_move_bw(db_t, xv, p_b, g_b, out=slab)
                        gp_t.slab_written(p_b, p_b + slice_c)
                        gp_t.slab_written(g_b, g_b + slice_c)
                        ttnn.deallocate(db_t)
                    else:
                        dp_a, dg_a = TF.trimul_gated_move_bw(da_t, xv, p_a, g_a, mask=(mv if fuse_bw_mask else None))
                        ttnn.deallocate(da_t)
                        gp_t.add_grad_slice(dp_a, [0, 0, 0, p_a], [B, N, N, p_a + slice_c])
                        gp_t.add_grad_slice(dg_a, [0, 0, 0, g_a], [B, N, N, g_a + slice_c])
                        dp_b, dg_b = TF.trimul_gated_move_bw(db_t, xv, p_b, g_b)
                        ttnn.deallocate(db_t)
                        gp_t.add_grad_slice(dp_b, [0, 0, 0, p_b], [B, N, N, p_b + slice_c])
                        gp_t.add_grad_slice(dg_b, [0, 0, 0, g_b], [B, N, N, g_b + slice_c])

                    STATS["trimul_cycle_bfp8_bwd" if use_bfp8 else "trimul_cycle_bf16_bwd"] += 1
            finally:
                for tv in (a_cur, b_cur):
                    if tv is not None:
                        try:
                            if tv.is_allocated():
                                ttnn.deallocate(tv)
                        except Exception:
                            pass
                if own_dc and dc_t is not None:
                    ttnn.deallocate(dc_t)
                if sms is not None:
                    sms["refs"] -= 1
                    if sms["refs"] <= 0 and sms["val"] is not None:
                        try:
                            if sms["val"].is_allocated():
                                ttnn.deallocate(sms["val"])
                        except Exception:
                            pass
                        sms["val"] = None
                elif mv is not None:
                    ttnn.deallocate(mv)

        return bw

    out_t = ag._tape(out_v, [gp_t], make, reads=(0,))
    if out_t.node is not None and out_t.node.fn is not None:
        out_t.node.fn._trimul_cycle_compact = _compact_ab
    return out_t, False


# ---------------------------------------------------------------------------
# Runtime Hook Installation (Zero Edits to Forbidden Shared Modules)
# ---------------------------------------------------------------------------

_LOCK = threading.RLock()
_ACTIVE_POLICY: PrecisionPolicy | None = None
_ORIGINALS: dict[str, Any] = {}
_LN_ORIG: dict[str, Any] = {}
_PAIR_SCOPE = threading.local()


def _tensor_rows(x) -> int:
    s = [int(d) for d in x.shape]
    rows = 1
    for d in s[:-1]:
        rows *= d
    return rows


def _fast_ln_bf16_ok(x, w, b) -> bool:
    if not LNF.LN_FWD_FUSED:
        return False
    if not isinstance(x, ttnn.Tensor) or x.dtype != ttnn.bfloat16:
        return False
    if _tensor_rows(x) < _LN_MIN_ROWS_BF16:
        return False
    return LNF.eligible_ln_fwd(x, w, b, out_dtype=ttnn.bfloat16, rms=False)


def _fast_ln_bfp8_raw(xv, wv, bv, eps: float, ckc):
    """Exact fp32-stats LayerNorm directly to `bfloat8_b` via `rfd4_ln_fwd` (zero standalone typecast)."""
    if (
        LNF.LN_FWD_FUSED
        and isinstance(xv, ttnn.Tensor)
        and _tensor_rows(xv) >= _LN_MIN_ROWS_BFP8
        and LNF.eligible_ln_fwd(xv, wv, bv, out_dtype=ttnn.bfloat8_b, rms=False)
    ):
        STATS["ln_fwd_bfp8"] += 1
        return LNF.ln_fwd_fused(xv, weight=wv, bias=bv, eps=eps, out_dtype=ttnn.bfloat8_b, rms=False)
    orig_ln = _LN_ORIG.get("layer_norm", ttnn.layer_norm)
    raw = orig_ln(xv, weight=wv, bias=bv, epsilon=eps, compute_kernel_config=ckc)
    out = ttnn.typecast(raw, ttnn.bfloat8_b)
    ttnn.deallocate(raw)
    return out


def _taped_ln_bfp8(x, weight, bias, eps: float, ckc):
    """Fused `LN -> bfp8_b` forward with exact `bf16` HiFi4 `ag._layer_norm_bw` backward when taped."""
    xv = x.value if isinstance(x, ag.Tensor) else x
    wv = weight.value if isinstance(weight, ag.Tensor) else weight
    bv = bias.value if isinstance(bias, ag.Tensor) else bias
    taped = ops.taping() and ag.is_grad_enabled()
    if taped:
        x_t = ag._wrap(x)
        w_t = ag._wrap(weight) if weight is not None else None
        b_t = ag._wrap(bias) if bias is not None else None
        parents = [t for t in (x_t, w_t, b_t) if t is not None]
        if not any(t.requires_grad for t in parents):
            taped = False
    with ag._no_param_scan(), ops.untaped_kernel():
        out_v = _fast_ln_bfp8_raw(xv, wv, bv, eps, ckc)
    if not taped:
        return ag.Tensor(out_v) if isinstance(x, ag.Tensor) else out_v
    bwcfg = ag.precise_config()

    def make():
        fn = ag._layer_norm_bw(x_t, w_t, b_t, eps, bwcfg, center=True)
        fn._keep_bf16_grad = True
        return fn

    return ag._tape(out_v, parents, make)


def _make_fast_ln_wrapper(orig_ln):
    def _fast_ttnn_layer_norm(x, *args, **kwargs):
        if (
            not args
            and kwargs.get("residual_input_tensor") is None
            and kwargs.get("program_config") is None
            and kwargs.get("output_tensor") is None
            and kwargs.get("recip_tensor") is None
        ):
            mc = kwargs.get("memory_config")
            mc_ok = (
                mc is None
                or (
                    mc.buffer_type == ttnn.BufferType.DRAM
                    and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
                )
            )
            if mc_ok:
                w = kwargs.get("weight")
                b = kwargs.get("bias")
                if _fast_ln_bf16_ok(x, w, b):
                    STATS["ln_fwd_bf16"] += 1
                    return LNF.ln_fwd_fused(
                        x,
                        weight=w,
                        bias=b,
                        eps=float(kwargs.get("epsilon", 1e-5)),
                        out_dtype=ttnn.bfloat16,
                        rms=False,
                    )
        return orig_ln(x, *args, **kwargs)

    return _fast_ttnn_layer_norm


def _install_ln_fwd_hook_locked() -> None:
    if _LN_ORIG or not LNF.LN_FWD_FUSED:
        return
    from .. import taped_ttnn as TT

    orig_ln = ttnn.layer_norm
    _LN_ORIG["layer_norm"] = orig_ln
    ttnn.layer_norm = _make_fast_ln_wrapper(orig_ln)
    TT.forget_shim_bindings("layer_norm")


def _uninstall_ln_fwd_hook_locked() -> None:
    if not _LN_ORIG:
        return
    from .. import taped_ttnn as TT

    ttnn.layer_norm = _LN_ORIG.pop("layer_norm")
    TT.forget_shim_bindings("layer_norm")


def active_policy() -> PrecisionPolicy | None:
    """Return the currently installed `PrecisionPolicy`, or `None` if inactive."""
    return _ACTIVE_POLICY


def _in_pair_scope() -> bool:
    return bool(getattr(_PAIR_SCOPE, "depth", 0) > 0)


def _trimul_eligible_fast(mod, x_in, mask, add_to_input, stream32, stats, stats_out) -> bool:
    """True when `mod(x_in, mask)` matches the clean RFD4 batched DRAM TriMul path."""
    from .. import tenstorrent as T

    if add_to_input or stats is not None or stats_out is not None:
        return False
    if mod.p_out_bias is not None or mod.g_out_bias is not None or mod._g_in_b is not None:
        return False
    # Never interfere with untaped serving T1/T2/gin/pair_tail fused kernels (`win_pre` / inference).
    # Under `ops.taping()` (both `ckpt=pair` initial forward and backward recompute), `stream32`
    # may be passed by `PairUpdateLayer` when `pair_tail` is in levers, and `TriangleMultiplication`
    # ignores it (`self.took_residual = False`).
    if not ops.taping():
        if stream32 is not None or T.lever("trimul_t1") or T.lever("trimul_t2") or T.lever("trimul_gin"):
            return False
    if T._dtype() == ttnn.float32:
        return False
    xv = x_in.value if isinstance(x_in, ag.Tensor) else x_in
    if xv.dtype != ttnn.bfloat16 or xv.layout != ttnn.TILE_LAYOUT:
        return False
    mc = xv.memory_config()
    if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return False
    s = [int(d) for d in xv.shape]
    if len(s) != 4:
        return False
    B, H, W, C_in = s
    C_hid = int(mod._hidden)
    if H != W or H < TBF.TILE or H % TBF.TILE != 0 or C_hid < TBF.TILE or C_hid % TBF.TILE != 0:
        return False
    if mask is not None:
        mv = mask.value if isinstance(mask, ag.Tensor) else mask
        if len(mv.shape) != 3:
            return False
    return True


def _make_trimul_multiply_hook(orig_multiply):
    from .. import tenstorrent as T
    from .. import trimul_fused as TF

    def _hooked_trimul_multiply(
        self,
        x_in,
        mask=None,
        add_to_input: bool = False,
        fused_residual=None,
        stream32=None,
        stats=None,
        stats_out=None,
    ):
        pol = _ACTIVE_POLICY
        if (
            pol is None
            or fused_residual is not None
            or (
                pol.trimul_bmm == "off"
                and pol.trimul_proj_bfp8 == "off"
                and pol.pair_bwd_dx_fidelity is None
                and pol.pair_bwd_dw_fidelity is None
                and not pol.bfp8_pair_lofi
            )
        ):
            return orig_multiply(self, x_in, mask, add_to_input, fused_residual, stream32, stats, stats_out)
        if not _trimul_eligible_fast(self, x_in, mask, add_to_input, stream32, stats, stats_out):
            return orig_multiply(self, x_in, mask, add_to_input, fused_residual, stream32, stats, stats_out)

        xv = x_in.value if isinstance(x_in, ag.Tensor) else x_in
        B, H = int(xv.shape[0]), int(xv.shape[1])
        C_hid = int(self._hidden)
        # Match `TriangleMultiplication._multiply`'s EXACT Hr/large_seq/chunk_size/group logic so
        # `_gp_in_chunks(chunk_size, group)` ALWAYS hits `self._gp_cache` prewarmed during
        # `DeviceFolds.recording()` (`single_chunk == True` for RFD4 N=256, B=1..4 -> zero missing grads!).
        Hr = T._trimul_route_n(H, B)
        memory_config = T._triangle_mul_memory_config(Hr)
        large_seq = memory_config.buffer_type == ttnn.BufferType.DRAM
        chunk_size = T._trimul_chunk_size(H, C_hid, B)
        if large_seq:
            chunk_size = T._trimul_inproj_chunk_cap(H, C_hid, B, chunk_size)
        n_pairs = C_hid // chunk_size
        group = T._trimul_inproj_group(H, chunk_size, B, n_pairs) if large_seq else 1
        gp_chunks = self._gp_in_chunks(chunk_size, group)
        if not gp_chunks:
            return orig_multiply(self, x_in, mask, add_to_input, fused_residual, stream32, stats, stats_out)
        slice_c = int(gp_chunks[0].shape[-1]) // 4
        if slice_c < TBF.TILE or slice_c % TBF.TILE != 0 or slice_c * len(gp_chunks) != C_hid:
            return orig_multiply(self, x_in, mask, add_to_input, fused_residual, stream32, stats, stats_out)

        self.took_residual = False
        self.stats_written = False
        ln_ckc = T.ln_compute_kernel_config(self.compute_kernel_config)
        base_mm_ckc = self.compute_kernel_config
        fwd_fid = pol.trunk_fidelity
        pair_bwd_fid = pol.pair_bwd_dx_fidelity or pol.bwd_dx_fidelity
        single_chunk = len(gp_chunks) == 1
        taping = ops.taping()

        # 1. Input LayerNorm (exact fp32-stats; fuses LN -> bfp8_b when cast_in_act is enabled)
        cast_in_act = pol.trimul_proj_bfp8 in ("a", "wa")
        cast_out_act = pol.trimul_proj_bfp8 == "wa"
        if cast_in_act:
            x_norm_in = _taped_ln_bfp8(
                x_in,
                self.in_norm_weight,
                self.in_norm_bias,
                1e-5,
                ln_ckc,
            )
            x_in_mm = x_norm_in
            STATS["trimul_proj_act_bfp8"] += 1
        else:
            x_norm_in = ttnn.layer_norm(
                x_in,
                weight=self.in_norm_weight,
                bias=self.in_norm_bias,
                epsilon=1e-5,
                compute_kernel_config=ln_ckc,
            )
            x_in_mm = x_norm_in

        # Precompute BMM compute configs once per call
        bmm_fwd_ckc = bmm_bwd_ckc = None
        if pol.trimul_bmm != "off":
            if pol.trimul_bmm == "bfp8_lofi":
                bmm_fwd_fid = "lofi"
                bmm_bwd_fid = "lofi"
            elif pol.trimul_bmm in ("bfp8_hifi2", "bfp8_dc_hifi2", "bfp8_hybrid"):
                bmm_fwd_fid = "lofi" if pol.bfp8_pair_lofi else "hifi2"
                bmm_bwd_fid = "lofi" if (pol.bfp8_pair_lofi or pol.pair_bwd_dx_fidelity == "lofi") else (
                    "lofi" if pol.bwd_dx_fidelity == "lofi" else "hifi2"
                )
            else:  # "bf16"
                bmm_fwd_fid = fwd_fid
                bmm_bwd_fid = pair_bwd_fid
            bmm_fwd_ckc = _ckc_with_fidelity(base_mm_ckc, bmm_fwd_fid)
            bmm_bwd_ckc = _ckc_with_fidelity(base_mm_ckc, bmm_bwd_fid)

        p_a = T.gp_off("p_a", slice_c)
        g_a = T.gp_off("g_a", slice_c)
        p_b = T.gp_off("p_b", slice_c)
        g_b = T.gp_off("g_b", slice_c)

        # Check `#29 trimul-v2` fused `trimul_back_ln` eligibility (taped single-chunk DRAM).
        # During `ckpt=pair` initial forward (`taping and not ag.is_grad_enabled()`), prefer
        # `#22`'s BFP8 `trimul_move_back_ln` when `out_norm` weights are already `[..., 32, C]`
        # rows; otherwise keep `#29`'s `trimul_back_ln` (which also handles 1D `[C]` weights).
        need_grad = taping and ag.is_grad_enabled()
        can_untaped_move_back_ln = bool(
            not need_grad
            and pol.trimul_bmm != "off"
            and pol.trimul_move_back_ln_untaped
            and single_chunk
            and _direct_ln_row_ok(self.out_norm_weight, self.out_norm_bias, slice_c)
        )
        use_back_ln = bool(
            taping
            and single_chunk
            and not can_untaped_move_back_ln
            and TF.FUSED
            and TF.FUSED_BACK_LN
            and self.out_norm_weight is not None
            and self.out_norm_bias is not None
            and slice_c <= 256
            and (self.out_norm_weight.value if isinstance(self.out_norm_weight, ag.Tensor) else self.out_norm_weight).dtype == ttnn.bfloat16
            and (self.out_norm_bias.value if isinstance(self.out_norm_bias, ag.Tensor) else self.out_norm_bias).dtype == ttnn.bfloat16
        )

        # 2 & 3. In-projection (composing with `#29` `trimul_in_proj_gout` when eligible)
        #        + TriMul contraction cycle (`#22` fused BMM or stock fallback)
        x_chunks = []
        out_normed = False
        taped_gout_xw = None
        taped_gout_off = 0
        for gp_w in gp_chunks:
            in_ckc = _select_ckc(base_mm_ckc, x_in_mm, gp_w, fid=fwd_fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
            gp_w_v = gp_w.value if isinstance(gp_w, ag.Tensor) else gp_w
            go_w_v = self.g_out_weight.value if isinstance(self.g_out_weight, ag.Tensor) else self.g_out_weight
            if (
                taping
                and single_chunk
                and TF.FUSED
                and TF.FUSED_GOUT
                and gp_w_v.dtype == go_w_v.dtype
                and int(gp_w_v.shape[-1]) % (4 * TF.TILE) == 0
                and int(go_w_v.shape[-1]) % TF.TILE == 0
                and TF.eligible_in_proj_gout(x_in_mm, gp_w, self.g_out_weight)
            ):
                gp_in_fused = TF.trimul_in_proj_gout(
                    x_in_mm, gp_w, self.g_out_weight,
                    in_ckc, ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16,
                )
                taped_gout_xw = gp_in_fused
                taped_gout_off = int(gp_w_v.shape[-1])
                STATS["trimul_v2_gout"] += 1
            else:
                gp_in_fused = T._in_proj_matmul(
                    x_in_mm, gp_w, in_ckc, ttnn.DRAM_MEMORY_CONFIG, None, dtype=ttnn.bfloat16,
                )

            x_c = None
            chunk_normed = False
            chunk_is_cm = False
            if pol.trimul_bmm != "off":
                x_c, chunk_normed = _run_trimul_bmm_cycle(
                    gp_in_fused,
                    p_a, g_a, p_b, g_b, slice_c,
                    incoming=bool(self.ending),
                    mask=mask,
                    out_norm_w=(self.out_norm_weight if single_chunk else None),
                    out_norm_b=(self.out_norm_bias if single_chunk else None),
                    ckc_fwd=bmm_fwd_ckc,
                    ckc_bwd=bmm_bwd_ckc,
                    mode=pol.trimul_bmm,
                    fuse_untaped_ln=(single_chunk and pol.trimul_move_back_ln_untaped),
                    return_channel_major=use_back_ln,
                )
                if x_c is not None:
                    chunk_is_cm = use_back_ln
                    out_normed = bool(single_chunk and chunk_normed)

            if x_c is None:
                # Fallback / `trimul_bmm == "off"` path (composes with `#29` FUSED_MASK + trimul_back_ln!)
                fuse_m = bool(
                    mask is not None
                    and TF.FUSED_MASK
                    and TF.eligible_gated_move(gp_in_fused, slice_c, ttnn.DRAM_MEMORY_CONFIG, mask=mask)
                )
                a_chunk = TF.trimul_gated_move(
                    gp_in_fused, p_a, g_a, slice_c,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mask=(mask if fuse_m else None),
                )
                b_chunk = TF.trimul_gated_move(gp_in_fused, p_b, g_b, slice_c, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                if mask is not None and not fuse_m:
                    m4 = ttnn.unsqueeze(mask, 1)
                    if taping:
                        m4 = ttnn.clone(m4)
                    a_chunk = ttnn.multiply_(a_chunk, m4)
                    if taping:
                        ttnn.deallocate(m4)
                seq_tiles = (H + 31) // 32
                pc = T._triangle_mul_program_config(seq_tiles, T._trimul_ibw_full(), T._trimul_subblock(), False)
                x_bmm = ttnn.matmul(
                    a_chunk, b_chunk,
                    compute_kernel_config=T._trimul_einsum_ckc(base_mm_ckc),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    program_config=pc,
                    dtype=ttnn.bfloat16,
                    transpose_a=bool(self.ending),
                    transpose_b=not bool(self.ending),
                )
                ttnn.deallocate(a_chunk)
                ttnn.deallocate(b_chunk)
                if use_back_ln:
                    x_c = x_bmm
                    chunk_is_cm = True
                else:
                    x_c = TF.trimul_move_back(x_bmm, ttnn.DRAM_MEMORY_CONFIG)
                    ttnn.deallocate(x_bmm)

            if taped_gout_xw is None:
                ttnn.deallocate(gp_in_fused)
            x_chunks.append(x_c)

        # 4. Output LayerNorm (fused `#29 trimul_back_ln` when channel-major, or separate LN)
        if single_chunk and chunk_is_cm:
            c_cm = x_chunks[0]
            c_cm_v = c_cm.value if isinstance(c_cm, ag.Tensor) else c_cm
            if TF.eligible_back_ln(c_cm_v, self.out_norm_weight, self.out_norm_bias, ttnn.DRAM_MEMORY_CONFIG):
                x = TF.trimul_back_ln(
                    c_cm, self.out_norm_weight, self.out_norm_bias, 1e-5,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                ttnn.deallocate(c_cm)
                out_normed = True
                STATS["trimul_v2_back_ln"] += 1
            else:
                x = TF.trimul_move_back(c_cm, ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(c_cm)
        elif single_chunk:
            x = x_chunks[0]
        else:
            x = ttnn.concat(x_chunks, dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for xc in x_chunks:
                ttnn.deallocate(xc)

        if not out_normed:
            if cast_in_act:
                xn = _taped_ln_bfp8(
                    x,
                    self.out_norm_weight,
                    self.out_norm_bias,
                    1e-5,
                    ln_ckc,
                )
                STATS["trimul_proj_act_bfp8"] += 1
            else:
                xn = ttnn.layer_norm(
                    x,
                    weight=self.out_norm_weight,
                    bias=self.out_norm_bias,
                    epsilon=1e-5,
                    compute_kernel_config=ln_ckc,
                )
            ttnn.deallocate(x)
            x = xn
            x_out_mm = x
        elif cast_out_act:
            x_out_mm = ttnn.typecast(x, ttnn.bfloat8_b)
            ttnn.deallocate(x)
            STATS["trimul_proj_act_bfp8"] += 1
        else:
            x_out_mm = x

        # 5. Output projection & output gate (composing with `#29` `trimul_out_gate` when `taped_gout_xw`)
        p_ckc = _select_ckc(base_mm_ckc, x_out_mm, self.out_p_weight, fid=fwd_fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
        p_out = T._trimul_out_proj(x_out_mm, self.out_p_weight, p_ckc, None)
        ttnn.deallocate(x_out_mm)

        if taped_gout_xw is not None:
            if x_in_mm is not x_norm_in:
                ttnn.deallocate(x_in_mm)
            ttnn.deallocate(x_norm_in)
            out = TF.trimul_out_gate(p_out, taped_gout_xw, taped_gout_off)
            ttnn.deallocate(p_out)
            ttnn.deallocate(taped_gout_xw)
            return out

        g_ckc = _select_ckc(base_mm_ckc, x_in_mm, self.g_out_weight, fid=fwd_fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
        g_out = T._trimul_out_proj(x_in_mm, self.g_out_weight, g_ckc, None)
        if x_in_mm is not x_norm_in:
            ttnn.deallocate(x_in_mm)
        ttnn.deallocate(x_norm_in)

        out = ttnn.multiply_(p_out, g_out, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
        return out

    return _hooked_trimul_multiply


def _make_trimul_init_hook(orig_init):
    from .. import tenstorrent as T

    def _hooked_trimul_init(self, ending, state_dict, compute_kernel_config, gated_move=False):
        pol = _ACTIVE_POLICY
        if pol is None or pol.trimul_proj_bfp8 not in ("w", "wa") or T._dtype() == ttnn.float32:
            orig_init(self, ending, state_dict, compute_kernel_config, gated_move=gated_move)
            return
        # Intercept `torch_to_tt` on the first upload so DeviceFolds records a single bfp8 spec
        # for `g_out.weight` and `p_out.weight` (zero orphan bf16 handles).
        orig_ttt = self.torch_to_tt

        def _b8_ttt(key, *args, **kwargs):
            if key in ("g_out.weight", "p_out.weight") and kwargs.get("dtype") is None:
                kwargs = {**kwargs, "dtype": ttnn.bfloat8_b}
                STATS["trimul_proj_w_bfp8"] += 1
            return orig_ttt(key, *args, **kwargs)

        self.torch_to_tt = _b8_ttt
        try:
            orig_init(self, ending, state_dict, compute_kernel_config, gated_move=gated_move)
        finally:
            if "torch_to_tt" in self.__dict__:
                del self.__dict__["torch_to_tt"]

    return _hooked_trimul_init


def _make_trimul_gp_chunks_hook(orig_gp_chunks):
    from .. import tenstorrent as T

    def _hooked_gp_chunks(self, C: int, group: int = 1):
        pol = _ACTIVE_POLICY
        if (
            pol is None
            or pol.trimul_proj_bfp8 not in ("w", "wa")
            or T._dtype() == ttnn.float32
            or self.g_in_weight is not None
        ):
            return orig_gp_chunks(self, C, group)
        key = (C * group, T.gp_roles())
        cached = self._gp_cache.get(key)
        if cached is not None:
            return cached
        chunks = [
            ttnn.from_torch(
                t, layout=ttnn.TILE_LAYOUT, device=self.device, dtype=ttnn.bfloat8_b,
            )
            for t in self._gp_fused_order((self._g_in_t, self._p_in_t), C, group)
        ]
        self._gp_cache[key] = chunks
        STATS["trimul_proj_w_bfp8"] += len(chunks)
        return chunks

    return _hooked_gp_chunks


def _make_attn_init_hook(orig_init):
    from .. import tenstorrent as T

    def _hooked_attn_init(self, state_dict, ckc, n_heads: int, dtype=None, attn_dtype=None, *, mm_ckc=None, bfp8: bool = False):
        pol = _ACTIVE_POLICY
        if pol is None or not pol.attn_go_bfp8 or bfp8 or T._dtype() == ttnn.float32:
            orig_init(self, state_dict, ckc, n_heads, dtype=dtype, attn_dtype=attn_dtype, mm_ckc=mm_ckc, bfp8=bfp8)
            return
        # Keep attn_fp32 Q/K/V/SDPA 100% fp32; upload only `to_g.weight` & `to_out_node.weight` in bfp8.
        orig_ttt = self.torch_to_tt

        def _b8_ttt(key, *args, **kwargs):
            if key in ("to_g.weight", "to_out_node.weight"):
                kwargs = {**kwargs, "dtype": ttnn.bfloat8_b}
                STATS["attn_go_bfp8"] += 1
            return orig_ttt(key, *args, **kwargs)

        self.torch_to_tt = _b8_ttt
        try:
            orig_init(self, state_dict, ckc, n_heads, dtype=dtype, attn_dtype=attn_dtype, mm_ckc=mm_ckc, bfp8=bfp8)
        finally:
            if "torch_to_tt" in self.__dict__:
                del self.__dict__["torch_to_tt"]

    return _hooked_attn_init


def _make_pair_transition_hook(orig_pt):
    from . import pair_transition as PT

    def _hooked_pair_transition(
        z, ln_w, ln_b, w1, b1, w2, b2, *, eps: float, ckc, mm_ckc, dtype, hidden_dtype,
    ):
        pol = _ACTIVE_POLICY
        if (
            pol is None
            or (
                pol.pair_trans_bfp8 not in ("a", "wa", "all")
                and not pol.bfp8_pair_lofi
                and pol.pair_bwd_dx_fidelity is None
                and pol.pair_bwd_dw_fidelity is None
                and pol.bwd_dx_fidelity == pol.trunk_fidelity
                and pol.bwd_dw_fidelity == pol.trunk_fidelity
            )
        ):
            return orig_pt(
                z, ln_w, ln_b, w1, b1, w2, b2,
                eps=eps, ckc=ckc, mm_ckc=mm_ckc, dtype=dtype, hidden_dtype=hidden_dtype,
            )
        if not PT.eligible(z, w1, w2):
            return None

        zv = z.value if isinstance(z, ag.Tensor) else z
        ln_wv = ln_w.value if isinstance(ln_w, ag.Tensor) else ln_w
        ln_bv = ln_b.value if isinstance(ln_b, ag.Tensor) else ln_b
        w1v = w1.value if isinstance(w1, ag.Tensor) else w1
        b1v = b1.value if isinstance(b1, ag.Tensor) else b1
        w2v = w2.value if isinstance(w2, ag.Tensor) else w2
        b2v = b2.value if isinstance(b2, ag.Tensor) else b2

        cast_zn = pol.pair_trans_bfp8 in ("a", "wa", "all") and zv.dtype == ttnn.bfloat16
        cast_bwd_g = pol.pair_trans_bfp8 == "all" and dtype == ttnn.bfloat16
        fwd_fid = pol.trunk_fidelity
        dx_fid = pol.pair_bwd_dx_fidelity or pol.bwd_dx_fidelity
        dw_fid = pol.pair_bwd_dw_fidelity or pol.bwd_dw_fidelity

        taped = ops.taping() and ag.is_grad_enabled()
        if taped:
            z_t = ag._wrap(z)
            ln_wt, ln_bt = ag._wrap(ln_w), ag._wrap(ln_b)
            w1_t, b1_t = ag._wrap(w1), ag._wrap(b1)
            w2_t, b2_t = ag._wrap(w2), ag._wrap(b2)
            parents = [t for t in (z_t, ln_wt, ln_bt, w1_t, b1_t, w2_t, b2_t) if t is not None]
            if not any(t.requires_grad for t in parents):
                taped = False

        with ag._no_param_scan():
            if cast_zn:
                zn = _fast_ln_bfp8_raw(zv, ln_wv, ln_bv, eps, ckc)
                STATS["pair_trans_wa"] += 1
            else:
                zn = ttnn.layer_norm(zv, weight=ln_wv, bias=ln_bv, epsilon=eps, compute_kernel_config=ckc)
            w1_ckc = _select_ckc(mm_ckc, zn, w1v, fid=fwd_fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
            h = PT._minimal_mm(zn, w1v, bias=b1v, activation="relu", ckc=w1_ckc, dtype=hidden_dtype)
            if not taped:
                ttnn.deallocate(zn)
            w2_ckc = _select_ckc(mm_ckc, h, w2v, fid=fwd_fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
            out_v = PT._minimal_mm(h, w2v, bias=b2v, activation=None, ckc=w2_ckc, dtype=dtype)
            if not taped:
                ttnn.deallocate(h)

        if not taped:
            return ag.Tensor(out_v) if isinstance(z, ag.Tensor) else out_v

        pcfg = ag.precise_config()
        zshape = zv.shape
        w1shape, w2shape = w1v.shape, w2v.shape

        def make():
            def bw(g):
                g_in = g
                dy = g if g.dtype == dtype else ttnn.typecast(g, dtype)
                dy_owned = dy is not g

                if b2_t is not None and b2_t.requires_grad:
                    b2_t.add_grad(ag._sum_leading(g_in, b2_t.value.shape))

                dy_mm = ttnn.typecast(dy, ttnn.bfloat8_b) if cast_bwd_g else dy
                if w2_t.requires_grad:
                    hf = ag._flat2d(h)
                    gf = ag._flat2d(dy_mm)
                    dw2_ckc = _select_ckc(pcfg, hf, gf, fid=dw_fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
                    dw2 = ag._mmvjp_dw(hf, gf, dw2_ckc) or ag._matmul(
                        hf, gf, transpose_a=True, dtype=ttnn.float32, compute_kernel_config=dw2_ckc,
                    )
                    w2_t.add_grad(ag._reduce_to(dw2, w2shape))

                need_h_path = (
                    z_t.requires_grad
                    or w1_t.requires_grad
                    or (b1_t is not None and b1_t.requires_grad)
                    or (ln_wt is not None and ln_wt.requires_grad)
                    or (ln_bt is not None and ln_bt.requires_grad)
                )
                if not need_h_path:
                    ttnn.deallocate(h)
                    ttnn.deallocate(zn)
                    if dy_mm is not dy:
                        ttnn.deallocate(dy_mm)
                    if dy_owned:
                        ttnn.deallocate(dy)
                    return

                w2_cur = w2_t.value
                w2_tr = ttnn.transpose(w2_cur, -2, -1)
                dx2_ckc = _select_ckc(pcfg, dy_mm, w2_tr, fid=dx_fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
                dh = PT._minimal_mm(dy_mm, w2_tr, ckc=dx2_ckc, dtype=dtype)
                ttnn.deallocate(w2_tr)
                if dy_mm is not dy:
                    ttnn.deallocate(dy_mm)
                if dy_owned:
                    ttnn.deallocate(dy)

                need_b1 = b1_t is not None and b1_t.requires_grad
                from .pair_trans_fused import eligible_relu_bw, relu_bw_fused
                if eligible_relu_bw(dh, h, return_bias_grad=need_b1):
                    if need_b1:
                        dh_pre, db1 = relu_bw_fused(dh, h, return_bias_grad=True, in_place=True)
                        ttnn.deallocate(h)
                        if dh_pre is not dh:
                            ttnn.deallocate(dh)
                        b1_t.add_grad(ag._reduce_to(db1, b1_t.value.shape))
                    else:
                        dh_pre = relu_bw_fused(dh, h, return_bias_grad=False, in_place=True)
                        ttnn.deallocate(h)
                        if dh_pre is not dh:
                            ttnn.deallocate(dh)
                else:
                    if ag.RELU_BW_GATED and h.dtype != ttnn.bfloat8_b:
                        dh_pre = ttnn.multiply(dh, h, input_tensor_b_activations=[ttnn.UnaryOpType.GTZ])
                        ttnn.deallocate(h)
                        ttnn.deallocate(dh)
                    else:
                        mask_h = ttnn.gtz(h)
                        ttnn.deallocate(h)
                        dh_pre = ttnn.multiply(dh, mask_h)
                        ttnn.deallocate(mask_h)
                        ttnn.deallocate(dh)
                    if need_b1:
                        b1_t.add_grad(ag._sum_leading(dh_pre, b1_t.value.shape))

                dh_mm = ttnn.typecast(dh_pre, ttnn.bfloat8_b) if cast_bwd_g else dh_pre
                if w1_t.requires_grad:
                    znf = ag._flat2d(zn)
                    dhf = ag._flat2d(dh_mm)
                    dw1_ckc = _select_ckc(pcfg, znf, dhf, fid=dw_fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
                    dw1 = ag._mmvjp_dw(znf, dhf, dw1_ckc) or ag._matmul(
                        znf, dhf, transpose_a=True, dtype=ttnn.float32, compute_kernel_config=dw1_ckc,
                    )
                    w1_t.add_grad(ag._reduce_to(dw1, w1shape))
                ttnn.deallocate(zn)

                need_ln_path = (
                    z_t.requires_grad
                    or (ln_wt is not None and ln_wt.requires_grad)
                    or (ln_bt is not None and ln_bt.requires_grad)
                )
                if not need_ln_path:
                    if dh_mm is not dh_pre:
                        ttnn.deallocate(dh_mm)
                    ttnn.deallocate(dh_pre)
                    return

                w1_cur = w1_t.value
                w1_tr = ttnn.transpose(w1_cur, -2, -1)
                dx1_ckc = _select_ckc(pcfg, dh_mm, w1_tr, fid=dx_fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
                dzn = PT._minimal_mm(dh_mm, w1_tr, ckc=dx1_ckc, dtype=dtype)
                ttnn.deallocate(w1_tr)
                if dh_mm is not dh_pre:
                    ttnn.deallocate(dh_mm)
                ttnn.deallocate(dh_pre)

                if tuple(int(d) for d in dzn.shape) != tuple(int(d) for d in zshape):
                    dzn_r = ttnn.reshape(dzn, list(zshape))
                    if dzn_r is not dzn:
                        ttnn.deallocate(dzn)
                    dzn = dzn_r

                ag._layer_norm_bw(z_t, ln_wt, ln_bt, eps, pcfg, center=True)(dzn)
                ttnn.deallocate(dzn)

            return bw

        return ag._tape(out_v, parents, make, reads=(0,))

    return _hooked_pair_transition


def _make_autograd_hooks(orig_dx, orig_dw, orig_mm, orig_pmm_or):
    """Wrap autograd matmul VJPs so split `dX`/`dW` & `bfp8_pair_lofi` reach every matmul."""

    def _is_pair_2d(a) -> bool:
        # Pair-sized flattened activations at mbs>=1, N>=128 have M >= 16384 (vs token M <= 4096).
        try:
            return len(a.shape) == 2 and int(a.shape[0]) >= 16384
        except Exception:  # noqa: BLE001
            return False

    def _hooked_mmvjp_dx(v, w, cfg, pre=False):
        pol = _ACTIVE_POLICY
        if pol is not None and not _has_fp32(v, w) and (
            pol.bwd_dx_fidelity != pol.trunk_fidelity
            or pol.pair_bwd_dx_fidelity is not None
            or pol.bfp8_pair_lofi
        ):
            fid = (
                pol.pair_bwd_dx_fidelity
                if (pol.pair_bwd_dx_fidelity is not None and _is_pair_2d(v))
                else pol.bwd_dx_fidelity
            )
            new_cfg = _select_ckc(cfg, v, w, fid=fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
            if new_cfg is not cfg:
                STATS["bw_dx_override"] += 1
                cfg = new_cfg
        return orig_dx(v, w, cfg, pre=pre)

    def _hooked_mmvjp_dw(x, g, cfg):
        pol = _ACTIVE_POLICY
        if pol is not None and not _has_fp32(x, g) and (
            pol.bwd_dw_fidelity != pol.trunk_fidelity
            or pol.pair_bwd_dw_fidelity is not None
            or pol.bfp8_pair_lofi
        ):
            fid = (
                pol.pair_bwd_dw_fidelity
                if (pol.pair_bwd_dw_fidelity is not None and _is_pair_2d(x))
                else pol.bwd_dw_fidelity
            )
            new_cfg = _select_ckc(cfg, x, g, fid=fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
            if new_cfg is not cfg:
                STATS["bw_dw_override"] += 1
                cfg = new_cfg
        return orig_dw(x, g, cfg)

    def _hooked_matmul(a, b, **kw):
        pol = _ACTIVE_POLICY
        tmp = []
        if pol is not None and not _has_fp32(a, b):
            ta = bool(kw.get("transpose_a", False))
            tb = bool(kw.get("transpose_b", False))
            # Work around `autograd._matmul` setting `core_grid` BEFORE its mixed `{bfp8, bf16}`
            # cast, which caused `_dw_2d_plan` to decline `DW_2D` (`+545 ms/step` on `pair_wa` and
            # lost `DW_2D` on `PairTransition` w2 under `mlp_act`). Pre-casting to same-dtype
            # `bfloat8_b` lets `_mm_layout.plan` serve `DW_2D` on the first try.
            if ta and not tb and kw.get("dtype") == ttnn.float32 and {a.dtype, b.dtype} == {ttnn.bfloat8_b, ttnn.bfloat16}:
                if a.dtype != ttnn.bfloat8_b:
                    a = ttnn.typecast(a, ttnn.bfloat8_b)
                    tmp.append(a)
                if b.dtype != ttnn.bfloat8_b:
                    b = ttnn.typecast(b, ttnn.bfloat8_b)
                    tmp.append(b)
                STATS["dw_mixed_bfp8_fixed"] += 1
            # dW = X^T @ G -> fp32 (including DW_2D and _split_k)
            if ta and not tb and kw.get("dtype") == ttnn.float32 and (
                pol.bwd_dw_fidelity != pol.trunk_fidelity
                or pol.pair_bwd_dw_fidelity is not None
                or pol.bfp8_pair_lofi
            ):
                fid = (
                    pol.pair_bwd_dw_fidelity
                    if (pol.pair_bwd_dw_fidelity is not None and _is_pair_2d(a))
                    else pol.bwd_dw_fidelity
                )
                cfg = kw.get("compute_kernel_config")
                new_cfg = _select_ckc(cfg, a, b, fid=fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
                if new_cfg is not cfg:
                    STATS["bw_dw_override"] += 1
                    kw = {**kw, "compute_kernel_config": new_cfg}
            elif tb and not ta and (
                pol.bwd_dx_fidelity != pol.trunk_fidelity
                or pol.pair_bwd_dx_fidelity is not None
                or pol.bfp8_pair_lofi
            ):
                fid = (
                    pol.pair_bwd_dx_fidelity
                    if (pol.pair_bwd_dx_fidelity is not None and _is_pair_2d(a))
                    else pol.bwd_dx_fidelity
                )
                cfg = kw.get("compute_kernel_config")
                new_cfg = _select_ckc(cfg, a, b, fid=fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
                if new_cfg is not cfg:
                    STATS["bw_dx_override"] += 1
                    kw = {**kw, "compute_kernel_config": new_cfg}
        try:
            return orig_mm(a, b, **kw)
        finally:
            for t in tmp:
                ttnn.deallocate(t)

    def _hooked_pair_mm_or(a, b, tb, fallback, cfg):
        pol = _ACTIVE_POLICY
        if pol is not None and not _has_fp32(a, b) and (
            pol.bwd_dx_fidelity != pol.trunk_fidelity
            or pol.pair_bwd_dx_fidelity is not None
            or pol.bfp8_pair_lofi
        ):
            fid = (
                pol.pair_bwd_dx_fidelity
                if (pol.pair_bwd_dx_fidelity is not None and _is_pair_2d(a))
                else pol.bwd_dx_fidelity
            )
            new_cfg = _select_ckc(cfg, a, b, fid=fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
            if new_cfg is not cfg:
                STATS["bw_dx_override"] += 1
                cfg = new_cfg
        return orig_pmm_or(a, b, tb, fallback, cfg)

    return _hooked_mmvjp_dx, _hooked_mmvjp_dw, _hooked_matmul, _hooked_pair_mm_or


def _make_compressed_pair_transition_hook(orig_cpt):
    """Hook `trunk_ckpt.compressed_pair_transition` so fused `LN -> bfp8_b` and split
    forward / `dX` / `dW` / `bfp8_pair_lofi` reach PairTransition under `ckpt=pair`."""

    def _hooked_compressed_pair_transition(
        pu,
        zb,
        pair_mask_c,
        *,
        eps: float = 1e-5,
        compress_h1: bool = True,
        compress_zn: bool = True,
        recompute_zn: bool = False,
    ):
        pol = _ACTIVE_POLICY
        if (
            pol is None
            or (
                pol.pair_trans_bfp8 not in ("a", "wa", "all")
                and not pol.bfp8_pair_lofi
                and pol.pair_bwd_dx_fidelity is None
                and pol.pair_bwd_dw_fidelity is None
                and pol.bwd_dx_fidelity == pol.trunk_fidelity
                and pol.bwd_dw_fidelity == pol.trunk_fidelity
            )
        ):
            return orig_cpt(
                pu, zb, pair_mask_c,
                eps=eps, compress_h1=compress_h1, compress_zn=compress_zn, recompute_zn=recompute_zn,
            )

        from .. import pair_mm as _pmm
        from ..tenstorrent import CORE_GRID_MAIN
        from .pair_trans_fused import _minimal_mm, eligible_pair_transition, eligible_relu_bw, relu_bw_fused
        from .trunk_ckpt import _fast_ln_fwd

        if not ops.taping() or not ag.is_grad_enabled():
            return pu._transition(zb, pair_mask_c)

        zb_t = ag._wrap(zb)
        w_ln = ag._wrap(pu.tr_ln_w)
        b_ln = ag._wrap(pu.tr_ln_b)
        w1 = ag._wrap(pu.tr_w1)
        b1 = ag._wrap(pu.tr_b1)
        w2 = ag._wrap(pu.tr_w2)
        b2 = ag._wrap(pu.tr_b2)
        mask_v = getattr(pair_mask_c, "value", pair_mask_c) if pair_mask_c is not None else None

        ckc = pu.compute_kernel_config
        mm_ckc = pu.mm_ckc
        dtype = pu.dtype
        h_dtype = dtype if compress_h1 else getattr(pu, "tr_hidden_dtype", dtype)
        use_min_mm = eligible_pair_transition(zb_t.value, w1.value, w2.value)

        cast_zn = pol.pair_trans_bfp8 in ("a", "wa", "all") and zb_t.value.dtype == ttnn.bfloat16
        cast_bwd_g = pol.pair_trans_bfp8 == "all" and dtype == ttnn.bfloat16
        fwd_fid = pol.trunk_fidelity
        dx_fid = pol.pair_bwd_dx_fidelity or pol.bwd_dx_fidelity
        dw_fid = pol.pair_bwd_dw_fidelity or pol.bwd_dw_fidelity

        STATS["pair_trans_ckpt"] += 1
        with ops.suspend_tape():
            if cast_zn:
                zn_v = _fast_ln_bfp8_raw(zb_t.value, w_ln.value, b_ln.value, eps, ckc)
                STATS["pair_trans_wa"] += 1
            else:
                zn_v = _fast_ln_fwd(zb_t.value, w_ln.value, b_ln.value, eps, ckc)
            zn_shape = zn_v.shape
            w1_ckc = _select_ckc(mm_ckc, zn_v, w1.value, fid=fwd_fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
            if use_min_mm:
                h1_bf16 = _minimal_mm(
                    zn_v, w1.value, bias=b1.value, activation="relu", ckc=w1_ckc, dtype=h_dtype,
                )
            else:
                h1_bf16 = _pmm.or_linear(
                    ttnn.linear, zn_v, w1.value, bias=b1.value,
                    dtype=h_dtype, activation="relu", compute_kernel_config=w1_ckc,
                )
            if recompute_zn:
                ttnn.deallocate(zn_v)
                zn_save = None
            elif compress_zn and zn_v.dtype != ttnn.bfloat8_b:
                zn_save = ttnn.typecast(zn_v, ttnn.bfloat8_b)
                ttnn.deallocate(zn_v)
            else:
                zn_save = zn_v

            w2_ckc = _select_ckc(mm_ckc, h1_bf16, w2.value, fid=fwd_fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
            if use_min_mm:
                out_v = _minimal_mm(
                    h1_bf16, w2.value, bias=b2.value, activation=None, ckc=w2_ckc, dtype=dtype,
                )
            else:
                out_v = _pmm.or_linear(
                    ttnn.linear, h1_bf16, w2.value, bias=b2.value,
                    dtype=dtype, compute_kernel_config=w2_ckc, core_grid=CORE_GRID_MAIN,
                )
            if mask_v is not None:
                masked_v = ttnn.multiply(out_v, mask_v)
                ttnn.deallocate(out_v)
                out_v = masked_v

            if compress_h1:
                _rm_bf16 = ttnn.gtz(h1_bf16)
                h1_rmask = ttnn.typecast(_rm_bf16, ttnn.bfloat4_b)
                ttnn.deallocate(_rm_bf16)
                h1_v = ttnn.typecast(h1_bf16, ttnn.bfloat8_b)
                ttnn.deallocate(h1_bf16)
            else:
                h1_rmask = None
                h1_v = h1_bf16

        parents = [zb_t, w_ln, b_ln, w1, b1, w2, b2]
        h1_shape = h1_v.shape
        w1_shape = w1.value.shape
        w2_shape = w2.value.shape
        pcfg = ag.precise_config()
        bwcfg2_dx = _select_ckc(pcfg, out_v, w2.value, fid=dx_fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
        bwcfg1_dx = _select_ckc(pcfg, out_v, w1.value, fid=dx_fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)

        def make():
            ln_bw = ag._layer_norm_bw(zb_t, w_ln, b_ln, eps, pcfg, center=True)

            def bw(g):
                g_cur = g
                own_g = False
                if mask_v is not None:
                    g_cur = ttnn.multiply(g, mask_v)
                    own_g = True
                elif g.dtype != dtype:
                    g_cur = ttnn.typecast(g, dtype)
                    own_g = True

                if b2.requires_grad:
                    b2.add_grad(ag._sum_leading(g if mask_v is None else g_cur, b2.value.shape))

                g_mm = ttnn.typecast(g_cur, ttnn.bfloat8_b) if cast_bwd_g else g_cur
                if w2.requires_grad:
                    hf, gf = ag._flat2d(h1_v), ag._flat2d(g_mm)
                    dw2_ckc = _select_ckc(pcfg, hf, gf, fid=dw_fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
                    w2.add_grad(ag._reduce_to(
                        ag._mmvjp_dw(hf, gf, dw2_ckc) or ag._matmul(
                            hf, gf, transpose_a=True,
                            compute_kernel_config=dw2_ckc, dtype=ttnn.float32,
                        ),
                        w2_shape,
                    ))

                dx2_ckc = _select_ckc(bwcfg2_dx, g_mm, w2.value, fid=dx_fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
                if use_min_mm:
                    w2_tr = ttnn.transpose(w2.value, -2, -1)
                    dh1 = _minimal_mm(g_mm, w2_tr, ckc=dx2_ckc, dtype=dtype)
                    ttnn.deallocate(w2_tr)
                else:
                    dh1 = ag._reduce_to(
                        ag._via2d(
                            g_mm,
                            lambda v: ag._pair_mm_or(
                                v, w2.value, True,
                                lambda: ag._mmvjp_dx(v, w2.value, dx2_ckc) or ag._matmul(
                                    v, w2.value, transpose_b=True, compute_kernel_config=dx2_ckc,
                                ),
                                dx2_ckc,
                            ),
                        ),
                        h1_shape,
                    )
                if g_mm is not g_cur:
                    ttnn.deallocate(g_mm)
                if own_g:
                    ttnn.deallocate(g_cur)

                need_b1 = b1.requires_grad
                b1_done = False
                if h1_rmask is not None:
                    ttnn.deallocate(h1_v)
                    dh1_m = ttnn.multiply(dh1, h1_rmask)
                    ttnn.deallocate(dh1)
                    ttnn.deallocate(h1_rmask)
                elif eligible_relu_bw(dh1, h1_v, return_bias_grad=need_b1):
                    if need_b1:
                        dh1_m, db1 = relu_bw_fused(dh1, h1_v, return_bias_grad=True, in_place=True)
                        ttnn.deallocate(h1_v)
                        if dh1_m is not dh1:
                            ttnn.deallocate(dh1)
                        b1.add_grad(ag._reduce_to(db1, b1.value.shape))
                        b1_done = True
                    else:
                        dh1_m = relu_bw_fused(dh1, h1_v, return_bias_grad=False, in_place=True)
                        ttnn.deallocate(h1_v)
                        if dh1_m is not dh1:
                            ttnn.deallocate(dh1)
                else:
                    rm = ttnn.gtz(h1_v)
                    ttnn.deallocate(h1_v)
                    dh1_m = ttnn.multiply(dh1, rm)
                    ttnn.deallocate(dh1)
                    ttnn.deallocate(rm)

                if need_b1 and not b1_done:
                    b1.add_grad(ag._sum_leading(dh1_m, b1.value.shape))

                dh1_mm = ttnn.typecast(dh1_m, ttnn.bfloat8_b) if cast_bwd_g else dh1_m
                if w1.requires_grad:
                    if zn_save is None:
                        if cast_zn:
                            zn_cur = _fast_ln_bfp8_raw(zb_t.value, w_ln.value, b_ln.value, eps, ckc)
                        else:
                            zn_cur = _fast_ln_fwd(zb_t.value, w_ln.value, b_ln.value, eps, ckc)
                    else:
                        zn_cur = zn_save
                    zf, df = ag._flat2d(zn_cur), ag._flat2d(dh1_mm)
                    dw1_ckc = _select_ckc(pcfg, zf, df, fid=dw_fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
                    w1.add_grad(ag._reduce_to(
                        ag._mmvjp_dw(zf, df, dw1_ckc) or ag._matmul(
                            zf, df, transpose_a=True,
                            compute_kernel_config=dw1_ckc, dtype=ttnn.float32,
                        ),
                        w1_shape,
                    ))
                    ttnn.deallocate(zn_cur)
                elif zn_save is not None:
                    ttnn.deallocate(zn_save)

                dx1_ckc = _select_ckc(bwcfg1_dx, dh1_mm, w1.value, fid=dx_fid, bfp8_pair_lofi=pol.bfp8_pair_lofi)
                if use_min_mm:
                    w1_tr = ttnn.transpose(w1.value, -2, -1)
                    dzn = _minimal_mm(dh1_mm, w1_tr, ckc=dx1_ckc, dtype=dtype)
                    ttnn.deallocate(w1_tr)
                    if tuple(int(d) for d in dzn.shape) != tuple(int(d) for d in zn_shape):
                        dzn_r = ttnn.reshape(dzn, list(zn_shape))
                        if dzn_r is not dzn:
                            ttnn.deallocate(dzn)
                        dzn = dzn_r
                else:
                    dzn = ag._reduce_to(
                        ag._via2d(
                            dh1_mm,
                            lambda v: ag._pair_mm_or(
                                v, w1.value, True,
                                lambda: ag._mmvjp_dx(v, w1.value, dx1_ckc) or ag._matmul(
                                    v, w1.value, transpose_b=True, compute_kernel_config=dx1_ckc,
                                ),
                                dx1_ckc,
                            ),
                        ),
                        zn_shape,
                    )
                if dh1_mm is not dh1_m:
                    ttnn.deallocate(dh1_mm)
                ttnn.deallocate(dh1_m)

                ln_bw(dzn)
                ttnn.deallocate(dzn)

            return bw

        return ag._tape(out_v, parents, make, reads=(0,))

    return _hooked_compressed_pair_transition


def _make_closure_grad_hook(orig_cg):
    """Preserve `bfloat16` cotangents for `_taped_ln_bfp8` outputs (`__slots__`-safe).

    Avoids `autograd.Tensor.closure_grad`'s downcast to `bfloat8_b`, saving a full DRAM
    typecast pass and keeping single-pass `lnbw` eligible on every `TriMul.in_norm` backward.
    """

    def _hooked_closure_grad(self):
        node = self.node
        if (
            node is not None
            and getattr(node.fn, "_keep_bf16_grad", False)
            and self.value is not None
            and self.value.dtype == ttnn.bfloat8_b
        ):
            self._join_parts()
            if self._pend is not None:
                pend, self._pend = self._pend, None
                ag.FANIN_CAST_STATS["served"] += 1
                self._grad = ag._rne_add.round_add(self._grad, pend)
                return self._grad
            g = self.grad
            if g is not None and g.dtype == ttnn.float32:
                g = ttnn.typecast(g, ttnn.bfloat16)
            return g
        return orig_cg(self)

    return _hooked_closure_grad


def _make_compact_trimul_tape_hook(orig_compact):
    """Extend `trunk_ckpt.compact_trimul_tape` to evict `bfloat8_b` `x_norm_in` and `xw`.

    When `trimul_proj_bfp8` produces `x_norm_in` via fused `LN -> bfp8_b`, stock
    `compact_trimul_tape._is_dram_bf16(x_norm_in)` returns False, which disables both
    `do_in_norm` and `do_xw` (~846 MB/TriMul at mbs=4 -> OOM on 8x4). This hook lets
    `orig_compact` evict `a/b` and `x_normed/p_out`, then evicts `x_norm_in` (recomputing
    fused `LN -> bfp8_b` once in backward), evicts `xw` (recomputing `trimul_in_proj_gout`
    from the recomputed `bfloat8_b` `x_norm_in`), and relocates `x_chunk` to keep DRAM
    contiguous.
    """

    def _hooked_compact_trimul_tape(
        u,
        zb,
        tri_mod,
        pair_mask,
        *,
        evict_mask: int = 7,
        compress_xw: bool = False,
        compress_x: bool = False,
        shared_mask_state: dict[str, Any] | None = None,
    ):
        pol = _ACTIVE_POLICY
        if (
            pol is None
            or pol.trimul_proj_bfp8 not in ("a", "wa")
            or not (evict_mask & 1)
            or not isinstance(u, ag.Tensor)
            or u.node is None
            or not isinstance(zb, ag.Tensor)
        ):
            return orig_compact(
                u, zb, tri_mod, pair_mask,
                evict_mask=evict_mask,
                compress_xw=compress_xw,
                compress_x=compress_x,
                shared_mask_state=shared_mask_state,
            )

        zb_id = id(zb)
        visited_nodes: dict[int, Any] = {}
        consumers_of: dict[int, list[Any]] = {}
        stack = [u]
        seen_t: set[int] = set()
        while stack:
            t = stack.pop()
            tid = id(t)
            if tid in seen_t:
                continue
            seen_t.add(tid)
            node = t.node
            if node is None or tid == zb_id:
                continue
            nid = id(node)
            if nid not in visited_nodes:
                visited_nodes[nid] = node
                for p in node.parents:
                    pid = id(p)
                    consumers_of.setdefault(pid, []).append(node)
                    if pid != zb_id and p.node is not None and pid not in seen_t:
                        stack.append(p)

        def _qual(node) -> str:
            return getattr(node.fn, "__qualname__", "") if node is not None else ""

        def _uniq_cons(t) -> list[Any]:
            return list({id(n): n for n in consumers_of.get(id(t), [])}.values())

        def _is_dram_dtype(t, dt) -> bool:
            if not isinstance(t, ag.Tensor) or t.node is None or not t.evictable or t.shares is not None:
                return False
            v = t.value
            try:
                return (
                    v is not None
                    and v.is_allocated()
                    and v.dtype == dt
                    and v.layout == ttnn.TILE_LAYOUT
                    and v.memory_config().buffer_type == ttnn.BufferType.DRAM
                )
            except Exception:
                return False

        def _set_val(t, v) -> None:
            t.value = v
            if t.box is not None:
                t.box[0] = v

        def _safe_dealloc(v) -> None:
            try:
                if v is not None and v.is_allocated():
                    ttnn.deallocate(v)
            except Exception:
                pass

        def _nbytes(v) -> int:
            try:
                el = 1
                for d in v.shape:
                    el *= int(d)
                if v.dtype == ttnn.bfloat8_b:
                    return int(el * 1.0625)
                if v.dtype == ttnn.float32:
                    return el * 4
                return el * 2
            except Exception:
                return 0

        u_node = u.node
        p_out = xw = x_normed = x_chunk = bmm_node = x_norm_in = inproj_node = None
        if "trimul_out_gate" in _qual(u_node) and len(u_node.parents) == 2:
            p_out, xw = u_node.parents[0], u_node.parents[1]
        if (
            p_out is not None
            and p_out.node is not None
            and ("_taped_linear" in _qual(p_out.node) or "_v_matmul" in _qual(p_out.node))
            and p_out.node.parents
        ):
            x_normed = p_out.node.parents[0]
        if x_normed is not None and x_normed.node is not None and "trimul_back_ln" in _qual(x_normed.node) and x_normed.node.parents:
            x_chunk = x_normed.node.parents[0]
        if x_chunk is not None and x_chunk.node is not None:
            if len(x_chunk.node.parents) >= 2:
                cand_a, cand_b = x_chunk.node.parents[0], x_chunk.node.parents[1]
                if (
                    cand_a.node is not None
                    and cand_b.node is not None
                    and "trimul_gated_move" in _qual(cand_a.node)
                    and "trimul_gated_move" in _qual(cand_b.node)
                    and cand_a.node.parents
                    and cand_b.node.parents
                    and cand_a.node.parents[0] is xw
                    and cand_b.node.parents[0] is xw
                ):
                    bmm_node = x_chunk.node
            elif (
                x_chunk.node.fn is not None
                and getattr(x_chunk.node.fn, "_trimul_cycle_compact", None) is not None
                and len(x_chunk.node.parents) == 1
                and x_chunk.node.parents[0] is xw
            ):
                bmm_node = x_chunk.node
        if xw is not None and xw.node is not None and "trimul_in_proj_gout" in _qual(xw.node) and xw.node.parents:
            cand_xn = xw.node.parents[0]
            if (
                cand_xn.node is not None
                and cand_xn.node.parents
                and cand_xn.node.parents[0] is zb
                and ("layer_norm" in _qual(cand_xn.node) or "ln_bw" in _qual(cand_xn.node))
            ):
                x_norm_in, inproj_node = cand_xn, xw.node

        is_bfp8_in_norm = bool(
            x_norm_in is not None
            and inproj_node is not None
            and _is_dram_dtype(x_norm_in, ttnn.bfloat8_b)
            and _uniq_cons(x_norm_in) == [inproj_node]
        )
        if not is_bfp8_in_norm:
            return orig_compact(
                u, zb, tri_mod, pair_mask,
                evict_mask=evict_mask,
                compress_xw=compress_xw,
                compress_x=compress_x,
                shared_mask_state=shared_mask_state,
            )

        inproj_qual = _qual(inproj_node)
        xw_is_pg = "trimul_in_proj_gout_pg" in inproj_qual and len(inproj_node.parents) == 4
        xw_is_cat = not xw_is_pg and "trimul_in_proj_gout" in inproj_qual and len(inproj_node.parents) == 3
        do_xw_bfp8 = bool(
            (evict_mask & 8)
            and xw is not None
            and _is_dram_dtype(xw, ttnn.bfloat16)
            and (xw_is_pg or xw_is_cat)
        )

        stats = orig_compact(
            u, zb, tri_mod, pair_mask,
            evict_mask=evict_mask,
            compress_xw=(False if do_xw_bfp8 else compress_xw),
            compress_x=compress_x,
            shared_mask_state=shared_mask_state,
        )

        from .. import tenstorrent as T
        from .. import trimul_fused as TF

        dram_mc = ttnn.DRAM_MEMORY_CONFIG
        nb = _nbytes(x_norm_in.value)
        with ops.suspend_tape(), ag._no_param_scan():
            ttnn.deallocate(x_norm_in.value)
        stats["evicted"] += 1
        stats["saved_bytes"] += nb
        STATS["trimul_compact_bfp8_in_norm"] += 1

        ln_ckc = T.ln_compute_kernel_config(tri_mod.compute_kernel_config)
        in_w = tri_mod.in_norm_weight.value if isinstance(tri_mod.in_norm_weight, ag.Tensor) else tri_mod.in_norm_weight
        in_b = tri_mod.in_norm_bias.value if isinstance(tri_mod.in_norm_bias, ag.Tensor) else tri_mod.in_norm_bias
        in_norm_state = {"ready": False}

        def _ensure_in_norm(_xn=x_norm_in, _zb=zb, _w=in_w, _b=in_b, _ckc=ln_ckc, _st=in_norm_state):
            if not _st["ready"]:
                with ops.suspend_tape(), ag._no_param_scan():
                    v = _fast_ln_bfp8_raw(_zb.value, _w, _b, 1e-5, _ckc)
                _set_val(_xn, v)
                _st["ready"] = True

        def _free_in_norm(_xn=x_norm_in, _st=in_norm_state):
            _safe_dealloc(_xn.value)
            _st["ready"] = False

        def _wrap_node(node, before, after):
            orig_fn = node.fn

            def _wrapped(g, _fn=orig_fn, _b=before, _a=after):
                _b()
                try:
                    return _fn(g)
                finally:
                    _a()

            node.fn = _wrapped

        _wrap_node(inproj_node, _ensure_in_norm, _free_in_norm)

        if do_xw_bfp8:
            nb_xw = _nbytes(xw.value)
            with ops.suspend_tape(), ag._no_param_scan():
                ttnn.deallocate(xw.value)
            stats["evicted"] += 1
            stats["saved_bytes"] += nb_xw

            xw_readers = list(_uniq_cons(xw))
            if (evict_mask & 2) and bmm_node is not None:
                xw_readers.append(bmm_node)
            uniq_xw_readers = list({id(n): n for n in xw_readers if n is not None}.values())
            base_mm_ckc = tri_mod.compute_kernel_config
            fwd_fid = pol.trunk_fidelity
            bfp8_pair_lofi = pol.bfp8_pair_lofi
            xw_state = {"ready": False, "remaining": len(uniq_xw_readers)}

            if xw_is_pg:
                p_in_t, g_in_t, g_out_t = (
                    inproj_node.parents[1],
                    inproj_node.parents[2],
                    inproj_node.parents[3],
                )
                bank_split = bool(T._TRIMUL_GP_BANK_SPLIT)

                def _ensure_xw(
                    _xw=xw, _xn=x_norm_in, _p=p_in_t, _g=g_in_t, _o=g_out_t,
                    _bs=bank_split, _bckc=base_mm_ckc, _fid=fwd_fid, _bpl=bfp8_pair_lofi,
                    _mc=dram_mc, _st=xw_state, _ein=_ensure_in_norm,
                ):
                    if not _st["ready"]:
                        _ein()
                        with ops.suspend_tape(), ag._no_param_scan():
                            ckc_in = _select_ckc(_bckc, _xn.value, _p.value, fid=_fid, bfp8_pair_lofi=_bpl)
                            v = TF.trimul_in_proj_gout_pg(
                                _xn.value, _p.value, _g.value, _o.value, _bs, ckc_in, _mc,
                                dtype=ttnn.bfloat16,
                            )
                        _set_val(_xw, v)
                        _st["ready"] = True
            else:
                w_gp_t, w_go_t = inproj_node.parents[1], inproj_node.parents[2]

                def _ensure_xw(
                    _xw=xw, _xn=x_norm_in, _wg=w_gp_t, _wo=w_go_t,
                    _bckc=base_mm_ckc, _fid=fwd_fid, _bpl=bfp8_pair_lofi,
                    _mc=dram_mc, _st=xw_state, _ein=_ensure_in_norm,
                ):
                    if not _st["ready"]:
                        _ein()
                        with ops.suspend_tape(), ag._no_param_scan():
                            ckc_in = _select_ckc(_bckc, _xn.value, _wg.value, fid=_fid, bfp8_pair_lofi=_bpl)
                            v = TF.trimul_in_proj_gout(
                                _xn.value, _wg.value, _wo.value, ckc_in, _mc,
                                dtype=ttnn.bfloat16,
                            )
                        _set_val(_xw, v)
                        _st["ready"] = True

            def _after_xw(_xw=xw, _st=xw_state):
                _st["remaining"] -= 1
                if _st["remaining"] <= 0:
                    _safe_dealloc(_xw.value)
                    _st["ready"] = False

            for rn in uniq_xw_readers:
                _wrap_node(rn, _ensure_xw, _after_xw)

        if (
            not compress_x
            and (evict_mask & 2)
            and (evict_mask & 4)
            and x_chunk is not None
            and _is_dram_dtype(x_chunk, ttnn.bfloat16)
        ):
            with ops.suspend_tape(), ag._no_param_scan():
                x_reloc = ttnn.clone(x_chunk.value)
                ttnn.deallocate(x_chunk.value)
            _set_val(x_chunk, x_reloc)

        return stats

    return _hooked_compact_trimul_tape


def install(policy: PrecisionPolicy | None) -> PrecisionPolicy | None:
    """Install `policy` runtime hooks (or uninstall if `None`).

    Always installs the exact pure-`bf16` `rfd4_ln_fwd` dispatch hook for large pair shapes
    (`rows >= 131072`) when `policy is not None` and `LNF.LN_FWD_FUSED` is enabled; installs
    precision hooks only when `policy.needs_hooks` is True. Returns the previously active
    `PrecisionPolicy`.
    """
    global _ACTIVE_POLICY
    with _LOCK:
        prev = _ACTIVE_POLICY
        if policy is None:
            _uninstall_locked()
            _uninstall_ln_fwd_hook_locked()
            _ACTIVE_POLICY = None
            return prev

        _install_ln_fwd_hook_locked()
        if not policy.needs_hooks:
            _uninstall_locked()
            _ACTIVE_POLICY = None
            return prev

        if not _ORIGINALS:
            from .. import taped_ttnn as TT
            from .. import tenstorrent as T
            from . import pair_transition as PT
            from . import trunk as TR
            from . import trunk_ckpt as TC

            _ORIGINALS["trimul_multiply"] = T.TriangleMultiplication._multiply
            _ORIGINALS["trimul_init"] = T.TriangleMultiplication.__init__
            _ORIGINALS["trimul_gp_chunks"] = T.TriangleMultiplication._gp_in_chunks
            _ORIGINALS["attn_init"] = TR.PairBiasAttention.__init__
            _ORIGINALS["pair_transition"] = PT.pair_transition
            _ORIGINALS["compressed_pair_transition"] = TC.compressed_pair_transition
            _ORIGINALS["compact_trimul_tape"] = TC.compact_trimul_tape
            _ORIGINALS["ag_dx"] = ag._mmvjp_dx
            _ORIGINALS["ag_dw"] = ag._mmvjp_dw
            _ORIGINALS["ag_mm"] = ag._matmul
            _ORIGINALS["tt_mm"] = TT._matmul
            _ORIGINALS["ag_pmm_or"] = ag._pair_mm_or
            _ORIGINALS["ag_closure_grad"] = ag.Tensor.closure_grad

            T.TriangleMultiplication._multiply = _make_trimul_multiply_hook(_ORIGINALS["trimul_multiply"])
            T.TriangleMultiplication.__init__ = _make_trimul_init_hook(_ORIGINALS["trimul_init"])
            T.TriangleMultiplication._gp_in_chunks = _make_trimul_gp_chunks_hook(_ORIGINALS["trimul_gp_chunks"])
            TR.PairBiasAttention.__init__ = _make_attn_init_hook(_ORIGINALS["attn_init"])
            PT.pair_transition = _make_pair_transition_hook(_ORIGINALS["pair_transition"])
            TC.compressed_pair_transition = _make_compressed_pair_transition_hook(
                _ORIGINALS["compressed_pair_transition"],
            )
            TC.compact_trimul_tape = _make_compact_trimul_tape_hook(
                _ORIGINALS["compact_trimul_tape"],
            )
            h_dx, h_dw, h_mm, h_pmm = _make_autograd_hooks(
                _ORIGINALS["ag_dx"], _ORIGINALS["ag_dw"], _ORIGINALS["ag_mm"], _ORIGINALS["ag_pmm_or"],
            )
            ag._mmvjp_dx = h_dx
            ag._mmvjp_dw = h_dw
            ag._matmul = h_mm
            TT._matmul = h_mm
            ag._pair_mm_or = h_pmm
            ag.Tensor.closure_grad = _make_closure_grad_hook(_ORIGINALS["ag_closure_grad"])

        _ACTIVE_POLICY = policy
        return prev


def _uninstall_locked() -> None:
    if not _ORIGINALS:
        return
    from .. import taped_ttnn as TT
    from .. import tenstorrent as T
    from . import pair_transition as PT
    from . import trunk as TR
    from . import trunk_ckpt as TC

    T.TriangleMultiplication._multiply = _ORIGINALS["trimul_multiply"]
    T.TriangleMultiplication.__init__ = _ORIGINALS["trimul_init"]
    T.TriangleMultiplication._gp_in_chunks = _ORIGINALS["trimul_gp_chunks"]
    TR.PairBiasAttention.__init__ = _ORIGINALS["attn_init"]
    PT.pair_transition = _ORIGINALS["pair_transition"]
    TC.compressed_pair_transition = _ORIGINALS["compressed_pair_transition"]
    TC.compact_trimul_tape = _ORIGINALS["compact_trimul_tape"]
    ag._mmvjp_dx = _ORIGINALS["ag_dx"]
    ag._mmvjp_dw = _ORIGINALS["ag_dw"]
    ag._matmul = _ORIGINALS["ag_mm"]
    TT._matmul = _ORIGINALS["tt_mm"]
    ag._pair_mm_or = _ORIGINALS["ag_pmm_or"]
    ag.Tensor.closure_grad = _ORIGINALS["ag_closure_grad"]
    _ORIGINALS.clear()


def uninstall() -> None:
    """Restore all hooked callables and clear the active policy."""
    install(None)


@contextmanager
def precision_scope(policy: PrecisionPolicy | None):
    """Context manager installing `policy` and restoring the previous policy on exit."""
    prev = install(policy)
    try:
        yield policy
    finally:
        install(prev)
