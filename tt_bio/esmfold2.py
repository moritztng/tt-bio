"""ESMFold2 on Tenstorrent (ttnn) — folding trunk.

ESMFold2 is a diffusion all-atom structure predictor built on ESMC-6B
embeddings. Reference architecture: the Biohub fork of transformers
(models/esmfold2/modeling_esmfold2_common.py), see tests/esmfold2_reference.py.

This module implements the `folding_trunk`: 48 PairUpdateBlocks, each
    z = z + tri_mul_out(z); z = z + tri_mul_in(z); z = z + pair_transition(z)
operating on the pair representation z [B, L, L, c_z=256].

The triangle-multiplication math is identical to AlphaFold3 / Boltz, so we
reuse tt-bio's proven ttnn `TriangleMultiplication` kernel and the ESMC
`SwiGLUFFN`, remapping ESMFold2's bundled weights into the expected layout:
  proj_bundle[:512]->p_in, proj_bundle[512:]->g_in, proj_emit->p_out,
  proj_gate->g_out, norm_start->norm_in, norm_mix->norm_out.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
import ttnn

from tt_bio.esmc import SwiGLUFFN, apply_rotary
from tt_bio.envflags import env_flag
from tt_bio.runtime import serial_host
from tt_bio.tenstorrent import (
    _DIT_L1_RESERVE,
    _DIT_QKVF_CKC,
    _SDPA32_PAD_MASK,
    CAPTURING,
    COMPUTE_GRID_MAIN,
    CORE_GRID_MAIN,
    Module,
    TorchWrapper,
    TriangleMultiplication,
    Weights,
    WeightScope,
    capture_trace,
    _accurate_softmax,
    _l1_fits,
    _padded_bytes,
    _sdpa_program_config_for_lengths,
    _with_fidelity,
    accurate_softmax_site,
    atom_l1_linears,
    attn_value_matmul,
    dit_gres_mm,
    fused_sdpa,
    is_wormhole,
    lever,
    lofi_allowed,
    _ColWin,
    _SigColWin,
    _SigBf16ColWin,
    _win_addcmul,
    sdpa32_mask,
    sdpa32_mask_lowp,
    sdpa32_rows,
    _sdpa32_fused,
    trunk_compute_kernel_config,
    trace_region_size,
)
from tt_bio.eltwise_fusion import scale_add
from tt_bio.addcmul_at import addcmul_at
from tt_bio import (
    dit_mcast as _dit_mcast,
    ln_split as _ln_split,
    mm_gate as _mm_gate,
    rms_adaln as _rms_adaln,
)

_ROW = lambda x: x.reshape(1, -1)
EF2_DIFF_FUSE = False


def _diff_fuse() -> bool:
    return EF2_DIFF_FUSE or lever("ef2_diff_fuse")


def _lin4d(lin, x, w, bias=None, **kw):
    """Flatten a [1, L, L, C] pair linear to [1, 1, L*L, C] under ef2_conf_flat."""
    if lever("ef2_conf_flat") and len(x.shape) == 4 and int(x.shape[0]) == 1 and int(x.shape[1]) > 1:
        d = [int(v) for v in x.shape]
        y = lin(ttnn.reshape(x, (1, 1, d[1] * d[2], d[3])), w, bias=bias, **kw)
        return ttnn.reshape(y, (1, d[1], d[2], int(y.shape[-1])))
    return lin(x, w, bias=bias, **kw)

_DTYPE = ttnn.bfloat16  # activation dtype for the diffusion / encoders

# Cache step-invariant diffusion quantities (pair_bias from z, atom conditioning
# c, the atom adaLN modulation) across the ~20 sampling steps, keyed by source-
# tensor identity. Bit-identical to recomputing.
_STEP_CACHE = True

# The token DiT's q/k/v/g with the 48 -> 64 head padding folded into the weights (AttentionPairBias
# ._folded): two matmuls per block instead of six plus a chunk and a concat. Same arithmetic.
_APB_FOLD = env_flag("TT_BIO_ESMFOLD2_APB_FOLD", False)


# Optional progress callback for the CLI display: report_progress(stage, step, total).
# A no-op unless a worker installs one via set_progress(); never affects compute.
_PROGRESS = None

def set_progress(fn):
    global _PROGRESS
    _PROGRESS = fn

def report_progress(stage, step=0, total=0):
    if _PROGRESS is not None:
        try:
            _PROGRESS(stage, step, total)
        except Exception:
            pass


# Optional trajectory hook: dump(step, x, x_denoised) receives the sampler's real coordinates,
# step -1 being the initial noise and x_denoised the network's prediction at that step. Off unless
# set_trajectory_dump() installs one. It only reads tensors the sampler already made, so a fold is
# bit-identical with or without it. An exception raised by the hook aborts the fold.
_DUMP = None

# The atom transformer's SwiGLU up-projection as two linears (one per half of w_up) instead of one linear and a
# ttnn.chunk: 6 atom blocks x every sampler step, the chunk was 0.30 s of device time per 512-aa fold (census c3).
ATOM_FFN_SPLIT = env_flag("TT_BIO_ESMFOLD2_ATOM_FFN_SPLIT", None)  # unset: the ef2_atom_ffn_split lever

# The MSA encoder's two SwiGLU transitions (MSA and pair) on the trunk's own pair-FFN path (split fc1, row-blocked,
# pair SwiGLU kernel and its folded residual where the mode's levers serve them) instead of one fc1 linear, a chunk,
# a silu and a multiply over the whole tensor. With an MSA deeper than max_depth the encoder runs every loop, and on
# p150a those ops were 2.2 s of a 5.6 s encoder (512 aa, 4096 rows, 1350 MHz, dmc).
MSA_FFN_FUSED = env_flag("TT_BIO_ESMFOLD2_MSA_FFN_FUSED", None)  # unset: the ef2_msa_ffn lever
# The outer product's Wout, [L, L, 1024] -> 256, on the shared pair-projection path (tenstorrent._pair_proj_linear)
# instead of a core_grid linear. ttnn's tall plan for it takes in0_block_w 1: 21 ms a call at 748 aa on p150a
# (~14 TF/s, 44 calls a deep-MSA fold, d748f) against ~13 ms for the 4x larger outer-product matmul before it.
OPM_PROJ = env_flag("TT_BIO_ESMFOLD2_OPM_PROJ", None)  # unset: the ef2_opm_proj lever


def gate(flag, name):
    """A branch-stack switch: its setting when given, else whether lever `name` is active in the fold's scope.
    esmfold2_runtime.fold_levers decides which ef2_* levers each mode and arch carries."""
    return lever(name) if flag is None else flag


#: Replay the diffusion step from a ttnn trace (StructureHead._step) when the device was opened
#: with get_device(trace="esmfold2"). Lossless. Pays where the step is host-dispatch bound: at
#: 64 aa on p150a the fold drops 2.03 -> 1.25 s (-Fast --fast) and 2.65 -> 2.21 s (ESMFold2
#: normal); at 256-512 aa the step is device-bound and it is flat on both arches.
DIFFUSION_TRACE = env_flag("TT_BIO_ESMFOLD2_DIFFUSION_TRACE", True)
DIFFUSION_TRACE_STATS = [0, 0]  # [steps replayed, steps run eager]


def set_diffusion_trace(on: bool) -> None:
    global DIFFUSION_TRACE
    DIFFUSION_TRACE = bool(on)


def set_trajectory_dump(fn):
    global _DUMP
    _DUMP = fn


def _attn_fp32(q, k, v, attn_mask, scale, ck, accurate_softmax: bool = False):
    """Manual fp32 attention (matmul + softmax + matmul). Used for the token
    AttentionPairBias, whose logits are NOT qk-normed and reach ~100+, making the
    softmax argmax too peaked for bf16 SDPA precision. q/k/v [B,H,L,Dp].

    This is ESMFold2's only softmax site: 100% of its softmax volume, and the shared
    ``accurate_softmax`` keyword on tenstorrent.AttentionPairBias never reached it, because
    ESMFold2 has its own AttentionPairBias class. ``accurate_softmax`` swaps the fused
    kernel, whose rows sum to 0.9944 here, for the 5-op chain."""
    f32 = ttnn.float32
    qf = ttnn.typecast(q, f32); kf = ttnn.typecast(k, f32); vf = ttnn.typecast(v, f32)
    kt = ttnn.permute(kf, (0, 1, 3, 2))  # [B,H,Dp,L]
    logits = ttnn.matmul(qf, kt, compute_kernel_config=ck, dtype=f32)
    if attn_mask is None:
        logits = ttnn.multiply(logits, scale)
    else:
        logits = scale_add(logits, scale, ttnn.typecast(attn_mask, f32))
    attn = (_accurate_softmax(logits, ck) if accurate_softmax
            else ttnn.softmax(logits, dim=-1))  # over keys
    ctx = attn_value_matmul(attn, vf, ck, f32)  # [B,H,L,Dp]
    return ttnn.typecast(ctx, _DTYPE)


def _sdpa32_mask(bias, scale, key_masked: bool = False):
    """The cached pair bias as the `_sdpa32` mask under dit_qkvf: fp32 (or bf16/bfp8 via `sdpa32_mask_lowp`),
    divided by `scale` (the program scales its mask with the scores), padded to `sdpa32_rows`.

    When `key_masked` is True, padded keys share a 16-wide bfp8 exponent block with real pair biases, so
    `dit_mask8` must keep the mask in bfloat16 (no shared exponent) instead of flushing neighbors to zero."""
    f32 = ttnn.float32
    b = ttnn.typecast(bias, f32)
    m = ttnn.multiply(b, 1.0 / scale)
    ttnn.deallocate(b)
    if sdpa32_rows(int(m.shape[-1])) != int(m.shape[-1]):
        mp = sdpa32_mask(m)
        ttnn.deallocate(m)
        m = mp
    if key_masked and lever("dit_mask8"):
        mt = ttnn.typecast(m, ttnn.bfloat16)
        ttnn.deallocate(m)
        return mt
    return sdpa32_mask_lowp(m)


def _sdpa_bf16(q, k, v, attn_mask, scale):
    """Scaled-dot-product attention; ttnn SDPA needs bf16, so cast i/o when _DTYPE is fp32."""
    if _DTYPE == ttnn.bfloat16:
        return fused_sdpa(
            q, k, v, attn_mask=attn_mask, scale=scale,
            program_config=_sdpa_program_config_for_lengths(q.shape[2], k.shape[2], q.shape[0] * q.shape[1], site="esmfold2", d=q.shape[3]))
    qb, kb, vb = (ttnn.typecast(t, ttnn.bfloat16) for t in (q, k, v))
    mb = ttnn.typecast(attn_mask, ttnn.bfloat16) if attn_mask is not None else None
    ctx = fused_sdpa(
        qb, kb, vb, attn_mask=mb, scale=scale,
        program_config=_sdpa_program_config_for_lengths(q.shape[2], k.shape[2], q.shape[0] * q.shape[1], site="esmfold2", d=q.shape[3]))
    ctx = ttnn.typecast(ctx, _DTYPE)
    ttnn.deallocate(qb); ttnn.deallocate(kb); ttnn.deallocate(vb)
    return ctx

C_Z = 256  # pair channels
from .token_axis import (bounded_rows as _bounded_rows, bucket_multiple as _bucket_multiple,
                         pad_amount, pad_poison as _pad_poison)

# token-dim tile bucket for the folding trunk (pads + masks + slices), from the fleet value.
PAD_MULTIPLE = _bucket_multiple("esmfold2")
#                    Stays at 32 (not 64): the trimul's matmul contraction size depends on
#                    the padded length, and in bf16 that is NOT exact across sizes — a 64
#                    bucket measurably shifts RMSD-vs-truth (~0.065 Å on ubiquitin). Unlike
#                    the ESMC LM (whose padded attention is masked exactly → bit-identical
#                    hidden states), the trunk can't be re-bucketed without an accuracy hit.


def _remap_trimul(sd: dict, prefix: str) -> WeightScope:
    """ESMFold2 TriangleMultiplicativeBlock weights -> tt-bio TriangleMultiplication."""
    g = lambda k: sd[f"{prefix}.{k}"]
    pb = g("proj_bundle.weight")  # [4*latent, c_z]; rows: signal(2*latent) | gate(2*latent)
    half = pb.shape[0] // 2
    return WeightScope({
        "norm_in.weight": g("norm_start.weight"),
        "norm_in.bias": g("norm_start.bias"),
        "norm_out.weight": g("norm_mix.weight"),
        "norm_out.bias": g("norm_mix.bias"),
        "p_in.weight": pb[:half],   # signal (left|right values)
        "g_in.weight": pb[half:],   # gate (left|right gates)
        "p_out.weight": g("proj_emit.weight"),
        "g_out.weight": g("proj_gate.weight"),
    })


def _remap_transition(sd: dict) -> WeightScope:
    """ESMFold2 pair_transition (LN + SwiGLUMLP w12/w3) -> ESMC SwiGLUFFN keys."""
    return WeightScope({
        "0.weight": sd["pair_transition.norm.weight"],
        "0.bias": sd["pair_transition.norm.bias"],
        "1.weight": sd["pair_transition.ffn.w12.weight"],
        "3.weight": sd["pair_transition.ffn.w3.weight"],
    })


class PairUpdateBlock(Module):
    """z = z + tri_mul_out(z); z = z + tri_mul_in(z); z = z + pair_transition(z)."""

    def __init__(self, state_dict: Weights, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        sd = self.weights.as_dict()
        # tri_mul_out = outgoing (ending=False); tri_mul_in = incoming (ending=True).
        self.tri_out = TriangleMultiplication(
            False, _remap_trimul(sd, "tri_mul_out._engine"), compute_kernel_config,
            gated_move=True,
        )
        self.tri_in = TriangleMultiplication(
            True, _remap_trimul(sd, "tri_mul_in._engine"), compute_kernel_config,
            gated_move=True,
        )
        self.tri_out.mask01 = self.tri_in.mask01 = True
        self.transition = SwiGLUFFN(
            _remap_transition(sd), compute_kernel_config, fuse_swiglu=True
        )

    def __call__(self, z: ttnn.Tensor, mask: ttnn.Tensor | None = None,
                 stats_buf: ttnn.Tensor | None = None,
                 tri_out_stats: ttnn.Tensor | None = None,
                 ws_stats_buf: ttnn.Tensor | None = None) -> ttnn.Tensor:
        # `z + tri(z)` through the trimul's own residual path, as the Pairformer runs it: the
        # in-place add (`_add_input`), or under the trimul_tail lever the add folded into the
        # tail's epilogue, which saves one pair-tensor pass per trimul.
        z = self.tri_out(z, mask, add_to_input=True, stats=tri_out_stats, stats_out=stats_buf)
        st_in = stats_buf if (stats_buf is not None and getattr(self.tri_out, "stats_written", False)) else None
        z = self.tri_in(z, mask, add_to_input=True, stats=st_in)
        # `z + transition(z)`, but the add belongs to the transition: on the row-blocked path it
        # runs per block so fc2's output never round-trips DRAM (lever F, esmc.PAIR_FFN_FUSED_
        # RESIDUAL). Bit-exact -- the add is elementwise and row-independent.
        out = self.transition.residual(z, stats_out=ws_stats_buf)
        if out is not z:  # ws_resid wrote into z
            ttnn.deallocate(z)
        return out


T2CM_STATS = False
WS_STATS = False


class FoldingTrunkModel(Module):
    """ModuleList of PairUpdateBlocks over the pair representation z."""

    def __init__(self, n_layers: int, state_dict: Weights, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        self.blocks = [
            PairUpdateBlock(self.scope(f"blocks.{i}"), compute_kernel_config)
            for i in range(n_layers)
        ]

    def __call__(self, z: ttnn.Tensor, mask: ttnn.Tensor | None = None) -> ttnn.Tensor:
        from .tenstorrent import is_wormhole
        coda8 = len(self.blocks) == 2 and lever("ef2_coda2_b8")
        z8 = (mask is None and z.dtype == ttnn.bfloat16 and len(z.shape) == 4
              and int(z.shape[0]) == 1 and int(z.shape[1]) == int(z.shape[2])
              and int(z.shape[1]) % 32 == 0 and (len(self.blocks) >= 4 or coda8)
              and (lever("pair_bfp8z") or coda8)
              and (not is_wormhole() or os.environ.get("TT_BIO_WH_PAIR_BFP8Z", "0") == "1"))
        if z8:
            z_in = z
            z = ttnn.typecast(z_in, ttnn.bfloat8_b)
            ttnn.deallocate(z_in)
        want_t2s = T2CM_STATS or env_flag("TT_BIO_ESMFOLD2_T2CM_STATS", False)
        want_wss = WS_STATS or env_flag("TT_BIO_ESMFOLD2_WS_STATS", False)
        stats_buf = None
        if (mask is None and len(z.shape) == 4 and int(z.shape[0]) == 1
                and int(z.shape[1]) == int(z.shape[2]) and int(z.shape[1]) % 32 == 0
                and (want_t2s or want_wss) and not is_wormhole()):
            S = int(z.shape[1])
            stats_buf = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, S, S // 32, 64]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT,
                z.device(), ttnn.DRAM_MEMORY_CONFIG,
            )
        t2s_buf = stats_buf if want_t2s else None
        wss_buf = stats_buf if want_wss else None
        prev_ws_st = None
        try:
            for block in self.blocks:
                z = block(z, mask, stats_buf=t2s_buf, tri_out_stats=prev_ws_st, ws_stats_buf=wss_buf)
                prev_ws_st = wss_buf if (wss_buf is not None and getattr(block.transition, "stats_written", False)) else None
        finally:
            if stats_buf is not None and stats_buf.is_allocated():
                ttnn.deallocate(stats_buf)
        if z8 and z.dtype == ttnn.bfloat8_b:
            z_out = z
            z = ttnn.typecast(z_out, ttnn.bfloat16)
            ttnn.deallocate(z_out)
        return z


class FoldingTrunk(TorchWrapper):
    """Top-level folding trunk (torch z [B,L,L,256] in/out)."""

    def __init__(self, n_layers: int = 48, d_pair: int = C_Z):
        super().__init__()
        self.n_layers = n_layers
        self.d_pair = d_pair

    def _create_module(self, weights: WeightScope) -> FoldingTrunkModel:
        # The trunk's matmul fidelity, as every Pairformer-family trunk takes it (`trunk_hifi3`).
        return FoldingTrunkModel(self.n_layers, weights,
                                 trunk_compute_kernel_config(self.compute_kernel_config))

    def forward(self, z):
        # Pad both sequence axes to a tile multiple and mask padding out of the
        # triangle contraction, then slice back (mirrors tt-bio PairformerModule).
        seq_len = z.shape[1]
        pad = pad_amount(seq_len, PAD_MULTIPLE)
        mask = None
        if pad:
            z = F.pad(z, (0, 0, 0, pad, 0, pad))
            real = torch.zeros(1, z.shape[1], z.shape[1])
            real[:, :seq_len, :seq_len] = 1.0
            mask = self._from_torch(real)
        out = self.module(self._from_torch(z), mask)
        return self._to_torch(out)[:, :seq_len, :seq_len, :]


# ===========================================================================
# Diffusion structure head — token transformer (DiT with pair bias)
# ===========================================================================


class AdaLN(Module):
    """Adaptive LayerNorm (adaLN-Zero): sigmoid(s_gate(LN_s(s)))*LN(a) + s_shift(LN_s(s))."""

    def __init__(self, state_dict: Weights, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        self.s_scale = self.torch_to_tt("s_scale", transform=lambda x: x)
        self.s_gate_w = self.torch_to_tt("s_gate.weight")
        self.s_gate_b = self.torch_to_tt("s_gate.bias", transform=_ROW)
        self.s_shift_w = self.torch_to_tt("s_shift.weight")

    def folded(self):
        """(scale weight, scale bias, shift weight) on the un-weighted LN(s): the s-norm's gamma folded in."""
        g = self.weights["s_scale"].float()[:, None]
        return (g * self.weights["s_gate.weight"].float().t(), self.weights["s_gate.bias"].float(),
                g * self.weights["s_shift.weight"].float().t())

    def __call__(self, a: ttnn.Tensor, s: ttnn.Tensor, terms=None) -> ttnn.Tensor:
        """`terms`: this block's (scale, shift) windows of the step's wide conditioning (dit_shoist)."""
        if terms is not None and lever("adaln_at"):
            l1_tok = (lever("dit_act_l1_tok") and not is_wormhole()
                      and _l1_fits(_padded_bytes(a.shape, 2), 8.0, _DIT_L1_RESERVE))
            out = _ln_split.adaln(a, terms[0], terms[1], sig_w=isinstance(terms[0], _SigColWin),
                                  memory_config=ttnn.L1_MEMORY_CONFIG if l1_tok else None,
                                  fast=l1_tok or (lever("dit_act_l1_tok") and not is_wormhole()),
                                  g1_fast=lever("ef2_adaln_g1_fast"),
                                  fast_sig=lever("ef2_adaln_fsig"),
                                  rfid_lofi=lever("ef2_adaln_lofi"))
            if out is not None:
                return out
        ck = self.compute_kernel_config
        a_norm = ttnn.layer_norm(a, epsilon=1e-5, compute_kernel_config=ck)
        if terms is not None:
            sig_w = isinstance(terms[0], _SigColWin)
            (sc_t, sc_off, w, sc_row), (sh_t, sh_off, _, sh_row) = terms
            out = (None if sig_w else
                   addcmul_at(sh_t, a_norm, sc_t, w, x_off=sh_off, z_off=sc_off, x_row=sh_row, z_row=sc_row))
            if out is None:
                sc, sh = terms[0].cut(), terms[1].cut()
                if sig_w:
                    sc_s = ttnn.sigmoid(sc); ttnn.deallocate(sc); sc = sc_s
                out = ttnn.addcmul(sh, a_norm, sc, value=1.0)
                ttnn.deallocate(sc); ttnn.deallocate(sh)
            ttnn.deallocate(a_norm)
            return out
        s_norm = ttnn.layer_norm(s, weight=self.s_scale, epsilon=1e-5, compute_kernel_config=ck)
        gate = ttnn.sigmoid(self._lin(s_norm, self.s_gate_w, bias=self.s_gate_b))
        shift = self._lin(s_norm, self.s_shift_w)
        return ttnn.add(ttnn.multiply(gate, a_norm), shift)


class AttentionPairBias(Module):
    """Gated multi-head attention conditioned on s (adaLN) with per-head pair bias from z."""

    def __init__(self, num_heads: int, state_dict: Weights, compute_kernel_config,
                 accurate_softmax: bool = False):
        super().__init__(state_dict, compute_kernel_config)
        self.num_heads = num_heads
        self.accurate_softmax = accurate_softmax
        self.adaln = AdaLN(self.scope("adaln"), compute_kernel_config)
        self.q_w = self.torch_to_tt("q_proj.weight")
        self.q_b = self.torch_to_tt("q_proj.bias", transform=_ROW)
        self.kv_w = self.torch_to_tt("kv_proj.weight")
        self.g_w = self.torch_to_tt("g_proj.weight")
        self.out_gate_w = self.torch_to_tt("out_gate.weight")
        self.out_gate_b = self.torch_to_tt("out_gate.bias", transform=_ROW)
        self.pair_norm_w = self.torch_to_tt("pair_norm.weight")
        self.pair_norm_b = self.torch_to_tt("pair_norm.bias")
        self.pair_bias_w = self.torch_to_tt("pair_bias_proj.weight")
        self._pb = None       # cached pair_bias (see __call__)
        self._pb_src = None   # identity of the z it was built from

        # head_dim may not be a tile multiple (e.g. 768/16=48 -> padded to 64 by
        # the nlp head ops). Fold the head un-padding into two constant scatter
        # matmuls: pad g (d_model->Dpad) and a padded out_proj (Dpad->d_model).
        d_model = self.weights["out_proj.weight"].shape[0]
        H, hd = num_heads, d_model // num_heads
        self.head_dim = hd
        hdp = -(-hd // 32) * 32  # round up to tile multiple
        self.head_dim_pad = hdp
        Dpad = H * hdp
        Sg = torch.zeros(d_model, Dpad)  # g[.,768] @ Sg -> g[.,1024] (real slots only)
        for h in range(H):
            Sg[h * hd : (h + 1) * hd, h * hdp : h * hdp + hd] = torch.eye(hd)
        owt = self.weights["out_proj.weight"].t()  # [in d_model, out d_model]
        Op = torch.zeros(Dpad, d_model)  # padded out_proj input dim
        for h in range(H):
            Op[h * hdp : h * hdp + hd, :] = owt[h * hd : (h + 1) * hd, :]
        wd = ttnn.bfloat8_b if lever("dit_w8") else _DTYPE
        to_tt = lambda x, d=_DTYPE: ttnn.from_torch(
            x, layout=ttnn.TILE_LAYOUT, device=self.device, dtype=d
        )
        self.scatter_g = to_tt(Sg)
        self.out_w_padded = to_tt(Op, wd)
        self._Sg = Sg
        self._wd = wd
        self._fold = None  # (qkv_w, qkv_b, g_w) with the head padding folded in, built on first use

    def _folded(self):
        """q/k/v/g projections with scatter_g folded into the weights: W @ Sg only moves columns, so
        x @ (W @ Sg) is the padded projection exactly, one matmul for q|k|v and one for g."""
        if self._fold is None:
            Sg, d = self._Sg, self._Sg.shape[0]
            W = lambda k: self.weights[k].float()
            kv = W("kv_proj.weight")
            qkv = torch.cat([W("q_proj.weight").t() @ Sg, kv[:d].t() @ Sg, kv[d:].t() @ Sg], dim=1)
            b = torch.cat([W("q_proj.bias").reshape(1, -1) @ Sg, torch.zeros(1, 2 * Sg.shape[1])], dim=1)
            wd = self._wd
            to_tt = lambda x, dt=_DTYPE: ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=self.device, dtype=dt)
            self._fold = (to_tt(qkv, wd), to_tt(b), to_tt(W("g_proj.weight").t() @ Sg, wd))
        return self._fold

    def __call__(self, a: ttnn.Tensor, s: ttnn.Tensor, z: ttnn.Tensor, terms=None, key_mask=None, gres=None) -> ttnn.Tensor:
        """`terms` (dit_shoist): the adaLN windows; the output then comes back without its s-gate, which the
        caller applies with the residual add. `key_mask`: see `_pair_bias`."""
        ck = self.compute_kernel_config
        d_model = a.shape[-1]
        head_dim = d_model // self.num_heads

        lin = self._lin
        if lever("dit_qkvf"):
            # dit_qkvf: one q|k|v projection (head padding folded in) read straight by the shared `_sdpa32_fused`
            # program, which writes the heads concatenated on their padded lanes: no head split, no casts, no
            # re-assembly. The token axis arrives padded to sdpa32_rows (DiffusionTransformerModel).
            qkv_w, qkv_b, g_w = self._folded()
            qkv_raw = g_pre = None
            _qkvg_sig = lever("dit_qkvg_sig")
            _m_tot = 1
            for _d in list(a.padded_shape)[:-1]:
                _m_tot *= int(_d)
            # qkvg_104 writes DRAM when m_chunks > 1 (B >= 2 at L=512); only gate on output L1 at m_chunks == 1.
            _qkvg_ok = (_m_tot > 512) or _l1_fits(
                _padded_bytes(tuple(a.shape)[:-1] + (int(qkv_w.shape[-1]) + int(g_w.shape[-1]),), 2),
                1.5, _DIT_L1_RESERVE)
            x = None
            if (is_wormhole() and lever("dit_qkvg_adaln") and lever("dit_qkvg_64") and _qkvg_ok
                    and terms is not None and isinstance(terms[0], _SigColWin)
                    and isinstance(terms[1], _ColWin) and not isinstance(terms[1], _SigColWin)
                    and terms[0][3] is None and terms[1][3] is None):
                res_qa = _dit_mcast.qkvg_adaln_8x8(
                    a, terms[0][0], terms[0][1], terms[1][1], qkv_w, qkv_b, g_w, ck,
                    sb_tensor=terms[1][0], sig_gate=_qkvg_sig)
                if res_qa is not None:
                    qkv_raw, g_pre = res_qa
                    s = None
            if qkv_raw is None:
                x = self.adaln(a, s, terms)
                s = s if terms is None else None  # no s: _out skips the gate
                if lever("dit_qkvg_104") and not is_wormhole() and _qkvg_ok:
                    _qg_mc = (ttnn.L1_MEMORY_CONFIG
                              if (lever("ef2_qkvg_l1") and _m_tot > 512
                                  and _l1_fits(_padded_bytes(tuple(x.shape)[:-1] + (int(qkv_w.shape[-1]) + int(g_w.shape[-1]),), 2),
                                               1.0, _DIT_L1_RESERVE))
                              else None)
                    res_qg = _dit_mcast.qkvg_104(x, qkv_w, qkv_b, g_w, ck, sig_gate=_qkvg_sig, memory_config=_qg_mc)
                    if res_qg is not None:
                        qkv_raw, g_pre = res_qg
                elif lever("dit_qkvg_64") and is_wormhole() and _qkvg_ok:
                    res_qg = _dit_mcast.qkvg_8x8(x, qkv_w, qkv_b, g_w, ck, sig_gate=_qkvg_sig)
                    if res_qg is not None:
                        qkv_raw, g_pre = res_qg
            if qkv_raw is not None:
                if x is not None:
                    ttnn.deallocate(x)
                qkv = ttnn.unsqueeze(qkv_raw, 1)
                if _qkvg_sig:
                    g_pad = g_pre
                else:
                    g_pad = ttnn.sigmoid(g_pre, memory_config=g_pre.memory_config())
                    ttnn.deallocate(g_pre)
            else:
                qkv = ttnn.unsqueeze(lin(x, qkv_w, qkv_b), 1)
                g_pad = lin(x, g_w, activation="sigmoid") if _diff_fuse() else ttnn.sigmoid(lin(x, g_w))
                ttnn.deallocate(x)
            B, _, n, w = (int(d) for d in qkv.shape)
            hp = w // 3
            o_l1 = (qkv.memory_config() == ttnn.L1_MEMORY_CONFIG
                    and (lever("dit_act_l1") or lever("dit_act_l1_tok"))
                    and _l1_fits(_padded_bytes(tuple(qkv.shape), 2)
                                 + 3 * _padded_bytes((B, n, hp), 2), 1.0, _DIT_L1_RESERVE))
            sdpa_ckc = _DIT_QKVF_CKC if lever("dit_qkvf_h2") else None
            ctx = _sdpa32_fused(qkv, self._pair_bias(z, head_dim, ck, key_mask), head_dim**-0.5, self.num_heads,
                                out_dtype=_DTYPE, ckc=sdpa_ckc,
                                memory_config=ttnn.L1_MEMORY_CONFIG if o_l1 else None)
            ttnn.deallocate(qkv)
            return self._out(ttnn.reshape(ctx, (B, n, hp)), g_pad, s, gres=gres)
        x = self.adaln(a, s, terms)
        s = s if terms is None else None  # no s: _out skips the gate
        if _APB_FOLD:
            qkv_w, qkv_b, g_w = self._folded()
            qh, kh, vh = self._split_heads(lin(x, qkv_w, qkv_b), self.num_heads)
            g_pad = ttnn.sigmoid(lin(x, g_w))  # pad lanes read 0.5, against ctx pad lanes that are 0
            ttnn.deallocate(x)
            return self._attend(qh, kh, vh, g_pad, s, z, head_dim, ck, key_mask)
        q = lin(x, self.q_w, self.q_b)
        kv = lin(x, self.kv_w)
        k, v = ttnn.chunk(kv, 2, dim=-1)
        ttnn.deallocate(kv)
        g = ttnn.sigmoid(lin(x, self.g_w))
        ttnn.deallocate(x)

        # Pack q,k,v into heads. nlp_create_qkv_heads splits at stride = head_dim
        # rounded UP to a tile multiple (64 for head_dim 48), so a raw stride-48
        # pack would be misread (heads bleed into neighbours). Pad each head
        # 48->64 via scatter_g FIRST so nlp's stride-64 split lands on real
        # boundaries; the padded dims are zero (no effect on q.k or on ctx).
        qp = lin(q, self.scatter_g)  # [B, L, Dpad]  per-head 48 real + 16 zero
        kp = lin(k, self.scatter_g)
        vp = lin(v, self.scatter_g)
        ttnn.deallocate(q); ttnn.deallocate(k); ttnn.deallocate(v)
        qkv = ttnn.concat([qp, kp, vp], dim=-1)  # [B, L, 3*Dpad]
        ttnn.deallocate(qp); ttnn.deallocate(kp); ttnn.deallocate(vp)
        qh, kh, vh = self._split_heads(qkv, self.num_heads)
        g_pad = lin(g, self.scatter_g)  # [B, L, Dpad]
        ttnn.deallocate(g)
        return self._attend(qh, kh, vh, g_pad, s, z, head_dim, ck, key_mask)

    def _pair_bias(self, z, head_dim, ck, key_mask=None):
        """pair_bias = pair_bias_proj(layer_norm(z)) [B, H, L, L], or under dit_qkvf `_sdpa32`'s mask
        made from it (`_sdpa32_mask`).

        A pure function of the pair conditioning z, which is constant across the diffusion sampling steps (the
        resident sampler feeds the same cached z object each step). So it is built once and reused while the same
        z is fed; a new protein passes a fresh z, which rebuilds it. Bit-identical to recomputing, and saves an
        O(L^2 . H) layer_norm + projection per step per layer, the single largest step-invariant cost in the
        token DiT.

        `key_mask` [1, 1, 1, L], 0 on real tokens and `_SDPA32_PAD_MASK` on the pad of a token axis held at its
        bucket: added to the bias, it takes the pad keys out of every softmax and adds 0.0 to the real ones."""
        if _STEP_CACHE and self._pb_src is z:
            return self._pb
        if self._pb is not None:
            ttnn.deallocate(self._pb)
        pair_bias = self._compute_pair_bias(z, head_dim, ck, key_mask)
        self._pb = pair_bias
        self._pb_src = z
        return pair_bias

    def _compute_pair_bias(self, z, head_dim, ck, key_mask=None):
        z_norm = ttnn.layer_norm(
            z, weight=self.pair_norm_w, bias=self.pair_norm_b, epsilon=1e-5, compute_kernel_config=ck
        )
        pb = _lin4d(self._lin, z_norm, self.pair_bias_w, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # [B, L, L, H], cached
        ttnn.deallocate(z_norm)
        pair_bias = ttnn.permute(pb, (0, 3, 1, 2))  # [B, H, L, L]
        ttnn.deallocate(pb)
        if key_mask is not None:
            masked = ttnn.add(pair_bias, key_mask)
            ttnn.deallocate(pair_bias)
            pair_bias = masked
        if lever("dit_qkvf"):  # cache the fp32 mask in place of the bf16 bias
            m = _sdpa32_mask(pair_bias, head_dim**-0.5, key_masked=(key_mask is not None))
            ttnn.deallocate(pair_bias)
            pair_bias = m
        return pair_bias

    def _attend(self, qh, kh, vh, g_pad, s, z, head_dim, ck, key_mask=None):
        pair_bias = self._pair_bias(z, head_dim, ck, key_mask)
        ctx = _attn_fp32(qh, kh, vh, pair_bias, head_dim**-0.5, ck, self.accurate_softmax)
        ttnn.deallocate(qh); ttnn.deallocate(kh); ttnn.deallocate(vh)
        return self._out(self._merge_heads(ctx), g_pad, s)  # [B, L, H*head_dim_pad]  (pad value dims are 0)

    def _out(self, ctx, g_pad, s, gres=None):
        """Gate + out_proj in the padded head layout, then project back to d_model; times the s gate."""
        self.gres_hit = False
        if (gres is not None and lever("dit_gres_ingate")
                and (lever("dit_gres_10x12") or lever("dit_gres_96") or (is_wormhole() and lever("dit_gres_64")))
                and ctx.dtype == ttnn.bfloat16 and g_pad.dtype == ttnn.bfloat16):
            out_mc = gres[2] if len(gres) > 2 else None
            out = dit_gres_mm(ctx, self.out_w_padded, gres[1], gres[0], self.compute_kernel_config, True,
                              memory_config=out_mc, in_gate=g_pad, in_gate_presig=True)
            if out is not None:
                ttnn.deallocate(ctx)
                ttnn.deallocate(g_pad)
                self.gres_hit = True
                return out
        mc_mul = ctx.memory_config() if ctx.memory_config() == ttnn.L1_MEMORY_CONFIG else None
        ctx = (ttnn.multiply(ctx, g_pad, memory_config=mc_mul) if mc_mul is not None
               else ttnn.multiply(ctx, g_pad))
        ttnn.deallocate(g_pad)
        if gres is not None:
            out_mc = gres[2] if len(gres) > 2 else None
            out = dit_gres_mm(ctx, self.out_w_padded, gres[1], gres[0], self.compute_kernel_config, True,
                              memory_config=out_mc)
            if out is not None:
                ttnn.deallocate(ctx)
                self.gres_hit = True
                return out
        out = self._lin(ctx, self.out_w_padded)  # [B, L, d_model]
        ttnn.deallocate(ctx)
        if s is None:
            return out
        out_gate = ttnn.sigmoid(self._lin(s, self.out_gate_w, self.out_gate_b))
        return ttnn.multiply(out_gate, out)


class ConditionedTransitionBlock(Module):
    """adaLN-conditioned SwiGLU transition, gated by sigmoid(output_gate(s))."""

    def __init__(self, state_dict: Weights, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        self.adaln = AdaLN(self.scope("adaln"), compute_kernel_config)
        wd = ttnn.bfloat8_b if lever("dit_w8") else _DTYPE
        self.swish_w = self.torch_to_tt("lin_swish.weight", dtype=wd)
        self.out_w = self.torch_to_tt("lin_out.weight", dtype=wd)
        self.gate_w = self.torch_to_tt("output_gate.weight")
        self.gate_b = self.torch_to_tt("output_gate.bias", transform=_ROW)
        self._wd = wd
        self._w12_cache = {}
        self._swish_ab = None
        self._w_fc12_2p = None

    def _w_ab_fc12(self):
        if self._w_fc12_2p is None:
            if CAPTURING[0]:
                return None
            sw = self.weights["lin_swish.weight"].float()
            h = sw.shape[0] // 2
            pack_fn = _dit_mcast.interleave_w2_8x8 if is_wormhole() else _dit_mcast.interleave_w2_8x12
            packed = pack_fn(sw[:h].t(), sw[h:].t())
            self._w_fc12_2p = ttnn.from_torch(
                packed.to(torch.bfloat16) if self._wd != ttnn.float32 else packed,
                layout=ttnn.TILE_LAYOUT, device=self.device, dtype=self._wd)
        return self._w_fc12_2p

    def _mmgate_w(self, group: int):
        w = self._w12_cache.get(group)
        if w is None:
            sw = self.weights["lin_swish.weight"].float()
            h = sw.shape[0] // 2
            w12 = _mm_gate.interleave(sw[:h].t(), sw[h:].t(), group)
            w = ttnn.from_torch(w12.contiguous(), dtype=self._wd, layout=ttnn.TILE_LAYOUT, device=self.device)
            self._w12_cache[group] = w
        return w

    def _swish_split(self):
        if self._swish_ab is None:
            sw = self.weights["lin_swish.weight"].float()
            h = sw.shape[0] // 2
            up = lambda t: ttnn.from_torch(t.contiguous(), dtype=self._wd, layout=ttnn.TILE_LAYOUT, device=self.device)
            self._swish_ab = (up(sw[:h].t()), up(sw[h:].t()))
        return self._swish_ab

    def __call__(self, a: ttnn.Tensor, s: ttnn.Tensor, terms=None, gres=None) -> ttnn.Tensor:
        """`terms` as AttentionPairBias's: the output then comes back without its s-gate."""
        lin = self._lin
        ck = self.compute_kernel_config
        self.gres_hit = False
        if (is_wormhole() and gres is not None and lever("dit_fc12g_adaln")
                and lever("dit_fc12g_b2a_64") and lever("dit_fc12g_fpu")
                and a.dtype == ttnn.bfloat16
                and terms is not None and isinstance(terms[0], _SigColWin)
                and isinstance(terms[1], _ColWin) and not isinstance(terms[1], _SigColWin)
                and terms[0][3] is None and terms[1][3] is None):
            w2 = self._w_ab_fc12()
            if w2 is not None:
                out_mc = gres[2] if len(gres) > 2 else None
                g_arg = tuple(gres[1]) if isinstance(gres[1], _ColWin) else gres[1]
                out = _dit_mcast.fc12g_b2a_adaln_8x8(
                    a, terms[0][0], terms[0][1], terms[1][1], w2, self.out_w, g_arg, ck,
                    sb_tensor=terms[1][0], memory_config=out_mc,
                    mul_fpu=True,
                    sig_gate=isinstance(gres[1], _SigColWin),
                    sig_bf16=isinstance(gres[1], _SigBf16ColWin))
                if out is not None:
                    self.gres_hit = True
                    return out
        x = self.adaln(a, s, terms)
        if (not is_wormhole() and gres is not None and lever("dit_fc12g_b2a_96")
                and x.dtype == ttnn.bfloat16):
            w2 = self._w_ab_fc12()
            if w2 is not None:
                out_mc = gres[2] if len(gres) > 2 else None
                g_arg = tuple(gres[1]) if isinstance(gres[1], _ColWin) else gres[1]
                _fc_fn = _dit_mcast.fc12g_b2a_10x12 if lever("dit_fc12g_b2a_120") else _dit_mcast.fc12g_b2a_8x12
                out = _fc_fn(
                    x, w2, self.out_w, g_arg, gres[0], ck,
                    memory_config=out_mc,
                    exact_partials=not lever("dit_fc12g_f32"),
                    mul_fpu=lever("dit_fc12g_fpu"),
                    sig_gate=isinstance(gres[1], _SigColWin),
                    sig_bf16=isinstance(gres[1], _SigBf16ColWin),
                    two_prod=True)
                if out is None and _fc_fn is _dit_mcast.fc12g_b2a_10x12:
                    out = _dit_mcast.fc12g_b2a_8x12(
                        x, w2, self.out_w, g_arg, gres[0], ck,
                        memory_config=out_mc,
                        exact_partials=not lever("dit_fc12g_f32"),
                        mul_fpu=lever("dit_fc12g_fpu"),
                        sig_gate=isinstance(gres[1], _SigColWin),
                        sig_bf16=isinstance(gres[1], _SigBf16ColWin),
                        two_prod=True)
                if out is not None:
                    ttnn.deallocate(x)
                    self.gres_hit = True
                    return out
        if (is_wormhole() and gres is not None and lever("dit_fc12g_b2a_64")
                and lever("dit_fc12g_fpu") and x.dtype == ttnn.bfloat16):
            w2 = self._w_ab_fc12()
            if w2 is not None:
                out_mc = gres[2] if len(gres) > 2 else None
                g_arg = tuple(gres[1]) if isinstance(gres[1], _ColWin) else gres[1]
                out = _dit_mcast.fc12g_b2a_w2_8x8(
                    x, w2, self.out_w, g_arg, gres[0], ck,
                    memory_config=out_mc,
                    mul_fpu=True,
                    sig_gate=isinstance(gres[1], _SigColWin),
                    sig_bf16=isinstance(gres[1], _SigBf16ColWin))
                if out is not None:
                    ttnn.deallocate(x)
                    self.gres_hit = True
                    return out
        b = None
        if lever("dit_mmgate"):
            gs = x.device().compute_with_storage_grid_size()
            grid = (int(gs.x), int(gs.y))
            cfg = _mm_gate.config(x, int(self.swish_w.shape[-1]), int(x.padded_shape[-1]) // 32, grid, False)
            if cfg is not None:
                try:
                    b = _mm_gate.gated(x, self._mmgate_w(cfg[2] // 2 * 32), cfg, ck, grid, out_dtype=_DTYPE)
                except RuntimeError:
                    b = None
        if b is None:
            if _diff_fuse():
                w1, w2 = self._swish_split()
                a1 = lin(x, w1, activation="silu")
                a2 = lin(x, w2)
                ttnn.deallocate(x)
                b = ttnn.multiply(a1, a2)
                ttnn.deallocate(a1); ttnn.deallocate(a2)
            else:
                sw = lin(x, self.swish_w)
                ttnn.deallocate(x)
                a1, a2 = ttnn.chunk(sw, 2, dim=-1)
                ttnn.deallocate(sw)
                b = ttnn.multiply(ttnn.silu(a1), a2)
                ttnn.deallocate(a1); ttnn.deallocate(a2)
        else:
            ttnn.deallocate(x)
        self.gres_hit = False
        if gres is not None:
            out_mc = gres[2] if len(gres) > 2 else None
            out = dit_gres_mm(b, self.out_w, gres[1], gres[0], ck, True, memory_config=out_mc)
            if out is not None:
                ttnn.deallocate(b)
                self.gres_hit = True
                return out
        out = lin(b, self.out_w)
        ttnn.deallocate(b)
        if terms is not None:
            return out
        gate = ttnn.sigmoid(lin(s, self.gate_w, self.gate_b))
        return ttnn.multiply(gate, out)


class DiffusionTransformerModel(Module):
    """Token DiT: x = x + attn(x,s,z); x = x + transition(x,s), repeated."""

    def __init__(self, num_heads: int, num_blocks: int, state_dict: Weights, compute_kernel_config,
                 accurate_softmax: bool = False):
        super().__init__(state_dict, compute_kernel_config)
        ck_attn = (_with_fidelity(compute_kernel_config, "lofi")
                   if (lever("ef2_dit_attn_lofi") and lofi_allowed()) else compute_kernel_config)
        ck_trans = (_with_fidelity(compute_kernel_config, "lofi")
                    if (lever("ef2_dit_trans_lofi") and lofi_allowed()) else compute_kernel_config)
        self.attn = [
            AttentionPairBias(num_heads, self.scope(f"attn_blocks.{i}"), ck_attn,
                              accurate_softmax=accurate_softmax)
            for i in range(num_blocks)
        ]
        self.trans = [
            ConditionedTransitionBlock(self.scope(f"transition_blocks.{i}"), ck_trans)
            for i in range(num_blocks)
        ]
        self._shoist_w = None

    def _shoist(self, s, *, sc_cons: bool = False, g_cons: bool = False):
        """`dit_shoist`: every block's s-terms as three wide linears off this step's `s`: (adaLN scales,
        adaLN shifts, output gates), one 768-column window per sub-block in order (attention 0,
        transition 0, attention 1, ...). The adaLN pair reads the un-weighted LN(s), its gamma folded in."""
        if self._shoist_w is None:
            sw, sb, hw, gw, gb = [], [], [], [], []
            for attn, trans in zip(self.attn, self.trans):
                for blk, g in ((attn, "out_gate."), (trans, "output_gate.")):
                    w_sc, b_sc, w_sh = blk.adaln.folded()
                    sw.append(w_sc); sb.append(b_sc); hw.append(w_sh)
                    gw.append(blk.weights[g + "weight"].float().t()); gb.append(blk.weights[g + "bias"].float())
            wd = ttnn.bfloat8_b if lever("dit_w8") else _DTYPE
            up = lambda t, d=_DTYPE: ttnn.from_torch(t.contiguous(), dtype=d, layout=ttnn.TILE_LAYOUT,  # noqa: E731
                                                     device=self.device)
            self._shoist_w = (up(torch.cat(sw, 1), wd), up(torch.cat(sb).reshape(1, -1)), up(torch.cat(hw, 1), wd),
                              up(torch.cat(gw, 1), wd), up(torch.cat(gb).reshape(1, -1)))
        w_sc, b_sc, w_sh, w_g, b_g = self._shoist_w
        s_hat = ttnn.layer_norm(s, epsilon=1e-5, compute_kernel_config=self.compute_kernel_config)
        dram = ttnn.DRAM_MEMORY_CONFIG
        sc_act = None if sc_cons else "sigmoid"
        g_act = None if g_cons else "sigmoid"
        if lever("dit_shoist_mm"):
            gs = s.device().compute_with_storage_grid_size()
            gx, gy = int(gs.x), int(gs.y)
            if (lever("ef2_shoist_fast") and lofi_allowed()
                    and int(s.padded_shape[-2]) % 4 == 0 and int(s.padded_shape[-1]) % (24 * 32) == 0):
                cfg = ttnn.MinimalMatmulConfig(
                    M_block_size=4, K_block_size=24, N_block_size=8, subblock_h=2, subblock_w=4,
                    compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy))
                ck_sh = ttnn.init_device_compute_kernel_config(
                    s.device().arch(), math_fidelity=ttnn.MathFidelity.LoFi,
                    fp32_dest_acc_en=False, packer_l1_acc=True)
            else:
                cfg = ttnn.MinimalMatmulConfig(
                    M_block_size=2, K_block_size=1, N_block_size=16, subblock_h=1, subblock_w=4,
                    compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy))
                ck_sh = self.compute_kernel_config
            sh_dt = ttnn.bfloat8_b if (lever("ef2_shoist_b8out") and not is_wormhole()) else _DTYPE
            def _slin(x, w, b=None, act=None, out_dt=_DTYPE):
                return ttnn.experimental.minimal_matmul(
                    x, w, bias_tensor=b, compute_kernel_config=ck_sh,
                    dtype=out_dt, memory_config=dram, config=cfg,
                    fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID) if act else None)
            out = (_slin(s_hat, w_sc, b_sc, sc_act, sh_dt if not sc_cons else _DTYPE),
                   _slin(s_hat, w_sh, out_dt=sh_dt),
                   _slin(s, w_g, b_g, g_act, sh_dt if not g_cons else _DTYPE))
        else:
            out = (self._lin(s_hat, w_sc, b_sc, activation=sc_act, memory_config=dram),
                   self._lin(s_hat, w_sh, memory_config=dram),
                   self._lin(s, w_g, b_g, activation=g_act, memory_config=dram))
        ttnn.deallocate(s_hat)
        return out

    def _blocks_shoist(self, a, s, z, key_mask=None):
        """The block loop under dit_shoist: each sub-block reads its adaLN windows and returns ungated; the gate
        window multiplies it into the residual in one op."""
        gres = lever("dit_gres")
        sc_cons = lever("dit_sig_cons") and lever("adaln_at") and not lever("ef2_sc_in_hoist")
        g_cons = (lever("dit_sig_cons") and gres and not lever("ef2_g_in_hoist") and int(a.shape[-2]) == 512
                  and ((is_wormhole() and lever("dit_gres_64"))
                       or (not is_wormhole() and lever("dit_gres_96") and lever("dit_gres_n3"))))
        sc, sh, g = self._shoist(s, sc_cons=sc_cons, g_cons=g_cons)
        W = lambda t, j: _ColWin(t, j * 768, 768)  # noqa: E731
        Ws = (lambda t, j: _SigColWin(t, j * 768, 768)) if sc_cons else W  # noqa: E731
        Wg = (lambda t, j: _SigBf16ColWin(t, j * 768, 768)) if g_cons else W  # noqa: E731
        l1_tok = (lever("dit_act_l1_tok") and not is_wormhole()
                  and _l1_fits(_padded_bytes(a.shape, 2), 8.0, _DIT_L1_RESERVE))
        n_sub = 2 * len(self.attn)
        x = a
        for i, (attn, trans) in enumerate(zip(self.attn, self.trans)):
            for j, blk in ((2 * i, attn), (2 * i + 1, trans)):
                terms = (Ws(sc, j), W(sh, j))
                out_mc = ttnn.L1_MEMORY_CONFIG if (l1_tok and j + 1 < n_sub) else ttnn.DRAM_MEMORY_CONFIG
                gr = (x, Wg(g, j), out_mc) if gres else None
                y = blk(x, s, z, terms, key_mask, gres=gr) if blk is attn else blk(x, s, terms, gres=gr)
                if gr is not None and getattr(blk, "gres_hit", False):
                    x_new = y
                else:
                    gw = Wg(g, j)
                    x_new = _win_addcmul(x, y, gw)
                    if x_new is None:
                        gj = gw.cut()
                        if isinstance(gw, _SigColWin):
                            gs = ttnn.sigmoid(gj); ttnn.deallocate(gj); gj = gs
                        x_new = ttnn.addcmul(x, y, gj, value=1.0)
                        ttnn.deallocate(gj)
                    ttnn.deallocate(y)
                if x is not a:
                    ttnn.deallocate(x)
                x = x_new
        for t in (sc, sh, g):
            ttnn.deallocate(t)
        return x

    def __call__(self, a: ttnn.Tensor, s: ttnn.Tensor, z: ttnn.Tensor, key_mask=None) -> ttnn.Tensor:
        # dit_qkvf runs the attention at sdpa32_rows. The token stream is padded to it here, once a call, not
        # q, k and v in every block: rows are independent everywhere but the attention, and its mask
        # (`_sdpa32_mask`) hides the new keys. The same padding Protenix's and OpenFold3's token DiTs do.
        n = int(a.shape[-2])
        npad = sdpa32_rows(n) if lever("dit_qkvf") else n
        if npad != n:
            a, s = (ttnn.pad(t, [(0, 0), (0, npad - n), (0, 0)], value=0.0) for t in (a, s))
        if lever("dit_shoist"):
            x = self._blocks_shoist(a, s, z, key_mask)
        else:
            x = a
            for attn, trans in zip(self.attn, self.trans):
                x = ttnn.add(x, attn(x, s, z, key_mask=key_mask))
                x = ttnn.add(x, trans(x, s))
        if npad != n:
            out = ttnn.slice(x, [0, 0, 0], [int(x.shape[0]), n, int(x.shape[2])])
            for t in (s, x):
                ttnn.deallocate(t)
            x = out
        return x


class DiffusionTransformer(TorchWrapper):
    """Top-level token transformer (torch a[B,L,768], s[B,L,768], z[B,L,L,256] in/out)."""

    def __init__(self, num_heads: int = 16, num_blocks: int = 12):
        super().__init__()
        self.num_heads = num_heads
        self.num_blocks = num_blocks

    def _create_module(self, weights: WeightScope) -> DiffusionTransformerModel:
        return DiffusionTransformerModel(
            self.num_heads, self.num_blocks, weights, self.compute_kernel_config
        )

    def forward(self, a, s, z):
        out = self.module(self._from_torch(a), self._from_torch(s), self._from_torch(z))
        return self._to_torch(out)


# ===========================================================================
# Diffusion conditioning (noise + s/z projections)
# ===========================================================================


#: First block size tried after a refusal. 384 is the outer product's first rung, and the two
#: transients are the same order, so it starts there rather than at a number of its own.
_TRANSITION_FALLBACK_ROWS = 384


class TransitionLayer(Module):
    """SwiGLU transition with separate a/b projections: out_proj(silu(a(LN(x)))*b(LN(x)))."""

    def __init__(self, state_dict: Weights, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        # Rows a refused pair shape settled at. Per layer, because the pair transitions and
        # the single ones carry different channel widths at the same shape, so what one
        # settles at says nothing about another.
        self._rows_refused: dict = {}
        self.norm_w = self.torch_to_tt("norm.weight")
        self.norm_b = self.torch_to_tt("norm.bias")
        self.a_w = self.torch_to_tt("a_proj.weight")
        self.b_w = self.torch_to_tt("b_proj.weight")
        self.out_w = self.torch_to_tt("out_proj.weight")

    def _body(self, x: ttnn.Tensor) -> ttnn.Tensor:
        ck = self.compute_kernel_config
        lin = self._lin
        xn = ttnn.layer_norm(x, weight=self.norm_w, bias=self.norm_b, epsilon=1e-5, compute_kernel_config=ck)
        a = _lin4d(lin, xn, self.a_w)
        b = _lin4d(lin, xn, self.b_w)
        ttnn.deallocate(xn)
        gated = ttnn.multiply(ttnn.silu(a), b)
        ttnn.deallocate(a); ttnn.deallocate(b)
        out = _lin4d(lin, gated, self.out_w)
        ttnn.deallocate(gated)
        return out

    def __call__(self, x: ttnn.Tensor) -> ttnn.Tensor:
        # On the pair tensor z [B,L,L,c] the a/b projections are ~1 GiB at L=1024,
        # which (with the 6B LM resident through the fold) OOMs the 12 GB/chip
        # Wormhole DRAM. The transition is row-independent over dim=1 (per-position
        # LayerNorm + matmuls + pointwise gate), so tiling is bit-exact. A pair
        # input (4D, transient ~ rows*L) uses the area-bounded tile; a single
        # input (3D, per-token) uses the fixed row tile. Blackhole has its own, much
        # larger, pair budget (tenstorrent.BH_PAIR_TILE_AREA): single pass to 1024, blocked
        # above it, where one of these transients passes 4 GiB and gets refused.
        from tt_bio import tenstorrent
        L = x.shape[1]
        if len(x.shape) == 4:
            chunk = tenstorrent.pair_row_tile(L)
        else:
            t = tenstorrent.SMALL_GRID_SEQ_TILE
            chunk = t if (t and L > t) else 0
        if chunk:
            return self._tiled(x, chunk)
        # Blackhole runs this in a single pass (`pair_row_tile` returns 0 on a big grid), which
        # is right at every size that fits and is not at 1536: the a/b projections off a
        # [1,1536,1536,512] pair are 2.25 GiB, and DRAM refused exactly that on a p150a with
        # 288.0 MiB wanted per bank, 561.2 MiB free and a 264.2 MiB largest free block -- room
        # enough, no single block big enough. Tiling is bit-exact here by the row-independence
        # argument this op already relies on for the Wormhole path above.
        return tenstorrent.row_block_after_refusal(
            self._rows_refused, tuple(x.padded_shape),
            lambda: self._body(x), lambda rows: self._tiled(x, rows),
            rows=_TRANSITION_FALLBACK_ROWS, tag="transition")

    def _tiled(self, x: ttnn.Tensor, chunk: int) -> ttnn.Tensor:
        # Sliced one block at a time and assembled by `_acc_concat`, as the shared Transition
        # does: `ttnn.chunk` copied every block up front, a whole second x, and the device concat
        # then wanted the whole output beside every part. That concat was esmfold2-fast's next
        # refusal at 1248 once the pair conditioning fitted. Same blocks, same order.
        from tt_bio import tenstorrent
        L = int(x.shape[1])
        host = tenstorrent._host_concat(x)
        parts = []
        for s in range(0, L, chunk):
            e = min(s + chunk, L)
            p = x[:, s:e]
            tenstorrent._acc_append(parts, self._body(p), host)
            if (s, e) != (0, L):          # a whole-range slice may alias x itself
                ttnn.deallocate(p)
        return tenstorrent._acc_concat(parts, 1, host)

    def fused_residual(self, x: ttnn.Tensor):
        """`x + out_proj(silu(a(LN(x))) * b(LN(x)))` via shared `pair_swiglu_ws`, or None."""
        from tt_bio import pair_swiglu_ws, tenstorrent as T
        if not T._ws_applies(x, self.compute_kernel_config):
            return None
        ws = getattr(self, "_ws", None)
        if ws is None:
            sd = self.weights.as_dict()
            w1 = sd["a_proj.weight"].float().t()
            w2 = sd["b_proj.weight"].float().t()
            w3 = sd["out_proj.weight"].float().t()
            try:
                ws = self._ws = pair_swiglu_ws.weights(
                    w1, w2, w3, x.device(), dtype=ttnn.bfloat8_b
                )
            except Exception:
                self._ws = False
                return None
        if not ws:
            return None
        return T.ws_swiglu(x, self.norm_w, self.norm_b, self.compute_kernel_config, ws, resid=x)


class DiffusionConditioningModel(Module):
    """Builds conditioning single s [B,L,c_s] and pair z [B,L,L,c_z] from inputs + noise."""

    def __init__(self, state_dict: Weights, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        self.z_in_w = self.torch_to_tt("z_input_norm.weight")
        self.z_in_b = self.torch_to_tt("z_input_norm.bias")
        self.z_proj_w = self.torch_to_tt("z_proj.weight")
        self.z_trans = [TransitionLayer(self.scope(f"z_transitions.{i}"), compute_kernel_config) for i in range(2)]
        self.s_in_w = self.torch_to_tt("s_input_norm.weight")
        self.s_in_b = self.torch_to_tt("s_input_norm.bias")
        self.s_proj_w = self.torch_to_tt("s_proj.weight")
        self.noise_n_w = self.torch_to_tt("noise_norm.weight")
        self.noise_n_b = self.torch_to_tt("noise_norm.bias")
        self.noise_proj_w = self.torch_to_tt("noise_proj.weight")
        self.s_trans = [TransitionLayer(self.scope(f"s_transitions.{i}"), compute_kernel_config) for i in range(2)]
        self._rows_refused: dict = {}

    def _pair_in(self, z_trunk, relpos):
        """`z_proj(LN(concat(z_trunk, relpos)))` over the whole pair tensor."""
        # Freed in `finally`, so a refused norm or projection leaves nothing behind for the
        # row-blocked retry to allocate around.
        zc = ttnn.concat([z_trunk, relpos], dim=-1)
        try:
            zn = ttnn.layer_norm(zc, weight=self.z_in_w, bias=self.z_in_b, epsilon=1e-5,
                                 compute_kernel_config=self.compute_kernel_config)
        finally:
            ttnn.deallocate(zc)
        try:
            return _lin4d(self._lin, zn, self.z_proj_w)
        finally:
            ttnn.deallocate(zn)

    def _pair_in_rows(self, z_trunk, relpos, rows):
        """`_pair_in` in row blocks. The concat, the norm and the projection are all row-local,
        so no [B,L,L,c_z+c_rel] tensor ever exists whole and the blocks reassemble exactly."""
        from tt_bio import tenstorrent
        L = int(z_trunk.shape[1])
        host = tenstorrent._host_concat(z_trunk)
        blocks = []
        for s in range(0, L, rows):
            e = min(s + rows, L)
            tenstorrent._acc_append(
                blocks, self._pair_in(z_trunk[:, s:e], relpos[:, s:e]), host)
        return tenstorrent._acc_concat(blocks, 1, host)

    def cond_pair(self, z_trunk, relpos):
        """Pair conditioning z = f(z_trunk, relpos). Step-INVARIANT (no t / no
        coords) — computed once and cached across the diffusion trajectory."""
        # Three full-size pair tensors used to be live when z_proj allocates its own
        # [B,L,L,256]: the concat and its layer_norm, both [B,L,L,c_z+c_rel], plus the
        # concat's own inputs which the caller still owns. At L=1095 on a trunk that has
        # already left ~10 GiB resident that is the allocation esmfold2's 9j4c exclusion
        # dies on at the campaign's 64 samples — 627916800 B = 1095x1120x256x2 refused
        # with 34281632 B/bank free, i.e. 96.8 pct occupancy, measured on the WH Galaxy.
        #
        # Both intermediates are dead the moment the next op has read them, so freeing
        # them there costs nothing and changes no arithmetic. The concat alone is wider
        # than the refused buffer, so releasing it before the matmul is what makes 9j4c
        # fit; releasing the norm after it keeps the transitions off the same ceiling.
        #
        # Even freed promptly the concat and its norm are two [B,L,L,512] tensors live at once, and
        # at 1248 tokens on the Galaxy that second 1.49 GiB was refused with 127.5 MiB free per bank
        # against 126.8 wanted, in pieces (esmfold2-fast). After a refusal the same three ops run in
        # row blocks, so the widest thing alive is one [B,L,L,256] output.
        from tt_bio import tenstorrent
        z = tenstorrent.row_block_after_refusal(
            self._rows_refused, tuple(z_trunk.padded_shape),
            lambda: self._pair_in(z_trunk, relpos),
            lambda rows: self._pair_in_rows(z_trunk, relpos, rows),
            rows=_TRANSITION_FALLBACK_ROWS, tag="cond_pair")
        # In place: `z` is this function's own tensor, and a fresh sum would be a third
        # [B,L,L,256] beside `z` and the update -- esmfold2-fast's next refusal at 1248, once the
        # two lines above fitted (797442048 B against a 62.1 MiB/bank largest block).
        use_cp_ws = (env_flag("TT_BIO_ESMFOLD2_COND_PAIR_WS", False)
                     or lever("ef2_cond_pair_ws"))
        for t in self.z_trans:
            if use_cp_ws:
                ws_out = t.fused_residual(z)
                if ws_out is not None:
                    z = ws_out
                    continue
            u = t(z)
            ttnn.add_(z, u)
            ttnn.deallocate(u)
        return z

    def prepare_s_base(self, s_inputs):
        """Step-invariant single-input projection: s_proj(LN(s_inputs))."""
        ck = self.compute_kernel_config
        return self._lin(
            ttnn.layer_norm(s_inputs, weight=self.s_in_w, bias=self.s_in_b, epsilon=1e-5, compute_kernel_config=ck),
            self.s_proj_w)

    def cond_single(self, s_inputs, n_raw, s_base=None):
        """Single conditioning s = f(s_inputs, fourier(t)). t-DEPENDENT (cheap,
        [B,L,c]) — recomputed each step."""
        ck = self.compute_kernel_config
        lin = self._lin
        own_base = s_base is None
        if own_base:
            s_base = self.prepare_s_base(s_inputs)
        n = lin(ttnn.layer_norm(n_raw, weight=self.noise_n_w, bias=self.noise_n_b, epsilon=1e-5, compute_kernel_config=ck), self.noise_proj_w)
        s = ttnn.add(s_base, ttnn.unsqueeze(n, 1))  # broadcast noise over the L axis
        if own_base:
            ttnn.deallocate(s_base)
        for t in self.s_trans:
            s = ttnn.add(s, t(s))
        return s

    def __call__(self, s_inputs, z_trunk, relpos, n_raw):
        return self.cond_single(s_inputs, n_raw), self.cond_pair(z_trunk, relpos)


class DiffusionConditioning(TorchWrapper):
    """Top-level conditioning (torch in/out). forward(t_hat, s_inputs, z_trunk, relpos) -> (s, z)."""

    def __init__(self, sigma_data: float = 16.0):
        super().__init__()
        self.sigma_data = sigma_data

    def _create_module(self, weights: WeightScope) -> DiffusionConditioningModel:
        self._fw = weights["fourier.w"]  # [fourier_dim] buffers (host fourier embed)
        self._fb = weights["fourier.b"]
        return DiffusionConditioningModel(weights, self.compute_kernel_config)

    def forward(self, t_hat, s_inputs, z_trunk, relpos):
        bsz = z_trunk.shape[0]
        t = torch.as_tensor(t_hat, dtype=torch.float32).reshape(-1)
        if t.numel() == 1:
            t = t.expand(bsz)
        t_noise = 0.25 * torch.log((t / self.sigma_data).clamp(min=1e-20))
        n_raw = torch.cos(2.0 * math.pi * (t_noise[:, None] * self._fw[None, :] + self._fb[None, :]))
        s, z = self.module(
            self._from_torch(s_inputs), self._from_torch(z_trunk),
            self._from_torch(relpos), self._from_torch(n_raw.float()),
        )
        return self._to_torch(s), self._to_torch(z)


# ===========================================================================
# Atom encoder/decoder — SWA (sliding-window) attention with 3D RoPE
# ===========================================================================


def build_3d_rope_tables(ref_pos, ref_space_uid, head_dim, n_spatial_per_axis,
                         n_uid_pairs, spatial_base_freq, uid_base_freq):
    """Host-side 3D RoPE cos/sin, returned duplicated as [B, 1, N, head_dim]
    (matches modeling_esmfold2_common.build_3d_rope + apply_rotary_emb_3d)."""
    B, N = ref_pos.shape[:2]
    half = head_dim // 2
    spatial_inv = 1.0 / (spatial_base_freq ** (torch.arange(n_spatial_per_axis, dtype=torch.float32) / n_spatial_per_axis))
    uid_inv = 1.0 / (uid_base_freq ** (torch.arange(n_uid_pairs, dtype=torch.float32) / n_uid_pairs))
    spatial = torch.einsum("bna,k->bnak", ref_pos.float(), spatial_inv).reshape(B, N, 3 * n_spatial_per_axis)
    uid = torch.einsum("bn,k->bnk", ref_space_uid.float(), uid_inv)
    freqs = torch.cat([spatial, uid], dim=-1)
    if freqs.shape[-1] < half:
        freqs = torch.cat([freqs, torch.zeros(B, N, half - freqs.shape[-1])], dim=-1)
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).view(B, 1, N, head_dim)
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).view(B, 1, N, head_dim)
    return cos, sin


def _valid_rank(n_or_mask):
    """Atom validity [N] (bool) and each atom's rank among the valid ones, cumsum(valid) - 1."""
    if isinstance(n_or_mask, int):
        valid = torch.ones(n_or_mask, dtype=torch.bool)
    else:
        valid = (n_or_mask.reshape(-1) > 0.5)
    return valid, torch.cumsum(valid.long(), 0) - 1


def _allowed(valid, rank, i, j, half_window):
    """Whether query atom i may attend key atom j (index tensors that broadcast, all in range)."""
    within = (rank[i] - rank[j]).abs() <= half_window
    return (within & valid[i] & valid[j]) | (i == j)


def band_mask(n_or_mask, half_window: int):
    """Sliding-window additive attention bias [1,1,N,N], validity-aware.

    Accepts either an int N (all atoms valid) or an atom mask [1,N]/[N] (1=valid).
    Mirrors SWA3DRoPEAttention: window is over the *valid* atom ranking
    (rank=cumsum(valid)-1), padded atoms are excluded, and the diagonal is always
    allowed (so a fully-masked/invalid row doesn't produce NaN under softmax).
    """
    valid, rank = _valid_rank(n_or_mask)
    idx = torch.arange(valid.shape[0])
    allowed = _allowed(valid, rank, idx[:, None], idx[None, :], half_window)
    return torch.where(allowed, 0.0, float("-inf")).view(1, 1, *allowed.shape)


# The atom transformer's sliding window as ONE windowed SDPA: block i of 32 queries reads the 160 keys
# [32 i - 64, 32 i + 96) straight from a zero-framed K/V (sdpa_generic `kv_window`, the program
# Protenix's and OpenFold3's atom attention run), instead of a dense [N, N] band mask over every atom.
# Keys outside the band get zero weight on both paths, so it is the same attention; the softmax reduces
# over 160 keys instead of N, which is ~26x fewer scores at 512 tokens. When a valid atom's window does
# not fit the 160 keys (padding inside the atom list) the dense band runs instead. p300c 512 aa: -0.82 s ESMFold2,
# -1.05 s ESMFold2-Fast; on a Wormhole Galaxy chip -11.0 s per 5-sample ESMFold2-Fast grade fold. Graded on both
# models on both architectures (perf/spd/grade.py, 11 complexes x 4 seeds), so on by default; 0 restores the dense band.
_SWA_WINDOW = env_flag("TT_BIO_ESMFOLD2_SWA_WINDOW", True)
SWA_STATS = [0, 0]  # atom transformer masks built (windowed, dense)


def _window_bias(n_or_mask, half_window, nq=32):
    """`band_mask`'s 0/-inf band cut to per-block bias [nb, nq, W] over keys [nq*i - lead, nq*i - lead + W),
    or None when some valid query row has an allowed key outside its window. Built from the ranks over
    the W keys a row can see, never the dense [N, N] (at 512 aa ~4k atoms, that cost ~0.5 s of host
    time per build)."""
    valid, rank = _valid_rank(n_or_mask)
    N = valid.shape[0]
    lead = -(-half_window // nq) * nq
    W, NP = 2 * lead + nq, -(-N // nq) * nq
    i = torch.arange(NP)[:, None]
    j = (i // nq) * nq - lead + torch.arange(W)[None, :]                     # [NP, W] key atom per slot
    inside = (i < N) & (j >= 0) & (j < N)
    allowed = inside & _allowed(valid, rank, i.clamp(max=N - 1), j.clamp(0, N - 1), half_window)
    # A dense row allows every valid atom within half_window ranks of a valid query (a contiguous rank
    # range clipped to [0, V)), or only the diagonal for a padding query.
    V = int(valid.sum())
    r = rank[:N]
    need = torch.where(valid, (r + half_window).clamp(max=V - 1) - (r - half_window).clamp(min=0) + 1, 1)
    if not torch.equal(allowed[:N].sum(1), need):
        return None
    return torch.where(allowed, 0.0, float("-inf")).view(NP // nq, nq, W)


class SWAWindow:
    """The windowed atom attention's device state: the 0/-big bias [1, H*nb, 32, W] and the zero rows
    that frame K and V. Stands where the dense band mask stood."""

    NQ = 32

    def __init__(self, win, n, heads, head_dim, upload, device):
        nb, nq, W = win.shape
        self.n, self.nb, self.W, self.lead = n, nb, W, (W - nq) // 2
        # finite, so a fully masked padding row stays finite; pre-scaled because the kernel scales the
        # mask with the scores (OpenFold3 _superset does the same)
        bias = win.clamp(min=-1e4) * head_dim ** 0.5
        _bt = bias.unsqueeze(0).expand(heads, nb, nq, W).reshape(1, heads * nb, nq, W).contiguous()
        if lever("ef2_swa_bias_b8"):
            self.bias = ttnn.from_torch(_bt.float(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
        else:
            self.bias = upload(_bt)
        self.zero = ttnn.zeros((1, heads, self.lead, head_dim), dtype=_DTYPE, layout=ttnn.TILE_LAYOUT, device=device)
        self._batched = {}  # B -> (bias, zero) for B diffusion samples folded into the heads
        self._prebuilt = False

    def _frame(self, B):
        """Bias and zero rows for a batch of B samples run as B * H heads: query block (b H + h) nb + i
        reads frame head b H + h, which is the row-major [B, H] -> [B H] reshape of q, k and v."""
        if B == 1 or getattr(self, "_prebuilt", False):
            return self.bias, self.zero
        if B not in self._batched:
            H, lead, dh = self.zero.shape[1], self.zero.shape[2], self.zero.shape[3]
            self._batched[B] = (ttnn.repeat(self.bias, [1, B, 1, 1]),
                                ttnn.zeros((1, B * H, lead, dh), dtype=_DTYPE, layout=ttnn.TILE_LAYOUT,
                                           device=self.zero.device()))
        return self._batched[B]

    def attend_framed(self, q, kf, vf, scale, memory_config=None):
        """Pre-framed variant: kf, vf already carry `self.lead` zero rows at top and bottom."""
        import tt_bio.tenstorrent as _T
        from tt_bio import sdpa_generic as SG
        B, dh, nb, nq, N = q.shape[0], q.shape[3], self.nb, self.NQ, self.n
        H, NP = B * q.shape[1], nb * nq
        bias, _ = self._frame(B)
        if B > 1:
            kf = ttnn.reshape(kf, (1, H, NP + 2 * self.lead, dh))
            vf = ttnn.reshape(vf, (1, H, NP + 2 * self.lead, dh))
        qb = ttnn.reshape(q, (1, H * nb, nq, dh))
        o = ttnn.allocate_tensor_on_device(ttnn.Shape([1, H * nb, nq, dh]), q.dtype, ttnn.TILE_LAYOUT,
                                           q.device(), memory_config or ttnn.DRAM_MEMORY_CONFIG)
        fid = ttnn.MathFidelity.LoFi if (lever("ef2_swa_lofi") and lofi_allowed()) else ttnn.MathFidelity.HiFi2
        SG.sdpa(q.device(), qb, kf, vf, bias, o, nq, self.W, tuple(_T.COMPUTE_GRID_MAIN),
                (fid, True, False, False), scale, kv_window=(nb, self.W))
        o = ttnn.reshape(o, (B, H // B, NP, dh))
        return ttnn.slice(o, [0, 0, 0, 0], [B, H // B, N, dh]) if NP != N else o

    def attend(self, q, k, v, scale):
        """q, k, v [B, H, N, dh] -> ctx [B, H, N, dh]."""
        import tt_bio.tenstorrent as _T
        from tt_bio import sdpa_generic as SG
        B, dh, nb, nq, N = q.shape[0], q.shape[3], self.nb, self.NQ, self.n
        H, NP = B * q.shape[1], nb * nq
        bias, zero = self._frame(B)
        if NP != N:
            q, k, v = (ttnn.pad(t, [(0, 0), (0, 0), (0, NP - N), (0, 0)], 0.0) for t in (q, k, v))
        if B > 1:  # tile-aligned rows, so a view
            q, k, v = (ttnn.reshape(t, (1, H, NP, dh)) for t in (q, k, v))
        kf = ttnn.concat([zero, k, zero], dim=2)
        vf = ttnn.concat([zero, v, zero], dim=2)
        qb = ttnn.reshape(q, (1, H * nb, nq, dh))
        o = ttnn.allocate_tensor_on_device(ttnn.Shape([1, H * nb, nq, dh]), q.dtype, ttnn.TILE_LAYOUT,
                                           q.device(), ttnn.DRAM_MEMORY_CONFIG)
        # the wheel SDPA's default compute config, which the dense band path runs at
        SG.sdpa(q.device(), qb, kf, vf, bias, o, nq, self.W, tuple(_T.COMPUTE_GRID_MAIN),
                (ttnn.MathFidelity.HiFi2, True, False, False), scale, kv_window=(nb, self.W))
        ttnn.deallocate(kf); ttnn.deallocate(vf)
        if NP != N:
            for t in (q, k, v):
                ttnn.deallocate(t)
        o = ttnn.reshape(o, (B, H // B, NP, dh))
        return ttnn.slice(o, [0, 0, 0, 0], [B, H // B, N, dh]) if NP != N else o

    def deallocate(self):
        for t in (self.bias, self.zero, *(t for f in self._batched.values() for t in f)):
            ttnn.deallocate(t)
        self._batched = {}


def concat_swa_windows(bands):
    """Combine B distinct SWAWindows (same nb, nq, W, lead, heads, head_dim) into one B-fold window."""
    b0 = bands[0]
    if len(bands) == 1:
        return b0
    B = len(bands)
    for b in bands[1:]:
        assert (b.nb, b.W, b.lead, b.n) == (b0.nb, b0.W, b0.lead, b0.n), (
            f"SWAWindow mismatch: {(b.nb, b.W, b.lead, b.n)} vs {(b0.nb, b0.W, b0.lead, b0.n)}"
        )
    w = SWAWindow.__new__(SWAWindow)
    w.n, w.nb, w.W, w.lead = b0.n, b0.nb, b0.W, b0.lead
    w.bias = ttnn.concat([b.bias for b in bands], dim=1)
    H, lead, dh = int(b0.zero.shape[1]), int(b0.zero.shape[2]), int(b0.zero.shape[3])
    w.zero = ttnn.zeros((1, B * H, lead, dh), dtype=_DTYPE, layout=ttnn.TILE_LAYOUT,
                        device=b0.zero.device())
    w._batched = {}
    w._prebuilt = True
    return w


def swa_band(n_or_mask, half_window, upload, device, heads=4, head_dim=32):
    """The atom transformer's attention mask on the device: a SWAWindow when the windowed path holds,
    else the dense [1, 1, N, N] band."""
    win = _window_bias(n_or_mask, half_window) if _SWA_WINDOW else None
    SWA_STATS[win is None] += 1
    if win is None:
        return upload(band_mask(n_or_mask, half_window).float())
    return SWAWindow(win, _valid_rank(n_or_mask)[0].shape[0], heads, head_dim, upload, device)


_ROT_HALF = {}  # (device id, head_dim) -> the rotate-half matrix on that device


def _rope_mm(x, cos, sin):
    """apply_rotary with rotate_half(x) = cat([-x2, x1]) as one matmul against a signed permutation.

    ttnn.experimental.rotary_embedding needs head_dim % 64 == 0 and the atom heads are 32 wide. Each output element
    is one product with +-1 and zeros, so the matmul is exact and replaces chunk, neg and concat."""
    d = x.shape[-1]
    dev = x.device()
    key = (dev.id(), d)
    if key not in _ROT_HALF:
        r = torch.zeros(d, d)
        h = d // 2
        r[h:, :h] = -torch.eye(h)
        r[:h, h:] = torch.eye(h)
        _ROT_HALF[key] = ttnn.from_torch(r, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    if lever("ef2_rope_lofi") and lofi_allowed():
        ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False,
                                              fp32_dest_acc_en=False, packer_l1_acc=False)
    else:
        ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
                                              fp32_dest_acc_en=True, packer_l1_acc=False)
    rot = ttnn.matmul(x, _ROT_HALF[key], compute_kernel_config=ck)
    out = ttnn.add(ttnn.multiply(x, cos), ttnn.multiply(rot, sin))
    ttnn.deallocate(rot)
    return out


def _rms_norm(x, ck, eps=1e-6):
    return ttnn.rms_norm(x, epsilon=eps, compute_kernel_config=ck)


class SWAAttention(Module):
    """Sliding-window attention with 3D RoPE, qk RMSNorm, sigmoid gate."""

    def __init__(self, n_heads: int, state_dict: Weights, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        self.n_heads = n_heads
        wd = ttnn.bfloat8_b if lever("dit_w8") else _DTYPE
        self.qkv_w = self.torch_to_tt("Wqkv.weight", dtype=wd)
        self.gate_w = self.torch_to_tt("gate_proj.weight", dtype=wd)
        self.out_w = self.torch_to_tt("out_proj.weight", dtype=wd)
        self._wd = wd
        self._qkvg_w = None

    def _qkvg_weight(self):
        if self._qkvg_w is None:
            if CAPTURING[0]:
                return None
            w = torch.cat([self.weights["Wqkv.weight"].float(),
                           self.weights["gate_proj.weight"].float()], dim=0).t().contiguous()
            self._qkvg_w = ttnn.from_torch(
                w.to(torch.bfloat16) if self._wd != ttnn.float32 else w,
                layout=ttnn.TILE_LAYOUT, device=self.device, dtype=self._wd)
        return self._qkvg_w

    def __call__(self, x, cos, sin, attn_mask, valid=None, res_x=None, res_gate=None, adaln=None):
        ck = self.compute_kernel_config
        lin = self._lin
        d = int(x.shape[-1])
        head_dim = d // self.n_heads
        gate_pre = None
        if lever("ef2_atom_qkvg"):
            qkvg_w = self._qkvg_weight()
            if qkvg_w is not None:
                qkvg = lin(x, qkvg_w)
                b_sh, n_sh = int(qkvg.shape[0]), int(qkvg.shape[1])
                qkv = ttnn.slice(qkvg, [0, 0, 0], [b_sh, n_sh, 3 * d])
                gate_pre = ttnn.slice(qkvg, [0, 0, 3 * d], [b_sh, n_sh, 4 * d])
                ttnn.deallocate(qkvg)
                q, k, v = self._split_heads(qkv, self.n_heads)
            else:
                q, k, v = self._split_heads(lin(x, self.qkv_w), self.n_heads)
        else:
            _atom_l1 = (ttnn.L1_MEMORY_CONFIG
                        if (lever("ef2_atom_l1")
                            and _l1_fits(4 * _padded_bytes(tuple(x.shape), 2), 1.0, _DIT_L1_RESERVE))
                        else None)
            _attn_in_own = False
            fused_qkr = None
            if (adaln is not None and head_dim == 32 and isinstance(attn_mask, SWAWindow)
                    and attn_mask.nb * attn_mask.NQ == int(x.shape[1])):
                from . import atom_adaln_qkv_rope as _aqr
                _res_aqr = _aqr.atom_adaln_qkv_rope(
                    x, adaln[0], adaln[1], self.qkv_w, cos, sin,
                    self.n_heads, lead_rows=attn_mask.lead, ckc=ck, memory_config=_atom_l1)
                if _res_aqr is not None:
                    x, q, kf, vf = _res_aqr
                    _attn_in_own = True
                    fused_qkr = (q, kf, vf)
                    qkv = None
            if fused_qkr is None:
                if adaln is not None:
                    x = adaln[2](x, adaln[0], adaln[1])
                    _attn_in_own = True
                qkv = lin(x, self.qkv_w)
                if (lever("ef2_atom_qknorm_rope")
                        and head_dim == 32 and isinstance(attn_mask, SWAWindow)
                        and attn_mask.nb * attn_mask.NQ == int(qkv.shape[1])):
                    from . import atom_rope as _ar
                    fused_qkr = _ar.atom_qknorm_rope(qkv, cos, sin, self.n_heads, lead_rows=attn_mask.lead, memory_config=_atom_l1)
            if fused_qkr is not None:
                if qkv is not None:
                    ttnn.deallocate(qkv)
                q, kf, vf = fused_qkr
                ctx = attn_mask.attend_framed(q, kf, vf, head_dim**-0.5,
                                              memory_config=q.memory_config() if lever("ef2_atom_l1") else None)
                ttnn.deallocate(q); ttnn.deallocate(kf); ttnn.deallocate(vf)
                if (res_x is not None and res_gate is not None and valid is not None
                        and lever("ef2_atom_out_res")):
                    from . import atom_out as _ao
                    _ao_mc = ctx.memory_config() if lever("ef2_atom_l1") else None
                    fused_out = _ao.atom_out_res(res_x, x, res_gate, valid, ctx, self.gate_w, self.out_w, ckc=ck, memory_config=_ao_mc)
                    if fused_out is not None:
                        ttnn.deallocate(ctx)
                        if _attn_in_own:
                            ttnn.deallocate(x)
                        return (fused_out, True)
                ctx = self._merge_heads(ctx)
                if valid is not None:
                    ctx = ttnn.multiply(ctx, valid)
                gate = lin(x, self.gate_w, activation="sigmoid") if _diff_fuse() else ttnn.sigmoid(lin(x, self.gate_w))
                ctx = ttnn.multiply(ctx, gate)
                ttnn.deallocate(gate)
                out = lin(ctx, self.out_w)
                ttnn.deallocate(ctx)
                if _attn_in_own:
                    ttnn.deallocate(x)
                return out
            q, k, v = self._split_heads(qkv, self.n_heads)
        q, k = _rms_norm(q, ck), _rms_norm(k, ck)
        if lever("ef2_atom_rope"):
            q, k = _rope_mm(q, cos, sin), _rope_mm(k, cos, sin)
        else:
            q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        if isinstance(attn_mask, SWAWindow):
            ctx = attn_mask.attend(q, k, v, head_dim**-0.5)
        else:
            ctx = _sdpa_bf16(q, k, v, attn_mask, head_dim**-0.5)
        ttnn.deallocate(q); ttnn.deallocate(k); ttnn.deallocate(v)
        ctx = self._merge_heads(ctx)
        # Zero invalid (padding) atom outputs so they can't blow up / NaN-contaminate
        # valid atoms via masked 0*inf in later blocks (matches reference out*valid).
        if valid is not None:
            ctx = ttnn.multiply(ctx, valid)
        if gate_pre is not None:
            gate = ttnn.sigmoid(gate_pre, memory_config=gate_pre.memory_config())
            ttnn.deallocate(gate_pre)
        else:
            gate = lin(x, self.gate_w, activation="sigmoid") if _diff_fuse() else ttnn.sigmoid(lin(x, self.gate_w))
        ctx = ttnn.multiply(ctx, gate)
        ttnn.deallocate(gate)
        out = lin(ctx, self.out_w)
        ttnn.deallocate(ctx)
        if _attn_in_own:
            ttnn.deallocate(x)
        return out


class SWAAtomBlock(Module):
    """adaLN-Zero (RMSNorm * (1+scale) + shift) + SWA attn + SwiGLU FFN, gated residuals."""

    def __init__(self, n_heads: int, state_dict: Weights, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        self.adaln_w = self.torch_to_tt("adaln_modulation.1.weight")
        self.attn = SWAAttention(n_heads, self.scope("attn"), compute_kernel_config)
        wd = ttnn.bfloat8_b if lever("dit_w8") else _DTYPE
        self.ffn_up = self.torch_to_tt("ffn.w_up.weight", dtype=wd)
        h = self.weights["ffn.w_up.weight"].shape[0] // 2
        self.ffn_up_ab = tuple(self.torch_to_tt("ffn.w_up.weight", lambda w, s=s: w[s].t(), dtype=wd)
                               for s in (slice(0, h), slice(h, None)))
        self.ffn_down = self.torch_to_tt("ffn.w_down.weight", dtype=wd)
        self._mod = None       # cached adaLN modulation chunks (see __call__)
        self._mod_src = None   # identity of the conditioning c_l they were built from
        self._mod_pre1 = False
        self._w12_cache = {}

    def _mmgate_w(self, group: int):
        w = self._w12_cache.get(group)
        if w is None:
            sw = self.weights["ffn.w_up.weight"].float()
            h = sw.shape[0] // 2
            w12 = _mm_gate.interleave(sw[:h].t(), sw[h:].t(), group)
            wd = ttnn.bfloat8_b if lever("dit_w8") else _DTYPE
            w = ttnn.from_torch(w12.contiguous(), dtype=wd, layout=ttnn.TILE_LAYOUT, device=self.device)
            self._w12_cache[group] = w
        return w

    def _compute_mod(self, c_l, want_pre1: bool):
        mod = self._lin(ttnn.silu(c_l), self.adaln_w, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # [B,N,6d], cached
        sa, ca, ga, sf, cf, gf = ttnn.chunk(mod, 6, dim=-1)
        ttnn.deallocate(mod)
        if want_pre1:
            ca1 = ttnn.add(ca, 1.0, memory_config=ttnn.DRAM_MEMORY_CONFIG); ttnn.deallocate(ca)
            cf1 = ttnn.add(cf, 1.0, memory_config=ttnn.DRAM_MEMORY_CONFIG); ttnn.deallocate(cf)
            ca, cf = ca1, cf1
        return sa, ca, ga, sf, cf, gf

    def _modulate(self, x, scale, shift, pre1: bool = False):
        if pre1 and lever("ef2_atom_rms_adaln"):
            mc = (ttnn.L1_MEMORY_CONFIG if (lever("ef2_swa_mmgate") and not is_wormhole()
                                            and _l1_fits(_padded_bytes(x.shape, 2), 4.0, _DIT_L1_RESERVE))
                  else None)
            out = _rms_adaln.rms_adaln(x, scale, shift, pre_sigmoid=True, memory_config=mc)
            if out is not None:
                return out
        ck = self.compute_kernel_config
        sc = scale if pre1 else ttnn.add(scale, 1.0)
        return ttnn.add(ttnn.multiply(_rms_norm(x, ck), sc), shift)

    def __call__(self, x, c_l, cos, sin, attn_mask, valid=None):
        ck = self.compute_kernel_config
        lin = self._lin
        df = _diff_fuse()
        want_pre1 = df or lever("ef2_atom_rms_adaln")
        if _STEP_CACHE and self._mod_src is c_l and self._mod_pre1 == want_pre1:
            sa, ca, ga, sf, cf, gf = self._mod
        else:
            if self._mod is not None:
                for _t in self._mod:
                    ttnn.deallocate(_t)
            sa, ca, ga, sf, cf, gf = self._compute_mod(c_l, want_pre1)
            self._mod = (sa, ca, ga, sf, cf, gf)
            self._mod_src = c_l
            self._mod_pre1 = want_pre1

        if want_pre1 and lever("ef2_atom_adaln_qkv_rope") and not lever("ef2_atom_qkvg"):
            attn_out = self.attn(x, cos, sin, attn_mask, valid, res_x=x, res_gate=ga,
                                 adaln=(ca, sa, lambda _x, _c, _s: self._modulate(_x, _c, _s, pre1=True)))
        else:
            attn_in = self._modulate(x, ca, sa, pre1=want_pre1)
            attn_out = self.attn(attn_in, cos, sin, attn_mask, valid, res_x=x, res_gate=ga)
            ttnn.deallocate(attn_in)
        if isinstance(attn_out, tuple):
            if x is not c_l:
                ttnn.deallocate(x)
            x = attn_out[0]
        else:
            x = ttnn.addcmul(x, ga, attn_out, value=1.0) if df else ttnn.add(x, ttnn.multiply(ga, attn_out))
            ttnn.deallocate(attn_out)

        if want_pre1 and lever("ef2_atom_ffn_fused"):
            from . import atom_ffn as _affn
            _ffn_mc = (x.memory_config() if (lever("ef2_atom_l1") and x.memory_config() == ttnn.L1_MEMORY_CONFIG) else None)
            x_new = _affn.atom_ffn_blk(
                x, cf, sf, gf, self.ffn_up_ab[0], self.ffn_up_ab[1], self.ffn_down, ckc=ck,
                memory_config=_ffn_mc,
            )
            if x_new is not None:
                if x is not c_l:
                    ttnn.deallocate(x)
                return x_new

        ffn_in = self._modulate(x, cf, sf, pre1=want_pre1)
        gated = None
        if lever("ef2_swa_mmgate"):
            gs = ffn_in.device().compute_with_storage_grid_size()
            grid = (int(gs.x), int(gs.y))
            cfg = _mm_gate.config(ffn_in, int(self.ffn_up.shape[-1]), int(ffn_in.padded_shape[-1]) // 32, grid, False)
            if cfg is not None:
                try:
                    gated = _mm_gate.gated(ffn_in, self._mmgate_w(cfg[2] // 2 * 32), cfg, ck, grid, out_dtype=_DTYPE)
                except RuntimeError:
                    gated = None
        if gated is not None:
            ttnn.deallocate(ffn_in)
            ffn_out = lin(gated, self.ffn_down)
            ttnn.deallocate(gated)
        elif df and gate(ATOM_FFN_SPLIT, "ef2_atom_ffn_split"):
            h1 = lin(ffn_in, self.ffn_up_ab[0], activation="silu")
            h2 = lin(ffn_in, self.ffn_up_ab[1])
            ttnn.deallocate(ffn_in)
            ffn_out = lin(ttnn.multiply(h1, h2), self.ffn_down)
            ttnn.deallocate(h1); ttnn.deallocate(h2)
        else:
            if gate(ATOM_FFN_SPLIT, "ef2_atom_ffn_split"):
                h1, h2 = (lin(ffn_in, w) for w in self.ffn_up_ab)
            else:
                h1, h2 = ttnn.chunk(lin(ffn_in, self.ffn_up), 2, dim=-1)
            ttnn.deallocate(ffn_in)
            ffn_out = lin(ttnn.multiply(ttnn.silu(h1), h2), self.ffn_down)
            ttnn.deallocate(h1); ttnn.deallocate(h2)
        x = ttnn.addcmul(x, gf, ffn_out, value=1.0) if df else ttnn.add(x, ttnn.multiply(gf, ffn_out))
        ttnn.deallocate(ffn_out)
        return x


class SWAAtomTransformerModel(Module):
    def __init__(self, n_heads: int, n_blocks: int, state_dict: Weights, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        self.blocks = [
            SWAAtomBlock(n_heads, self.scope(f"blocks.{i}"), compute_kernel_config)
            for i in range(n_blocks)
        ]

    def __call__(self, q_l, c_l, cos, sin, attn_mask, valid=None):
        for block in self.blocks:
            q_l = block(q_l, c_l, cos, sin, attn_mask, valid)
        return q_l


# Atom 3D-RoPE config (DiffusionModule defaults).
ATOM_ROPE = dict(n_spatial_per_axis=2, n_uid_pairs=10, spatial_base_freq=20.0, uid_base_freq=10000.0)


class SWAAtomTransformer(TorchWrapper):
    """Token-free SWA atom transformer (torch in/out).
    forward(q_l[B,N,d], c_l[B,N,d], ref_pos[B,N,3], ref_space_uid[B,N]) -> [B,N,d]."""

    def __init__(self, n_blocks: int = 3, n_heads: int = 4, swa_window_size: int = 128, d_atom: int = 128):
        super().__init__()
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.half_window = swa_window_size // 2
        self.head_dim = d_atom // n_heads

    def _create_module(self, weights: WeightScope) -> SWAAtomTransformerModel:
        return SWAAtomTransformerModel(self.n_heads, self.n_blocks, weights, self.compute_kernel_config)

    def forward(self, q_l, c_l, ref_pos, ref_space_uid):
        n = q_l.shape[1]
        cos, sin = build_3d_rope_tables(ref_pos, ref_space_uid, self.head_dim, **ATOM_ROPE)
        mask = swa_band(n, self.half_window, self._from_torch, self.tt_device, self.n_heads, self.head_dim)
        out = self.module(
            self._from_torch(q_l), self._from_torch(c_l),
            self._from_torch(cos.float()), self._from_torch(sin.float()), mask,
        )
        return self._to_torch(out)


# ===========================================================================
# Atom encoder / decoder wrappers + DiffusionModule
# ===========================================================================

SIGMA_DATA = 16.0


class AtomEncoder(Module):
    """ref atom features (+ noisy coords) -> token-aggregated repr a, atom repr q, c."""

    def __init__(self, n_heads, n_blocks, state_dict: Weights, compute_kernel_config,
                 structure_prediction: bool = True):
        super().__init__(state_dict, compute_kernel_config)
        self.structure_prediction = structure_prediction
        self.atom_linear_w = self.torch_to_tt("atom_linear.weight")
        self.atom_norm_w = self.torch_to_tt("atom_norm.weight")
        self.atom_norm_b = self.torch_to_tt("atom_norm.bias")
        self.coords_w = self.torch_to_tt("coords_linear.weight") if structure_prediction else None
        self.a2t_w = self.torch_to_tt("atom_to_token_linear.weight")
        self.transformer = SWAAtomTransformerModel(n_heads, n_blocks, self.scope("atom_transformer"), compute_kernel_config)
        self._c = None       # cached atom conditioning c (see __call__)
        self._c_src = None   # identity of the atom_feats it was built from

    def _compute_c(self, atom_feats):
        h = self._lin(atom_feats, self.atom_linear_w, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        c = ttnn.layer_norm(h, weight=self.atom_norm_w, bias=self.atom_norm_b, epsilon=1e-5,
                            compute_kernel_config=self.compute_kernel_config)
        ttnn.deallocate(h)
        return c

    def __call__(self, atom_feats, cos, sin, band, scatter_m, r_input=None, valid=None,
                 scatter_starts=None, scatter_kspan=0):
        ck = self.compute_kernel_config
        lin = self._lin
        # c = layer_norm(atom_linear(atom_feats)) depends only on the (step-
        # invariant) reference atom features, so cache it across sampling steps
        # keyed by the atom_feats identity. This also keeps the SAME c object
        # flowing into both atom transformers, which lets each SWAAtomBlock cache
        # its adaLN modulation too. Bit-identical to recomputing.
        if _STEP_CACHE and self._c_src is atom_feats:
            c = self._c
        else:
            if self._c is not None:
                ttnn.deallocate(self._c)
            c = self._compute_c(atom_feats)
            self._c = c
            self._c_src = atom_feats
        q = ttnn.add(c, lin(r_input, self.coords_w)) if self.structure_prediction else c
        q = self.transformer(q, c, cos, sin, band, valid)
        if lever("ef2_atom_a2t_relu"):
            q_to_a = lin(q, self.a2t_w, activation="relu")  # [B,N,d_token]
        else:
            q_to_a = ttnn.relu(lin(q, self.a2t_w))  # [B,N,d_token]
        a = None
        if lever("ef2_atom_sparse_bmm") and scatter_starts is not None and scatter_kspan > 0:
            from . import sparse_bmm as _sbmm
            a = _sbmm.sparse_bmm(scatter_m, q_to_a, scatter_starts, scatter_kspan,
                                 compute_kernel_config=ck, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if a is None:
            a = ttnn.matmul(scatter_m, q_to_a, compute_kernel_config=ck, dtype=_DTYPE, core_grid=CORE_GRID_MAIN)
        ttnn.deallocate(q_to_a)
        return a, q, c


class AtomDecoder(Module):
    """token repr a + atom skip (q,c) -> per-atom coordinate update r_update [B,N,3]."""

    def __init__(self, n_heads, n_blocks, state_dict: Weights, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        self.t2a_w = self.torch_to_tt("token_to_atom_linear.weight")
        self.norm_w = self.torch_to_tt("norm.weight")
        self.norm_b = self.torch_to_tt("norm.bias")
        self.out_w = self.torch_to_tt("output_linear.weight")
        self.transformer = SWAAtomTransformerModel(n_heads, n_blocks, self.scope("atom_transformer"), compute_kernel_config)

    def __call__(self, a, q_skip, c_skip, cos, sin, band, gather_g, valid=None, tok_idx_u32=None):
        ck = self.compute_kernel_config
        lin = self._lin
        a_to_q = lin(a, self.t2a_w)  # [B,L,d_atom]
        B_t, L_t, D_a = int(a_to_q.shape[0]), int(a_to_q.shape[1]), int(a_to_q.shape[2])
        use_gather_emb = bool(lever("ef2_atom_gather_emb") and tok_idx_u32 is not None)
        Na_g = (int(tok_idx_u32.shape[1]) // B_t
                if (gather_g is None and use_gather_emb and B_t > 0)
                else int(gather_g.shape[1]))
        if (use_gather_emb
                and (B_t == 1 or (int(tok_idx_u32.shape[0]) == 1 and int(tok_idx_u32.shape[1]) == B_t * Na_g))):
            w_rm = ttnn.reshape(ttnn.to_layout(a_to_q, ttnn.ROW_MAJOR_LAYOUT), (B_t * L_t, D_a))
            ttnn.deallocate(a_to_q)
            emb = ttnn.embedding(tok_idx_u32, w_rm, layout=ttnn.TILE_LAYOUT)
            ttnn.deallocate(w_rm)
            if B_t > 1:
                emb_b = ttnn.reshape(emb, (B_t, Na_g, D_a))
                ttnn.deallocate(emb)
                emb = emb_b
            a_to_q = ttnn.multiply(emb, valid) if valid is not None else emb
            if valid is not None:
                ttnn.deallocate(emb)
        else:
            if gather_g is None:
                raise RuntimeError("AtomDecoderModel requires gather_g when ef2_atom_gather_emb is ineligible")
            a_to_q = ttnn.matmul(gather_g, a_to_q, compute_kernel_config=ck, dtype=_DTYPE, core_grid=CORE_GRID_MAIN)  # [B,N,d_atom]
        q = ttnn.add(q_skip, a_to_q)
        q = self.transformer(q, c_skip, cos, sin, band, valid)
        q = ttnn.layer_norm(q, weight=self.norm_w, bias=self.norm_b, epsilon=1e-5, compute_kernel_config=ck)
        return lin(q, self.out_w)  # [B,N,3]


class DiffusionModuleModel(Module):
    def __init__(self, state_dict: Weights, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        ck = compute_kernel_config
        ck_dit = (_with_fidelity(ck, "lofi") if (lever("dit_lofi") and lofi_allowed())
                  else (_with_fidelity(ck, "hifi2") if lever("dit_hifi2") else ck))
        ck_atom = _with_fidelity(ck_dit, "lofi") if (lever("ef2_atom_lofi") and lofi_allowed()) else ck_dit
        self.conditioning = DiffusionConditioningModel(self.scope("conditioning"), ck)
        self.atom_encoder = AtomEncoder(4, 3, self.scope("atom_encoder"), ck_atom)
        self.atom_decoder = AtomDecoder(4, 3, self.scope("atom_decoder"), ck_atom)
        self.token_transformer = DiffusionTransformerModel(
            16, 12, self.scope("token_transformer"), ck_dit,
            accurate_softmax=accurate_softmax_site("esmfold2.token_transformer"))
        self.s_step_norm_w = self.torch_to_tt("s_step_norm.weight")
        self.s_step_norm_b = self.torch_to_tt("s_step_norm.bias")
        self.s_to_token_w = self.torch_to_tt("s_to_token.weight")
        self.token_norm_w = self.torch_to_tt("token_norm.weight")
        self.token_norm_b = self.torch_to_tt("token_norm.bias")

    def _denoise(self, s, z, atom_feats, r_input, cos, sin, band, scatter_m, gather_g, valid, key_mask=None,
                 tok_idx_u32=None, scatter_starts=None, scatter_kspan=0):
        with atom_l1_linears():
            return self._denoise_step(s, z, atom_feats, r_input, cos, sin, band, scatter_m, gather_g, valid,
                                      key_mask, tok_idx_u32, scatter_starts, scatter_kspan)

    def _denoise_step(self, s, z, atom_feats, r_input, cos, sin, band, scatter_m, gather_g, valid, key_mask,
                      tok_idx_u32=None, scatter_starts=None, scatter_kspan=0):
        ck = self.compute_kernel_config
        lin = self._lin
        a, q_skip, c_skip = self.atom_encoder(atom_feats, cos, sin, band, scatter_m, r_input=r_input, valid=valid,
                                              scatter_starts=scatter_starts, scatter_kspan=scatter_kspan)
        s_step = ttnn.layer_norm(s, weight=self.s_step_norm_w, bias=self.s_step_norm_b, epsilon=1e-5, compute_kernel_config=ck)
        a = ttnn.add(a, lin(s_step, self.s_to_token_w))
        a = self.token_transformer(a, s, z, key_mask)
        a = ttnn.layer_norm(a, weight=self.token_norm_w, bias=self.token_norm_b, epsilon=1e-5, compute_kernel_config=ck)
        return self.atom_decoder(a, q_skip, c_skip, cos, sin, band, gather_g, valid=valid, tok_idx_u32=tok_idx_u32)

    def __call__(self, s_inputs, z_trunk, relpos, n_raw, atom_feats, r_input,
                 cos, sin, band, scatter_m, gather_g, valid=None):
        s, z = self.conditioning(s_inputs, z_trunk, relpos, n_raw)
        out = self._denoise(s, z, atom_feats, r_input, cos, sin, band, scatter_m, gather_g, valid)
        ttnn.deallocate(z); ttnn.deallocate(s)
        return out

    # --- Cached sampling path: prepare step-invariant device tensors once, then
    # run each diffusion step transferring only the (tiny) noisy coords. Avoids
    # re-transferring z_trunk/relpos (~L²·256) and re-computing the pair
    # conditioning at every one of the ~20 sampling steps. ---
    def prepare(self, s_inputs, z_trunk, relpos, atom_feats, cos, sin, band,
                scatter_m, gather_g, valid=None, key_mask=None, tok_idx_u32=None,
                scatter_starts=None, scatter_kspan=0):
        self._ctx = dict(
            s_inputs=s_inputs, atom_feats=atom_feats, cos=cos, sin=sin, band=band,
            scatter_m=scatter_m, gather_g=gather_g, valid=valid, key_mask=key_mask,
            tok_idx_u32=tok_idx_u32, scatter_starts=scatter_starts, scatter_kspan=scatter_kspan,
            z=self.conditioning.cond_pair(z_trunk, relpos),  # cached pair conditioning
            s_base=self.conditioning.prepare_s_base(s_inputs),
        )
        ttnn.deallocate(z_trunk); ttnn.deallocate(relpos)

    def step(self, n_raw, r_input):
        c = self._ctx
        s = self.conditioning.cond_single(c["s_inputs"], n_raw, s_base=c.get("s_base"))
        out = self._denoise(s, c["z"], c["atom_feats"], r_input, c["cos"], c["sin"],
                            c["band"], c["scatter_m"], c["gather_g"], c["valid"], c["key_mask"],
                            c.get("tok_idx_u32"), c.get("scatter_starts"), c.get("scatter_kspan", 0))
        ttnn.deallocate(s)
        return out

    def release_cache(self):
        for k, v in getattr(self, "_ctx", {}).items():
            if isinstance(v, (ttnn.Tensor, SWAWindow)):
                try:
                    v.deallocate() if isinstance(v, SWAWindow) else ttnn.deallocate(v)
                except Exception:
                    pass
        self._ctx = {}
        # The per-layer step caches are keyed on the identity of tensors freed above, so nothing can
        # hit them again. Freed here rather than when the next fold rebuilds them: left in place, the
        # token DiT's 12 pair biases alone ([1, 16, L, L], 384 MiB at 1024 tokens) sat through the
        # next fold's language model and trunk, and a warm 1024-token ESMFold2-Fast fold on a
        # Wormhole chip ran out of DRAM where the cold one fit.
        owners = ([(m, "_pb", "_pb_src") for m in self.token_transformer.attn]
                  + [(b, "_mod", "_mod_src") for b in
                     self.atom_encoder.transformer.blocks + self.atom_decoder.transformer.blocks]
                  + [(self.atom_encoder, "_c", "_c_src")])
        for owner, cache, src in owners:
            held = getattr(owner, cache)
            for t in held if isinstance(held, tuple) else (held,):
                if t is not None and t.is_allocated():
                    ttnn.deallocate(t)
            setattr(owner, cache, None)
            setattr(owner, src, None)


class DiffusionModule(TorchWrapper):
    """One diffusion denoising step. forward(x_noisy[B,N,3], t_hat, feats...) -> x_denoised[B,N,3]."""

    def __init__(self, sigma_data: float = SIGMA_DATA):
        super().__init__()
        self.sigma_data = sigma_data

    def _create_module(self, weights: WeightScope) -> DiffusionModuleModel:
        self._fw = weights["conditioning.fourier.w"]
        self._fb = weights["conditioning.fourier.b"]
        return DiffusionModuleModel(weights, self.compute_kernel_config)

    def forward(self, x_noisy, t_hat, ref_pos, ref_charge, ref_mask, ref_element,
                ref_atom_name_chars, ref_space_uid, tok_idx, s_inputs, z_trunk, relpos):
        sigma, B, N = self.sigma_data, x_noisy.shape[0], x_noisy.shape[1]
        L = s_inputs.shape[1]
        t = torch.as_tensor(t_hat, dtype=torch.float32).reshape(-1)
        if t.numel() == 1:
            t = t.expand(B)

        # host: noise embedding, normalized coords, atom features, rope/band/scatter/gather
        t_noise = 0.25 * torch.log((t / sigma).clamp(min=1e-20))
        n_raw = torch.cos(2.0 * math.pi * (t_noise[:, None] * self._fw[None, :] + self._fb[None, :])).float()
        denom = torch.sqrt(t * t + sigma * sigma)
        r_noisy = x_noisy / denom[:, None, None]
        r_input = torch.cat([r_noisy, torch.zeros_like(r_noisy)], dim=-1)  # [B,N,6]
        atom_feats = torch.cat([
            ref_pos, ref_charge.unsqueeze(-1), ref_mask.unsqueeze(-1).float(),
            ref_element, ref_atom_name_chars.reshape(B, N, -1),
        ], dim=-1)  # [B,N,389]
        cos, sin = build_3d_rope_tables(ref_pos, ref_space_uid, 32, **ATOM_ROPE)
        ft = self._from_torch
        band = swa_band(ref_mask, 64, ft, self.tt_device)
        valid = ref_mask.reshape(1, N, 1).float()  # [1,N,1] zero out padding atoms
        oh = F.one_hot(tok_idx[0].long(), L).float() * ref_mask[0].float()[:, None]  # [N,L]
        gather_g = oh.unsqueeze(0)  # [1,N,L]
        scatter_m = (oh / oh.sum(0).clamp(min=1)).t().unsqueeze(0)  # [1,L,N]

        r_update = self.module(
            ft(s_inputs), ft(z_trunk), ft(relpos), ft(n_raw), ft(atom_feats.float()),
            ft(r_input.float()), ft(cos.float()), ft(sin.float()), band,
            ft(scatter_m.float()), ft(gather_g.float()), ft(valid),
        )
        r_update = self._to_torch(r_update)

        sigma2, t2 = sigma * sigma, (t * t)
        out = (sigma2 / (sigma2 + t2))[:, None, None] * x_noisy
        out = out + ((sigma * t) / torch.sqrt(sigma2 + t2))[:, None, None] * r_update
        return out


# ===========================================================================
# Inputs embedder + relative-position (pair init)
# ===========================================================================


def relpos_features(residue_index, asym_id, sym_id, entity_id, token_index,
                    r_bins=32, c_bins=2):
    """Host-build the relative-position one-hot features [B,L,L,n_feats]
    (mirrors ResIdxAsymIdSymIdEntityIdEncoding.forward)."""
    same_chain = asym_id.unsqueeze(2) == asym_id.unsqueeze(1)
    same_res = residue_index.unsqueeze(2) == residue_index.unsqueeze(1)
    same_entity = entity_id.unsqueeze(2) == entity_id.unsqueeze(1)

    dij = torch.clip(residue_index.unsqueeze(2) - residue_index.unsqueeze(1) + r_bins, 0, 2 * r_bins)
    dij = torch.where(same_chain, dij, torch.full_like(dij, 2 * r_bins + 1))
    a_res = F.one_hot(dij, 2 * r_bins + 2)

    dtok = torch.clip(token_index.unsqueeze(2) - token_index.unsqueeze(1) + r_bins, 0, 2 * r_bins)
    dtok = torch.where(same_chain & same_res, dtok, torch.full_like(dtok, 2 * r_bins + 1))
    a_tok = F.one_hot(dtok, 2 * r_bins + 2)

    dch = torch.clip(sym_id.unsqueeze(2) - sym_id.unsqueeze(1) + c_bins, 0, 2 * c_bins)
    dch = torch.where(same_chain, torch.full_like(dch, 2 * c_bins + 1), dch)
    a_ch = F.one_hot(dch, 2 * c_bins + 2)

    return torch.cat([a_res.float(), a_tok.float(), same_entity.float().unsqueeze(-1), a_ch.float()], dim=-1)


class PairLookup:
    """A [B,L,L,c] pair tensor held as `rows[codes]`: one int code per pair, one fp32 row per distinct code.

    The vendored forward only stores it, adds it or calls `.float()` / `.detach()` on it; `host()` is the
    dense fp32 tensor and `device(dev)` builds it on the device with one embedding (an L*L index and a
    [U,c] table cross PCIe instead of the 134 MB bf16 pair at 512 tokens)."""

    dtype = torch.float32

    def __init__(self, codes, rows):
        self.codes, self.rows = codes, rows

    @property
    def shape(self):
        return (*self.codes.shape, self.rows.shape[-1])

    def float(self):
        return self

    detach = float

    def host(self):
        return F.embedding(self.codes, self.rows)

    def device(self, dev):
        assert self.codes.shape[0] == 1, self.codes.shape
        from tt_bio.tenstorrent import pair_lookup_device
        return pair_lookup_device(self.codes[0], self.rows, dev)


def relpos_rows(w, residue_index, asym_id, sym_id, entity_id, token_index, r_bins=32, c_bins=2) -> PairLookup:
    """`relpos_features(...) @ w.T` without the one-hots: every feature group is one-hot (entity is one
    0/1 column), so the product is a sum of rows of w.T picked by index, and each distinct index tuple is
    one row of the table. Rows are summed in fp32 in the order relpos_lookup always used."""
    n = 2 * r_bins + 2
    t = w.t().float()  # [n_feats, d_pair]
    same_chain = asym_id.unsqueeze(2) == asym_id.unsqueeze(1)
    same_res = residue_index.unsqueeze(2) == residue_index.unsqueeze(1)
    same_entity = entity_id.unsqueeze(2) == entity_id.unsqueeze(1)
    dij = torch.clip(residue_index.unsqueeze(2) - residue_index.unsqueeze(1) + r_bins, 0, 2 * r_bins)
    dij = torch.where(same_chain, dij, 2 * r_bins + 1)
    dtok = torch.clip(token_index.unsqueeze(2) - token_index.unsqueeze(1) + r_bins, 0, 2 * r_bins)
    dtok = torch.where(same_chain & same_res, dtok, 2 * r_bins + 1)
    dch = torch.clip(sym_id.unsqueeze(2) - sym_id.unsqueeze(1) + c_bins, 0, 2 * c_bins)
    dch = torch.where(same_chain, 2 * c_bins + 1, dch)
    nc = 2 * c_bins + 2
    uniq, codes = torch.unique(((dij.long() * n + dtok) * nc + dch) * 2 + same_entity.long(), return_inverse=True)
    se, rest = uniq % 2, uniq // 2
    ch, rest = rest % nc, rest // nc
    rows = t[:n][rest // n] + t[n:2 * n][rest % n]
    rows += t[2 * n + 1:][ch]
    rows += se.bool().unsqueeze(-1) * t[2 * n]
    return PairLookup(codes, rows)


def relpos_lookup(w, residue_index, asym_id, sym_id, entity_id, token_index, r_bins=32, c_bins=2):
    """Dense fp32 `relpos_features(...) @ w.T` (relpos_rows on the host)."""
    return relpos_rows(w, residue_index, asym_id, sym_id, entity_id, token_index, r_bins, c_bins).host()


# Relative positions by table lookup on the host (relpos_lookup); False = one-hot features through a device linear.
# Unset follows the ef2_relpos_lookup lever.
RELPOS_LOOKUP = env_flag("TT_BIO_ESMFOLD2_RELPOS_LOOKUP", None)


class RelPosEncoding(TorchWrapper):
    """Relative-position pair encoding: host one-hot features -> Linear(n_feats, d_pair)."""

    def __init__(self, r_bins: int = 32, c_bins: int = 2):
        super().__init__()
        self.r_bins, self.c_bins = r_bins, c_bins

    def _create_module(self, weights: WeightScope):
        self._w = weights["embed.weight"]
        return weights  # no ttnn submodule; we just hold the weight

    def rows(self, residue_index, asym_id, sym_id, entity_id, token_index) -> PairLookup:
        return relpos_rows(self._w, residue_index, asym_id, sym_id, entity_id, token_index, self.r_bins, self.c_bins)

    def forward(self, residue_index, asym_id, sym_id, entity_id, token_index):
        if gate(RELPOS_LOOKUP, "ef2_relpos_lookup"):
            return self.rows(residue_index, asym_id, sym_id, entity_id, token_index).host()
        feats = relpos_features(residue_index, asym_id, sym_id, entity_id, token_index, self.r_bins, self.c_bins)
        w = ttnn.from_torch(self._w.t(), layout=ttnn.TILE_LAYOUT, device=self.tt_device, dtype=_DTYPE)
        out = ttnn.linear(self._from_torch(feats.float()), w, compute_kernel_config=self.compute_kernel_config,
                          dtype=_DTYPE, core_grid=CORE_GRID_MAIN)
        return self._to_torch(out)


def _pad_atom_inputs(atom_feats, ref_pos, ref_space_uid, atom_mask, tok_idx):
    """Pad atom-axis inputs to `_bounded_rows(N)` so InputsEmbedder and StructureHead share one shape."""
    N = int(ref_pos.shape[1])
    Na = _bounded_rows(N)
    if Na > N:
        p = Na - N
        pv = _pad_poison()
        atom_feats = F.pad(atom_feats, (0, 0, 0, p), value=pv)
        ref_pos = F.pad(ref_pos, (0, 0, 0, p), value=pv)
        ref_space_uid = F.pad(ref_space_uid, (0, p))
        atom_mask = F.pad(atom_mask, (0, p), value=False)
        tok_idx = F.pad(tok_idx, (0, p), value=0)
    return Na, atom_feats, ref_pos, ref_space_uid, atom_mask, tok_idx


class InputsEmbedder(TorchWrapper):
    """Atom encoder (no coords) -> concat [a, aatype, profile, deletion_mean] = s_inputs [B,L,451]."""

    def __init__(self, n_heads: int = 4, n_blocks: int = 3):
        super().__init__()
        self.n_heads, self.n_blocks = n_heads, n_blocks

    def _create_module(self, weights: WeightScope) -> AtomEncoder:
        return AtomEncoder(self.n_heads, self.n_blocks, weights.child("atom_attention_encoder"),
                           self.compute_kernel_config, structure_prediction=False)

    def forward(self, aatype, profile, deletion_mean, ref_pos, atom_mask, ref_space_uid,
                ref_charge, ref_element, ref_atom_name_chars, atom_to_token):
        B, N, L = ref_pos.shape[0], ref_pos.shape[1], aatype.shape[1]
        atom_feats = torch.cat([
            ref_pos, ref_charge.unsqueeze(-1), atom_mask.unsqueeze(-1).float(),
            ref_element, ref_atom_name_chars.reshape(B, N, -1),
        ], dim=-1)
        Na, atom_feats, ref_pos, ref_space_uid, atom_mask, atom_to_token = _pad_atom_inputs(
            atom_feats, ref_pos, ref_space_uid, atom_mask, atom_to_token)
        cos, sin = build_3d_rope_tables(ref_pos, ref_space_uid, 32, **ATOM_ROPE)
        if B == 1:
            band = swa_band(atom_mask, 64, self._from_torch, self.tt_device)
        else:
            bands = [swa_band(atom_mask[b:b + 1], 64, self._from_torch, self.tt_device) for b in range(B)]
            if all(isinstance(bd, SWAWindow) for bd in bands):
                band = concat_swa_windows(bands)
                for bd in bands:
                    bd.deallocate()
            else:
                for bd in bands:
                    bd.deallocate() if isinstance(bd, SWAWindow) else ttnn.deallocate(bd)
                band = self._from_torch(torch.cat([band_mask(atom_mask[b:b + 1], 64) for b in range(B)], dim=0).float())
        valid = atom_mask.reshape(B, Na, 1).float()
        # The atom-to-token mean runs at the token bucket: the extra tokens own no atom and are cut on the host.
        Lp = L + pad_amount(L, PAD_MULTIPLE)
        ft = self._from_torch
        if env_flag("TT_BIO_ESMFOLD2_IE_SPARSE", False) and lever("ef2_atom_sparse_bmm"):
            from . import sparse_bmm as _sbmm
            sc_dtype = torch.bfloat16 if _DTYPE == ttnn.bfloat16 else torch.float32
            sc_b = torch.zeros((B, Lp, Na), dtype=sc_dtype)
            ti_raw = atom_to_token.long()
            rm_raw = atom_mask.float()
            for _b in range(B):
                nz = rm_raw[_b] != 0
                if bool(nz.any()):
                    ti_v = ti_raw[_b][nz]
                    a_v = torch.arange(Na, dtype=torch.long)[nz]
                    counts = torch.bincount(ti_v, minlength=Lp).clamp(min=1).float()
                    sc_b[_b, ti_v, a_v] = (rm_raw[_b][nz] / counts[ti_v]).to(sc_dtype)
            sp_buf, sc_kspan = _sbmm.window_starts_from_tok_idx(ti_raw, rm_raw, Lp, Na)
            sp_tt = (ttnn.from_torch(sp_buf, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                     device=self.tt_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                     if sp_buf is not None else None)
            sc_tt = ttnn.from_torch(sc_b, device=self.tt_device, layout=ttnn.TILE_LAYOUT, dtype=_DTYPE)
            a, _q, _c = self.module(ft(atom_feats.float()), ft(cos.float()), ft(sin.float()),
                                    band, sc_tt, valid=ft(valid),
                                    scatter_starts=sp_tt, scatter_kspan=sc_kspan)
            ttnn.deallocate(sc_tt)
            if sp_tt is not None:
                ttnn.deallocate(sp_tt)
        else:
            oh = F.one_hot(atom_to_token.long(), Lp).float() * atom_mask.float().unsqueeze(-1)
            scatter_m = (oh / oh.sum(1, keepdim=True).clamp(min=1)).transpose(1, 2)
            a, _q, _c = self.module(ft(atom_feats.float()), ft(cos.float()), ft(sin.float()),
                                    band, ft(scatter_m.float()), valid=ft(valid))
        band.deallocate() if isinstance(band, SWAWindow) else ttnn.deallocate(band)
        a = self._to_torch(a)[:, :L]  # [B,L,384]
        return torch.cat([a, aatype, profile, deletion_mean.unsqueeze(-1)], dim=-1)


# ===========================================================================
# LanguageModelShim (ESMC hidden states -> pair init)
# ===========================================================================


class LanguageModelShimModel(Module):
    def __init__(self, state_dict: Weights, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        self.zl_ln_w = self.torch_to_tt("base_z_linear.0.weight"); self.zl_ln_b = self.torch_to_tt("base_z_linear.0.bias")
        self.zl_w = self.torch_to_tt("base_z_linear.1.weight")
        self.dp_w = self.torch_to_tt("base_z_mlp.0.downproject.weight"); self.dp_b = self.torch_to_tt("base_z_mlp.0.downproject.bias", transform=_ROW)
        self.o0_w = self.torch_to_tt("base_z_mlp.0.output_mlp.0.weight"); self.o0_b = self.torch_to_tt("base_z_mlp.0.output_mlp.0.bias", transform=_ROW)
        self.o0_w_mul = self.o0_w_sub = None
        if env_flag("TT_BIO_ESMFOLD2_LM_PAIR_SPLIT", False):
            self.o0_w_mul = self.torch_to_tt("base_z_mlp.0.output_mlp.0.weight", transform=lambda w: w[:, :w.shape[1] // 2].t().contiguous())
            self.o0_w_sub = self.torch_to_tt("base_z_mlp.0.output_mlp.0.weight", transform=lambda w: w[:, w.shape[1] // 2:].t().contiguous())
        self.o2_w = self.torch_to_tt("base_z_mlp.0.output_mlp.2.weight"); self.o2_b = self.torch_to_tt("base_z_mlp.0.output_mlp.2.bias", transform=_ROW)
        self.fln_w = self.torch_to_tt("base_z_mlp.1.weight"); self.fln_b = self.torch_to_tt("base_z_mlp.1.bias")

    def __call__(self, hidden, combine_w, precombined=False):  # hidden [B, L*K, d_model] (flat_layers); combine_w torch [K]
        ck = self.compute_kernel_config
        lin = self._lin
        ln = lambda t, w, b: ttnn.layer_norm(t, weight=w, bias=b, epsilon=1e-5, compute_kernel_config=ck)
        K = 1 if precombined else combine_w.numel()
        B, L = hidden.shape[0], hidden.shape[1] // K
        if precombined:  # K = 1: the ESMC already summed the weighted layer norms (combine_lm)
            x = lin(lin(hidden, self.zl_w), self.dp_w, self.dp_b)
            return self._pair_init(x, L)
        lz = lin(ln(hidden, self.zl_ln_w, self.zl_ln_b), self.zl_w)  # [B, L*K, 256]
        # Softmax-weighted layer combine on host (non-learned given combine_w).
        lz_t = torch.Tensor(ttnn.to_torch(lz)).float().reshape(B, L, K, 256)
        x_t = (combine_w.view(1, 1, K, 1) * lz_t).sum(2)  # [B,L,256]
        x = lin(ttnn.from_torch(x_t, layout=ttnn.TILE_LAYOUT, device=self.device, dtype=_DTYPE), self.dp_w, self.dp_b)
        return self._pair_init(x, L)

    def _pair_init(self, x, L):
        # The outer-product pair init holds a, b, their product and difference, and the
        # 512-wide concat all at full [B,L,L,*]: ~4.4 GiB at L=1095, which is the
        # allocation esmfold2's 9j4c exclusion dies on (1255833600 B = 1095x1120x512x2,
        # measured on the WH Galaxy). Every op below is row-local over dim=1 (a varies
        # along rows, b is a broadcast of x along rows, and the MLP/LN are per-row), so
        # row tiles reassemble bit-identically and the full-size tensors never exist.
        from tt_bio import tenstorrent
        tile = tenstorrent.pair_row_tile(L)
        if tile:
            parts = [self._pair_init_rows(x, s, min(s + tile, L), L)
                     for s in range(0, L, tile)]
            return ttnn.concat(parts, dim=1)
        return self._pair_init_rows(x, 0, L, L)

    def _pair_init_rows(self, x, s, e, L):
        ck = self.compute_kernel_config
        lin = self._lin
        ln = lambda t, w, b: ttnn.layer_norm(t, weight=w, bias=b, epsilon=1e-5, compute_kernel_config=ck)
        xa = x if (s == 0 and e == L) else x[:, s:e]
        if self.o0_w_mul is not None and self.o0_w_sub is not None:
            # Algebraic split: [a*b, a-b] @ [W_mul; W_sub] = (a*b) @ W_mul + (a @ W_sub)[i] - (b @ W_sub)[j].
            # Eliminates repeat(a), repeat(b), concat(512), and halves the 2D matmul K from 512 to 256.
            prod = ttnn.multiply(ttnn.unsqueeze(xa, 2), ttnn.unsqueeze(x, 1))
            hm = lin(prod, self.o0_w_mul, self.o0_b)
            ttnn.deallocate(prod)
            sa = lin(xa, self.o0_w_sub)
            sb = lin(x, self.o0_w_sub)
            h1 = ttnn.add(hm, ttnn.unsqueeze(sa, 2))
            ttnn.deallocate(hm); ttnn.deallocate(sa)
            h2 = ttnn.subtract(h1, ttnn.unsqueeze(sb, 1))
            ttnn.deallocate(h1); ttnn.deallocate(sb)
            h = ttnn.gelu(h2)
            ttnn.deallocate(h2)
        else:
            a = ttnn.repeat(ttnn.unsqueeze(xa, 2), (1, 1, L, 1))  # [B,R,L,256]
            b = ttnn.repeat(ttnn.unsqueeze(x, 1), (1, e - s, 1, 1))
            feat = ttnn.concat([ttnn.multiply(a, b), ttnn.subtract(a, b)], dim=-1)  # [B,R,L,512]
            ttnn.deallocate(a); ttnn.deallocate(b)
            h = ttnn.gelu(lin(feat, self.o0_w, self.o0_b))
            ttnn.deallocate(feat)
        h2 = lin(h, self.o2_w, self.o2_b)
        ttnn.deallocate(h)
        return ln(h2, self.fln_w, self.fln_b)


def flat_layers(hidden_states):
    """ESMC hidden states [B, L, K, d] -> [B, L*K, d], the layout the shim projects, on the host.

    A host reshape is a view. The device reshape it replaces went through the tile-padded
    [B, L, K, d] (K = 81 pads to 96) and left a buffer the process never got back, held by no
    Python object: 451,215,360 B at 1024 tokens, which a warm 1088-token ESMFold2-Fast fold on a
    Wormhole chip then ran out of DRAM for. The upload is also 16 % smaller without the padding.
    """
    B, L, K, d = hidden_states.shape
    return hidden_states.reshape(B, L * K, d)


class LanguageModelShim(TorchWrapper):
    """ESMC hidden states [B,L,n_layers+1,d_model] -> pair init z [B,L,L,256]."""

    def _create_module(self, weights: WeightScope) -> LanguageModelShimModel:
        self._combine = weights["base_z_combine"]  # [n_layers+1]
        self._ln_bias = weights["base_z_linear.0.bias"].float()
        return LanguageModelShimModel(weights, self.compute_kernel_config)

    def combine_lm(self):
        """What the ESMC needs to combine its layers itself: (softmax weights, LayerNorm weight, bias)."""
        return torch.softmax(self._combine, 0).tolist(), self.module.zl_ln_w, self.module.zl_ln_b

    @staticmethod
    def is_precombined(hidden_states) -> bool:
        """The ESMC hands over one layer only when it combined them itself (combine_lm); the 6B has 81."""
        return hidden_states.shape[2] == 1

    def fill_absent(self, hidden_states):
        """Non-protein tokens reach the shim as zero rows, and the reference's LayerNorm maps a zero row to
        its bias in every layer, so their combined state is that bias (the weights sum to 1)."""
        absent = (hidden_states == 0).all(-1, keepdim=True)
        return torch.where(absent, self._ln_bias.to(hidden_states.dtype), hidden_states)

    def forward(self, hidden_states):
        w = torch.softmax(self._combine, 0)  # [K]
        pre = self.is_precombined(hidden_states)
        if pre:
            hidden_states = self.fill_absent(hidden_states)
        return self._to_torch(self.module(self._from_torch(flat_layers(hidden_states)), w, precombined=pre))


# ===========================================================================
# MSA encoder (optional trunk; conditions pair on an MSA)
# ===========================================================================


def _msa_row_blocks(L: int, M: int):
    """Row blocks over L for the MSA encoder's [B,L,M,c] ops, or None for a single
    pass. Every op split here is row-independent (LayerNorm over the last dim,
    per-position linears, elementwise), so the split is bit-exact; it exists
    because one encoder block's transients are ~8x the [B,L,M,c] tensor itself —
    2 GiB at L=1024, M=8192 — which a 12 GB Wormhole chip cannot hold."""
    from tt_bio import tenstorrent
    chunk = tenstorrent.msa_row_tile(L, M)
    if not chunk:
        return None
    return [(s, min(s + chunk, L)) for s in range(0, L, chunk)]


def _msa_transition_residual(m, ffn):
    """`m + ffn(m)` for the MSA transition, one row block at a time.

    Uses `SwiGLUFFN`'s own dim=1 partition (`pair_row_tile` + `ttnn.chunk`, the
    identical call it makes internally), so each block sees exactly the tensor it
    would have seen anyway and the arithmetic is bit-identical. What changes is
    lifetime: the FFN no longer concatenates a full [B,L,M,c] result that then has
    to sit next to `m` for the residual add. At L=1024, M=8192 that is two 2 GiB
    buffers the chip never has to hold."""
    from tt_bio import tenstorrent
    L = m.shape[1]
    chunk = tenstorrent.pair_row_tile(L) if len(m.shape) == 4 else 0
    if not chunk:
        return ttnn.add(m, ffn(m))
    out = []
    for part in ttnn.chunk(m, -(-L // chunk), dim=1):
        upd = ffn(part)
        out.append(ttnn.add(part, upd))
        ttnn.deallocate(upd)
    # The concat needs the whole result while `m` and every block are live. With a real MSA
    # (2ad6, 1280 tokens x 8192 rows) DRAM refused it: 106.7 MiB/bank against a 74.7 MiB
    # largest block. `m` is the MPWA output and nothing else holds it, so it is consumed.
    return tenstorrent._acc_concat(out, 1, False, consume=m)


#: L -> outer-product row block, once DRAM has refused the single pass at that L. Keyed on L
#: because the refused shape is a function of L alone, and remembered so the 48 trunk blocks x
#: 10 recycles do not each pay a failed 4.5 GiB allocation.
_OPM_ROWS_REFUSED: dict[int, int] = {}


def _opm_fallback_rows(L: int) -> int:
    """Rows per block for a refused outer product, tile-aligned and at most a quarter of L.

    The transient is rows*32 x L*32 and two are live at once across the permute, so the block
    has to shrink with L rather than sit at a constant: a quarter keeps the pair inside the
    504088512 B largest free block measured at L=1536 with room to spare, and `_row_blocked`
    halves again if the chip disagrees.
    """
    return max(32, (max(32, L // 4) // 32) * 32)


#: How the outer product meets Wout. "tile" (the original): the [L*32, L*32] product, then two tile
#: reshapes that turn each 32x32 tile into a row of 1024; at 512 aa those reshapes are 95 of the op's
#: ~114 ms (census c3, p150a), and with a 1024-row MSA 8.0 s of a 49 s fold on Wormhole (wpo). "pk": the
#: same product, the move done by `permute_back_pk.tile_rows` (bit-exact, a copy). "kq": contract a with
#: Wout's q-blocks first (K = 32 x MSA depth), so no tile ever changes shape. "rm": the original with its
#: reshapes done row-major. A/B in perf/spd_gap_esmf/opm_bench.py. Unset: "pk". It replaced the ef2_opm_kq
#: lever (kq for MSAs up to 64 rows): Wormhole, 512 aa, 35 rows, 24.8 ms a call against kq's 63.7 and tile's 231.8,
#: and exact where kq moves the result (opk/mic).
_OPM_PATH = os.environ.get("TT_BIO_ESMFOLD2_OPM") or None
_OPM_KQ_MAX_DEPTH = 64


class OuterProductMean(Module):
    """MSA -> pair update via outer-product mean (d_hidden=32, tile-aligned -> full ttnn)."""

    def __init__(self, state_dict: Weights, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        self.norm_w = self.torch_to_tt("norm.weight"); self.norm_b = self.torch_to_tt("norm.bias")
        self.W = self.torch_to_tt("W.weight")
        self.Wout = self.torch_to_tt("Wout.weight"); self.Wout_b = self.torch_to_tt("Wout.bias", transform=_ROW)
        self._wq = None

    def _wout_q(self):
        """Wout as 32 [32p, 256] blocks, one per q: Wout's input index is p*32 + q."""
        if self._wq is None:
            w = self.weights["Wout.weight"].t().reshape(32, 32, -1)  # [p, q, c]
            self._wq = [ttnn.from_torch(w[:, q].contiguous(), layout=ttnn.TILE_LAYOUT, device=self.device,
                                        dtype=_DTYPE) for q in range(32)]
        return self._wq

    def _wout(self, outer):  # [B,Bl,L,1024] -> [B,Bl,L,256]
        if gate(OPM_PROJ, "ef2_opm_proj"):
            from tt_bio import tenstorrent
            return tenstorrent._pair_proj_linear(outer, self.Wout, self.compute_kernel_config, _DTYPE, bias=self.Wout_b)
        return self._lin(outer, self.Wout, self.Wout_b)

    def _rows_kq(self, a_blk, b, recip_blk, L, M):  # a_blk [B,Bl,M,32], b [B,L,M,32] -> [B,Bl,L,256]
        """out[i,j,c] = sum over (q,m) of b[j,m,q] * U[i,(q,m),c], U[i,m,q,c] = sum_p a[i,m,p] Wout[p*32+q,c].

        Same sum as `_rows`, reassociated: the 32x32 outer block is never formed, so nothing is
        reshaped across tiles. The MSA axis is zero-padded to a tile so it can be the inner run of K."""
        ck = self.compute_kernel_config
        B, Bl = int(a_blk.shape[0]), int(a_blk.shape[1])
        Mp = -(-M // 32) * 32
        if Mp != M:
            a_blk = ttnn.pad(a_blk, [(0, 0), (0, 0), (0, Mp - M), (0, 0)], 0.0)
            b = ttnn.pad(b, [(0, 0), (0, 0), (0, Mp - M), (0, 0)], 0.0)
        u = ttnn.concat([ttnn.matmul(a_blk, w, compute_kernel_config=ck, dtype=_DTYPE) for w in self._wout_q()],
                        dim=2)  # [B,Bl,32*Mp,256], row q*Mp + m
        ut = ttnn.transpose(u, -2, -1)  # [B,Bl,256,32*Mp]
        ttnn.deallocate(u)
        bt = ttnn.reshape(ttnn.permute(b, (0, 3, 2, 1)), (1, 1, 32 * Mp, L))  # [(q,m), j]  (B == 1)
        o = ttnn.matmul(ut, bt, compute_kernel_config=ck, dtype=_DTYPE, core_grid=CORE_GRID_MAIN)  # [B,Bl,256,L]
        ttnn.deallocate(ut)
        out = ttnn.add(ttnn.transpose(o, -2, -1), self.Wout_b)
        ttnn.deallocate(o)
        return ttnn.multiply(out, recip_blk)

    def _rows_rm(self, a_blk, b2, recip_blk, L, M):
        """`_rows` with its two cross-tile reshapes done row-major (views) around one untilize/tilize."""
        ck = self.compute_kernel_config
        B, Bl = a_blk.shape[0], a_blk.shape[1]
        a2 = ttnn.reshape(ttnn.permute(a_blk, (0, 1, 3, 2)), (B, Bl * 32, M))
        prod = ttnn.matmul(a2, b2, compute_kernel_config=ck, dtype=_DTYPE, core_grid=CORE_GRID_MAIN)
        r = ttnn.to_layout(prod, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(prod)
        r = ttnn.permute(ttnn.reshape(r, (B, Bl, 32, L, 32)), (0, 1, 3, 2, 4))
        outer = ttnn.to_layout(ttnn.reshape(r, (B, Bl, L, 1024)), ttnn.TILE_LAYOUT)
        ttnn.deallocate(r)
        out = self._wout(outer)
        return ttnn.multiply(out, recip_blk)

    def _rows(self, a_blk, b2, recip_blk, L, M):  # a_blk [B,Bl,M,32] -> [B,Bl,L,256]
        ck = self.compute_kernel_config
        B, Bl = a_blk.shape[0], a_blk.shape[1]
        a2 = ttnn.reshape(ttnn.permute(a_blk, (0, 1, 3, 2)), (B, Bl * 32, M))   # [B,Bl*32,M]
        prod = ttnn.matmul(a2, b2, compute_kernel_config=ck, dtype=_DTYPE, core_grid=CORE_GRID_MAIN)  # [B,Bl*32,L*32]
        prod = ttnn.permute(ttnn.reshape(prod, (B, Bl, 32, L, 32)), (0, 1, 3, 2, 4))  # [B,Bl,L,32,32]
        outer = ttnn.reshape(prod, (B, Bl, L, 1024))
        out = self._wout(outer)  # [B,Bl,L,256]
        return ttnn.multiply(out, recip_blk)

    def _rows_pk(self, a_blk, b2, recip_blk, L, M):
        """`_rows` with the tile -> row move on `permute_back_pk.tile_rows`; `_rows` where that kernel does not serve.

        `b2` may carry zero columns past L*32 (the caller pads L up to a tile so tile_rows serves it);
        the output is sliced back to L."""
        from . import permute_back_pk as PK
        from .tenstorrent import COMPUTE_GRID_MAIN
        ck = self.compute_kernel_config
        B, Bl = int(a_blk.shape[0]), int(a_blk.shape[1])
        Lw = int(b2.shape[-1]) // 32
        a2 = ttnn.reshape(ttnn.permute(a_blk, (0, 1, 3, 2)), (B, Bl * 32, M))
        prod = ttnn.matmul(a2, b2, compute_kernel_config=ck, dtype=_DTYPE, core_grid=CORE_GRID_MAIN)  # [B,Bl*32,Lw*32]
        outer = ttnn.allocate_tensor_on_device(ttnn.Shape([B, Bl, Lw, 1024]), _DTYPE, ttnn.TILE_LAYOUT,
                                               prod.device(), prod.memory_config())
        if not PK.tile_rows_ok(prod, outer):
            ttnn.deallocate(outer)
            ttnn.deallocate(prod)
            if Lw == L:
                return self._rows(a_blk, b2, recip_blk, L, M)
            b2l = ttnn.slice(b2, [0, 0, 0], [int(b2.shape[0]), int(b2.shape[1]), L * 32])
            out = self._rows(a_blk, b2l, recip_blk, L, M)
            ttnn.deallocate(b2l)
            return out
        PK.tile_rows(prod, outer, tuple(COMPUTE_GRID_MAIN))
        ttnn.deallocate(prod)
        out = self._wout(outer)  # [B,Bl,Lw,256]
        ttnn.deallocate(outer)
        if Lw != L:
            real = ttnn.slice(out, [0, 0, 0, 0], [B, Bl, L, int(out.shape[-1])])
            ttnn.deallocate(out)
            out = real
        return ttnn.multiply(out, recip_blk)

    def _project(self, mm, mf=None):  # [B,rows,M,128] -> a, b each [B,rows,M,32]
        ck = self.compute_kernel_config
        x = self._lin(ttnn.layer_norm(mm, weight=self.norm_w, bias=self.norm_b, epsilon=1e-5, compute_kernel_config=ck), self.W)
        if mf is not None:  # masked MSA entries contribute nothing to the outer product
            x = ttnn.multiply(x, mf)
        return ttnn.chunk(x, 2, dim=-1)

    def __call__(self, m, pair, recip_nvalid, mf=None):  # m [B,L,M,128]; recip_nvalid [B,L,L,1]; mf [B,L,M,1] or None
        """`pair += outer_product_mean(m)`, in place."""
        ck = self.compute_kernel_config
        B, L, M = m.shape[0], m.shape[1], m.shape[2]
        # The LayerNorm transient is a full [B,L,M,128] (2 GiB at L=1024, M=8192);
        # rows are independent, so build a/b in row blocks.
        blocks = _msa_row_blocks(L, M)
        if blocks:
            parts = [self._project(m[:, s:e], None if mf is None else mf[:, s:e]) for s, e in blocks]
            a = ttnn.concat([p[0] for p in parts], dim=1)
            b = ttnn.concat([p[1] for p in parts], dim=1)
        else:
            a, b = self._project(m, mf)  # [B,L,M,32]
        # kq costs 16384 L^2 Mp flops against tile's 2048 L^2 M + 524288 L^2 and holds a [L, 32 Mp, 256] transient,
        # so it is for shallow MSAs only (the page fixture has 35 rows); deep ones take pk.
        path = _OPM_PATH or "pk"
        if path == "kq" and M <= _OPM_KQ_MAX_DEPTH:
            b2, rows = b, self._rows_kq  # kq contracts the [B,L,M,32] b itself
        else:
            b2 = ttnn.reshape(ttnn.permute(b, (0, 2, 1, 3)), (B, M, L * 32))   # [B,M,L*32]
            rows = {"rm": self._rows_rm, "tile": self._rows}.get(path, self._rows_pk)  # a deep MSA under kq too
            if rows == self._rows_pk and L % 32:
                # tile_rows serves only a tile-aligned L. Any other length fell back to `_rows`, whose
                # 5-D permute of the [B, L*32, L*32] product costs ~22 s to set up the first time a
                # process sees that L (a fresh 585-aa fold: prep 25 s, 41 s in all; 576 aa: 3 s and
                # 17.5 s), so every worker paid it again for every new protein length. Zero columns
                # out to the next tile: column j of the product reads only b[:, :, j], so the real
                # columns are what they were, and _rows_pk slices the padding off its output.
                pad = (-L % 32) * 32
                b2p = ttnn.pad(b2, [(0, 0), (0, 0), (0, pad)], 0.0)
                ttnn.deallocate(b2)
                b2 = b2p
        # The a2@b2 product is [B,L*32,L*32] (~2 GiB at L=1024), which OOMs the
        # 12 GB/chip Wormhole DRAM. Output row i depends only on a[i] and b, so
        # tiling over the i (row) dim is bit-exact. Pair op -> area-bounded tile
        # (transient ~ rows*L). This is the tensor that ends a 1536 fold when it is not
        # blocked: 2048*L^2 bytes, 4.50 GiB at L=1536.
        from tt_bio import tenstorrent
        chunk = tenstorrent.pair_row_tile(L)
        done = [0]  # rows already in `pair`: a block re-run after a refusal resumes here and adds no row twice
        blocked = lambda n: self._row_blocked(pair, a, b2, recip_nvalid, L, M, n, rows, done)
        if chunk:
            return blocked(chunk)
        # `pair_row_tile` returns 0 on a big grid, so Blackhole runs this op in a single
        # pass -- which was right at every size it was measured at and is not at 1536.
        # `_rows` builds a [B, Bl*32, L*32] product, quadratic in L with a 32x blow-up on
        # BOTH axes: at L=1536 that is 49152 x 49152 in bf16, 4831838208 B, and the permute
        # on the next line needs a second one live at the same time. Measured on qb1
        # card 0: DRAM refused exactly that, 603979776 B per bank against a 4278190016 B
        # bank, with 698519488 B free and a 504088512 B largest block -- room enough, no
        # single block big enough.
        # Row-blocking is bit-exact here by this op's own argument, stated in the comment
        # above: output row i depends only on a[i] and b, so tiling the i axis partitions
        # independent rows and reassociates nothing. That is a stronger correctness story
        # than the pair-FFN row block, which can move a bf16 bit through the matmul program
        # ttnn derives -- nothing here changes a reduction.
        # After the refusal, never before it, so every size that fits keeps its single pass.
        # The try/refuse/halve/remember loop itself is `tenstorrent.row_block_after_refusal`,
        # shared with the pair transition rather than written out again here.
        def single():
            u = rows(a, b2, recip_nvalid, L, M)
            ttnn.add_(pair, u)
            ttnn.deallocate(u)

        tenstorrent.row_block_after_refusal(_OPM_ROWS_REFUSED, L, single, blocked, rows=_opm_fallback_rows(L), tag="opm")

    def _row_blocked(self, pair, a, b2, recip_nvalid, L, M, chunk, rows, done):
        """`pair += rows(...)` (one of the `_rows*` paths) over `chunk`-row blocks. A further refusal is the caller's to shrink.

        Each block is added into its rows of `pair` and freed (`tt_bio/pair_add.py`, the bytes `add_` writes).
        Joining the blocks first needs every block and the whole update live beside `pair`: at 1664 tokens
        with a 16,384-row MSA Wormhole refused that join, 1.42 GB with 11.8 of 12.5 GB allocated."""
        from tt_bio import ops, pair_add
        inplace = not ops.taping() and pair_add.ok(pair, pair)
        outs = []
        for s in range(done[0], L, chunk):
            e = min(s + chunk, L)
            u = rows(a[:, s:e, :, :], b2, recip_nvalid[:, s:e, :, :], L, M)
            if inplace:
                pair_add.add_rows(pair, u, s)
                ttnn.deallocate(u)
                done[0] = e
            else:
                outs.append(u)
        if outs:
            u = ttnn.concat(outs, dim=1)
            ttnn.add_(pair, u)
            ttnn.deallocate(u)


class MSAPairWeightedAveraging(Module):
    """Pair-biased MSA row update on tt-bio's shared `PairWeightedAveraging` (AF3 Algorithm 10).

    The shared module holds the MSA depth-major, [1, M, L, c]; ESMFold2 holds it token-major,
    [1, L, M, c], so the update is one permute in and one out. The old path ran the head contraction
    on the host in fp32 because head_width 16 is sub-tile; the shared module's unpadded head path
    does it on the chip. With a 1024-row MSA at 512 tokens that host einsum was 1.3 s a call, 33
    calls a fold (11 loops x 3 blocks).
    """

    def __init__(self, n_heads, head_width, state_dict: Weights, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        from tt_bio import tenstorrent
        sd = self.weights.as_dict()
        names = {"norm_m": "norm_single", "norm_z": "compute_bias.0", "proj_z": "compute_bias.1",
                 "proj_m": "Wv", "proj_g": "Wgate", "proj_o": "Wout"}
        self.pwa = tenstorrent.PairWeightedAveraging(head_width, n_heads, WeightScope(
            {f"{k}.{t}": sd[f"{v}.{t}"] for k, v in names.items() for t in ("weight", "bias")
             if f"{v}.{t}" in sd}), compute_kernel_config)

    def __call__(self, m, pair, attn_mask=None):
        """Returns `m + update`."""
        mt = ttnn.permute(m, (0, 2, 1, 3))
        o = self.pwa(mt, pair, attn_mask=attn_mask)
        ttnn.deallocate(mt)
        u = ttnn.permute(o, (0, 2, 1, 3))
        ttnn.deallocate(o)
        out = ttnn.add(m, u)
        ttnn.deallocate(u)
        return out


class MSAEncoderBlock(Module):
    def __init__(self, n_heads_msa, msa_head_width, is_final, state_dict: Weights, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        self.is_final = is_final
        self.opm = OuterProductMean(self.scope("outer_product_mean"), compute_kernel_config)
        # Both builds of each transition, at construction: a lazy build would take its weights out of turn
        # under the shared tile cache, which keys every weight on its construction order. ~0.3 MB a block.
        names = ("pair_transition",) if is_final else ("msa_transition", "pair_transition")
        self._ffns = {(n, f): SwiGLUFFN(_remap_transition_named(self.weights.as_dict(), n), compute_kernel_config,
                                        fuse_swiglu=f) for n in names for f in (False, True)}
        if not is_final:
            self.mpwa = MSAPairWeightedAveraging(n_heads_msa, msa_head_width, self.scope("msa_pair_weighted_averaging"), compute_kernel_config)
        self.tri_out = TriangleMultiplication(False, _remap_trimul(self.weights.as_dict(), "tri_mul_out._engine"), compute_kernel_config)
        self.tri_in = TriangleMultiplication(True, _remap_trimul(self.weights.as_dict(), "tri_mul_in._engine"), compute_kernel_config)

    def _residual(self, name, x):
        """`x + transition(x)`. Under ef2_msa_ffn, the trunk's `SwiGLUFFN.residual` wherever its row block serves
        the shape; elsewhere (and with the lever off) the original path, which a DRAM-bound shape needs: it
        updates the pair in place, and `_msa_transition_residual` frees the MSA as it goes."""
        if gate(MSA_FFN_FUSED, "ef2_msa_ffn"):
            ffn = self._ffns[name, True]
            if ffn._split_plan(x)[1]:
                # ws_lofi was graded on the trunk's pair transition only. On these two it cost a 512 aa deep-MSA
                # fold 0.18 pLDDT under --fast (0.912 -> 0.732, qb2 fab), so the encoder keeps the kernel's own fidelity.
                import tt_bio.tenstorrent as _T
                with _T.levers(_T._LEVERS - {"ws_lofi"}):
                    out = ffn.residual(x)
                if out is not x:
                    ttnn.deallocate(x)
                return out
        ffn = self._ffns[name, False]
        if name == "msa_transition":
            return _msa_transition_residual(x, ffn)
        ffn.add_into(x)
        return x

    def __call__(self, m, pair, recip_nvalid, mf=None, pair_mask=None, attn_mask=None):
        # `pair` is the encoder's own tensor (block 0 gets MSAEncoder.forward's upload), so every
        # residual adds in place. A fresh sum is a third pair tensor beside the MSA: 3abq at 1536
        # with its MSA was refused the pair-transition sum, 1193803776 B against a 64.7 MiB/bank
        # largest block.
        self.opm(m, pair, recip_nvalid, mf)
        if not self.is_final:
            m = self.mpwa(m, pair, attn_mask=attn_mask)  # residual included
            m = self._residual("msa_transition", m)
        # The trunk's form: a row-blocked update goes into the pair's rows, never a second pair beside it
        # (1664 tokens with a 16,384-row MSA was refused that update on Wormhole, 118 MiB a bank with 177 free).
        pair = self.tri_out(pair, pair_mask, add_to_input=True)
        pair = self.tri_in(pair, pair_mask, add_to_input=True)
        return m, self._residual("pair_transition", pair)


def _remap_transition_named(sd: dict, prefix: str) -> WeightScope:
    return WeightScope({
        "0.weight": sd[f"{prefix}.norm.weight"], "0.bias": sd[f"{prefix}.norm.bias"],
        "1.weight": sd[f"{prefix}.ffn.w12.weight"], "3.weight": sd[f"{prefix}.ffn.w3.weight"],
    })


class MSAEncoderModel(Module):
    def __init__(self, n_layers, n_heads_msa, msa_head_width, state_dict: Weights, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        self.embed_w = self.torch_to_tt("embed.weight")
        self.project_w = self.torch_to_tt("project_inputs.weight")
        self.blocks = [
            MSAEncoderBlock(n_heads_msa, msa_head_width, i == n_layers - 1, self.scope(f"blocks.{i}"), compute_kernel_config)
            for i in range(n_layers)
        ]

    def __call__(self, x_pair, x_inputs, m_feat, recip_nvalid, mf=None, pair_mask=None, attn_mask=None):
        ck = self.compute_kernel_config
        lin = self._lin
        m = ttnn.add(lin(m_feat, self.embed_w), ttnn.unsqueeze(lin(x_inputs, self.project_w), 2))
        # The features are an MSA-sized upload used only here; the blocks hold `m` beside it.
        ttnn.deallocate(m_feat)
        pair = x_pair
        for block in self.blocks:
            m, pair = block(m, pair, recip_nvalid, mf, pair_mask=pair_mask, attn_mask=attn_mask)
        return pair


class MSAEncoder(TorchWrapper):
    """MSA encoder: refine pair using an MSA. forward(x_pair, x_inputs, msa_oh, has_deletion, deletion_value, msa_mask)."""

    def __init__(self, n_layers: int = 4, n_heads_msa: int = 8, msa_head_width: int = 16):
        super().__init__()
        self.n_layers, self.n_heads_msa, self.msa_head_width = n_layers, n_heads_msa, msa_head_width

    def _create_module(self, weights: WeightScope) -> MSAEncoderModel:
        return MSAEncoderModel(self.n_layers, self.n_heads_msa, self.msa_head_width, weights, self.compute_kernel_config)

    def forward(self, x_pair, x_inputs, msa_oh, has_deletion, deletion_value, msa_mask, to_host=True, pad_to=None):
        """`to_host=False` returns the device pair, for a caller that keeps the injection on the chip."""
        L = int(x_inputs.shape[1])
        Lp = int(x_pair.shape[1]) if isinstance(x_pair, ttnn.Tensor) else (int(pad_to) if pad_to is not None else L)
        pad = Lp - L
        m_feat = torch.cat([msa_oh, has_deletion.unsqueeze(-1), deletion_value.unsqueeze(-1)], dim=-1)  # [B,L,M,35]
        mask_f = msa_mask.float()
        all_valid = bool(mask_f.all())
        if pad > 0:
            x_inputs = F.pad(x_inputs, (0, 0, 0, pad))
            m_feat = F.pad(m_feat, (0, 0, 0, 0, 0, pad))
            mask_f = F.pad(mask_f, (0, 0, 0, pad))
            if not isinstance(x_pair, ttnn.Tensor) and x_pair.shape[1] == L:
                x_pair = F.pad(x_pair, (0, 0, 0, pad, 0, pad))
        n_valid = (mask_f @ mask_f.transpose(-1, -2)).clamp(min=1.0).unsqueeze(-1)  # [B,Lp,Lp,1]
        ft = self._from_torch
        # An all-ones mask (no column masking) multiplies by one: skip it.
        mf = None if all_valid else ft(mask_f.unsqueeze(-1))
        pair_mask = attn_mask = None
        if pad > 0:
            pm = torch.zeros(1, Lp, Lp)
            pm[:, :L, :L] = 1.0
            pair_mask = ft(pm)
            am = torch.zeros(1, 1, 1, Lp)
            am[:, :, :, L:] = -1e9
            attn_mask = ft(am)
        # A device x_pair (ESMFold2's z_init built on the device) is copied: the blocks update the pair in place.
        xp = ttnn.clone(x_pair) if isinstance(x_pair, ttnn.Tensor) else ft(x_pair)
        out = self.module(xp, ft(x_inputs), ft(m_feat.float()), ft((1.0 / n_valid).float()), mf,
                          pair_mask=pair_mask, attn_mask=attn_mask)
        if pair_mask is not None:
            ttnn.deallocate(pair_mask)
        if attn_mask is not None:
            ttnn.deallocate(attn_mask)
        if to_host:
            res = self._to_torch(out)
            return res[:, :L, :L] if pad > 0 else res
        return out


# ===========================================================================
# Diffusion sampler (host orchestration over the ttnn DiffusionModule)
# ===========================================================================


def karras_schedule(steps, sigma_data=16.0, s_min=0.0004, s_max=160.0, p=7.0):
    """Karras power-law noise schedule (mirrors DiffusionStructureHead)."""
    inv_p = 1.0 / p
    k = torch.arange(steps, dtype=torch.float32)
    base = s_max ** inv_p + (k / (steps - 1)) * (s_min ** inv_p - s_max ** inv_p)
    return F.pad(sigma_data * base.pow(p), (0, 1), value=0.0)


def _random_rotations(n, gen):
    q = torch.randn((n, 4), generator=gen)
    scale = torch.sqrt((q * q).sum(1))
    signs = torch.where(q[:, 0] < 0, -scale, scale)
    q = q / signs[:, None]
    r, i, j, k = torch.unbind(q, -1)
    two_s = 2.0 / (q * q).sum(-1)
    return torch.stack((
        1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r),
        two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r),
        two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j),
    ), -1).reshape(n, 3, 3)


def _center_random_augmentation(x, atom_mask, gen, second=None):
    mask = atom_mask.unsqueeze(-1)
    mean = (x * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1)
    x = x - mean
    if second is not None:
        second = second - mean
    r = _random_rotations(x.shape[0], gen).to(x.dtype)
    x = torch.einsum("bmd,bds->bms", x, r)
    if second is not None:
        second = torch.einsum("bmd,bds->bms", second, r)
    t = torch.randn(x[:, 0:1, :].shape, generator=gen)
    return x + t, (None if second is None else second + t)


def _weighted_rigid_align(x, x_gt, w, mask):
    w = (mask * w).unsqueeze(-1)
    denom = w.sum(-2, keepdim=True).clamp(min=1e-8)
    mu, mu_gt = (x * w).sum(-2, keepdim=True) / denom, (x_gt * w).sum(-2, keepdim=True) / denom
    H = torch.einsum("bni,bnj->bij", w * (x_gt - mu_gt), (x - mu))
    U, _, Vh = torch.linalg.svd(H.float())
    det = torch.linalg.det(U @ Vh)
    R = (U @ torch.diag_embed(torch.stack([torch.ones_like(det), torch.ones_like(det), det], -1)) @ Vh).to(H.dtype)
    return torch.einsum("bni,bij->bnj", x - mu, R.transpose(-1, -2)) + mu_gt


def sample_structure(denoise_fn, n_atoms, ref_mask, *, steps=14, sigma_data=16.0,
                     s_min=0.0004, s_max=160.0, p=7.0, gamma_0=0.8, gamma_min=1.0,
                     noise_scale=1.003, step_scale=1.5, max_inference_sigma=256.0, seed=0,
                     seeds=None):
    """Run reverse diffusion (Algorithm 18). denoise_fn(x_noisy[B,N,3], t_hat[B]) -> x_denoised."""
    # By default the sampler draws from a private generator seeded with `seed`
    # so a fold is reproducible independent of global RNG state. The torch
    # reference's DiffusionStructureHead.sample instead draws from the GLOBAL
    # RNG (controlled by torch.manual_seed). When TT_BIO_ESMFOLD2_DIFFUSION_SHARED_RNG
    # is set, match that convention (gen=None -> torch.randn uses the global
    # generator): the device sampler then shares draws with the reference for
    # same-seed parity, and the public `seed` param actually controls the
    # sampler (the private-generator path ignores it, because the forward never
    # threads the seed kwarg -- the mp-spawn-worker-unseeded-rng-pattern).
    gen = None if env_flag("TT_BIO_ESMFOLD2_DIFFUSION_SHARED_RNG", False) else torch.Generator().manual_seed(seed)
    # Shared-draws hook for the integration-parity gate (see tt_bio/boltz2.py
    # AtomDiffusion.sample). The private generator above makes a fold reproducible
    # regardless of global RNG state, but for the envelope test the device and CPU
    # references must draw byte-identical noise. TT_BIO_SHARED_DRAW_SEED forces the
    # GLOBAL RNG (gen=None) into an identical state immediately before the first
    # draw on both paths, so every torch.randn(..., generator=gen) below shares
    # draws. Unset in production, so normal folds keep the private-generator path.
    _sds = os.environ.get("TT_BIO_SHARED_DRAW_SEED")
    if _sds:
        gen = None
        torch.manual_seed(int(_sds))
    schedule = karras_schedule(steps, sigma_data, s_min, s_max, p)
    if max_inference_sigma is not None:
        schedule = schedule[schedule <= float(max_inference_sigma)]
        schedule = F.pad(schedule, (1, 0), value=float(max_inference_sigma))
    lam, eta = noise_scale, step_scale
    B = ref_mask.shape[0]
    gens = None
    if seeds is not None:
        if len(seeds) != B:
            raise ValueError(f"seeds length {len(seeds)} != batch size {B}")
        gens = [torch.Generator().manual_seed(int(s)) for s in seeds]
    def _randn_b(shape):
        if gens is not None:
            return torch.cat([torch.randn((1, *shape[1:]), generator=g) for g in gens], dim=0)
        return torch.randn(shape, generator=gen)
    def _rot_b(n):
        if gens is not None:
            return torch.cat([_random_rotations(1, g) for g in gens], dim=0)
        return _random_rotations(n, gen)
    x = schedule[0] * _randn_b((B, n_atoms, 3))
    if _DUMP is not None:
        _DUMP(-1, x, None)
    atom_mask = ref_mask.float()
    gammas = torch.where(schedule > gamma_min, torch.full_like(schedule, gamma_0), torch.zeros_like(schedule))
    x_prev = None
    n_steps = len(schedule) - 1
    if lever("ef2_fast_edm"):
        import numpy as np
        mask_u = atom_mask.unsqueeze(-1)
        m_inv = 1.0 / mask_u.sum(1, keepdim=True).clamp(min=1.0)
        w_u = (atom_mask * atom_mask).unsqueeze(-1)
        w_inv = 1.0 / w_u.sum(1, keepdim=True).clamp(min=1e-8)
        sched_l = schedule.tolist()
        gammas_l = gammas.tolist()
        x_shape = x.shape
        overlap = bool(getattr(denoise_fn, "_supports_overlap", False))
        _next = [None]
        def _draw_step_rng():
            return (_rot_b(B), _randn_b((B, 1, 3)), _randn_b(x_shape))
        with serial_host():
            if overlap and n_steps > 0:
                _next[0] = _draw_step_rng()
            for i in range(n_steps):
                report_progress("diffusion", i, n_steps)
                s_tm_v, s_t_v, g_v = sched_l[i], sched_l[i + 1], gammas_l[i + 1]
                t_hat = s_tm_v * (1.0 + g_v)
                eps = lam * math.sqrt(max(t_hat * t_hat - s_tm_v * s_tm_v, 0.0))
                if overlap:
                    r_raw, t_tr, noise = _next[0]
                    _next[0] = None
                    if i + 1 < n_steps:
                        denoise_fn._after_submit = lambda: _next.__setitem__(0, _draw_step_rng())
                    else:
                        denoise_fn._after_submit = None
                else:
                    r_raw, t_tr, noise = _draw_step_rng()
                mean = (x * mask_u).sum(1, keepdim=True) * m_inv
                x = torch.bmm(x - mean, r_raw.to(x.dtype)) + t_tr
                x_noisy = x + eps * noise
                if overlap:
                    x_den = denoise_fn(x_noisy, t_hat)
                    if _next[0] is None and i + 1 < n_steps:
                        _next[0] = _draw_step_rng()
                else:
                    x_den = denoise_fn(x_noisy, torch.full((B,), t_hat))
                xn_f = x_noisy.float()
                xd_f = x_den.float()
                mu = (xn_f * w_u).sum(1, keepdim=True) * w_inv
                mu_gt = (xd_f * w_u).sum(1, keepdim=True) * w_inv
                xc = xn_f - mu
                H = torch.bmm((w_u * (xd_f - mu_gt)).transpose(1, 2), xc).numpy()
                U, _, Vh = np.linalg.svd(H)
                UVh = U @ Vh
                det = np.linalg.det(UVh)
                U[:, :, 2] *= det[:, None]
                R_T = torch.from_numpy(np.ascontiguousarray((U @ Vh).transpose(0, 2, 1)))
                x_al = torch.bmm(xc, R_T) + mu_gt
                x = x_al + (eta * (s_t_v - t_hat) / t_hat) * (x_al - xd_f)
                if _DUMP is not None:
                    _DUMP(i, x, x_den)
        if overlap:
            denoise_fn._after_submit = None
        return x
    for i, (s_tm, s_t, gamma) in enumerate(zip(schedule[:-1], schedule[1:], gammas[1:])):
        report_progress("diffusion", i, n_steps)
        s_tm_v = float(s_tm); t_hat = s_tm_v * (1.0 + float(gamma))
        eps = lam * max(t_hat ** 2 - s_tm_v ** 2, 0.0) ** 0.5
        with serial_host():  # atom-sized host math, cheaper on one thread than fanned out
            if gens is not None:
                xs, xps, xns = [], [], []
                for b_i, g_i in enumerate(gens):
                    xb, xpb = _center_random_augmentation(
                        x[b_i:b_i + 1], atom_mask[b_i:b_i + 1], g_i,
                        None if x_prev is None else x_prev[b_i:b_i + 1])
                    xs.append(xb)
                    xps.append(xpb)
                    xns.append(xb + eps * torch.randn(xb.shape, generator=g_i))
                x = torch.cat(xs, dim=0)
                x_prev = None if x_prev is None else torch.cat(xps, dim=0)
                x_noisy = torch.cat(xns, dim=0)
            else:
                x, x_prev = _center_random_augmentation(x, atom_mask, gen, x_prev)
                x_noisy = x + eps * torch.randn(x.shape, generator=gen)
        x_den = denoise_fn(x_noisy, torch.full((B,), t_hat))
        with serial_host():
            x_noisy = _weighted_rigid_align(x_noisy.float(), x_den.float(), atom_mask, atom_mask)
            x = x_noisy + eta * (float(s_t) - t_hat) * (x_noisy - x_den) / t_hat
        x_prev = x_den
        if _DUMP is not None:
            _DUMP(i, x, x_den)
    return x


class StructureHead(TorchWrapper):
    """ttnn DiffusionModule + diffusion sampler -> 3D coordinates."""

    def __init__(self, sigma_data: float = SIGMA_DATA):
        super().__init__()
        self.sigma_data = sigma_data

    def _create_module(self, weights: WeightScope) -> DiffusionModuleModel:
        self._fw = weights["diffusion_module.conditioning.fourier.w"]
        self._fb = weights["diffusion_module.conditioning.fourier.b"]
        return DiffusionModuleModel(weights.child("diffusion_module"), self.compute_kernel_config)

    def sample(self, *args, steps=14, seed=0, multiplicity=1):
        self.prepare(*args)
        try:
            return self.draw(steps=steps, seed=seed, multiplicity=multiplicity)
        finally:
            self.release()

    def prepare(self, z_trunk, s_inputs, relpos, ref_pos, ref_charge, ref_mask, ref_element,
                ref_atom_name_chars, ref_space_uid, tok_idx, n_real=None):
        # Build the step-invariant tensors ONCE and keep them resident on the
        # device until release(): the pair conditioning, atom features,
        # 3D-RoPE / band / scatter / gather tables. Only the (tiny) noisy coords
        # cross PCIe each step — z_trunk/relpos (~L²·256) and the pair
        # conditioning are not re-transferred / re-computed per step, nor per
        # sample chunk: the fp32 z_trunk upload is one contiguous L²·256·4 B
        # request, and re-making it per chunk is what failed 1152 tokens x 2
        # samples on Wormhole once the first chunk had fragmented DRAM.
        #
        # `n_real`: the token count when z_trunk, s_inputs and relpos arrive padded to the token bucket. No atom
        # maps to a pad token, so the atom side never reads one; the token DiT must not attend to them (key_mask).
        dmm = self.module
        B, N, L = ref_pos.shape[0], ref_pos.shape[1], s_inputs.shape[1]
        ref_mask_orig = ref_mask
        ft = self._from_torch
        atom_feats = torch.cat([
            ref_pos, ref_charge.unsqueeze(-1), ref_mask.unsqueeze(-1).float(),
            ref_element, ref_atom_name_chars.reshape(B, N, -1),
        ], dim=-1)
        Na, atom_feats, ref_pos, ref_space_uid, ref_mask, tok_idx = _pad_atom_inputs(
            atom_feats, ref_pos, ref_space_uid, ref_mask, tok_idx)
        cos, sin = build_3d_rope_tables(ref_pos, ref_space_uid, 32, **ATOM_ROPE)
        band = swa_band(ref_mask, 64, ft, self.tt_device)
        valid = ref_mask.reshape(1, Na, 1).float()
        oh = F.one_hot(tok_idx[0].long(), L).float() * ref_mask[0].float()[:, None]
        gather_g = oh.unsqueeze(0)
        scatter_m = (oh / oh.sum(0).clamp(min=1)).t().unsqueeze(0)
        relpos = relpos.device(self.tt_device) if isinstance(relpos, PairLookup) else ft(relpos)
        key_mask = None
        if n_real is not None and n_real != L:
            key_mask = torch.zeros(1, 1, 1, L)
            key_mask[..., n_real:] = _SDPA32_PAD_MASK
            key_mask = ft(key_mask)
        tok_idx_u32 = (ttnn.from_torch(tok_idx[0:1].to(torch.int32).contiguous(),
                                       layout=ttnn.ROW_MAJOR_LAYOUT, device=self.tt_device, dtype=ttnn.uint32)
                       if lever("ef2_atom_gather_emb") else None)
        scatter_starts, scatter_kspan = None, 0
        if lever("ef2_atom_sparse_bmm"):
            from . import sparse_bmm as _sbmm
            scatter_starts, scatter_kspan = _sbmm.build_window_meta(scatter_m.float(), self.tt_device)
        dmm.prepare(ft(s_inputs), z_trunk if isinstance(z_trunk, ttnn.Tensor) else ft(z_trunk), relpos, ft(atom_feats.float()),
                    ft(cos.float()), ft(sin.float()), band,
                    ft(scatter_m.float()), ft(gather_g.float()), ft(valid), key_mask, tok_idx_u32,
                    scatter_starts, scatter_kspan)
        self._base, self._ref_mask, self._n_atoms, self._n_atoms_pad = dmm._ctx, ref_mask_orig, N, Na

    def draw(self, steps=14, seed=0, multiplicity=1):
        """One trajectory of `multiplicity` samples on the tensors prepare() left resident."""
        dmm, sigma, ft = self.module, self.sigma_data, self._from_torch
        ref_mask, N, Na = self._ref_mask, self._n_atoms, self._n_atoms_pad

        # Best-of-N batching: the conditioning is molecule-only (identical
        # across diffusion samples), so replicate the resident tensors to
        # `multiplicity` — then a SINGLE B=N trajectory draws N distinct
        # samples (different noise per batch row) for ~1x the device cost of one
        # (B=1 underutilizes the grid). B=1 is untouched (bit-identical). The
        # only data crossing PCIe per step stays the tiny noisy coords. The base
        # stays resident beside the replicas for the next chunk; multiplicity > 1
        # only happens where B·L² fits the budget, so that costs at most one
        # L≈390 pair conditioning.
        if getattr(self, "_persist", None) is not None:
            self._release_persist()
        if multiplicity > 1:
            rep = lambda v: (ttnn.repeat(v, [multiplicity] + [1] * (len(v.shape) - 1))
                             if isinstance(v, ttnn.Tensor) else v)
            # sparse_bmm broadcasts W_B=1 against B>1 using the B=1 scatter_starts table;
            # repeating scatter_m without repeating scatter_starts causes reader.cpp to read
            # starts[b*MT + m] out of bounds on samples b >= 1.
            keep_b1 = {"scatter_starts"}
            if (lever("ef2_atom_sparse_bmm")
                    and self._base.get("scatter_starts") is not None
                    and self._base.get("scatter_kspan", 0) > 0):
                keep_b1.add("scatter_m")
            dmm._ctx = {k: (v if k in keep_b1 else rep(v)) for k, v in self._base.items()}
            ref_mask = ref_mask.repeat(multiplicity, 1)

        def denoise(x_noisy, t_hat):
            t = torch.as_tensor(t_hat, dtype=torch.float32).reshape(-1)
            if t.numel() == 1:
                t = t.expand(x_noisy.shape[0])
            t_noise = 0.25 * torch.log((t / sigma).clamp(min=1e-20))
            n_raw = torch.cos(2.0 * math.pi * (t_noise[:, None] * self._fw[None, :] + self._fb[None, :])).float()
            denom = torch.sqrt(t * t + sigma * sigma)
            r_noisy = x_noisy / denom[:, None, None]
            r_input = torch.cat([r_noisy, torch.zeros_like(r_noisy)], dim=-1)  # [B,N,6]
            if Na > N:
                r_input = F.pad(r_input, (0, 0, 0, Na - N), value=_pad_poison())
            r_update = self._step(n_raw, r_input.float())
            if Na > N:
                r_update = r_update[:, :N, :]
            sigma2, t2 = sigma * sigma, t * t
            out = (sigma2 / (sigma2 + t2))[:, None, None] * x_noisy
            return out + ((sigma * t) / torch.sqrt(sigma2 + t2))[:, None, None] * r_update

        try:
            return sample_structure(denoise, N, ref_mask, steps=steps,
                                    sigma_data=sigma, seed=seed)
        finally:
            self._release_trace()
            if dmm._ctx is not self._base:
                # the replicas, not what they share with the base (the SWAWindow is batched in place)
                dmm._ctx = {k: v for k, v in dmm._ctx.items() if v is not self._base.get(k)}
                dmm.release_cache()
                dmm._ctx = self._base

    def _step(self, n_raw, r_input, after_submit=None, n_host=None, r_host=None):
        """One denoiser call. Replayed from a ttnn trace when the device has a region for it.

        The step is shape-stable within a trajectory and reads only two small inputs, so the
        graph captured once replays every later step with new input contents: the same program
        on the same buffers, bit-identical to the eager call. What it removes is the host
        dispatch of every op of every step, which the eager loop pays in full because each step
        ends in a download. Steps 1-2 run eager (they fill the modules' lazy device caches,
        which must not be created inside a capture); step 3 is captured and replayed.
        The trace bakes in the addresses of the trajectory's resident tensors, so it lives
        exactly as long as one draw().
        """
        tr = getattr(self, "_trace", None)
        key = (tuple(n_raw.shape), tuple(r_input.shape))
        if tr is not None and tr["key"] != key:
            self._release_trace()
            tr = None
        if tr is None:
            self._eager_steps = getattr(self, "_eager_steps", 0) + 1
            if self._eager_steps > (1 if _diff_fuse() else 2) and DIFFUSION_TRACE and trace_region_size() > 0:
                tr = self._capture_step(n_raw, r_input, key)
            if tr is None:
                DIFFUSION_TRACE_STATS[1] += 1
                out = self.module.step(self._from_torch(n_raw), self._from_torch(r_input))
                res = self._to_torch(out)
                ttnn.deallocate(out)
                return res
        if tr.get("rm"):
            hn = n_host if n_host is not None else ttnn.from_torch(n_raw.to(torch.bfloat16).contiguous(), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16)
            hr = r_host if r_host is not None else ttnn.from_torch(r_input.to(torch.bfloat16).contiguous(), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16)
            ttnn.copy_host_to_device_tensor(hn, tr["n"])
            ttnn.copy_host_to_device_tensor(hr, tr["r"])
            ttnn.execute_trace(self.tt_device, tr["tid"], cq_id=0, blocking=False)
            if after_submit is not None:
                after_submit()
            DIFFUSION_TRACE_STATS[0] += 1
            return ttnn.to_torch(tr["out"]).float()
        hn = n_host if n_host is not None else ttnn.from_torch(n_raw, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        hr = r_host if r_host is not None else ttnn.from_torch(r_input, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        ttnn.copy_host_to_device_tensor(hn, tr["n"])
        ttnn.copy_host_to_device_tensor(hr, tr["r"])
        ttnn.execute_trace(self.tt_device, tr["tid"], cq_id=0, blocking=False)
        if after_submit is not None:
            after_submit()
        DIFFUSION_TRACE_STATS[0] += 1
        return self._to_torch(tr["out"])

    def _capture_step(self, n_raw, r_input, key):
        """The captured step, or None when this draw runs eager: a capture that fails (the step
        outgrew the trace region) is not retried until the next draw."""
        if getattr(self, "_trace_failed", False):
            return None
        dev = self.tt_device
        use_rm = lever("ef2_step_rm")
        if use_rm:
            n_t = ttnn.from_torch(n_raw.to(torch.bfloat16).contiguous(), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=dev)
            r_t = ttnn.from_torch(r_input.to(torch.bfloat16).contiguous(), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=dev)
            def _fn():
                nt = ttnn.to_layout(n_t, ttnn.TILE_LAYOUT)
                rt = ttnn.to_layout(r_t, ttnn.TILE_LAYOUT)
                ot = self.module.step(nt, rt)
                ttnn.deallocate(nt); ttnn.deallocate(rt)
                orm = ttnn.to_layout(ot, ttnn.ROW_MAJOR_LAYOUT)
                ttnn.deallocate(ot)
                return orm
            # Compile to_layout binaries before trace capture (trace forbids load_binaries).
            _warm = _fn()
            ttnn.deallocate(_warm)
            ttnn.synchronize_device(dev)
        else:
            n_t, r_t = self._from_torch(n_raw), self._from_torch(r_input)
            _fn = lambda: self.module.step(n_t, r_t)
        ttnn.synchronize_device(dev)
        try:
            tid, out = capture_trace(dev, _fn)
        except Exception as e:
            print(f"  [esmfold2 diffusion] trace capture failed, steps run eagerly: {e}")
            ttnn.deallocate(n_t)
            ttnn.deallocate(r_t)
            self._trace_failed = True
            return None
        self._trace = {"tid": tid, "n": n_t, "r": r_t, "out": out, "key": key, "rm": use_rm}
        return self._trace

    def _release_trace(self):
        tr = getattr(self, "_trace", None)
        self._trace, self._eager_steps, self._trace_failed = None, 0, False
        if tr is None:
            return
        ttnn.synchronize_device(self.tt_device)
        ttnn.release_trace(self.tt_device, tr["tid"])
        for k in ("n", "r", "out"):
            ttnn.deallocate(tr[k])

    def _release_persist(self):
        pers = getattr(self, "_persist", None)
        self._persist = None
        if pers is None:
            return
        ttnn.synchronize_device(self.tt_device)
        edm = pers.get("edm")
        if edm is not None:
            if edm.get("tid") is not None:
                ttnn.release_trace(self.tt_device, edm["tid"])
            for v in edm.get("bufs", ()):
                if v is not None:
                    try:
                        ttnn.deallocate(v)
                    except Exception:
                        pass
        self._trace = pers.get("trace")
        self._release_trace()
        if pers.get("ctx") is not None:
            self.module._ctx = pers["ctx"]
            self.module.release_cache()

    def _refresh_persist_caches(self, ctx):
        dmm = self.module
        sb = dmm.conditioning.prepare_s_base(ctx["s_inputs"])
        ttnn.copy(sb, ctx["s_base"]); ttnn.deallocate(sb)
        ae = dmm.atom_encoder
        new_c = ae._compute_c(ctx["atom_feats"])
        ttnn.copy(new_c, ae._c); ttnn.deallocate(new_c)
        for blk in ae.transformer.blocks + dmm.atom_decoder.transformer.blocks:
            new_m = blk._compute_mod(ae._c, blk._mod_pre1)
            for nt, ot in zip(new_m, blk._mod):
                ttnn.copy(nt, ot); ttnn.deallocate(nt)
        tt_m = dmm.token_transformer
        hd = 768 // 16
        for attn in tt_m.attn:
            npb = attn._compute_pair_bias(ctx["z"], hd, attn.compute_kernel_config, ctx["key_mask"])
            ttnn.copy(npb, attn._pb); ttnn.deallocate(npb)

    def _persist_caches_ready(self):
        dmm = self.module
        if dmm.atom_encoder._c is None:
            return False
        if any(b._mod is None for b in dmm.atom_encoder.transformer.blocks + dmm.atom_decoder.transformer.blocks):
            return False
        if any(a._pb is None for a in dmm.token_transformer.attn):
            return False
        return True

    def _sample_edm_device(self, B, Na, ref_mask_b, steps, seeds, *,
                           s_max=160.0, s_min=0.0004, p=7.0, gamma_0=0.8, gamma_min=1.0,
                           noise_scale=1.003, step_scale=1.5, max_inference_sigma=256.0,
                           persist_slot=None):
        """Device-side EDM loop (1 captured trace per step) with exact host 3x3 Kabsch SVD."""
        import numpy as np
        from .edm_device import matmul_f32 as _matmul_f32
        dev, dmm, sigma = self.tt_device, self.module, self.sigma_data
        f32, bf16 = ttnn.float32, ttnn.bfloat16
        schedule = karras_schedule(steps, sigma, s_min, s_max, p)
        if max_inference_sigma is not None:
            schedule = schedule[schedule <= float(max_inference_sigma)]
            schedule = F.pad(schedule, (1, 0), value=float(max_inference_sigma))
        gammas = torch.where(schedule > gamma_min, torch.full_like(schedule, gamma_0), torch.zeros_like(schedule))
        sched_l = schedule.tolist()
        gammas_l = gammas.tolist()
        n_steps = len(sched_l) - 1
        lam, eta = noise_scale, step_scale
        gens = [torch.Generator().manual_seed(int(s)) for s in seeds]
        def _randn_b(shape):
            return torch.cat([torch.randn((1, *shape[1:]), generator=g) for g in gens], dim=0)
        def _rot_b(n):
            return torch.cat([_random_rotations(1, g) for g in gens], dim=0)
        x0 = sched_l[0] * _randn_b((B, Na, 3)).float()
        am = ref_mask_b.float()
        m_u = am.unsqueeze(-1)
        m_row = (m_u / m_u.sum(1, keepdim=True).clamp(min=1.0)).transpose(1, 2).contiguous()
        w_u_pt = (am * am).unsqueeze(-1).contiguous()
        w_row = (w_u_pt / w_u_pt.sum(1, keepdim=True).clamp(min=1e-8)).transpose(1, 2).contiguous()
        n_dim = int(self._fw.shape[0])
        eye_b = torch.eye(3, dtype=torch.float32).unsqueeze(0).expand(B, 3, 3).contiguous()
        ckc_f32 = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False)
        ht_t = lambda t, dt=f32: ttnn.from_torch(t.contiguous(), layout=ttnn.TILE_LAYOUT, dtype=dt)
        ht_nz = lambda t: ttnn.from_torch(t.reshape(B, Na // 32, 96).contiguous(), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=f32)
        ht_n = lambda t: ttnn.from_torch(t.to(torch.bfloat16).contiguous(), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=bf16)
        sc_t = lambda v: ht_t(torch.full((1, 1, 1), float(v), dtype=torch.float32))
        sigma2 = sigma * sigma
        n_host_cache = {}
        def _n_host(t_val):
            h = n_host_cache.get(t_val)
            if h is None:
                tn = 0.25 * math.log(max(t_val / sigma, 1e-20))
                row = torch.cos((2.0 * math.pi) * (tn * self._fw + self._fb)).float()
                h = ht_n(row.unsqueeze(0).expand(B, -1))
                n_host_cache[t_val] = h
            return h
        edm = persist_slot.get("edm") if persist_slot is not None else None
        reuse_edm = edm is not None and edm.get("tid") is not None
        if reuse_edm:
            buf_x, buf_xc, buf_xd, buf_mu_gt = edm["buf_x"], edm["buf_xc"], edm["buf_xd"], edm["buf_mu_gt"]
            mrow_d, wrow_d, wu_d, z3_d = edm["mrow_d"], edm["wrow_d"], edm["wu_d"], edm["z3_d"]
            st_r, st_t, st_nz, st_n, st_RT, st_sc = edm["st_r"], edm["st_t"], edm["st_nz"], edm["st_n"], edm["st_RT"], edm["st_sc"]
            tid, H_out = edm["tid"], edm["H_out"]
            ttnn.copy_host_to_device_tensor(ht_t(x0), buf_x)
            ttnn.copy_host_to_device_tensor(ht_t(x0), buf_xc)
            ttnn.copy_host_to_device_tensor(ht_t(x0), buf_xd)
            ttnn.copy_host_to_device_tensor(ht_t(torch.zeros((B, 1, 3), dtype=torch.float32)), buf_mu_gt)
            ttnn.copy_host_to_device_tensor(ht_t(m_row), mrow_d)
            ttnn.copy_host_to_device_tensor(ht_t(w_row), wrow_d)
            ttnn.copy_host_to_device_tensor(ht_t(w_u_pt), wu_d)
            ttnn.copy_host_to_device_tensor(ht_t(eye_b), st_RT)
            own_edm = False
        else:
            up = lambda t, dt=f32: ttnn.to_device(ht_t(t, dt), dev)
            buf_x = up(x0)
            buf_xc = up(x0)
            buf_xd = up(x0)
            buf_mu_gt = up(torch.zeros((B, 1, 3), dtype=torch.float32))
            mrow_d = up(m_row)
            wrow_d = up(w_row)
            wu_d = up(w_u_pt)
            z3_d = up(torch.zeros((B, Na, 3), dtype=torch.float32), bf16)
            st_r = up(eye_b)
            st_t = up(torch.zeros((B, 1, 3), dtype=torch.float32))
            st_nz = ttnn.to_device(ht_nz(torch.zeros((B, Na, 3), dtype=torch.float32)), dev)
            st_n = ttnn.to_device(ht_n(torch.zeros((B, n_dim), dtype=torch.float32)), dev)
            st_RT = up(eye_b)
            st_sc = [up(torch.zeros((1, 1, 1), dtype=torch.float32)) for _ in range(5)]
            tid = H_out = None
            own_edm = True

        def _stage(r_raw, t_tr, noise, n_host, alpha_prev, eps, inv_denom, c_skip, c_out, RT_np):
            ttnn.copy_host_to_device_tensor(ht_t(r_raw.float()), st_r)
            ttnn.copy_host_to_device_tensor(ht_t(t_tr.float()), st_t)
            ttnn.copy_host_to_device_tensor(ht_nz(noise.float()), st_nz)
            ttnn.copy_host_to_device_tensor(n_host, st_n)
            if RT_np is not None:
                ttnn.copy_host_to_device_tensor(ht_t(torch.from_numpy(RT_np)), st_RT)
            for val, dst in zip((alpha_prev, eps, inv_denom, c_skip, c_out), st_sc):
                ttnn.copy_host_to_device_tensor(sc_t(val), dst)

        def _edm_body():
            alpha_p, eps_t, inv_d, c_sk, c_ou = st_sc
            x_al = _matmul_f32(buf_xc, st_RT, ckc_f32)
            x_al_m = ttnn.add(x_al, buf_mu_gt); ttnn.deallocate(x_al)
            d_x = ttnn.subtract(x_al_m, buf_xd)
            d_xs = ttnn.multiply(d_x, alpha_p); ttnn.deallocate(d_x)
            x_new = ttnn.add(x_al_m, d_xs); ttnn.deallocate(x_al_m); ttnn.deallocate(d_xs)
            ttnn.copy(x_new, buf_x); ttnn.deallocate(x_new)
            mean = _matmul_f32(mrow_d, buf_x, ckc_f32)
            x_c0 = ttnn.subtract(buf_x, mean); ttnn.deallocate(mean)
            x_rot = _matmul_f32(x_c0, st_r, ckc_f32); ttnn.deallocate(x_c0)
            x_aug = ttnn.add(x_rot, st_t); ttnn.deallocate(x_rot)
            nz = ttnn.to_layout(ttnn.reshape(st_nz, (B, Na, 3)), ttnn.TILE_LAYOUT)
            nz_s = ttnn.multiply(nz, eps_t); ttnn.deallocate(nz)
            x_noisy = ttnn.add(x_aug, nz_s); ttnn.deallocate(x_aug); ttnn.deallocate(nz_s)
            xn_d = ttnn.multiply(x_noisy, inv_d)
            rn_16 = ttnn.typecast(xn_d, bf16); ttnn.deallocate(xn_d)
            r_in = ttnn.concat([rn_16, z3_d], dim=-1); ttnn.deallocate(rn_16)
            n_t = ttnn.to_layout(st_n, ttnn.TILE_LAYOUT)
            r_up = dmm.step(n_t, r_in)
            ttnn.deallocate(n_t); ttnn.deallocate(r_in)
            r_up_f = ttnn.typecast(r_up, f32); ttnn.deallocate(r_up)
            t1 = ttnn.multiply(x_noisy, c_sk)
            t2 = ttnn.multiply(r_up_f, c_ou); ttnn.deallocate(r_up_f)
            x_den = ttnn.add(t1, t2); ttnn.deallocate(t1); ttnn.deallocate(t2)
            mu = _matmul_f32(wrow_d, x_noisy, ckc_f32)
            mu_gt = _matmul_f32(wrow_d, x_den, ckc_f32)
            xc = ttnn.subtract(x_noisy, mu); ttnn.deallocate(x_noisy); ttnn.deallocate(mu)
            xd0 = ttnn.subtract(x_den, mu_gt)
            xdw = ttnn.multiply(xd0, wu_d); ttnn.deallocate(xd0)
            xdt = ttnn.permute(xdw, (0, 2, 1)); ttnn.deallocate(xdw)
            H = _matmul_f32(xdt, xc, ckc_f32); ttnn.deallocate(xdt)
            ttnn.copy(xc, buf_xc); ttnn.deallocate(xc)
            ttnn.copy(x_den, buf_xd); ttnn.deallocate(x_den)
            ttnn.copy(mu_gt, buf_mu_gt); ttnn.deallocate(mu_gt)
            return H

        def _kabsch_RT(H_np):
            U, _, Vh = np.linalg.svd(H_np)
            UVh = U @ Vh
            det = np.linalg.det(UVh)
            U[:, :, 2] *= det[:, None]
            return np.ascontiguousarray((U @ Vh).transpose(0, 2, 1), dtype=np.float32)

        def _draw_rng():
            return (_rot_b(B), _randn_b((B, 1, 3)), _randn_b((B, Na, 3)))

        alpha_prev = 0.0
        RT_np = None
        next_rng = _draw_rng() if n_steps > 0 else None
        try:
            with serial_host():
                for i in range(n_steps):
                    report_progress("diffusion", i, n_steps)
                    s_tm_v, s_t_v, g_v = sched_l[i], sched_l[i + 1], gammas_l[i + 1]
                    t_hat = s_tm_v * (1.0 + g_v)
                    eps = lam * math.sqrt(max(t_hat * t_hat - s_tm_v * s_tm_v, 0.0))
                    t2 = t_hat * t_hat
                    denom = math.sqrt(t2 + sigma2)
                    inv_denom = 1.0 / denom
                    inv_s2t2 = 1.0 / (sigma2 + t2)
                    c_skip = sigma2 * inv_s2t2
                    c_out = (sigma * t_hat) / denom
                    r_raw, t_tr, noise = next_rng
                    next_rng = None
                    _stage(r_raw, t_tr, noise, _n_host(t_hat), alpha_prev, eps, inv_denom, c_skip, c_out, RT_np)
                    if tid is None:
                        if i == 0:
                            # Step 0 eager warms lazy module caches before capture.
                            H_t = _edm_body()
                            H_np = ttnn.to_torch(H_t).float().numpy()
                            ttnn.deallocate(H_t)
                            if i + 1 < n_steps:
                                next_rng = _draw_rng()
                        else:
                            ttnn.synchronize_device(dev)
                            tid, H_out = capture_trace(dev, _edm_body)
                            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                            if i + 1 < n_steps:
                                next_rng = _draw_rng()
                            H_np = ttnn.to_torch(H_out).float().numpy()
                    else:
                        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                        if i + 1 < n_steps:
                            next_rng = _draw_rng()
                        H_np = ttnn.to_torch(H_out).float().numpy()
                    RT_np = _kabsch_RT(H_np)
                    alpha_prev = eta * (s_t_v - t_hat) / t_hat
                # Final align on device and read back x once.
                ttnn.copy_host_to_device_tensor(ht_t(torch.from_numpy(RT_np)), st_RT)
                ttnn.copy_host_to_device_tensor(sc_t(alpha_prev), st_sc[0])
                x_al = _matmul_f32(buf_xc, st_RT, ckc_f32)
                x_al_m = ttnn.add(x_al, buf_mu_gt); ttnn.deallocate(x_al)
                d_x = ttnn.subtract(x_al_m, buf_xd)
                d_xs = ttnn.multiply(d_x, st_sc[0]); ttnn.deallocate(d_x)
                x_fin = ttnn.add(x_al_m, d_xs); ttnn.deallocate(x_al_m); ttnn.deallocate(d_xs)
                coords = ttnn.to_torch(x_fin).float()
                ttnn.deallocate(x_fin)
            if persist_slot is not None and tid is not None:
                persist_slot["edm"] = dict(
                    tid=tid, H_out=H_out,
                    buf_x=buf_x, buf_xc=buf_xc, buf_xd=buf_xd, buf_mu_gt=buf_mu_gt,
                    mrow_d=mrow_d, wrow_d=wrow_d, wu_d=wu_d, z3_d=z3_d,
                    st_r=st_r, st_t=st_t, st_nz=st_nz, st_n=st_n, st_RT=st_RT, st_sc=st_sc,
                    bufs=[H_out, buf_x, buf_xc, buf_xd, buf_mu_gt, mrow_d, wrow_d, wu_d, z3_d,
                          st_r, st_t, st_nz, st_n, st_RT] + list(st_sc),
                )
                own_edm = False
            return coords
        finally:
            if own_edm:
                ttnn.synchronize_device(dev)
                if tid is not None:
                    ttnn.release_trace(dev, tid)
                for v in [H_out, buf_x, buf_xc, buf_xd, buf_mu_gt, mrow_d, wrow_d, wu_d, z3_d,
                          st_r, st_t, st_nz, st_n, st_RT] + list(st_sc):
                    if v is not None:
                        try:
                            ttnn.deallocate(v)
                        except Exception:
                            pass

    def _sample_edm_device_fused(self, B, Na, ref_mask_b, steps, seeds, *,
                                 s_max=160.0, s_min=0.0004, p=7.0, gamma_0=0.8, gamma_min=1.0,
                                 noise_scale=1.003, step_scale=1.5, max_inference_sigma=256.0,
                                 persist_slot=None):
        """Fused C++ device-side EDM loop (`edm_step_pre` -> `dmm.step` -> `edm_step_post` in 1 trace)."""
        import numpy as np
        from .edm_step import edm_step_pre, edm_step_post
        dev, dmm, sigma = self.tt_device, self.module, self.sigma_data
        f32, bf16 = ttnn.float32, ttnn.bfloat16
        nt_a = Na // 32
        schedule = karras_schedule(steps, sigma, s_min, s_max, p)
        if max_inference_sigma is not None:
            schedule = schedule[schedule <= float(max_inference_sigma)]
            schedule = F.pad(schedule, (1, 0), value=float(max_inference_sigma))
        gammas = torch.where(schedule > gamma_min, torch.full_like(schedule, gamma_0), torch.zeros_like(schedule))
        sched_l = schedule.tolist()
        gammas_l = gammas.tolist()
        n_steps = len(sched_l) - 1
        lam, eta = noise_scale, step_scale
        gens = [torch.Generator().manual_seed(int(s)) for s in seeds]
        def _randn_b(shape):
            return torch.cat([torch.randn((1, *shape[1:]), generator=g) for g in gens], dim=0)
        def _rot_b():
            return torch.cat([_random_rotations(1, g) for g in gens], dim=0)
        x0 = (sched_l[0] * _randn_b((B, Na, 3)).float()).reshape(B, nt_a, 96).contiguous()
        am = ref_mask_b.float()
        mk_rm = am.reshape(B, nt_a, 32).contiguous()
        wu_rm = (am * am).reshape(B, nt_a, 32).contiguous()
        m_inv_np = (1.0 / am.sum(1).clamp(min=1.0)).float().numpy()
        w_inv_np = (1.0 / (am * am).sum(1).clamp(min=1e-8)).float().numpy()
        n_dim = int(self._fw.shape[0])
        sigma2 = sigma * sigma
        ht_rm = lambda t: ttnn.from_torch(t.contiguous(), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=f32)
        ht_n_tl = lambda t: ttnn.from_torch(t.contiguous(), layout=ttnn.TILE_LAYOUT, dtype=bf16)
        n_host_cache = {}
        def _n_host(t_val):
            h = n_host_cache.get(t_val)
            if h is None:
                tn = 0.25 * math.log(max(t_val / sigma, 1e-20))
                row = torch.cos((2.0 * math.pi) * (tn * self._fw + self._fb)).float()
                h = ht_n_tl(row.unsqueeze(0).expand(B, -1))
                n_host_cache[t_val] = h
            return h
        meta_np = np.zeros((B, 32), dtype=np.float32)
        meta_np[:, 26] = m_inv_np
        meta_np[:, 27] = w_inv_np
        meta_t = torch.from_numpy(meta_np)
        edm = persist_slot.get("edm") if persist_slot is not None else None
        reuse_edm = edm is not None and edm.get("fused") and edm.get("tid") is not None
        if reuse_edm:
            buf_xd, buf_xc, buf_mu_gt = edm["buf_xd"], edm["buf_xc"], edm["buf_mu_gt"]
            mask_d, wu_d, buf_xn, buf_rin = edm["mask_d"], edm["wu_d"], edm["buf_xn"], edm["buf_rin"]
            st_nz, st_n, st_meta, H_out, tid = edm["st_nz"], edm["st_n"], edm["st_meta"], edm["H_out"], edm["tid"]
            ttnn.copy_host_to_device_tensor(ht_rm(x0), buf_xd)
            ttnn.copy_host_to_device_tensor(ht_rm(x0), buf_xc)
            ttnn.copy_host_to_device_tensor(ht_rm(torch.zeros((B, 4), dtype=torch.float32)), buf_mu_gt)
            ttnn.copy_host_to_device_tensor(ht_rm(mk_rm), mask_d)
            ttnn.copy_host_to_device_tensor(ht_rm(wu_rm), wu_d)
            own_edm = False
        else:
            up_rm = lambda t: ttnn.to_device(ht_rm(t), dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            buf_xd = up_rm(x0)
            buf_xc = up_rm(x0)
            buf_mu_gt = up_rm(torch.zeros((B, 4), dtype=torch.float32))
            mask_d = up_rm(mk_rm)
            wu_d = up_rm(wu_rm)
            buf_xn = up_rm(torch.zeros((B, nt_a, 96), dtype=torch.float32))
            buf_rin = ttnn.to_device(ht_n_tl(torch.zeros((B, Na, 6), dtype=torch.bfloat16)), dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            st_nz = up_rm(torch.zeros((B, nt_a, 96), dtype=torch.float32))
            st_n = ttnn.to_device(ht_n_tl(torch.zeros((B, n_dim), dtype=torch.bfloat16)), dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            st_meta = up_rm(meta_t)
            H_out = up_rm(torch.zeros((B, 16), dtype=torch.float32))
            tid = None
            own_edm = True

        def _stage(r_raw, t_tr, noise, n_host, alpha_prev, eps, inv_denom, c_skip, c_out, RT_np, do_align, fin=False):
            meta_np[:, 0:9] = r_raw.numpy().reshape(B, 9)
            meta_np[:, 9:12] = t_tr.numpy().reshape(B, 3)
            if RT_np is not None:
                meta_np[:, 12:21] = RT_np.reshape(B, 9)
            else:
                meta_np[:, 12:21] = 0.0
            meta_np[:, 21] = alpha_prev
            meta_np[:, 22] = eps
            meta_np[:, 23] = inv_denom
            meta_np[:, 24] = c_skip
            meta_np[:, 25] = c_out
            meta_np[:, 28] = 1.0 if do_align else 0.0
            meta_np[:, 29] = 1.0 if fin else 0.0
            ttnn.copy_host_to_device_tensor(ht_rm(meta_t), st_meta)
            if not fin:
                ttnn.copy_host_to_device_tensor(ht_rm(noise.float().reshape(B, nt_a, 96)), st_nz)
                ttnn.copy_host_to_device_tensor(n_host, st_n)

        def _edm_body_fused():
            edm_step_pre(buf_xc, buf_xd, buf_mu_gt, mask_d, st_nz, st_meta, buf_xn, buf_rin, B, Na)
            r_up = dmm.step(st_n, buf_rin)
            edm_step_post(r_up, buf_xn, wu_d, st_meta, buf_xd, buf_xc, buf_mu_gt, H_out, B, Na)
            ttnn.deallocate(r_up)
            return H_out

        def _kabsch_RT(H_np):
            U, _, Vh = np.linalg.svd(H_np)
            UVh = U @ Vh
            det = np.linalg.det(UVh)
            U[:, :, 2] *= det[:, None]
            return np.ascontiguousarray((U @ Vh).transpose(0, 2, 1), dtype=np.float32)

        def _draw_rng():
            return (_rot_b(), _randn_b((B, 1, 3)), _randn_b((B, Na, 3)))

        alpha_prev = 0.0
        RT_np = None
        next_rng = _draw_rng() if n_steps > 0 else None
        try:
            with serial_host():
                for i in range(n_steps):
                    report_progress("diffusion", i, n_steps)
                    s_tm_v, s_t_v, g_v = sched_l[i], sched_l[i + 1], gammas_l[i + 1]
                    t_hat = s_tm_v * (1.0 + g_v)
                    eps = lam * math.sqrt(max(t_hat * t_hat - s_tm_v * s_tm_v, 0.0))
                    t2 = t_hat * t_hat
                    denom = math.sqrt(t2 + sigma2)
                    inv_denom = 1.0 / denom
                    inv_s2t2 = 1.0 / (sigma2 + t2)
                    c_skip = sigma2 * inv_s2t2
                    c_out = (sigma * t_hat) / denom
                    r_raw, t_tr, noise = next_rng
                    next_rng = None
                    _stage(r_raw, t_tr, noise, _n_host(t_hat), alpha_prev, eps, inv_denom, c_skip, c_out, RT_np, do_align=(i > 0))
                    if tid is None:
                        if i == 0:
                            _edm_body_fused()
                            if i + 1 < n_steps:
                                next_rng = _draw_rng()
                            H_np = ttnn.to_torch(H_out).float().numpy()[:, :9].reshape(B, 3, 3)
                        else:
                            ttnn.synchronize_device(dev)
                            tid, _ = capture_trace(dev, _edm_body_fused)
                            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                            if i + 1 < n_steps:
                                next_rng = _draw_rng()
                            H_np = ttnn.to_torch(H_out).float().numpy()[:, :9].reshape(B, 3, 3)
                    else:
                        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                        if i + 1 < n_steps:
                            next_rng = _draw_rng()
                        H_np = ttnn.to_torch(H_out).float().numpy()[:, :9].reshape(B, 3, 3)
                    RT_np = _kabsch_RT(H_np)
                    alpha_prev = eta * (s_t_v - t_hat) / t_hat
                # Final align in-place into buf_xn via edm_step_pre(finalize_only=1)
                meta_np[:, 12:21] = RT_np.reshape(B, 9)
                meta_np[:, 21] = alpha_prev
                meta_np[:, 28] = 1.0
                meta_np[:, 29] = 1.0
                ttnn.copy_host_to_device_tensor(ht_rm(meta_t), st_meta)
                edm_step_pre(buf_xc, buf_xd, buf_mu_gt, mask_d, st_nz, st_meta, buf_xn, buf_rin, B, Na)
                coords = ttnn.to_torch(buf_xn).float().reshape(B, Na, 3)
            if persist_slot is not None and tid is not None:
                persist_slot["edm"] = dict(
                    fused=True, tid=tid, H_out=H_out,
                    buf_xd=buf_xd, buf_xc=buf_xc, buf_mu_gt=buf_mu_gt,
                    mask_d=mask_d, wu_d=wu_d, buf_xn=buf_xn, buf_rin=buf_rin,
                    st_nz=st_nz, st_n=st_n, st_meta=st_meta,
                    bufs=[H_out, buf_xd, buf_xc, buf_mu_gt, mask_d, wu_d, buf_xn, buf_rin,
                          st_nz, st_n, st_meta],
                )
                own_edm = False
            return coords
        finally:
            if own_edm:
                ttnn.synchronize_device(dev)
                if tid is not None:
                    ttnn.release_trace(dev, tid)
                for v in [H_out, buf_xd, buf_xc, buf_mu_gt, mask_d, wu_d, buf_xn, buf_rin,
                          st_nz, st_n, st_meta]:
                    if v is not None:
                        try:
                            ttnn.deallocate(v)
                        except Exception:
                            pass

    def prepare_item(self, z_trunk, s_inputs, relpos, ref_pos, ref_charge, ref_mask, ref_element,
                     ref_atom_name_chars, ref_space_uid, tok_idx, n_real=None, free_z=True):
        """Build one fold's step-invariant pair conditioning on-device immediately (freeing z_trunk/relpos)
        and keep compact host atom inputs so draw_many() can stack B distinct folds into one traced rollout."""
        dmm = self.module
        B, N, L = ref_pos.shape[0], ref_pos.shape[1], s_inputs.shape[1]
        assert B == 1, f"prepare_item expects B=1, got {B}"
        ft = self._from_torch
        atom_feats = torch.cat([
            ref_pos, ref_charge.unsqueeze(-1), ref_mask.unsqueeze(-1).float(),
            ref_element, ref_atom_name_chars.reshape(B, N, -1),
        ], dim=-1)
        Na, atom_feats, ref_pos, ref_space_uid, ref_mask_p, tok_idx_p = _pad_atom_inputs(
            atom_feats, ref_pos, ref_space_uid, ref_mask, tok_idx)
        zt = z_trunk if isinstance(z_trunk, ttnn.Tensor) else ft(z_trunk)
        rt = relpos.device(self.tt_device) if isinstance(relpos, PairLookup) else ft(relpos)
        z_cond = dmm.conditioning.cond_pair(zt, rt)
        if free_z or zt is not z_trunk:
            ttnn.deallocate(zt)
        ttnn.deallocate(rt)
        return dict(
            z=z_cond, s_inputs=s_inputs.float(), atom_feats=atom_feats.float(),
            ref_pos=ref_pos, ref_space_uid=ref_space_uid, ref_mask=ref_mask_p,
            ref_mask_orig=ref_mask.float(), tok_idx=tok_idx_p,
            n_real=L if n_real is None else int(n_real), L=L, N=N, Na=Na,
        )

    def draw_many(self, items, steps=14, seeds=None):
        """Run one B-wide cross-fold traced diffusion trajectory across B distinct prepare_item() dicts.
        Returns a list of B tensors, each [1, N_b, 3]."""
        B = len(items)
        if B == 0:
            return []
        if seeds is None:
            seeds = [0] * B
        dmm, sigma, ft = self.module, self.sigma_data, self._from_torch
        L = max(it["L"] for it in items)
        Na = max(it["Na"] for it in items)
        if any(it["L"] != L for it in items):
            raise ValueError(f"draw_many expects identical token bucket L across items, got {[it['L'] for it in items]}")
        dev = self.tt_device
        # Pad atom tensors to shared Na and build per-item SWAWindow + attention tables.
        use_gather_emb = bool(lever("ef2_atom_gather_emb"))
        use_sparse_bmm = bool(lever("ef2_atom_sparse_bmm"))
        s_in_l, af_l, cos_l, sin_l, ga_l, val_l, rm_l, km_l, bands, unique_bands, ti_l = (
            [], [], [], [], [], [], [], [], [], [], []
        )
        ti_raw_l, rm_pad_l = [], []
        band_by_mask = {}
        sc_dtype = torch.bfloat16 if _DTYPE == ttnn.bfloat16 else torch.float32
        sc_b = torch.zeros((B, L, Na), dtype=sc_dtype)
        atom_idx = torch.arange(Na, dtype=torch.int64)
        need_km = any(it["n_real"] != L for it in items)
        for b, it in enumerate(items):
            pad_a = Na - it["Na"]
            af = F.pad(it["atom_feats"], (0, 0, 0, pad_a)) if pad_a else it["atom_feats"]
            rp = F.pad(it["ref_pos"], (0, 0, 0, pad_a)) if pad_a else it["ref_pos"]
            ru = F.pad(it["ref_space_uid"], (0, pad_a)) if pad_a else it["ref_space_uid"]
            rm = F.pad(it["ref_mask"], (0, pad_a)) if pad_a else it["ref_mask"]
            ti = F.pad(it["tok_idx"], (0, pad_a)) if pad_a else it["tok_idx"]
            cos, sin = build_3d_rope_tables(rp, ru, 32, **ATOM_ROPE)
            rm_key = (tuple(rm.shape), rm.dtype, rm.detach().cpu().contiguous().numpy().tobytes())
            band = band_by_mask.get(rm_key)
            if band is None:
                band = swa_band(rm, 64, ft, dev)
                if not isinstance(band, SWAWindow):
                    for prev in unique_bands:
                        prev.deallocate()
                    if isinstance(band, ttnn.Tensor):
                        ttnn.deallocate(band)
                    raise RuntimeError(f"draw_many requires SWAWindow (got {type(band).__name__})")
                band_by_mask[rm_key] = band
                unique_bands.append(band)
            bands.append(band)
            valid = rm.reshape(1, Na, 1).float()
            ti_row = ti[0].long()
            rm_row = rm[0].float()
            if use_gather_emb:
                nz = rm_row != 0
                if bool(nz.any().item()):
                    ti_v = ti_row[nz]
                    a_v = atom_idx[nz]
                    counts = torch.bincount(ti_v, minlength=L).clamp(min=1)
                    sc_b[b, ti_v, a_v] = (rm_row[nz] / counts[ti_v].float()).to(sc_dtype)
            else:
                oh = F.one_hot(ti_row, L).float() * rm_row[:, None]
                ga_l.append(oh.unsqueeze(0))
                sc_b[b] = (oh / oh.sum(0).clamp(min=1)).t().to(sc_dtype)
            s_in_l.append(it["s_inputs"])
            af_l.append(af)
            cos_l.append(cos.float())
            sin_l.append(sin.float())
            val_l.append(valid)
            rm_l.append(F.pad(it["ref_mask_orig"], (0, Na - it["N"])))
            if use_sparse_bmm:
                ti_raw_l.append(ti_row.unsqueeze(0))
                rm_pad_l.append(rm_row.unsqueeze(0))
            if need_km:
                km = torch.zeros(1, 1, 1, L)
                if it["n_real"] < L:
                    km[..., it["n_real"]:] = _SDPA32_PAD_MASK
                km_l.append(km)
            if use_gather_emb:
                ti_l.append(ti[0].to(torch.int32) + b * L)
        z_list = [it["z"] for it in items]
        z_b = z_list[0] if B == 1 else ttnn.concat(z_list, dim=0)
        if B > 1:
            for zt in z_list:
                ttnn.deallocate(zt)
        for it in items:
            it["z"] = None
        sp_buf, scatter_kspan = None, 0
        if use_sparse_bmm:
            from . import sparse_bmm as _sbmm
            sp_buf, scatter_kspan = _sbmm.window_starts_from_tok_idx(
                torch.cat(ti_raw_l, dim=0), torch.cat(rm_pad_l, dim=0), L, Na)
        _wh_ef2_tr = env_flag("TT_BIO_WH_EF2_TRACE", False)
        _wh_edm_f = _wh_ef2_tr or env_flag("TT_BIO_WH_EDM_FUSED", False)
        use_edm_fused = bool(lever("ef2_edm_fused") and (not is_wormhole() or _wh_edm_f) and _DUMP is None and trace_region_size() > 0)
        use_edm_dev = bool((use_edm_fused or lever("ef2_edm_device")) and (not is_wormhole() or _wh_ef2_tr) and _DUMP is None and trace_region_size() > 0)
        # On 12 GiB Wormhole, cap persistent diffusion trace buffers at 4*512*512 (<=1024^2) so 1280/1536 never OOM.
        _persist_cap = 4 * 512 * 512 if is_wormhole() else 8 * 512 * 512
        use_persist = bool(lever("ef2_persist_trace") and (not is_wormhole() or _wh_ef2_tr) and B * L * L <= _persist_cap and trace_region_size() > 0)
        slot_key = (B, L, Na, need_km, bool(lever("ef2_step_rm")), int(scatter_kspan),
                    use_gather_emb, use_sparse_bmm, use_edm_dev, use_edm_fused)
        pers = getattr(self, "_persist", None)
        persist_hit = bool(use_persist and pers is not None and pers["key"] == slot_key)
        if not persist_hit and pers is not None:
            self._release_persist()
            pers = None
        if persist_hit:
            slot_ctx = pers["ctx"]
            ht_bf = lambda t: ttnn.from_torch((t if t.dtype == torch.bfloat16 else t.float()).contiguous(),
                                              layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
            ttnn.copy_host_to_device_tensor(ht_bf(torch.cat(s_in_l, dim=0)), slot_ctx["s_inputs"])
            ttnn.copy_host_to_device_tensor(ht_bf(torch.cat(af_l, dim=0)), slot_ctx["atom_feats"])
            ttnn.copy_host_to_device_tensor(ht_bf(torch.cat(cos_l, dim=0)), slot_ctx["cos"])
            ttnn.copy_host_to_device_tensor(ht_bf(torch.cat(sin_l, dim=0)), slot_ctx["sin"])
            ttnn.copy_host_to_device_tensor(ht_bf(sc_b), slot_ctx["scatter_m"])
            if not use_gather_emb:
                ttnn.copy_host_to_device_tensor(ht_bf(torch.cat(ga_l, dim=0)), slot_ctx["gather_g"])
            ttnn.copy_host_to_device_tensor(ht_bf(torch.cat(val_l, dim=0)), slot_ctx["valid"])
            if need_km:
                ttnn.copy_host_to_device_tensor(ht_bf(torch.cat(km_l, dim=0)), slot_ctx["key_mask"])
            if ti_l:
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(torch.cat(ti_l, dim=0).unsqueeze(0).contiguous(),
                                    layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint32),
                    slot_ctx["tok_idx_u32"])
            if sp_buf is not None and slot_ctx["scatter_starts"] is not None:
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(sp_buf, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
                    slot_ctx["scatter_starts"])
            bias_all = ttnn.concat([bd.bias for bd in bands], dim=1) if B > 1 else bands[0].bias
            ttnn.copy(bias_all, slot_ctx["band"].bias)
            if B > 1:
                ttnn.deallocate(bias_all)
            for bd in unique_bands:
                bd.deallocate()
            ttnn.copy(z_b, slot_ctx["z"])
            ttnn.deallocate(z_b)
            dmm._ctx = slot_ctx
            self._refresh_persist_caches(slot_ctx)
            self._trace = pers["trace"]
        else:
            band_b = concat_swa_windows(bands)
            if B > 1:
                for bd in unique_bands:
                    bd.deallocate()
            tok_idx_u32 = (ttnn.from_torch(torch.cat(ti_l, dim=0).unsqueeze(0).contiguous(),
                                           layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, dtype=ttnn.uint32)
                           if ti_l else None)
            scatter_starts = (ttnn.from_torch(sp_buf, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                              device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                              if sp_buf is not None else None)
            s_in_b = ft(torch.cat(s_in_l, dim=0))
            dmm._ctx = dict(
                s_inputs=s_in_b,
                s_base=dmm.conditioning.prepare_s_base(s_in_b),
                atom_feats=ft(torch.cat(af_l, dim=0)),
                cos=ft(torch.cat(cos_l, dim=0)),
                sin=ft(torch.cat(sin_l, dim=0)),
                band=band_b,
                scatter_m=ft(sc_b),
                gather_g=None if use_gather_emb else ft(torch.cat(ga_l, dim=0)),
                valid=ft(torch.cat(val_l, dim=0)),
                key_mask=ft(torch.cat(km_l, dim=0)) if need_km else None,
                tok_idx_u32=tok_idx_u32,
                scatter_starts=scatter_starts,
                scatter_kspan=scatter_kspan,
                z=z_b,
            )
            if use_persist:
                pers = {"key": slot_key, "ctx": dmm._ctx, "trace": None, "edm": None}
        ref_mask_b = torch.cat(rm_l, dim=0)
        sigma2 = sigma * sigma
        r_tmp = torch.empty((B, Na, 3), dtype=torch.float32)
        r_buf_f32 = torch.zeros((B, Na, 6), dtype=torch.float32)
        r_buf_bf16 = torch.zeros((B, Na, 6), dtype=torch.bfloat16)
        n_cache = {}
        n_host_cache = {}

        def denoise(x_noisy, t_hat):
            after = getattr(denoise, "_after_submit", None)
            if isinstance(t_hat, (int, float)):
                t_val = float(t_hat)
                t2 = t_val * t_val
                denom = math.sqrt(t2 + sigma2)
                n_raw = n_cache.get(t_val)
                if n_raw is None:
                    tn = 0.25 * math.log(max(t_val / sigma, 1e-20))
                    row = torch.cos((2.0 * math.pi) * (tn * self._fw + self._fb)).float()
                    n_raw = row.unsqueeze(0).expand(B, -1).contiguous()
                    n_cache[t_val] = n_raw
                tr = getattr(self, "_trace", None)
                n_host = None
                r_host = None
                torch.div(x_noisy, denom, out=r_tmp)
                if tr is not None:
                    use_rm = bool(tr.get("rm"))
                    nk = (t_val, use_rm)
                    n_host = n_host_cache.get(nk)
                    if n_host is None:
                        if use_rm:
                            n_host = ttnn.from_torch(n_raw.to(torch.bfloat16).contiguous(), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16)
                        else:
                            n_host = ttnn.from_torch(n_raw, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
                        n_host_cache[nk] = n_host
                    if use_rm:
                        r_buf_bf16[:, :, :3].copy_(r_tmp)
                        r_host = ttnn.from_torch(r_buf_bf16, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16)
                        r_input = r_buf_f32
                    else:
                        r_buf_f32[:, :, :3].copy_(r_tmp)
                        r_input = r_buf_f32
                        r_host = ttnn.from_torch(r_buf_f32, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
                else:
                    r_buf_f32[:, :, :3].copy_(r_tmp)
                    r_input = r_buf_f32
                r_update = self._step(n_raw, r_input, after_submit=after, n_host=n_host, r_host=r_host)
                inv_s2t2 = 1.0 / (sigma2 + t2)
                c_skip = sigma2 * inv_s2t2
                c_out = (sigma * t_val) / denom
                return torch.add(x_noisy * c_skip, r_update, alpha=c_out)
            t = torch.as_tensor(t_hat, dtype=torch.float32).reshape(-1)
            if t.numel() == 1:
                t = t.expand(x_noisy.shape[0])
            t_noise = 0.25 * torch.log((t / sigma).clamp(min=1e-20))
            n_raw = torch.cos(2.0 * math.pi * (t_noise[:, None] * self._fw[None, :] + self._fb[None, :])).float()
            denom = torch.sqrt(t * t + sigma2)
            r_noisy = x_noisy / denom[:, None, None]
            r_input = torch.cat([r_noisy, torch.zeros_like(r_noisy)], dim=-1)
            r_update = self._step(n_raw, r_input.float(), after_submit=after)
            t2 = t * t
            out = (sigma2 / (sigma2 + t2))[:, None, None] * x_noisy
            return out + ((sigma * t) / torch.sqrt(sigma2 + t2))[:, None, None] * r_update

        denoise._supports_overlap = True
        denoise._after_submit = None

        kept = False
        try:
            if use_edm_fused:
                coords = self._sample_edm_device_fused(B, Na, ref_mask_b, steps, seeds,
                                                       persist_slot=pers if use_persist else None)
                if use_persist and pers is not None and pers.get("edm") is not None and self._persist_caches_ready():
                    self._persist = pers
                    kept = True
            elif use_edm_dev:
                coords = self._sample_edm_device(B, Na, ref_mask_b, steps, seeds,
                                                 persist_slot=pers if use_persist else None)
                if use_persist and pers is not None and pers.get("edm") is not None and self._persist_caches_ready():
                    self._persist = pers
                    kept = True
            else:
                coords = sample_structure(denoise, Na, ref_mask_b, steps=steps,
                                          sigma_data=sigma, seeds=seeds)
                if use_persist and self._trace is not None and self._persist_caches_ready():
                    pers["trace"] = self._trace
                    self._persist = pers
                    kept = True
            return [coords[b:b + 1, :items[b]["N"], :] for b in range(B)]
        finally:
            if not kept:
                self._persist = None
                if pers is not None and pers.get("edm") is not None:
                    edm_d = pers["edm"]
                    ttnn.synchronize_device(dev)
                    if edm_d.get("tid") is not None:
                        ttnn.release_trace(dev, edm_d["tid"])
                    for v in edm_d.get("bufs", ()):
                        if v is not None:
                            try:
                                ttnn.deallocate(v)
                            except Exception:
                                pass
                self._release_trace()
                dmm.release_cache()
            else:
                self._trace = None

    def release(self):
        if getattr(self, "_persist", None) is not None:
            self._release_persist()
        self.module._ctx = getattr(self, "_base", {}) or {}
        self.module.release_cache()
        self._base = self._ref_mask = None


# ===========================================================================
# Distogram head
# ===========================================================================


class DistogramHead(Module):
    """Plain pair->bins linear. Symmetrizing z is the caller's job: the reference
    forward passes `z + z.transpose(-2, -3)` in, so this module must not do it again."""

    def __init__(self, state_dict: Weights, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        self.w = self.torch_to_tt("weight")
        self.b = self.torch_to_tt("bias", transform=_ROW)

    def __call__(self, z: ttnn.Tensor) -> ttnn.Tensor:
        return _lin4d(self._lin, z, self.w, bias=self.b)


class DistogramHeadModel(TorchWrapper):
    def _create_module(self, weights: WeightScope) -> DistogramHead:
        return DistogramHead(weights, self.compute_kernel_config)

    def forward(self, z):
        return self._to_torch(self.module(self._from_torch(z)))

