"""AlphaFold2 on ttnn: the blocks that are AF2's and nobody else's.

Serves `model_1_ptm` and AF2-multimer_v3 from one set of classes. The two variants run the same
ops at the same widths on card and differ by two orderings: multimer_v3 folds the outer product
mean into the pair before the row attention reads it, and its template pair stack runs the
multiplications before the attentions where the monomer's runs the attentions first. Everything
else that separates them -- the 73-channel relative encoding, the nine summed template feature
embeddings, the backbone unit vectors -- is host featurisation, in `af2_reference.py`.


Everything AF2 shares with the four models already in `tenstorrent.py` -- the triangle
multiplication, the triangle attention, the outer product mean -- is that module's class, driven
through its constructor flags. What lives here is what AF2 does differently:

* `ReluTransition`. Every other model in the repo has a SwiGLU transition; AF2 has LayerNorm,
  linear, ReLU, linear. One caller, so it does not belong on a hot shared file.
* `AF2PairBlock`. AF2's pair track in AF2's order, with no single representation and no
  attention-pair-bias. It deliberately does NOT subclass `PairformerLayer`: fitting AF2 into
  that class needs three new constructor hooks (transition class, transition scope, bias
  plumbing) on a class four other models run through, and the reuse would end at the MSA track,
  which `PairformerLayer` does not model at all.
* `AF2Attention`. The MSA track's two attention users in one class. Its row variant is the
  shared `TriangleAttention` with the bias taken from a second tensor through a second
  LayerNorm, and its column variant softmaxes over the MSA depth, which needs a compute kernel
  config the shared fp32-softmax helper does not pass.
* `AF2EvoformerBlock`. `AF2PairBlock` plus the MSA track and the outer product mean.

The reference is `tt_bio/af2_reference.py`, scored against a captured JAX run by
`scripts/af2_port/tap_gate.py`. This file is scored against the reference's own activations by
`scripts/af2_port/device_gate.py`.

**The masks.** AF2 builds `mask_2d = seq_mask[:, None] * seq_mask[None, :]`, so a masked fold
arrives as an outer product and never as an arbitrary matrix. That is what makes the shared
triangle multiplication usable: it masks the `a` half of the fused projection alone
(`tenstorrent.py:7326`) where AF2 masks both halves before the split
(`af2_reference.py:242`), and on an outer-product mask the two are the same number on every
real residue pair. `af2_pair_masks` carries the algebra and the guard that keeps it true. An
all-ones mask still takes the None path, so every fold PXDesign runs today is unchanged.
"""
from __future__ import annotations

import collections
import functools
import hashlib
import os

import torch
import ttnn

from .af2_reference import AF2Model, load_af2_model
from .envflags import env_flag
from .tenstorrent import (
    CORE_GRID_MAIN,
    PAIR_ROW_BLOCK,
    Module,
    OuterProductMean,
    TriangleAttention,
    TriangleMultiplication,
    Weights,
    _fp32_softmax_attention,
    _pair_bias_from_z,
    _tri_att_sdpa_hifi,
    _PAIR_L1_CONSUMER_RESERVE,
    _l1_fits,
    _padded_bytes,
    _residual_update_memory_config,
    capture_trace,
    host_f64_softmax_site,
    batched_matmul,
    get_device,
    is_wormhole,
    model_levers,
    precise_fidelity,
    trace_region_size,
    under_levers,
)

# The pair-track shape constants of `model_1_ptm`, from the checkpoint's own config
# (`scripts/af2_port/af2ig_model_config.json`).
C_Z = 128
TRI_MUL_HIDDEN = 128
TRI_ATT_HEADS = 4
TRI_ATT_HEAD_DIM = 32
PAIR_TRANSITION_FACTOR = 4
MSA_ATT_HEADS = 8
MSA_ATT_HEAD_DIM = 32

# The template pair stack's own dims, read off `template.pair_stack.0.` in the checkpoint:
# `tri_att_start.linear.weight (4, 64)` is 4 heads and `linear_q.weight (64, 64)` is 4 x 16.
# Every other width in the block is inferred from the weights by the ops themselves.
TEMPLATE_TRI_ATT_HEADS = 4
TEMPLATE_TRI_ATT_HEAD_DIM = 16

#: The three pair stacks `AF2DeviceModel.triatt_fused` can send to the fused SDPA. The template's
#: two blocks are separable from the 52 trunk ones because they are a different `head_dim` (16
#: against 32, both padded to a 32-channel tile) on a tensor the trunk never sees.
TRIATT_FUSED_STACKS = ("extra_msa", "evoformer", "template")

#: The named arms `scripts/af2_port/*.py --triatt-fused` offers, so three scripts cannot drift
#: into three spellings of the same configuration. `trunk` is the fallback the accuracy verdict
#: prices if `all` flips a design: the lever where pass 8 measured it, template left materialised.
TRIATT_FUSED_ARMS = {
    "inherit": None,
    "none": frozenset(),
    "trunk": frozenset({"extra_msa", "evoformer"}),
    "all": frozenset(TRIATT_FUSED_STACKS),
}

# Row-block the MSA row attentions pair bias once LN(pair) would be the biggest tensor in the
# block. It is 11 MB at 208 tokens and 184 MB at 848, and the norm is row-local.
PAIR_BIAS_ROWBLOCK_BYTES = 128 * 2 ** 20

# Row-block the transition once its hidden activation would be the biggest tensor in the block.
# `factor` is 4, so the hidden is 4 pair tensors; at 208 tokens that is 88 MB and fits, and the
# block is row-local (LayerNorm over channels, two matmuls over channels), so blocking changes
# nothing a row computes.
# 128 MiB, not the 256 MiB this started at: at 480 tokens the hidden is 225 MiB and so ran as one
# allocation, and that single request is what a 12 GiB Wormhole chip fails in the BindCraft 2
# Evoformer backward while it still holds 12.49 of 12.885 GB (`state/spd-bc2.md`, the 480 rung of
# the Wormhole size ladder). Tokens 352-512 block now; 224 and below are unchanged either way.
TRANSITION_ROWBLOCK_BYTES = int(os.environ.get("TT_BIO_TRANSITION_ROWBLOCK_BYTES", 128 * 2 ** 20))
# The transition's normed input and its 4x-wide hidden in L1 when the grid has room, so fc1 and fc2
# read them on chip instead of a DRAM round trip. Same arithmetic, so bit-exact; never under a tape
# (`_l1_fits` declines there), so a BindCraft 2 round is unchanged.
TRANSITION_L1 = env_flag("TT_BIO_AF2_TRANSITION_L1", False)
# The whole transition as one program (`pair_swiglu_ws.pair_relu`): LayerNorm, fc1 + bias, ReLU, fc2 + bias with
# both weights resident in L1, so x is read once, the output written once, and the normed x and the 4x-wide hidden
# never reach DRAM. Under a tape only with the `pair_relu` entry installed (TT_BIO_TAPED_KERNELS): the node saves x
# alone and its backward is `pair_relu_bw` (pre-activation recomputed in L1) then `lnbw.layer_norm_bw`. AF2-IG at 195
# tokens: Evoformer -0.12 s on Wormhole, -0.10 s on p150a, structure within 0.03 A of the composed path.
TRANSITION_WS = env_flag("TT_BIO_AF2_TRANSITION_WS", True)
# The transition's residual add inside that program (`pair_relu(resid=x, keep_x=True)`): `x + f(x)` summed in float32
# and rounded once, so the update is never written and the residual add is not a pass of its own. Not bit-identical
# to the update rounded to bfloat16 and then added, so `bindcraft2.fast_round` arms it on Blackhole and a plain
# AF2 fold leaves it off.
TRANSITION_RES = env_flag("TT_BIO_AF2_TRANSITION_RES", False)
# Hand the pair representation from the extra-MSA stack straight to the Evoformer stack as a
# device tensor, instead of downloading it and uploading the same bytes back. `AF2Model.forward`
# does not touch `pair` between the two calls -- it only concatenates the template torsion rows
# onto the MSA -- so this moves no arithmetic and is bit-exact by construction. Device A/B on
# .114 WH 2026-10-12 (off / on / off2 x 3 inputs, AICLK 1000): coords_sha16 identical on every
# input, extra-MSA stage 0.41-0.44 -> 0.36 s and Evoformer 4.136 -> 4.09 s per fold.
PAIR_ON_CARD = env_flag("TT_BIO_AF2_PAIR_ON_CARD", True)
# The triangle multiplications' output tail with the dropped residual as one T2CM kernel in the
# forwards a tape does not record (`AF2PairBlock._pair_op`). Off outside a BindCraft 2 round on
# Blackhole (`bindcraft2._FAST_ROUND`): with it and GIN_BIASED on, AF2-IG's trunk misses its i_ptm bar.
_AF2_T2CM = env_flag("TT_BIO_AF2_T2CM", False)
# The MSA column attention at depth 2 in closed form (`AF2Attention._column_depth2`). With two keys
# the softmax is a sigmoid of the logit gap, so the attention is elementwise in the MSA's own
# [rows, n, c] layout: no permutes, and no 2-row axis padded to a 32-row tile. Depth 2 is every
# BindCraft 2 round and every AF2-IG fold (the query row plus one template torsion row).
COL_DEPTH2 = env_flag("TT_BIO_AF2_COL_DEPTH2", True)
# The MSA row attention through the fused SDPA the triangle attention uses (`AF2Attention._row_sdpa`):
# scores, bias, softmax and the value product as one program, and under a tape one backward program
# (`triatt_bw`) where the composed fp32 chain runs about nine and eighteen. Not bit-identical to that
# chain. Off here; `bindcraft2._FAST_ROUND` arms it, where BindCraft 2's designs grade it.
ROW_SDPA = env_flag("TT_BIO_AF2_ROW_SDPA", False)


#: The op classes `scripts/af2_port/tap_gate.py --substitute` moves to host torch, one class per
#: run. A class is every attribute running the same arithmetic, so both triangle-multiplication
#: directions are one class and both triangle attentions are another. `all` is the control: with
#: every op substituted the device blocks only carry the residual adds, so the arm has to
#: reproduce the torch trunk's error growth or the instrument is not measuring what it claims.
SUBSTITUTION_CLASSES = {
    "trimul": ("tri_mul_out", "tri_mul_in"),
    "triatt": ("tri_att_start", "tri_att_end"),
    "msa_row": ("msa_row_attn",),
    "msa_col": ("msa_col_attn",),
    "transitions": ("pair_transition", "msa_transition"),
    "opm": ("opm",),
}
SUBSTITUTION_CLASSES["all"] = tuple(
    name for names in list(SUBSTITUTION_CLASSES.values()) for name in names)


def _to_card(t: torch.Tensor, device) -> ttnn.Tensor:
    return ttnn.from_torch(t.unsqueeze(0).to(torch.bfloat16), layout=ttnn.TILE_LAYOUT,
                           device=device, dtype=ttnn.bfloat16)


def _to_host(t: ttnn.Tensor, dtype: torch.dtype, shape: tuple | None = None) -> torch.Tensor:
    """Back to host torch, leading ones squeezed down to `shape`'s rank (to rank 3 without one)."""
    x = torch.Tensor(ttnn.to_torch(t))
    while x.dim() > (3 if shape is None else len(shape)) and x.shape[0] == 1:
        x = x.squeeze(0)
    assert shape is None or tuple(x.shape) == tuple(shape), f"device gave {tuple(x.shape)}, want {shape}"
    return x.to(dtype)


def _host_twins(block, msa_mask: torch.Tensor, pair_mask: torch.Tensor) -> dict:
    """Each substitutable op's reference module, curried with the masks the reference takes.

    The ttnn blocks take their masks as two prepared tensors (`af2_pair_masks`) and
    `af2_reference` takes the one `mask_2d` they were built from, so the currying is where the
    two signatures meet.
    """
    return {
        "tri_mul_out": lambda z: block.tri_mul_out(z, pair_mask),
        "tri_mul_in": lambda z: block.tri_mul_in(z, pair_mask),
        "tri_att_start": lambda z: block.tri_att_start(z, pair_mask),
        "tri_att_end": lambda z: block.tri_att_end(z, pair_mask),
        "pair_transition": lambda z: block.pair_transition(z),
        "msa_row_attn": lambda m, z: block.msa_row_attn(m, msa_mask, z),
        "msa_col_attn": lambda m: block.msa_col_attn(m, msa_mask),
        "msa_transition": lambda m: block.msa_transition(m),
        "opm": lambda m: block.opm(m, msa_mask),
    }


#: AF2's masked-logit constant (`modules.py`: `1e9 * (mask - 1)`), shared by the pair track's key
#: bias and `AF2EvoformerBlock._mask_biases`.
MASK_LOGIT_BIAS = 1e9


def af2_pair_masks(mask_2d: torch.Tensor,
                   device=None) -> tuple[ttnn.Tensor, ttnn.Tensor] | tuple[None, None]:
    """`mask_2d` -> the two tensors `AF2PairBlock` takes, or `(None, None)` if it is all ones.

    AF2 builds `mask_2d = seq_mask[:, None] * seq_mask[None, :]`, so it is an OUTER PRODUCT of a
    0/1 vector. Everything below rests on that, and the assert is what keeps it honest.

    *The multiply.* AF2 masks the fused projection before the split -- `mask * p_in(x)`, both
    halves (`af2_reference.py:242`) -- and `TriangleMultiplication` masks the `a` half alone
    (`tenstorrent.py:7326`, and its own comment at :7155 says so). On an outer-product mask the
    two are the same number on every real pair: masking both gives
    `s_i s_j sum_k s_k a_ik b_jk` and masking `a` gives `s_i sum_k s_k a_ik b_jk`, equal wherever
    `s_j = 1`, and the padded `k` is killed by `a`'s own mask in either. They differ only on
    masked rows and columns, which nothing downstream reads: the padded key `j` is removed by the
    bias below, the padded MSA column by `AF2EvoformerBlock._mask_biases`, and the padded
    residue pair by `AF2MaskedOuterProductMean`. Measured in float64 on both directions,
    max |difference| 0.0 over the real block (`perf/bcx_mask/one_sided_algebra.json`). So this
    port needs no both-halves triangle multiplication, and the shared class stays shared.

    *The key bias.* AF2's triangle attention adds `1e9 * (mask_2d - 1)` per query row
    (`af2_reference.py:262`). This returns `1e9 * (seq_mask - 1)` broadcast over the query axis
    instead: `[1, 1, 1, n]` against `[n, 1, 1, n]`, the same numbers on every real row, and the
    rows where they differ are the masked queries whose output nothing reads. The pair mask is
    the outer product and not the 1-D mask for the reason `token_axis.py:420` records.
    """
    assert mask_2d.dim() == 2 and mask_2d.shape[0] == mask_2d.shape[1], mask_2d.shape
    if bool((mask_2d == 1).all()):
        return None, None
    seq = torch.diagonal(mask_2d).float()
    assert bool(((seq == 0) | (seq == 1)).all()), "mask_2d's diagonal is not 0/1"
    assert torch.equal(mask_2d.float(), seq[:, None] * seq[None, :]), (
        "AF2's mask_2d is an outer product of seq_mask; the `a`-half triangle multiplication is "
        "only exact on one, so a general pair mask needs the both-halves form written first")
    up = lambda t: ttnn.from_torch(t.to(torch.bfloat16), layout=ttnn.TILE_LAYOUT,
                                   device=device or get_device(), dtype=ttnn.bfloat16)
    return (up(mask_2d.float().unsqueeze(0)),
            up(((seq - 1.0) * MASK_LOGIT_BIAS).reshape(1, 1, 1, -1)))


def compute_kernel_config() -> ttnn.DeviceComputeKernelConfig:
    """The repo's trunk kernel config: HiFi4 (HiFi3 under `tenstorrent.PRECISE_HIFI3`) with an fp32
    accumulator, per part."""
    device = get_device()
    cls = (ttnn.types.WormholeComputeKernelConfig
           if device.arch() == ttnn.Arch.WORMHOLE_B0
           else ttnn.types.BlackholeComputeKernelConfig)
    return cls(math_fidelity=precise_fidelity(), math_approx_mode=False,
               fp32_dest_acc_en=True, packer_l1_acc=True)


class ReluTransition(Module):
    """AF2's `Transition`: LayerNorm, linear, ReLU, linear, all three with a bias.

    The ReLU is fused into the first matmul's pack, so the expanded hidden is written once.
    """

    def __init__(self, state_dict: Weights,
                 compute_kernel_config: ttnn.DeviceComputeKernelConfig):
        super().__init__(state_dict, compute_kernel_config)
        self.norm_weight = self.torch_to_tt("norm.weight")
        self.norm_bias = self.torch_to_tt("norm.bias")
        self.fc1_weight = self.torch_to_tt("fc1.weight")
        self.fc1_bias = self.torch_to_tt("fc1.bias")
        self.fc2_weight = self.torch_to_tt("fc2.weight")
        self.fc2_bias = self.torch_to_tt("fc2.bias")
        self._ws_weights = self._ws_bw = None

    def residual(self, x: ttnn.Tensor) -> ttnn.Tensor | None:
        """`x + self(x)` as one program in a new tensor (`TRANSITION_RES`), or None where it does not serve."""
        return self._ws(x, residual=True) if TRANSITION_WS and TRANSITION_RES else None

    def _ws(self, x: ttnn.Tensor, residual: bool = False) -> ttnn.Tensor | None:
        """The transition as one `pair_relu` program, or None where it does not serve."""
        from . import ops
        from . import pair_swiglu_ws as W
        if ops.declines_under_tape("pair_relu") and ops.recording():
            return None
        w = self.weights
        if self._ws_weights is None:
            self._ws_weights = W.relu_weights(w["fc1.weight"].t(), w["fc1.bias"], w["fc2.weight"].t(),
                                              w["fc2.bias"], self.device)
        if ops.recording() and self._ws_bw is None:
            self._ws_bw = W.relu_bw_weights(w["fc1.weight"].t(), w["fc2.weight"].t(), self.device)
        w1, b1, w2, b2 = self._ws_weights
        ln = (self.norm_weight, self.norm_bias)
        if not W.relu_eligible(x, w1, w2, ln, resid=x if residual else None):
            return None
        return W.pair_relu(x, w1, b1, w2, b2, fidelity=self.compute_kernel_config.math_fidelity,
                           ln=ln + (1e-5,), bw_weights=self._ws_bw, **({"resid": x, "keep_x": True} if residual else {}))

    def _rows(self, x: ttnn.Tensor) -> ttnn.Tensor:
        if TRANSITION_L1:
            from .size_limits import is_alloc_refusal
            try:
                return self._rows_at(x, True)
            except RuntimeError as exc:
                # A refusal, or circular buffers that clash with what L1 already holds: both
                # throw before anything runs, so the DRAM form below recomputes cleanly.
                if not (is_alloc_refusal(exc) or "clash" in str(exc)):
                    raise
        return self._rows_at(x, False)

    def _rows_at(self, x: ttnn.Tensor, l1: bool) -> ttnn.Tensor:
        shape = [int(d) for d in x.shape]
        hidden = shape[:-1] + [int(self.fc1_weight.shape[-1])]
        xn_mc = _residual_update_memory_config(shape, x.dtype) if l1 else None
        h_mc = (_residual_update_memory_config(hidden, ttnn.bfloat16) if l1 else None) \
            or ttnn.DRAM_MEMORY_CONFIG
        xn = ttnn.layer_norm(
            x, weight=self.norm_weight, bias=self.norm_bias, epsilon=1e-5,
            compute_kernel_config=self.compute_kernel_config, memory_config=xn_mc,
        )
        try:
            h = self._lin(xn, self.fc1_weight, bias=self.fc1_bias, activation="relu",
                          memory_config=h_mc)
        except RuntimeError:
            ttnn.deallocate(xn)
            raise
        ttnn.deallocate(xn)
        try:
            return self._lin(h, self.fc2_weight, bias=self.fc2_bias,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
        finally:
            ttnn.deallocate(h)

    def __call__(self, x: ttnn.Tensor) -> ttnn.Tensor:
        if TRANSITION_WS and (out := self._ws(x)) is not None:
            return out
        shape = [int(d) for d in x.shape]
        hidden_bytes = 1
        for d in shape[:-1]:
            hidden_bytes *= d
        hidden_bytes *= int(self.fc1_weight.shape[-1]) * 2
        if hidden_bytes <= TRANSITION_ROWBLOCK_BYTES:
            return self._rows(x)
        rows = shape[-3]
        blocks = [self._rows(x[:, s:min(s + PAIR_ROW_BLOCK, rows)])
                  for s in range(0, rows, PAIR_ROW_BLOCK)]
        out = ttnn.concat(blocks, dim=-3)
        for b in blocks:
            ttnn.deallocate(b)
        return out


def sigmoid_gate(x: ttnn.Tensor, gate: ttnn.Tensor, wide: bool) -> ttnn.Tensor:
    """`x * sigmoid(gate)`, owning `gate`. `wide` takes the sigmoid in float32.

    The SFPU's bfloat16 sigmoid disagrees with torch's on 10.38% of elements at 1.77e-03 rms
    relative; taking it in float32 and narrowing once is bit-identical to torch at 0 of 5,537,792
    (`scripts/af2_port/eltwise_rounding_probe.py`). Unlike the residual add the disagreement is
    not one-sided -- 46.2% of it grows the magnitude -- so it compounds as a random walk rather
    than linearly, which is why it survived the residual fix as a residue no single op class
    owned. Measured, and it is a regression: see `AF2Attention.rne_sigmoid`. Kept as the
    instrument that says so.
    """
    if not wide:
        out = ttnn.multiply_(x, gate, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
        ttnn.deallocate(gate)
        return out
    prob = ttnn.typecast(gate, ttnn.float32)
    ttnn.deallocate(gate)
    prob = ttnn.sigmoid(prob)
    narrow = ttnn.typecast(prob, ttnn.bfloat16)
    ttnn.deallocate(prob)
    out = ttnn.multiply_(x, narrow)
    ttnn.deallocate(narrow)
    return out


_O, _G_O = frozenset({"o"}), frozenset({"g", "o"})


class AF2PairBlock(Module):
    """AF2's pair track: two triangle multiplications, two triangle attentions, a transition.

    `evoformer_order=False` is the template pair stack, which runs the attentions before the
    multiplications (`modules.py:212-241` against `modules.py:1330-1356`).

    `fused_hifi` picks which attention kernel serves that fp32 softmax: `None` follows the
    process-wide `TT_BIO_TRIATT_FUSED_HIFI`, a bool pins this block. `AF2DeviceModel.triatt_fused`
    is what sets it per stack, and says why AF2 does not use the variable.

    `scale_pair_bias=False, fp32_softmax=True` on both attentions, which is openfold3's
    combination for the identical reference convention: AF2 wants `softmax(qk / sqrt(d) + b)` with
    the pair bias raw (`af2_reference.Attention._attend`), and the fp32-softmax path adds it raw
    after scaling the logits. The two flags are coupled, measured on card at Evoformer block 0
    against the reference's own activations (rms against the torch bf16 arm, with the torch fp32
    arm on the same input as the envelope):

        arm                                  tri_att_start   tri_att_end
        fused SDPA, bias unscaled                  9.0x           53x
        fused SDPA, bias pre-scaled by sqrt(d)     9.0x          21.3x
        fp32 softmax, bias raw                     2.75x          2.78x

    The fused SDPA computes `softmax(scale * (qk + attn_mask))`, so an unscaled bias arrives
    sqrt(32) = 5.66x too flat -- that is the 53x column. Pre-scaling fixes the convention but
    leaves the softmax reduction in bfloat16, and at AF2's 4-head pair bias that alone is worth
    3.4-7.7x. The fused triangle-attention kernel (K2) is bit-identical on this shape either way,
    so it is not implicated.

    `gated_move=False` because the fused chunk+gate forward move takes no bias.
    """

    #: Op attribute names whose ttnn output is replaced, in chain, by the host-torch twin's.
    #: `AF2DeviceModel._install_substitution` sets it together with `host_ops`; a fold leaves it
    #: empty and pays nothing for it.
    substitute: frozenset = frozenset()

    #: `(download, upload, twins)`, the bridge a substituted op crosses.
    host_ops: tuple | None = None

    #: Op attribute names dropped entirely: the op does not run and its residual add becomes the
    #: identity. `substitute` is the wrong instrument for a COST screen because it moves an op to
    #: host torch, so a leg measures `host_X - device_X` rather than `device_X`. This one measures
    #: the device cost of the op class plus the one residual add that carries it. It is
    #: arithmetically wrong on purpose -- a leg times synthetic inputs and makes no accuracy claim,
    #: the same convention `trunk_timing.py` ships -- and, like `substitute`, a fold leaves it
    #: empty. Set by `scripts/af2_port/fold_timing.py --skip`.
    skip: frozenset = frozenset()

    #: Route every residual add through float32 so the bfloat16 result rounds ties to even, which
    #: is what torch and JAX do. `ttnn.add` breaks them away from zero and its bfloat16 datapath
    #: is narrower than float32, so it disagrees with the reference on 11.2% of elements at equal
    #: operand magnitudes -- 1 ulp each, 9 adds per Evoformer block, 432 over the stack
    #: (`scripts/af2_port/residual_add_probe.py`). On by default because it is the whole of this
    #: trunk's error growth: it takes the four-recycle device leg from 52 failed taps of 94 and
    #: 0.084555 of i_pTM to 9 and 0.002605, and costs 0.42 s over four trunk passes.
    rne_residual = True

    #: Where the two float32 temporaries live. They are twice the width of the bfloat16 pair, and
    #: inheriting its memory config puts them in L1 with it: at 512 tokens the bfloat16 pair fits
    #: (64 MB) and its float32 copy does not (128 MB across 130 banks, 943 KB free per bank), so
    #: the trunk OOMs at a length it runs at with the fix off, and runs again at 848 where the
    #: bfloat16 pair is itself too big for L1. DRAM has room at every length and the arithmetic
    #: does not depend on where the operands sit, so the temporaries go there and the result
    #: comes back to whatever memory config the input arrived in.
    rne_wide_dram = True

    #: Run the whole wide residual as ONE kernel instead of four ttnn calls. Same function --
    #: `tt_bio/rne_add.py` is graded bit-exact against `round_rne_bf16(exact_sum)` in float64 on
    #: random pairs, a 256x operand ratio and real ties -- at 6 B/element instead of 30, which is
    #: 398 GB and ~1.41 s of BindCraft 2's composed round (`state/perf10/bcx-CALLS.md` leg 3).
    #: AF2-IG on a Wormhole chip: digests identical on all three PD-L1 fixtures, 0.5-0.7 s less per
    #: complex at 195 tokens. Under a tape it also needs `rne_add`'s entry in TT_BIO_TAPED_KERNELS;
    #: without it `rne_add.eligible` declines and the four calls run.
    rne_kernel = True

    #: Ride linear_g.bias inside the triangle attentions' gate matmul as well as linear_o.bias, one
    #: rounding instead of a matmul then a 225 us row-broadcast add at 1x195x195x128. Read at call
    #: time because `bindcraft2.fast_round()` re-arms it per round (off on Wormhole, where the
    #: gradient grade is unsettled). AF2-IG fold A/B off/on/off2 x 3 inputs (perf/spd/af2_flag_ab.sh):
    #: Wormhole 4.258 -> 4.160 s, faster than both off arms on every input; Blackhole 2.754 -> 2.711 s;
    #: CA RMSD to off <= 0.115 A. RF3 keeps its own separate add (`tenstorrent._bias_in_matmul`).
    tri_att_g_in_matmul = env_flag("TT_BIO_AF2_G_BIAS_IN_MATMUL", True)

    #: `run(step, *inputs)` that every residual step goes through, or None to call each one
    #: directly. `tt_bio.autograd.substep` is the one runner there is: it checkpoints each step
    #: inside a checkpointed block's recompute, so the block's backward holds one step's tape at
    #: a time rather than all nine. Set per block by `bindcraft2`'s lean memory mode.
    step_runner = None

    def _step(self, step, *inputs):
        run = self.step_runner
        return step(*inputs) if run is None else run(step, *inputs)

    def _residual(self, x: ttnn.Tensor, update: ttnn.Tensor | None) -> ttnn.Tensor:
        """`x + update`, and it owns `update`.

        The wide path is bit-identical to torch's bfloat16 add at every operand ratio measured,
        which the in-place `ttnn.add_` is not.

        `None` is a skipped op (see `skip`): there is no update, so the residual is the identity.
        """
        if update is None:
            return x
        if not self.rne_residual:
            out = ttnn.add_(x, update)
            ttnn.deallocate(update)
            return out
        config = x.memory_config()
        if self.rne_kernel:
            from . import rne_add as K
            if K.eligible(x, update, config):
                out = K.rne_add(x, update, memory_config=config)
                ttnn.deallocate(update)
                ttnn.deallocate(x)
                return out
        wide_config = ttnn.DRAM_MEMORY_CONFIG if self.rne_wide_dram else config
        wide = ttnn.typecast(x, ttnn.float32, memory_config=wide_config)
        other = ttnn.typecast(update, ttnn.float32, memory_config=wide_config)
        ttnn.deallocate(update)
        ttnn.deallocate(x)
        wide = ttnn.add_(wide, other)
        ttnn.deallocate(other)
        out = ttnn.typecast(wide, ttnn.bfloat16, memory_config=config)
        ttnn.deallocate(wide)
        return out

    def __init__(
        self,
        state_dict: Weights,
        compute_kernel_config: ttnn.DeviceComputeKernelConfig,
        head_dim: int = TRI_ATT_HEAD_DIM,
        n_heads: int = TRI_ATT_HEADS,
        evoformer_order: bool = True,
        fused_hifi: bool | None = None,
    ):
        super().__init__(state_dict, compute_kernel_config)
        self.evoformer_order = evoformer_order
        self.tri_mul_out = TriangleMultiplication(
            False, self.scope("tri_mul_out"), compute_kernel_config)
        self.tri_mul_in = TriangleMultiplication(
            True, self.scope("tri_mul_in"), compute_kernel_config)
        # `bias_in_matmul="o"` keeps linear_o.bias inside the output projection's matmul, which
        # is 9 failing taps at pcc 0.99690 against 13 at 0.99180 for a separate `ttnn.add_`. It is
        # named here rather than defaulted in the shared block because RF3 biases the same
        # projection and the same form costs it accuracy (state/pxdesign-af2ig-port.md, pass 21).
        # `l1_padded_plan=True` derives the fp32-softmax L1 block from the tile-padded token
        # extent, which is the extent the shard takes. AF2-IG's token counts are ragged at every
        # rung it runs (208/336/592/848 are all 16 mod 32), so the logical extent under-sizes the
        # plan and the block loses residency it has already paid for: 1.3621x on the 848 trunk
        # pass, bit-exact, `structure_sha16 cd80f8e274306706` unchanged. Named here rather than
        # defaulted in the shared block because the pairformer stacks share this class and were
        # priced with the lever off (state/pxdesign-af2ig-land.md, D2).
        # `ragged_m=True`: the swept qkv/gate matmul config at 195 tokens, -0.12 s/complex, CA RMSD
        # 0.0000 A; it moves OpenFold3/OpenBind digests, so it is not the shared default.
        self.tri_att_start = TriangleAttention(
            head_dim, n_heads, False, self.scope("tri_att_start"), compute_kernel_config,
            scale_pair_bias=False, fp32_softmax=True, fused_hifi=fused_hifi,
            bias_in_matmul="o", l1_padded_plan=True, softmax_site="af2.tri_att",
            ragged_m=True)
        self.tri_att_end = TriangleAttention(
            head_dim, n_heads, True, self.scope("tri_att_end"), compute_kernel_config,
            scale_pair_bias=False, fp32_softmax=True, fused_hifi=fused_hifi,
            bias_in_matmul="o", l1_padded_plan=True, softmax_site="af2.tri_att",
            ragged_m=True)
        self.pair_transition = ReluTransition(
            self.scope("pair_transition"), compute_kernel_config)

    @staticmethod
    def _dropped(name: str, update, drop):
        """AF2's dropout: the update, times its keep mask, before the residual add.

        `drop` is `{op name: mask}` for this block, built by the caller; a name with no entry
        has rate 0 and is left alone, which is every op outside the five AF2 draws for. The mask
        already carries the `1 / keep_rate` rescale and is broadcast over the axis
        `shared_dropout` shares it along, so this is one multiply rather than a full-sized mask:
        `(1, n, c)` against `(n, n, c)` for a `per_row` draw and `(n, 1, c)` for `per_column`
        (`modules.apply_dropout`, `broadcast_dim`).

        Under a tape `ttnn` is the proxy, so the multiply tapes itself and the backward is the
        same mask on the cotangent. The mask is a raw tensor and never a taped one, so it takes
        no gradient and the broadcast needs no reduction.

        The product lands where the update is unless that is L1 with no room for a second copy.
        `_residual_update_memory_config` sizes an L1 update for one pair tensor, and a tape
        keeps the update alive beside its masked copy, so at 576 tokens on a p300c (two 84.9 MB
        copies against 160.8 MB of L1) the multiply refused in the extra-MSA stack.
        """
        mask = None if drop is None else drop.get(name)
        if mask is None or update is None:
            return update
        if update.memory_config().buffer_type == ttnn.BufferType.L1 and not _l1_fits(
                2 * _padded_bytes(update.shape, 4 if update.dtype == ttnn.float32 else 2),
                1.0, _PAIR_L1_CONSUMER_RESERVE):
            return ttnn.multiply(update, mask, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.multiply(update, mask)

    def _residual_dropped(self, x, name: str, update, drop):
        """`_residual(x, _dropped(name, update, drop))`, in one kernel where `rne_add_masked`
        serves the mask (`TT_BIO_RNE_MASK`): the update is read once and the masked update is
        never written. Same function, rounded the way torch rounds each of the two steps."""
        mask = None if drop is None or update is None else drop.get(name)
        if mask is not None and self.rne_residual and self.rne_kernel:
            from . import rne_add as K
            config = x.memory_config()
            if K.masked_eligible(x, update, mask, config):
                out = K.rne_add_masked(x, update, mask, memory_config=config)
                ttnn.deallocate(update)
                ttnn.deallocate(x)
                return out
        return self._residual(x, self._dropped(name, update, drop))

    def _update(self, name: str, device, x: ttnn.Tensor,
                *args: ttnn.Tensor, **kw) -> ttnn.Tensor | None:
        """One op's residual update: from the card, or from its host-torch twin if substituted.

        The residual add stays on card either way, so a substitution changes exactly one op's
        arithmetic and nothing about how the block is chained. That is the whole point of the
        instrument: an isolated per-op screen scores an op against its own captured input and
        measures how much error it injects, while this one leaves the op in the chain and
        measures how fast the block's error grows with it swapped out.

        A skipped op has no update at all, which `_residual` turns into the identity.
        """
        if name in self.skip:
            return None
        if name not in self.substitute:
            return device(x, *args, **kw)
        down, up, twins = self.host_ops
        return up(twins[name](*[down(t) for t in (x, *args)]))

    def __call__(self, z: ttnn.Tensor, mask: ttnn.Tensor | None = None,
                 attn_mask: ttnn.Tensor | None = None, drop=None) -> ttnn.Tensor:
        self.tri_att_start.bias_in_matmul = self.tri_att_end.bias_in_matmul = (
            _G_O if self.tri_att_g_in_matmul else _O)
        order = [("tri_mul_out", lambda t, **kw: self.tri_mul_out(t, mask, **kw)),
                 ("tri_mul_in", lambda t, **kw: self.tri_mul_in(t, mask, **kw)),
                 ("tri_att_start", lambda t: self.tri_att_start(t, attn_mask)),
                 ("tri_att_end", lambda t: self.tri_att_end(t, attn_mask))]
        if not self.evoformer_order:
            order = order[2:] + order[:2]
        for name, device in order:
            z = self._step(lambda t, name=name, device=device: self._pair_op(t, name, device, drop), z)
        return self._step(lambda t: self._transition("pair_transition", self.pair_transition, t, drop), z)

    def _transition(self, name: str, transition: ReluTransition, x, drop=None):
        """`x + transition(x)`: one program where `ReluTransition.residual` serves it, else the update and its add."""
        plain = name not in self.skip and name not in self.substitute and (drop is None or drop.get(name) is None)
        if plain and (out := transition.residual(x)) is not None:
            ttnn.deallocate(x)
            return out
        return self._residual_dropped(x, name, self._update(name, transition, x), drop)

    def _pair_op(self, x, name: str, device, drop):
        """One pair op and its dropped residual. Under `TT_BIO_AF2_T2CM` a triangle multiplication is
        offered the residual (`TriangleMultiplication.fused_residual`); where its T2CM tail takes it,
        the op returns `x + mask * update` and `x` is freed here, as `_residual_dropped` frees it."""
        kw = {}
        if _AF2_T2CM and name in ("tri_mul_out", "tri_mul_in"):
            kw = {"fused_residual": (None if drop is None else drop.get(name),)}
            getattr(self, name).took_residual = False
        update = self._update(name, device, x, **kw)
        if kw and update is not None and getattr(self, name).took_residual:
            ttnn.deallocate(x)
            return update
        return self._residual_dropped(x, name, update, drop)
class AF2DeviceTemplatePairStack:
    """The template's two `PairBlock`s in ttnn: host torch in, host torch out.

    `AF2PairBlock` with `evoformer_order=False` -- the template runs the attentions before the
    multiplications -- at the template's own widths. It takes the same `mask_2d` the trunk does,
    through the same `af2_pair_masks`; the template's pair stack is the same four ops.

    It holds the device and the dtype, not the model's own `_up`/`_down`: a bound method here
    closes a reference loop through the model (model -> stack -> method -> model), and a trunk
    in a loop is freed only when the cyclic collector next runs, with all its device weights.
    BindCraft 2 evicts trunks a hundred times a trajectory, so they piled up on the card.
    """

    def __init__(self, blocks: list, device, dtype: torch.dtype):
        self.blocks, self.device, self.dtype = blocks, device, dtype

    def __call__(self, act: torch.Tensor, mask_2d: torch.Tensor) -> torch.Tensor:
        masks = af2_pair_masks(mask_2d)
        shape = tuple(act.shape)
        z = _to_card(act, self.device)
        for block in self.blocks:
            z = block(z, *masks)
        out = _to_host(z, self.dtype, shape)
        ttnn.deallocate(z)
        return out


class AF2Attention(Module):
    """AF2's MSA attention: row-wise with a pair bias, and column-wise, in one class.

    Both are `af2_reference.Attention` with a LayerNorm in front, and the two flags are exactly
    what the reference's two subclasses differ by:

    * `pair_bias` adds `linear(pair_norm(z))` to the logits. That is the only thing separating
      the row variant from the shared `TriangleAttention` -- its bias comes from a second tensor
      through a second LayerNorm instead of from its own input -- and it is why this class exists
      rather than a `bias_from=` hook on a class four other models run through.
    * `column` attends over the MSA depth axis instead of the residue axis.

    The softmax is the one place the two paths genuinely differ. The row softmax is L wide and
    takes `_fp32_softmax_attention` with the bias RAW (`bias_scale_inv=1.0`): AF2 scales q by
    `key_dim**-0.5` and adds the bias unscaled, so a raw bias handed to the fused SDPA arrives
    sqrt(32) = 5.66x too flat. The column softmax is only as wide as the MSA is deep, so its
    exp-sum sits in (1, depth] -- the regime where `ttnn.softmax` called without a compute kernel
    config loses up to 2.9e-2, and `_fp32_softmax_attention` passes none. The column path
    therefore writes its four ops out here with the config attached: 4.9e-4 instead of 2.9e-2 on
    a probability, measured by `scripts/af2_port/softmax_ckc_probe.py`. Fixing the shared helper
    instead would move shipped numbers on Boltz-2, Protenix-v2, OpenFold3 and ESMFold2.

    `msa_mask` is all ones for every fold this port serves, so AF2s `1e9 * (msa_mask - 1)` logit
    bias is identically zero and is not built. ttnn masks its own tile padding, so a sequence
    length that is not a multiple of 32 needs no mask either (measured: an explicit -1e9 fill is
    bit-identical).
    """

    #: Take the gating sigmoid in float32. OFF, and measured that way: widening it is
    #: bit-identical to torch per op and worse end to end, pair growth 1.0465 -> 1.0492 and the
    #: structure module 3.51e-03 -> 6.75e-03 of 1-pcc. The add's rounding is one-sided (100% of
    #: its disagreements grow the magnitude) so removing it removes a bias; the sigmoid's is
    #: not (46.2%), so removing it only redraws a random walk, and this draw landed worse. One
    #: probe column, `grew`, separates the two cases and it is the one to read.
    rne_sigmoid = False

    #: Derive the fp32-softmax L1 block from the tile-PADDED token extent, which is the extent
    #: the shard takes. On for AF2-IG, whose token counts are ragged at every rung it runs; see
    #: `AF2PairBlock.tri_att_start` for the measurement and `AF2DeviceModel.set_l1_padded_plan`
    #: for the arm. Only the row variant reads it -- the column softmax has no pair bias, so it
    #: never reaches `_fp32_softmax_attention` at all.
    l1_padded_plan = True

    def __init__(
        self,
        state_dict: Weights,
        compute_kernel_config: ttnn.DeviceComputeKernelConfig,
        n_heads: int = MSA_ATT_HEADS,
        head_dim: int = MSA_ATT_HEAD_DIM,
        pair_bias: bool = False,
        column: bool = False,
    ):
        super().__init__(state_dict, compute_kernel_config)
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.pair_bias = pair_bias
        self.column = column
        # Only the row variant reaches `_fp32_softmax_attention`; the column softmax has no
        # pair bias and takes the plain `ttnn.softmax` below, which no site flag gates.
        self._softmax_f64 = host_f64_softmax_site("af2.msa")
        self.scale_inv = head_dim**-0.5
        self.norm_weight = self.torch_to_tt("layer_norm.weight")
        self.norm_bias = self.torch_to_tt("layer_norm.bias")
        # One fused q/k/v weight, as `TriangleAttention.__init__` builds it. AF2s q/k/v are
        # `Projection`, so there is no bias to fuse. The key names the first of the three; the
        # transform argument is unused because the weight is a concatenation of all three.
        self.qkv_weight = self.torch_to_tt(
            "linear_q.weight",
            lambda _: torch.cat([self.weights[f"linear_{p}.weight"] for p in "qkv"], dim=0).t(),
        )
        self.g_weight = self.torch_to_tt("linear_g.weight")
        self.g_bias = self.torch_to_tt("linear_g.bias")
        self.o_weight = self.torch_to_tt("linear_o.weight")
        self.o_bias = self.torch_to_tt("linear_o.bias")
        if column:
            # Sums each head's channels and spreads the sum back over them, times the q scale:
            # x @ head_sum is every channel's own head logit. A constant, not a weight.
            width = n_heads * head_dim
            self.head_sum = ttnn.from_torch(
                torch.block_diag(*[torch.full((head_dim, head_dim), self.scale_inv)] * n_heads)
                .reshape(width, width), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                device=self.device)
        if pair_bias:
            self.pair_norm_weight = self.torch_to_tt("pair_norm.weight")
            self.pair_norm_bias = self.torch_to_tt("pair_norm.bias")
            # No sqrt(head_dim) pre-scale, which is `TriangleAttention`s own
            # `scale_pair_bias=False`: AF2 adds the bias raw.
            self.bias_weight = self.torch_to_tt("linear.weight")

    def _bias(self, z: ttnn.Tensor) -> ttnn.Tensor:
        if len(z.shape) == 4:
            z = ttnn.reshape(z, tuple(z.shape)[1:])
        rows, cols, channels = (int(d) for d in z.shape)
        chunk = (None if rows * cols * channels * 2 <= PAIR_BIAS_ROWBLOCK_BYTES
                 else PAIR_ROW_BLOCK)
        return _pair_bias_from_z(z, self.pair_norm_weight, self.pair_norm_bias, self.bias_weight,
                                 self.compute_kernel_config, chunk)

    def _attend(self, q: ttnn.Tensor, k: ttnn.Tensor, v: ttnn.Tensor,
                bias: ttnn.Tensor | None) -> ttnn.Tensor:
        # Route on the variant, not on whether a bias came in. The column attention's only bias
        # is the MSA mask's, and routing it to the fp32 helper took it off its own softmax: at one
        # MSA row, where the answer is v exactly, the helper misses by rel L2 2.8e-2 and this path
        # by 0.0 (perf/bcx_maskbias/colop.json). That was the whole of the masked block's `mo`
        # error at an all-ones mask (perf/bcx_maskbias/fwd_b0.json).
        out = self._row_sdpa(q, k, v, bias) if self.pair_bias and ROW_SDPA else None
        if out is not None:
            pass
        elif self.pair_bias:
            out = _fp32_softmax_attention(
                q, k, v, bias, scale_inv=self.scale_inv,
                compute_kernel_config=self.compute_kernel_config,
                out_dtype=ttnn.bfloat16, bias_scale_inv=1.0,
                host_f64=self._softmax_f64,
                l1_padded_plan=self.l1_padded_plan)
        else:
            kt = ttnn.permute(k, (0, 1, 3, 2))
            scores = batched_matmul(q, kt, compute_kernel_config=self.compute_kernel_config)
            ttnn.deallocate(kt)
            scores = ttnn.multiply_(scores, self.scale_inv)
            if bias is not None:
                # AF2 adds the mask bias AFTER the scale, unscaled, so it goes here and not
                # into `scale_inv`.
                scores = ttnn.add(scores, bias)
            probs = ttnn.softmax(scores, dim=-1,
                                 compute_kernel_config=self.compute_kernel_config)
            ttnn.deallocate(scores)
            out = batched_matmul(probs, v, compute_kernel_config=self.compute_kernel_config,
                                 dtype=ttnn.bfloat16)
            ttnn.deallocate(probs)
        for t in (q, k, v):
            ttnn.deallocate(t)
        return out

    def _row_sdpa(self, q: ttnn.Tensor, k: ttnn.Tensor, v: ttnn.Tensor,
                  bias: ttnn.Tensor) -> ttnn.Tensor | None:
        """The row attention as the fused triangle-attention SDPA, or None where it declines.

        The MSA rows are independent attention problems that differ only in their mask bias, so
        they fold into the head axis: [rows, heads, n, d] is read as [1, rows * heads, n, d] and
        the summed bias as [1, rows * heads, n, n]. That is the one bias form the fused forward
        and its fused backward both take, and the reshapes move no data. The kernel adds the bias
        before the scale, so the raw AF2 bias goes in times sqrt(head_dim), as
        `TriangleAttention` hands a `scale_pair_bias=False` bias to the same kernel.
        """
        rows, heads, n, d = (int(x) for x in q.shape)
        if tuple(int(x) for x in bias.shape) != (rows, heads, n, n):
            return None
        fold = lambda t: ttnn.reshape(t, (1, rows * heads, n, int(t.shape[-1])))
        b = ttnn.multiply(fold(bias), 1.0 / self.scale_inv)
        out = _tri_att_sdpa_hifi(fold(q), fold(k), fold(v), b, self.scale_inv)
        ttnn.deallocate(b)
        return None if out is None else ttnn.reshape(out, (rows, heads, n, d))

    def _column_depth2(self, msa: ttnn.Tensor, mask_bias: ttnn.Tensor | None) -> ttnn.Tensor:
        """The column attention over exactly two MSA rows, in the MSA's own [2, n, c] layout.

        Each query row s sees two keys, so its softmax is `p = sigmoid(l_s0 - l_s1)` and
        `1 - p`, and the attended value is `v1 + p * (v0 - v1)`. The logit gap is
        `scale * q_s . (k0 - k1)` per head, plus the gap of the two keys' mask biases, which
        `_mask_biases` builds as one [1, n, 1] column. The general path permutes to [n, 2, c],
        where every tile carries 2 real rows of 32, and runs a [2, 2] softmax per column and
        head. This one never leaves the row layout. The arithmetic is the same function: the
        gap is taken before the dot product rather than after two rounded logits.
        """
        rows, n, c = (int(d) for d in msa.shape)
        x = ttnn.layer_norm(
            msa, weight=self.norm_weight, bias=self.norm_bias, epsilon=1e-5,
            compute_kernel_config=self.compute_kernel_config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        qkv = self._lin(x, self.qkv_weight, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        from . import col_mix as _cm
        if _cm.eligible(qkv, self.head_dim, mask_bias):
            # Everything between the projection and the gate as one program.
            out = _cm.col_mix(qkv, self.scale_inv, mask_bias)
            ttnn.deallocate(qkv)
        else:
            w = self.n_heads * self.head_dim
            part = lambda r0, r1, j: ttnn.slice(qkv, (r0, 0, j * w), (r1, n, (j + 1) * w))
            q = part(0, rows, 0)
            k0, k1 = part(0, 1, 1), part(1, 2, 1)
            v0, v1 = part(0, 1, 2), part(1, 2, 2)
            ttnn.deallocate(qkv)
            kd = ttnn.subtract(k0, k1)
            vd = ttnn.subtract(v0, v1)
            for t in (k0, k1, v0):
                ttnn.deallocate(t)
            qk = ttnn.multiply(q, kd)
            ttnn.deallocate(q)
            ttnn.deallocate(kd)
            gap = self._lin(qk, self.head_sum, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(qk)
            if mask_bias is not None:
                gap = ttnn.add(gap, mask_bias)
            mixed = ttnn.multiply(gap, vd, input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID])
            ttnn.deallocate(vd)
            ttnn.deallocate(gap)
            out = ttnn.add(mixed, v1)
            ttnn.deallocate(mixed)
            ttnn.deallocate(v1)
        gate = self._lin(x, self.g_weight, bias=self.g_bias,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(x)
        out = sigmoid_gate(out, gate, self.rne_sigmoid)
        projected = self._lin(out, self.o_weight, bias=self.o_bias,
                              memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(out)
        return projected

    def __call__(self, msa: ttnn.Tensor, pair: ttnn.Tensor | None = None,
                 mask_bias: ttnn.Tensor | None = None) -> ttnn.Tensor:
        """`mask_bias` is AF2's `1e9 * (msa_mask - 1)` already shaped for the softmax axis.

        It arrives prepared rather than as a mask because the two variants need different
        layouts of the same numbers -- `[rows, 1, 1, n]` for the row attention, whose keys
        are residues, and `[n, 1, 1, rows]` for the column attention, whose keys are rows --
        and `AF2EvoformerBlock` builds both once per block instead of once per attention.
        """
        assert (pair is not None) == self.pair_bias, "pair_bias and the pair argument disagree"
        if len(msa.shape) == 4:
            msa = ttnn.reshape(msa, tuple(msa.shape)[1:])
        if self.column and COL_DEPTH2 and int(msa.shape[0]) == 2:
            return self._column_depth2(msa, mask_bias)
        if self.column:
            msa = ttnn.permute(msa, (1, 0, 2))
        x = ttnn.layer_norm(
            msa, weight=self.norm_weight, bias=self.norm_bias, epsilon=1e-5,
            compute_kernel_config=self.compute_kernel_config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if self.column:
            ttnn.deallocate(msa)  # the permutes own copy, not the callers tensor
        qkv = self._lin(x, self.qkv_weight, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        bias = self._bias(pair) if self.pair_bias else None
        if mask_bias is not None:
            # AF2 adds the pair bias and the mask bias to the same logits. The pair bias is
            # [1, heads, n, n] and broadcasts over rows; the mask bias is per row, so the sum
            # is [rows, heads, n, n] -- 1.2 MB at n=192 with 2 rows, which is why this is an
            # add rather than a second softmax argument.
            bias = mask_bias if bias is None else ttnn.add(bias, mask_bias)
        out = self._attend(*self._split_heads(qkv, self.n_heads), bias)
        out = self._merge_heads(out)
        gate = self._lin(x, self.g_weight, bias=self.g_bias,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(x)
        out = sigmoid_gate(out, gate, self.rne_sigmoid)
        projected = self._lin(out, self.o_weight, bias=self.o_bias,
                              memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(out)
        if self.column:
            transposed = ttnn.permute(projected, (1, 0, 2))
            ttnn.deallocate(projected)
            projected = transposed
        return projected


def rows_joined_blocks(o: torch.Tensor, S: int, C: int, D: int) -> torch.Tensor:
    """`proj_o` ([C * D, c_z]) as `AF2MaskedOuterProductMean._rows_joined_weight` lays it out."""
    c_z = int(o.shape[-1])
    per_row = o.reshape(C, D, c_z).permute(2, 1, 0)
    blocks = torch.zeros(c_z, S, D, S, C, dtype=o.dtype)
    for s_i in range(S):
        blocks[:, s_i, :, s_i, :] = per_row
    return blocks.reshape(c_z * S * D, S * C)


class AF2MaskedOuterProductMean(OuterProductMean):
    """AF2's outer product mean with a real MSA mask.

    The shared `OuterProductMean` cannot express this and must not be changed to: it is
    Boltz's, BoltzGen's, OpenFold3's, Protenix's, OpenDDE's, RF3's and AF2-IG's as well.
    It differs from AF2 in exactly two ways, and both matter once a mask is not all ones.

    It masks only the `a` operand -- the same one-sided masking `AF2PairBlock` documents for
    the triangle multiplication -- where AF2 masks both, so its sum is
    `sum_s m_si a_si b_sj` against AF2's `sum_s m_si m_sj a_si b_sj`. And it divides by a
    scalar depth, where AF2 divides by `eps + sum_s m_si m_sj`, which is a matrix once the
    rows disagree about which residues are real.

    `eps` stops being cosmetic here. `AF2EvoformerBlock` drops it at an all-ones mask
    because bf16 rounds `eps + depth` back to the depth; with a real mask the norm is 0
    wherever both residues are masked in every row, and 1e-3 is what keeps that finite.
    """

    EPS = 1e-3
    # Rows joined along the contraction (`_sum_rows`), armed by `bindcraft2.fast_round`.
    rows_in_k = False
    # `_rows_joined_weight` is S x S blocks of proj_o, so it grows with the square of the depth.
    ROWS_JOINED_MAX = 4

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._o_joined: dict[tuple[int, int, int], ttnn.Tensor] = {}

    def _rows_joined_weight(self, S: int, C: int, D: int) -> ttnn.Tensor:
        """`proj_o` as [c_z * S * D, S * C], block diagonal over the rows: entry
        `((k * S + s) * D + d, s * C + c)` is `W[c, d, k]` and every other entry is 0.

        `this @ a^T` is every row's `sum_c a_sic W_cdk` at once as [c_z * S * D, I], which splits
        to [c_z, S * D, I] without moving a byte (S * D is whole tiles), and the contraction with
        `b` reads after one permute. Built from the device copy, so it holds exactly the bf16 values
        `proj_o` holds; the zero blocks add exact zeros to the fp32 destination."""
        w = self._o_joined.get((S, C, D))
        if w is None:
            w = ttnn.from_torch(rows_joined_blocks(ttnn.to_torch(self.o_weight), S, C, D),
                                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
            self._o_joined[(S, C, D)] = w
        return w

    def _sum_rows_joined(self, a, b, S, I, C, J, D):
        """`_sum_rows` with the rows inside the contraction: [I, c_z, S*D] x [S*D, J] is one
        product, accumulated in the fp32 destination, where S products and S-1 bf16 adds of
        [J, I, c_z] would round each partial. The first product comes out as [c_z * S * D, I],
        a tile view of [c_z, S * D, I], and one permute gives the operand the second reads.
        The per-row form took a matmul, a row-major round trip and a permute per row and a
        concat per operand; [I, c_z * S * D] would need a reshape that moves bytes at ~6 GB/s,
        and `transpose_a` on a batched operand against a 2D one is refused by ttnn."""
        w = self._rows_joined_weight(S, C, D)
        c_z = int(w.shape[0]) // (S * D)
        at = ttnn.reshape(ttnn.permute(a, (0, 2, 1)), (S * C, I))
        T = ttnn.matmul(w, at, compute_kernel_config=self.compute_kernel_config,
                        core_grid=CORE_GRID_MAIN)
        A = ttnn.permute(ttnn.reshape(T, (c_z, S * D, I)), (2, 0, 1))
        bt = ttnn.reshape(ttnn.permute(b, (0, 2, 1)), (S * D, J))
        # ttnn plans a matmul on a.shape[-2] alone, so [I, c_z, S*D] ran as a 4-tile-tall product
        # repeated I times. [1, I * c_z, S*D] is the same tiles in the same order, planned as one
        # product I * c_z tall; rank 3 keeps the tape's VJP on its `_flat2d`/`_via2d` path.
        A = ttnn.reshape(A, (1, I * c_z, S * D))
        out = ttnn.matmul(A, bt, compute_kernel_config=self.compute_kernel_config,
                          core_grid=CORE_GRID_MAIN)
        out = ttnn.permute(ttnn.reshape(out, (I, c_z, J)), (0, 2, 1))
        out = ttnn.add(out, self.o_bias)
        return ttnn.reshape(out, (1, *tuple(out.shape)))

    def _sum_rows(self, a: ttnn.Tensor, b: ttnn.Tensor) -> ttnn.Tensor:
        """`sum_s a_sic b_sjd W_cdk + o_bias`, unscaled, without `ttnn.repeat`.

        `OuterProductMean._small_depth` gives `b` the I batch with `ttnn.repeat`, which has
        no tape entry, so the masked OPM's backward cannot reach it. The same contraction
        runs transposed here: `[I, c_z, D] x [D, J]` broadcasts a 2D in1 over in0's batch,
        the direction ttnn supports, and both permutes are verbs the trunk already tapes.
        """
        S, I, C = (int(d) for d in a.shape)
        _, J, D = (int(d) for d in b.shape)
        if self.rows_in_k and 1 < S <= self.ROWS_JOINED_MAX and self.o_weight.dtype == ttnn.bfloat16:
            return self._sum_rows_joined(a, b, S, I, C, J, D)
        w = self._proj_o_folded(C, D)
        c_z = int(w.shape[1]) // D
        As, bts = [], []
        for s_i in range(S):
            a_s = ttnn.reshape(a if S == 1 else a[s_i:s_i + 1], (I, C))
            A = ttnn.matmul(a_s, w, compute_kernel_config=self.compute_kernel_config,
                            core_grid=CORE_GRID_MAIN)
            A = ttnn.to_layout(A, ttnn.ROW_MAJOR_LAYOUT)
            A = ttnn.reshape(A, (I, D, c_z))
            A = ttnn.to_layout(A, ttnn.TILE_LAYOUT)
            As.append(ttnn.permute(A, (0, 2, 1)))
            b_s = ttnn.reshape(b if S == 1 else b[s_i:s_i + 1], (J, D))
            bts.append(ttnn.permute(b_s, (1, 0)))
        if self.rows_in_k and S > 1:
            # Past `ROWS_JOINED_MAX` or on a non-bf16 weight: the same join, by concat.
            out = ttnn.matmul(ttnn.concat(As, dim=-1), ttnn.concat(bts, dim=0),
                              compute_kernel_config=self.compute_kernel_config)
            out = ttnn.permute(out, (0, 2, 1))
        else:
            out = None
            for A, bt in zip(As, bts):
                part = ttnn.matmul(A, bt, compute_kernel_config=self.compute_kernel_config)
                part = ttnn.permute(part, (0, 2, 1))
                out = part if out is None else ttnn.add(out, part)
        out = ttnn.add(out, self.o_bias)
        return ttnn.reshape(out, (1, *tuple(out.shape)))

    def masked(self, x: ttnn.Tensor, msa_mask: ttnn.Tensor) -> ttnn.Tensor:
        if len(x.shape) == 4:
            x = ttnn.reshape(x, tuple(x.shape)[1:])
        if len(msa_mask.shape) == 3:
            msa_mask = ttnn.reshape(msa_mask, tuple(msa_mask.shape)[1:])
        rows, n = (int(d) for d in msa_mask.shape)
        mask_col = ttnn.reshape(msa_mask, (rows, n, 1))

        normed = ttnn.layer_norm(x, weight=self.norm_weight, bias=self.norm_bias,
                                 epsilon=1e-5,
                                 compute_kernel_config=self.compute_kernel_config)
        a = ttnn.linear(normed, self.a_weight, bias=self.a_bias,
                        compute_kernel_config=self.compute_kernel_config,
                        core_grid=CORE_GRID_MAIN)
        b = ttnn.linear(normed, self.b_weight, bias=self.b_bias,
                        compute_kernel_config=self.compute_kernel_config,
                        core_grid=CORE_GRID_MAIN)
        ttnn.deallocate(normed)
        # BOTH operands, which is the difference from the shared class.
        a = ttnn.multiply_(a, mask_col)
        b = ttnn.multiply_(b, mask_col)

        # `n_msa=1` asks for the raw sum over rows plus proj_o's bias, unscaled: AF2's own
        # numerator. The divisor is applied below because it is per residue pair.
        # `_sum_rows` rather than `_small_depth`: same contraction, no `ttnn.repeat`, so the
        # backward can reach it. Both score 0.0040 against a float64 reference of the same
        # numbers (`perf/bcx_predictor/opm_unit.json`).
        z = self._sum_rows(a, b)

        # norm_ij = sum_s m_si m_sj, as a matmul over the row axis.
        mt = ttnn.permute(msa_mask, (1, 0))
        norm = ttnn.matmul(mt, msa_mask, compute_kernel_config=self.compute_kernel_config)
        ttnn.deallocate(mt)
        norm = ttnn.add_(norm, self.EPS)
        norm = ttnn.reshape(norm, (1, n, n, 1))
        out = ttnn.divide(z, norm)
        ttnn.deallocate(z)
        ttnn.deallocate(norm)
        return out


#: `_MaskBiasCache` bookkeeping, global so an A/B can read reach without a trunk handle.
#: `build` counts the pairs actually computed, `hit` the calls served from the cache, and
#: `verify_ok`/`verify_bad` the hits that were rebuilt and compared under `verify`.
MASK_BIAS_CACHE_STATS = collections.Counter()


class _MaskBiasCache:
    """`msa_mask -> (row_bias, col_bias)`, shared by every block of a stack.

    `AF2EvoformerBlock._mask_biases` is a pure function of `msa_mask`, and a fold hands the same
    mask to all 48 Evoformer blocks and all 4 extra-MSA ones, so the trunk builds one pair of
    tensors 52 times a forward and 52 more on the checkpoint recompute. This holds the first
    pair and returns it.

    Keyed on `id(msa_mask)`, which is sound here because the entry keeps a strong reference to
    the key tensor: the object cannot be freed while it is a key, so its address cannot be
    handed to a later tensor. A round has two live masks, one per stack; four entries leaves
    room and the cache never grows past that.

    Nothing downstream deallocates or writes a bias. The row attention sums it into a fresh
    tensor (`AF2Attention.__call__`) and the column attention hands it to an out-of-place
    `ttnn.add` (`AF2Attention._attend`). A hit still checks `is_allocated`, because a dangling
    entry would be a wrong answer rather than a slow one.
    """

    def __init__(self, cap: int = 4, verify: bool = False):
        self.cap, self.verify = cap, verify
        self._d: collections.OrderedDict = collections.OrderedDict()

    def get(self, key: ttnn.Tensor):
        hit = self._d.get(id(key))
        if hit is None:
            return None
        _, row, col = hit
        if not (row.is_allocated() and col.is_allocated()):
            del self._d[id(key)]
            MASK_BIAS_CACHE_STATS["evicted_freed"] += 1
            return None
        MASK_BIAS_CACHE_STATS["hit"] += 1
        return row, col

    def put(self, key: ttnn.Tensor, row: ttnn.Tensor, col: ttnn.Tensor) -> None:
        self._d[id(key)] = (key, row, col)
        while len(self._d) > self.cap:
            self._d.popitem(last=False)
        MASK_BIAS_CACHE_STATS["build"] += 1

    def check(self, fresh, cached) -> None:
        """Compare a rebuilt pair against the cached one and count the verdict.

        The lever's whole claim is that the rebuild is redundant, so this measures that claim at
        the shapes the round runs instead of arguing it. `torch.equal` on both tensors of every
        hit, which is expensive, which is why it is off for the timed rounds.
        """
        for f, c in zip(fresh, cached):
            same = torch.equal(torch.Tensor(ttnn.to_torch(f)), torch.Tensor(ttnn.to_torch(c)))
            MASK_BIAS_CACHE_STATS["verify_ok" if same else "verify_bad"] += 1
            ttnn.deallocate(f)


def set_mask_bias_cache(enabled: bool, verify: bool = False) -> None:
    """Turn the shared mask-bias cache on or off. Default OFF; see `_MaskBiasCache`.

    Set on the class, not per block, so an A/B can flip it at a round boundary without a handle
    on the trunk. Two trunks in one process stay separate anyway: the key is the mask, and they
    do not share one.
    """
    AF2EvoformerBlock.mask_bias_cache = _MaskBiasCache(verify=verify) if enabled else None


class AF2EvoformerBlock(AF2PairBlock):
    """One `EvoformerIteration`: the MSA track, the outer product mean, then the pair track.

    Subclasses `AF2PairBlock` for the reason the reference subclasses too. The checkpoint remap
    makes `evoformer.0.tri_mul_out` and `evoformer.0.opm` siblings, so a flat scope is the
    checkpoints own layout, and `outer_product_mean.first` is False so the MSA track runs first.
    """

    #: Set by `set_mask_bias_cache`. `None` rebuilds the biases per block, which is the default.
    mask_bias_cache: "_MaskBiasCache | None" = None

    def __init__(self, state_dict: Weights,
                 compute_kernel_config: ttnn.DeviceComputeKernelConfig,
                 opm_first: bool = False, **kwargs):
        super().__init__(state_dict, compute_kernel_config, **kwargs)
        self.opm_first = opm_first
        self.msa_row_attn = AF2Attention(
            self.scope("msa_row_attn"), compute_kernel_config, pair_bias=True)
        self.msa_col_attn = AF2Attention(
            self.scope("msa_col_attn"), compute_kernel_config, column=True)
        self.msa_transition = ReluTransition(
            self.scope("msa_transition"), compute_kernel_config)
        # `scale_bias=True` puts the proj_o bias inside the division by the pair norm, which is
        # AF2s own semantics.
        self.opm = AF2MaskedOuterProductMean(
            self.scope("opm"), compute_kernel_config, scale_bias=True)

    def _mask_biases(self, msa_mask: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """`[rows, n]` mask -> the row and column additive logit biases.

        Built once per block rather than once per attention: the two variants are the same
        numbers in different layouts, because the row attention's keys are residues and the
        column attention's keys are rows. `set_mask_bias_cache` shares one pair across a
        whole stack, since the mask does not change between blocks either.

        Both reshapes move a tile row into tiles of their own and write only its logical
        elements, so the new tiles' padding is whatever the buffer last held, which after a
        backward is often NaN or Inf. The broadcast add copies row 0's padding columns into the
        score tile's padding, and `softmax_in_place` masks a finite padding value but not a NaN:
        every row of that tile comes back NaN. On identical inputs the 48-block backward
        alternated clean, NaN, clean, NaN (perf/bcx_nan/). The padding is zeroed where it is
        created: tracing every op of a block's forward, these two reshapes are the only ones
        whose output padding is not finite (perf/bcx_nan/optrace_pad.json).
        """
        cache, key = self.mask_bias_cache, msa_mask
        cached = cache.get(key) if cache is not None else None
        if cached is not None and not cache.verify:
            return cached
        if len(msa_mask.shape) == 3:
            msa_mask = ttnn.reshape(msa_mask, tuple(msa_mask.shape)[1:])
        rows, n = (int(d) for d in msa_mask.shape)
        flat = ttnn.multiply(ttnn.subtract(msa_mask, 1.0), MASK_LOGIT_BIAS)
        row_bias = ttnn.fill_implicit_tile_padding(ttnn.reshape(flat, (rows, 1, 1, n)), 0.0)
        if rows == 2 and COL_DEPTH2:
            # `_column_depth2` adds the gap between the two keys' biases, per column.
            gap = ttnn.subtract(ttnn.slice(flat, (0, 0), (1, n)), ttnn.slice(flat, (1, 0), (2, n)))
            col_bias = ttnn.reshape(ttnn.permute(gap, (1, 0)), (1, n, 1))
            from . import col_mix as _cm
            if _cm.COL_MIX:
                # Its kernel spreads the column with a matmul, which reads the tile padding too.
                col_bias = ttnn.fill_implicit_tile_padding(col_bias, 0.0)
        else:
            transposed = ttnn.permute(flat, (1, 0))
            col_bias = ttnn.fill_implicit_tile_padding(
                ttnn.reshape(transposed, (n, 1, 1, rows)), 0.0)
        if cached is not None:
            cache.check((row_bias, col_bias), cached)
            return cached
        if cache is not None:
            cache.put(key, row_bias, col_bias)
        return row_bias, col_bias

    def _msa_track(self, msa: ttnn.Tensor, pair: ttnn.Tensor,
                   row_bias: ttnn.Tensor | None = None,
                   col_bias: ttnn.Tensor | None = None, drop=None) -> ttnn.Tensor:
        msa = self._step(lambda m, p: self._residual(
            m, self._dropped("msa_row_attn",
                             self._update("msa_row_attn", self.msa_row_attn, m, p, row_bias),
                             drop)), msa, pair)
        msa = self._step(lambda m: self._residual(
            m, self._update("msa_col_attn", self.msa_col_attn, m, None, col_bias)), msa)
        msa = self._step(lambda m: self._transition("msa_transition", self.msa_transition, m), msa)
        return msa

    def _opm_update(self, msa: ttnn.Tensor, msa_mask: ttnn.Tensor | None) -> ttnn.Tensor:
        call = ((lambda m: self.opm(m, None)) if msa_mask is None
                else (lambda m: self.opm.masked(m, msa_mask)))
        return self._update("opm", call, msa)

    def __call__(self, msa: ttnn.Tensor, z: ttnn.Tensor,
                 msa_mask: ttnn.Tensor | None = None, mask: ttnn.Tensor | None = None,
                 attn_mask: ttnn.Tensor | None = None,
                 drop=None) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        row_bias, col_bias = (self._mask_biases(msa_mask) if msa_mask is not None
                              else (None, None))
        if self.opm_first:
            # multimer_v3 sets `outer_product_mean.first`, so the pair carries the MSA before
            # the row attention reads it as a bias. Same ops and same weights as the monomer
            # block; only this order differs, and it differs for all 52 blocks.
            z = self._step(lambda p, m: self._residual(p, self._opm_update(m, msa_mask)), z, msa)
        msa = self._msa_track(msa, z, row_bias, col_bias, drop)
        # AF2 divides the outer product mean by `eps + norm`, and at an all-ones mask the norm
        # is the MSA depth everywhere. `eps` is 1e-3 and the trunk is bfloat16, whose spacing at
        # 2.0 is 0.0078, so `eps + norm` rounds back to the depth exactly -- at any depth, since
        # the spacing scales with the value. Adding it anyway measures 1.7x worse on card at
        # Evoformer 0 and 47 (`device_gate.py --opm-eps 1e-3`). `None` reads the depth off the
        # tensor, which is that divisor.
        if not self.opm_first:
            z = self._step(lambda p, m: self._residual(p, self._opm_update(m, msa_mask)), z, msa)
        return msa, super().__call__(z, mask, attn_mask, drop)


class AF2SingleActivations(Module):
    """`evoformer/single_activations`: MSA row 0 -> the single track, on card.

    AF2 computes this inside the Evoformer scope, so its weights are trunk weights and it is the
    only path from the structure module's cotangent back into the MSA track. Keeping it on the
    device side of a trunk/tail split is what makes `(single, pair)` the hand-off: a split that
    hands over `(msa, pair)` instead receives exactly zero on the MSA side, because no head or
    loss BindCraft 2 runs reads the MSA track directly.
    """

    def __init__(self, state_dict: Weights,
                 compute_kernel_config: ttnn.DeviceComputeKernelConfig):
        super().__init__(state_dict, compute_kernel_config)
        self.weight = self.torch_to_tt("weight")
        self.bias = self.torch_to_tt("bias")

    def __call__(self, msa: ttnn.Tensor) -> ttnn.Tensor:
        """[.., rows, n, C_M] -> [.., 1, n, C_S], reading row 0 only."""
        rows = int(msa.shape[-3])
        row0 = msa if rows == 1 else msa[..., :1, :, :]
        return self._lin(row0, self.weight, bias=self.bias)


class AF2DeviceModel(AF2Model):
    """`AF2Model` with its two block stacks on card and everything else in torch.

    Host keeps the embeddings, the recycling state, the template, the structure module and the
    two confidence heads. The card keeps the 4 extra-MSA blocks and the 48 Evoformer blocks,
    which is every O(L^3) op in the trunk. The boundary is one round trip per stack per
    recycling pass: the pair and the MSA go up, the same two come back down.

    Two things the reference does per pass, this class does once per design, both bit-exact
    rather than approximate (`scripts/af2_port/host_screen.py` proves each by substitution):

    * **The template embedding.** It is constant in its `pair` argument -- with one template the
      cross-attention softmaxes over a single key, so the weight is exactly 1.0 and the query
      never reaches the output -- and everything else it reads is fixed for a design. Four calls
      become one, which is what keeps it on host at 0.44 s per design against a 1.0 s bar.
    * **The extra-MSA stack's MSA track.** It reaches the pair through the outer product mean and
      nothing else, and with `extra_msa_mask` all zeros that output is `proj_o.bias / eps`, one
      vector repeated over every pair position. This class computes the constant on host and
      injects it, so `MsaColumnGlobalAttention` never has to exist in ttnn. The assert holds the
      claim to its precondition: a featurisation with a real extra MSA fails here rather than
      folding silently against the wrong constant.
    """

    #: `(tag, payload) -> None`, set by `scripts/af2_port/tap_gate.py`. When it is set the
    #: stacks download every block's output, the extra-MSA stack runs its dead MSA track on
    #: host, and the memoised template re-emits its two taps on the passes it does not
    #: recompute -- so the device leg owes exactly the taps the torch leg owes. A fold never
    #: sets it and never pays for any of it.
    block_tap = None

    #: Keep the pair on card across the extra-MSA -> Evoformer seam (see `PAIR_ON_CARD`). The
    #: two stacks are adjacent in `AF2Model.forward` with nothing between them that reads the
    #: pair, so the download and the matching upload are both dead. Taken only on the eager
    #: path and with no instrument installed -- `_pair_handoff` is where that is decided.
    pair_on_card: bool = PAIR_ON_CARD

    #: True runs the four extra-MSA blocks in host torch instead of on card. That stack sets
    #: the pair representation the 48 Evoformer blocks start from, so this is the other half of
    #: the substitution instrument: it moves the block-0 input between the two arms without
    #: touching anything in the 48 blocks that follow.
    extra_msa_host = False

    #: Op classes the Evoformer stack runs in host torch instead of on card, from
    #: `SUBSTITUTION_CLASSES`. Set by `scripts/af2_port/tap_gate.py --substitute` and empty for
    #: every fold.
    substitute: frozenset = frozenset()

    #: Op classes dropped from BOTH device stacks, for the cost census. `set_skip` sets it, a fold
    #: leaves it empty, and `AF2PairBlock.skip` says why it is not `substitute`.
    skip: frozenset = frozenset()

    #: True runs the template's two `PairBlock`s in host torch instead of on card. It is the
    #: arm that prices the seam in one process, and the control that has to reproduce pass 16's
    #: committed device numbers -- the template was on host when they were taken.
    template_host = False

    #: Which pair stacks run their two triangle attentions on the fused persistent-mask SDPA
    #: instead of the materialised fp32 softmax, from `TRIATT_FUSED_STACKS`. `None` follows the
    #: process-wide `TT_BIO_TRIATT_FUSED_HIFI` for every stack, which is what the perf branch's
    #: A/B legs assign. A set pins AF2's own blocks and leaves the variable alone, because
    #: PXDesign runs the Protenix filter in the same process and the same variable flips its
    #: triangle attention too. Not bit-exact against the materialised path: an online softmax
    #: reduces over k in a different order, so a change here is an accuracy question, scored by
    #: `filter_flip_rate.py` over both design populations.
    #: Default: every stack. AF2-IG on a Wormhole chip (three PD-L1 complexes, 195 tokens): all-atom
    #: RMSD to the materialised softmax 0.05-0.38 A, ipTM within 0.0007, ~2 s less per complex.
    #: Below `_TRIATT_FUSED_HIFI_MIN_S` tokens the materialised path still runs.
    triatt_fused: frozenset | None = frozenset(TRIATT_FUSED_STACKS)

    #: Off recomputes the template every pass. It must change no number anywhere, which is what
    #: `tap_gate.py --device --no-template-cache` checks against the same reference taps. On, the
    #: cache is keyed by `_template_key`, so it saves the three recycles of one design and is
    #: invalidated by the next design rather than served to it. Only the monomer may take it --
    #: see `template_cacheable`.
    template_cached = True

    #: Replay the extra-MSA and Evoformer stacks from a captured trace, which takes the host's
    #: per-op dispatch off the critical path. The first call at a shape runs the stack eagerly,
    #: the second runs it eagerly once more, captures it and replays it, and later calls only
    #: replay (see `_replay` for why the capture waits a call). Needs a device opened with `get_device(trace="af2")`;
    #: without the region, or under any instrument (`block_tap`, `substitute`, `skip`) or a real
    #: mask, the stack runs eagerly as before. Same ops on the same buffers as the eager loop.
    trace_stacks = False
    #: Bisection knobs for the trace: replay only the first `trace_blocks` Evoformer blocks (the
    #: rest run eagerly on clones of the trace's outputs) and execute the replay blocking.
    trace_blocks: int | None = None
    trace_blocking = False

    @property
    def template_cacheable(self) -> bool:
        """`template_cached`, and this variant's template embedding is constant in `pair`.

        `_template_key` omits `pair` on purpose, and that is sound for `AF2Template`: with one
        template its pointwise attention softmaxes over a single key, the weight is exactly 1.0
        and the query drops out. `TemplateEmbeddingMultimer` has no pointwise attention. Its
        `_features` ends with `(self.query_norm(pair), self.pair_embedding[8])`, so `pair` is
        summed into the template act and run through the triangle-attention pair stack, and
        there is nothing for a single-key softmax to collapse.

        `pair = pair + template_embedding(pair, ...)` fires once per recycling pass, so on
        multimer a key without `pair` serves recycle 1's embedding to recycles 2-4. Measured on
        a 207-token multimer_v3 complex: **27-30 % relative L2 per served call, 35.7 % on the
        trunk's pair output**, against 0.0 bit-for-bit on the same probe on the monomer
        (`perf/bcx_p10_tmplemb/out/{mv3,m1ptm}_bg119/cachecheck.json`). So the cache is refused
        here rather than at the knob: an explicit `template_cached = True` on a multimer costs
        three template passes a fold and cannot be wrong.
        """
        return self.template_cached and not self.multimer

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.device_extra_msa: list = []
        self.device_evoformer: list = []
        self.device_single = None
        self.device_template: list = []
        self.opm_constant: list = []
        self._device = None
        self._template_cache = None
        self._pair_card_shape: tuple | None = None
        self._traces: dict = {}
        self._opm_constant_tt: list = []
        # triatt_tail_bias: the biased triangle-attention tail in one program, AF2's only lever (no
        # other shared trunk lever fires at 195 tokens: biases, Kt = 7, its own kernel config).
        # AF2-IG on Wormhole (chip 8, 1000 MHz, 12 folds per arm, off/on/off): 5.056 / 4.984 / 5.111 s,
        # CA RMSD to the untouched fold 0.023 / 0.257 / 0.074 A on seeds 0-2, ipTM within 0.003.
        # pair_mm: the pair-track linears on minimal_matmul, Wormhole only until Blackhole is timed.
        # [1,195,195,128] x [128,512] + ReLU 1.17 -> 0.44 ms, 128 -> 128 0.39 -> 0.19 ms (.114,
        # 1000 MHz, perf/spd/af2_pair_linear_sweep.py), float64 rel L2 unchanged at 0.0017.
        own = frozenset({"triatt_tail_bias"}) | (frozenset({"pair_mm"}) if is_wormhole() else frozenset())
        self._levers = model_levers(normal=own, fast=own)

    @under_levers
    def to_device(self) -> "AF2DeviceModel":
        """Build the ttnn blocks from the parameters already loaded into the torch modules."""
        state = self.state_dict()
        ckc = compute_kernel_config()
        self._device = get_device()

        def scoped(prefix: str) -> Weights:
            return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}

        self.device_extra_msa = [AF2PairBlock(scoped(f"extra_msa.{i}."), ckc,
                                              fused_hifi=self._fused_hifi("extra_msa"))
                                 for i in range(len(self.extra_msa))]
        self.device_evoformer = [AF2EvoformerBlock(scoped(f"evoformer.{i}."), ckc,
                                                   opm_first=self.multimer,
                                                   fused_hifi=self._fused_hifi("evoformer"))
                                 for i in range(len(self.evoformer))]
        if self.template is not None:
            self.device_template = [
                AF2PairBlock(scoped(f"template.pair_stack.{i}."), ckc,
                             head_dim=TEMPLATE_TRI_ATT_HEAD_DIM,
                             n_heads=TEMPLATE_TRI_ATT_HEADS,
                             # The monomer's template stack runs the attentions first;
                             # multimer_v3's runs the Evoformer order.
                             evoformer_order=self.multimer,
                             fused_hifi=self._fused_hifi("template"))
                for i in range(len(self.template.pair_stack))]
            self._template_stack = AF2DeviceTemplatePairStack(
                self.device_template, self._device, self.trunk_dtype)
            self.set_template_host(self.template_host)
        self.device_single = AF2SingleActivations(scoped("single_activations."), ckc)
        zero = torch.zeros((), dtype=self.trunk_dtype)
        self.opm_constant = [
            block.opm.proj_o.bias.to(self.trunk_dtype) / (block.opm.eps + zero)
            for block in self.extra_msa]
        return self

    # ------------------------------------------------------------------ the boundary

    def _up(self, t: torch.Tensor) -> ttnn.Tensor:
        return _to_card(t, self._device)

    def _down(self, t: ttnn.Tensor, shape: tuple) -> torch.Tensor:
        return _to_host(t, self.trunk_dtype, shape)

    def _pair_handoff(self) -> bool:
        """Whether the extra-MSA stack may hand the Evoformer stack a device pair.

        Only on the plain eager path: an instrument (`block_tap`, `substitute`, `skip`) wants the
        host tensor at the seam, `extra_msa_host` never produced a device one, and a traced stack
        replays out of a buffer the next capture owns, so that one keeps the download.
        """
        return (self.pair_on_card and not self.extra_msa_host and self.block_tap is None
                and not self.substitute and not self.skip and not self.trace_stacks)

    @property
    def _device_blocks(self) -> list:
        """Every `AF2PairBlock` on card, so a global arm cannot miss a stack."""
        return self.device_extra_msa + self.device_evoformer + self.device_template

    def _fused_hifi(self, stack: str) -> bool | None:
        """Whether `stack`'s triangle attentions take the fused SDPA. See `triatt_fused`."""
        return None if self.triatt_fused is None else stack in self.triatt_fused

    def set_triatt_fused(self, stacks) -> None:
        """Pin which pair stacks take the fused SDPA, without rebuilding the blocks.

        The construction-time route is `triatt_fused` read by `to_device`; this one exists because
        an A/B has to interleave both arms in one process to be believable, and rebuilding 54
        blocks between arms costs more than the leg. See `triatt_fused` for what the values mean.
        """
        if stacks is not None:
            stacks = frozenset(stacks)
            unknown = stacks - set(TRIATT_FUSED_STACKS)
            assert not unknown, f"unknown pair stacks {sorted(unknown)}, want {TRIATT_FUSED_STACKS}"
        self.triatt_fused = stacks
        for stack, blocks in (("extra_msa", self.device_extra_msa),
                              ("evoformer", self.device_evoformer),
                              ("template", self.device_template)):
            for block in blocks:
                block.tri_att_start.fused_hifi = self._fused_hifi(stack)
                block.tri_att_end.fused_hifi = self._fused_hifi(stack)

    def set_l1_padded_plan(self, enabled: bool) -> None:
        """Pin every AF2 attention's fp32-softmax L1 plan to the padded or the logical extent.

        The construction-time route is the `l1_padded_plan=True` AF2PairBlock and AF2Attention
        already carry; this one exists so an A/B does not have to go through
        `TT_BIO_FP32_SOFTMAX_L1_PADDED`, which is read at import and therefore costs a process an
        arm. It reaches AF2's blocks only: the protenix filter's `AttentionPairBias` runs in the
        same process on PXDesign and keeps following the env var either way.
        """
        for block in self._device_blocks:
            block.tri_att_start.l1_padded_plan = enabled
            block.tri_att_end.l1_padded_plan = enabled
        for block in self.device_evoformer:
            block.msa_row_attn.l1_padded_plan = enabled

    def set_template_host(self, enabled: bool) -> None:
        """Run the template's pair stack in host torch. See `template_host`."""
        self.template_host = enabled
        if self.template is not None:
            self.template.pair_stack_device = None if enabled else self._template_stack

    def set_rne_residual(self, enabled: bool) -> None:
        """Route every residual add in both trunk stacks through float32. See
        `AF2PairBlock.rne_residual`."""
        for block in self._device_blocks:
            block.rne_residual = enabled

    def set_rne_wide_dram(self, enabled: bool) -> None:
        """Put the float32 residual temporaries in DRAM instead of inheriting the pair's memory
        config. See `AF2PairBlock.rne_wide_dram`; off is the arm that OOMs at 512 tokens."""
        for block in self._device_blocks:
            block.rne_wide_dram = enabled

    def set_rne_sigmoid(self, enabled: bool) -> None:
        """Route both MSA attentions' gating sigmoid through float32. A screening arm, not a
        default: see `AF2Attention.rne_sigmoid` for what it measured."""
        for block in self._device_blocks:
            for name in ("msa_row_attn", "msa_col_attn"):
                if hasattr(block, name):
                    getattr(block, name).rne_sigmoid = enabled

    def set_skip(self, names) -> None:
        """Drop an op class from both device stacks. See `AF2PairBlock.skip`; a fold never calls
        this, and every leg that does is a timing leg on synthetic inputs."""
        self.skip = frozenset(names)
        for block in self.device_extra_msa + self.device_evoformer:
            block.skip = self.skip

    def _install_substitution(self, msa_mask: torch.Tensor, pair_mask: torch.Tensor) -> None:
        """Point every Evoformer block's substituted ops at their host-torch twins.

        The Evoformer stack only, deliberately: the number being measured is the 48-block error
        growth rate, so leaving the extra-MSA stack entirely on card gives every arm the same
        block-0 input and the same intercept, and a substitution can then only move the slope.
        """
        for block, host in zip(self.device_evoformer, self.evoformer):
            block.substitute = self.substitute
            # Not bound methods: those would loop the blocks back to the model.
            block.host_ops = (functools.partial(_to_host, dtype=self.trunk_dtype),
                              functools.partial(_to_card, device=self._device),
                              _host_twins(host, msa_mask, pair_mask))

    def _tap(self, tag: str, **payload) -> None:
        if self.block_tap is not None:
            self.block_tap(tag, payload)

    # ------------------------------------------------------------------ the two stacks

    def _traceable(self, *masks, name: str = "") -> bool:
        stacks = self.trace_stacks
        return (stacks and (stacks is True or name in stacks) and self.block_tap is None and not self.substitute
                and not self.skip and all(m is None for m in masks)
                and trace_region_size() > 0)

    def _replay(self, name: str, run, *inputs: torch.Tensor) -> tuple | None:
        """`run(*inputs on card)` from a trace keyed on `name` and the input shapes, or None.

        None on the first call at a key: the caller runs its eager loop. A capture must come
        after every program and every persistent buffer the fold allocates lazily exists. A
        buffer first allocated after a capture can sit where the trace keeps an intermediate,
        and each replay then overwrites it: capturing the extra-MSA stack before the Evoformer
        had ever run, or one Evoformer block before the other 47, changed the fold's digest on
        a p150a, while capturing all 48 after a whole eager pass reproduced it exactly.

        The second call runs `run` once eagerly on the same clones and then captures it: a
        capture must not compile or upload anything, and only the exact code it records is
        sure to have compiled every program it dispatches (the `clone`s included). The trace
        owns persistent input buffers that each replay overwrites, and `run` reads clones of
        them, because the blocks deallocate their inputs as they go. The outputs are the
        trace's own buffers: download them, never deallocate them.
        """
        key = (name, *(tuple(t.shape) for t in inputs))
        if key not in self._traces:
            self._traces[key] = None
            return None
        tr = self._traces[key]
        if tr is None:
            bufs = [self._up(t) for t in inputs]
            for out in run(*[ttnn.clone(b) for b in bufs]):
                ttnn.deallocate(out)
            ttnn.synchronize_device(self._device)
            tid, outs = capture_trace(self._device, lambda: run(*[ttnn.clone(b) for b in bufs]))
            tr = self._traces[key] = (tid, bufs, outs)
        else:
            for t, buf in zip(inputs, tr[1]):
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(t.unsqueeze(0).to(torch.bfloat16), layout=ttnn.TILE_LAYOUT,
                                    dtype=ttnn.bfloat16), buf)
        ttnn.execute_trace(self._device, tr[0], cq_id=0, blocking=self.trace_blocking)
        return tr[2]

    def release_traces(self) -> None:
        for tr in self._traces.values():
            if tr is not None:
                ttnn.release_trace(self._device, tr[0])
        self._traces.clear()

    @under_levers
    def extra_msa_stack(self, extra: torch.Tensor, pair: torch.Tensor,
                        extra_mask: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        if self.extra_msa_host:
            # `AF2Model.extra_msa_stack`'s loop, with the taps the device path would emit. The
            # dead MSA track runs for real here rather than collapsing to its constant, which
            # `scripts/af2_port/host_screen.py` already proved is the same pair either way.
            for block in self.extra_msa:
                extra, pair = block(extra, pair, extra_mask, pair_mask)
                self._tap("extra_msa_stack", msa=extra, pair=pair)
            return pair
        assert bool((extra_mask == 0).all()), (
            "this port replaces the extra-MSA track with the constant its outer product mean "
            "collapses to under an all-zero mask; a real extra MSA needs the track written")
        shape = tuple(pair.shape)
        masks = af2_pair_masks(pair_mask, self._device)
        if self._traceable(*masks, name="extra_msa"):
            if len(self._opm_constant_tt) != len(self.opm_constant):
                self._opm_constant_tt = [self._up(c.reshape(1, 1, -1)) for c in self.opm_constant]

            def run(z):
                for block, const in zip(self.device_extra_msa, self._opm_constant_tt):
                    z = block(block._residual(z, ttnn.clone(const)), *masks)
                return (z,)

            out = self._replay("extra_msa", run, pair)
            if out is not None:
                return self._down(out[0], shape)
        z = self._up(pair)
        for index, block in enumerate(self.device_extra_msa):
            if self.block_tap is not None:
                # The dead track, on host, only so the device leg owes the torch leg's taps. It
                # reads the block's INPUT pair, which is what the reference hands it.
                extra = self.extra_msa[index]._msa_track(extra, self._down(z, shape), extra_mask)
            # `outer_product_mean.first` does not reach this path: the constant does not
            # depend on the MSA, and it lands on the pair before the pair track either way.
            const = self._up(self.opm_constant[index].reshape(1, 1, -1))
            z = block(block._residual(z, const), *masks)
            if self.block_tap is not None:
                self._tap("extra_msa_stack", msa=extra, pair=self._down(z, shape))
        if self._pair_handoff():
            # The Evoformer stack takes it from here and deallocates it; `forward` only passes
            # it along, so nothing on host ever looks at these bytes.
            self._pair_card_shape = shape
            return z
        out = self._down(z, shape)
        ttnn.deallocate(z)
        return out

    @under_levers
    def evoformer_stack(self, msa: torch.Tensor, pair: torch.Tensor, msa_mask: torch.Tensor,
                        pair_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.substitute:
            self._install_substitution(msa_mask, pair_mask)
        # `extra_msa_stack` hands the pair over on card under `_pair_handoff`; its host shape
        # comes with it, because a tiled device tensor is padded and no longer says it.
        pair_tt = pair if isinstance(pair, ttnn.Tensor) else None
        msa_shape = tuple(msa.shape)
        pair_shape = self._pair_card_shape if pair_tt is not None else tuple(pair.shape)
        assert pair_shape is not None
        # One set of mask tensors for all 48 blocks. `None` on an all-ones mask, which keeps
        # every fold PXDesign runs today on the arithmetic it ran before, bit for bit.
        pair_masks = af2_pair_masks(pair_mask, self._device)
        msa_mask_tt = (None if bool((msa_mask == 1).all())
                       else self._up(msa_mask.float()))
        if pair_tt is None and self._traceable(msa_mask_tt, *pair_masks, name="evoformer"):
            n = len(self.device_evoformer) if self.trace_blocks is None else self.trace_blocks

            def run(m, z):
                for block in self.device_evoformer[:n]:
                    m, z = block(m, z, None, *pair_masks)
                return m, z

            out = self._replay("evoformer", run, msa, pair)
        else:
            out = None
        if out is not None:
            m, z = out
            if n < len(self.device_evoformer):
                m, z = ttnn.clone(m), ttnn.clone(z)
                for block in self.device_evoformer[n:]:
                    m, z = block(m, z, None, *pair_masks)
                out = self._down(m, msa_shape), self._down(z, pair_shape)
                ttnn.deallocate(m)
                ttnn.deallocate(z)
                return out
            return self._down(m, msa_shape), self._down(z, pair_shape)
        m, z = self._up(msa), (pair_tt if pair_tt is not None else self._up(pair))
        for block in self.device_evoformer:
            m, z = block(m, z, msa_mask_tt, *pair_masks)
            if self.block_tap is not None:
                self._tap("evoformer_iteration", msa=self._down(m, msa_shape),
                          pair=self._down(z, pair_shape))
        out = self._down(m, msa_shape), self._down(z, pair_shape)
        ttnn.deallocate(m)
        ttnn.deallocate(z)
        return out

    # ------------------------------------------------------------------ the template, once

    @staticmethod
    def _template_key(feats: dict, mask_2d: torch.Tensor,
                      multichain_mask: torch.Tensor) -> tuple:
        """Content key over every input the template reads except `pair`.

        The cache is worth having because `AF2Template.forward` is constant in `pair`: with one
        template the pointwise attention softmaxes over a single key, so the weight is exactly
        1.0 and the query drops out. That holds for the monomer only, and `template_cacheable`
        is where the variant is checked. It is NOT constant in the template features, and those
        change with the design: `complex_features` masks the template sequence, so
        `template_aatype` is identical for every design and the whole design dependence sits in
        the coordinates. Two PXDesign backbones against the same target share their target block
        bit for bit and differ by 34 A in the binder, which a key on nothing serves to the wrong
        design.

        Every `template_*` feature goes in, not just the ones read today, so the key cannot go
        stale if the module starts reading one more. The hashed bytes are ~200 KB per call
        against a 0.44 s template pass.
        """
        parts = [feats[k] for k in sorted(feats) if k.startswith("template_")]
        parts += [mask_2d, multichain_mask]

        def digest(t: torch.Tensor) -> tuple:
            # `mask_2d` arrives in the trunk dtype, and numpy has no bfloat16. Widening to float64
            # is exact from every float dtype this model uses, and the dtype string is in the key
            # anyway, so a bf16 arm and an fp32 arm still hash apart.
            raw = t.detach().contiguous()
            raw = raw.double() if raw.dtype.is_floating_point else raw
            return (tuple(t.shape), str(t.dtype),
                    hashlib.blake2b(raw.cpu().numpy().tobytes(), digest_size=16).digest())

        return tuple(digest(t) for t in parts)

    @under_levers
    def template_embedding(self, pair: torch.Tensor, feats: dict, mask_2d: torch.Tensor,
                           multichain_mask: torch.Tensor) -> torch.Tensor:
        key = self._template_key(feats, mask_2d, multichain_mask)
        if self._template_cache is not None and self._template_cache[0] == key:
            # The pass that computed it already fired every hook a tap gate installed; only the
            # passes served from the cache have to re-emit, or the tap counts diverge.
            _, stack_out, embedding = self._template_cache
            self._tap("template_pair_stack", out=stack_out)
            self._tap("template_embedding", out=embedding)
            return embedding
        # A forward hook on the last torch block is dead once the stack is on card, so the tap
        # comes off `run_pair_stack`, which both arms go through.
        stack = []
        run = self.template.run_pair_stack

        def record(act, mask):
            act = run(act, mask)
            stack.append(act)
            self._tap("template_pair_stack", out=act)
            return act

        self.template.run_pair_stack = record
        try:
            embedding = super().template_embedding(pair, feats, mask_2d, multichain_mask)
        finally:
            # Removes the instance-dict entry and restores the bound class method.
            del self.template.run_pair_stack
        if self.template_cacheable:
            self._template_cache = (key, stack[-1], embedding)
        return embedding


def load_af2_device_model(state_dict: dict, *, template: bool = True, **kwargs):
    """`load_af2_model`, then the ttnn stacks. One device context per process."""
    return load_af2_model(state_dict, template=template, cls=AF2DeviceModel,
                          **kwargs).to_device()
