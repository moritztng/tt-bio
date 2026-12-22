"""OF3 TemplateEmbedderAllAtom device port (P8).

OF3 ``TemplateEmbedderAllAtom`` (AF3 Algorithm 16) composes three legs:

  1. ``TemplatePairEmbedderAllAtom`` (feature embedder): eight bias-free linears summed
     into ``a`` [N_templ, N, N, c_t=64] (dgram, pseudo_beta_mask, aatype_1/2, x/y/z unit
     vectors, backbone_mask), plus ``z_bias = linear_z(layer_norm_z(z))`` [1, N, N, c_t]
     shared across templates. ``t_embed = z_bias + a`` [N_templ, N, N, c_t].
  2. ``TemplatePairStack``: two AF2 PairBlocks (tri_mul_out/in + tri_att_start/end +
     swiglu pair_transition, tri_mul_first=True) + a final affine stack layer_norm. The
     block is structurally identical to the MSA module's ``pair_stack`` subtree, so it
     reuses ``PairformerLayer(transform_s=False)`` via ``remap_template_pair_stack``.
     Templates do not interact, so the stack runs per-template (the reference's
     per-template loop is mathematically identical to a batched pass, but the device
     ``TriangleAttention`` reshape assumes a singleton batch dim, so the loop is kept).
  3. Aggregate: ``z_template = linear_t(relu(sum_t(t_stack) / n_templ))`` [1, N, N, c_z].

Reuses the existing ``TriangleMultiplication``/``TriangleAttention``/``Transition``
primitives (the same ones the MSA pair_stack and Protenix-v2 trunk reuse) -- no new
pair primitive. The mask-derived feature products (multichain / pseudo-beta /
backbone-frame pair masks) are precomputed on host and captured in the golden
(``scripts/of3_template_embedder_golden.py``), so the device feature linears are gated
against the exact reference masks, isolating the device linear precision from the mask
logic (same discipline as the RefAtomFeatureEmbedder ``dlm``/``vlm``/``inv_sq_dists``
and the InputEmbedder glue's ``relpos``).

The trunk feeds the template embedder the cycle's ``z = z_init + linear_z(layer_norm_z(z))``
(z starts at zeros); the golden captures the cycle-0 z (a constant shift of ``z_init``)
so the device port is gated against the real trunk input, not a re-computation.
"""
from __future__ import annotations
import os

TMPL_DEDUP = False

import torch
import ttnn

from .tenstorrent import Module, PairformerLayer, accurate_softmax_site, triatt_sdpa_hifi_site
from . import ops
from .openfold3_weights import remap_template_pair_stack, _sub

# OF3 template_pair_stack dims: c_hidden_tri_att=16, no_heads=4 (config.model_config).
_TRI_DIMS = (16, 4)
_TRI_DIMS_128 = (32, 4)


def _mirror_template_block_64_to_128(b: dict) -> dict:
    """Exact channel-mirrored lift of a c_t=64 (head_dim=16, 4 heads) TemplatePairStack block
    to c_z=128 (head_dim=32, 4 heads) on [x, x].

    Because mean([x, x]) == mean(x) and var([x, x]) == var(x), every LayerNorm, TriangleMultiplication,
    TriangleAttention (q scaled by sqrt(2) with padded zero lanes 16..31), and Transition preserves
    [x, x] identically while hitting 100% of Blackhole's c_z=128 fused Pairformer kernels."""
    import math
    s2 = math.sqrt(2.0)
    out = {}
    def _dup1(t): return torch.cat([t, t], dim=0)
    def _pad_in(w): return torch.cat([w, torch.zeros_like(w)], dim=1)
    def _dup_out_pad_in(w): return torch.cat([_pad_in(w), _pad_in(w)], dim=0)
    for k, v in b.items():
        if k.startswith(("tri_mul_out.", "tri_mul_in.")):
            sub = k.split(".", 1)[1]
            if sub in ("norm_in.weight", "norm_in.bias", "norm_out.weight", "norm_out.bias"):
                out[k] = _dup1(v)
            elif sub in ("g_in.weight", "p_in.weight"):
                h = v.shape[0] // 2
                out[k] = torch.cat([_dup_out_pad_in(v[:h]), _dup_out_pad_in(v[h:])], dim=0)
            elif sub in ("g_out.weight", "p_out.weight"):
                out[k] = _dup_out_pad_in(v)
            else:
                out[k] = v
        elif k.startswith(("tri_att_start.", "tri_att_end.")):
            sub = k.split(".", 1)[1]
            if sub in ("layer_norm.weight", "layer_norm.bias"):
                out[k] = _dup1(v)
            elif sub == "linear.weight":
                out[k] = _pad_in(v)
            elif sub in ("mha.linear_q.weight", "mha.linear_k.weight", "mha.linear_v.weight", "mha.linear_g.weight"):
                w = v.reshape(4, 16, 64)
                if sub == "mha.linear_q.weight":
                    w = (w.float() * s2).to(v.dtype)
                wp = torch.zeros((4, 32, 128), dtype=v.dtype)
                wp[:, :16, :64] = w
                out[k] = wp.reshape(128, 128)
            elif sub == "mha.linear_o.weight":
                w = v.reshape(64, 4, 16)
                wp = torch.zeros((64, 4, 32), dtype=v.dtype)
                wp[:, :, :16] = w
                wp2 = wp.reshape(64, 128)
                out[k] = torch.cat([wp2, wp2], dim=0)
            else:
                out[k] = v
        elif k.startswith("transition_z."):
            sub = k.split(".", 1)[1]
            if sub in ("norm.weight", "norm.bias"):
                out[k] = _dup1(v)
            elif sub in ("fc1.weight", "fc2.weight"):
                out[k] = _pad_in(v)
            elif sub == "fc3.weight":
                out[k] = torch.cat([v, v], dim=0)
            else:
                out[k] = v
        else:
            out[k] = v
    return out


def _unbroadcast(key, v):
    """``restype_ti`` / ``restype_tj`` reduced to the row they broadcast, when they are one
    (a stride-0 view is one by construction; anything else is checked, so a caller that
    builds them otherwise keeps the full tensor)."""
    axis = {"restype_ti": -2, "restype_tj": -3}.get(key)
    if axis is None:
        return v
    r = v.narrow(axis, 0, 1)
    return r.contiguous() if v.stride(axis) == 0 or torch.equal(r.expand_as(v), v) else v


class TemplatePairFeatureEmbedder(Module):
    """OF3 ``TemplatePairEmbedderAllAtom`` feature embedder (leg 1).

    Inputs (device bf16, or host tensors for ``feat``):
        feat: dict of per-template feature tensors, each [N_templ, N, N, c_in] (the
              mask products precomputed on host): ``distogram`` (39),
              ``pseudo_beta_pair_mask`` (1), ``restype_ti``/``restype_tj`` (32),
              ``unit_vec_x``/``unit_vec_y``/``unit_vec_z`` (1),
              ``backbone_frame_pair_mask`` (1).
        z:    [1, N, N, c_z=128] -- the cycle trunk pair embedding.

    Outputs (device bf16):
        t_embed: [N_templ, N, N, c_t=64] = z_bias + a
        z_bias:  [1, N, N, c_t=64]       (returned for reuse/debug)
    """

    def __init__(self, state_dict, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        self.w_dgram = self.torch_to_tt("dgram_linear.weight")
        self.w_pbm = self.torch_to_tt("pseudo_beta_mask_linear.weight")
        self.w_aa1 = self.torch_to_tt("aatype_linear_1.weight")
        self.w_aa2 = self.torch_to_tt("aatype_linear_2.weight")
        self.w_x = self.torch_to_tt("x_linear.weight")
        self.w_y = self.torch_to_tt("y_linear.weight")
        self.w_z = self.torch_to_tt("z_linear.weight")
        self.w_bb = self.torch_to_tt("backbone_mask_linear.weight")
        self.w_lnz = self.torch_to_tt("layer_norm_z.weight")
        self.b_lnz = self.torch_to_tt("layer_norm_z.bias")
        self.w_linz = self.torch_to_tt("linear_z.weight")

    def features(self, feat):
        """``a``: the eight feature linears summed. A function of ``feat`` alone, so the
        trunk computes it once and hands it back on every later recycle.

        A host feature is uploaded, projected and freed one at a time, so only ``a`` is
        left on the device. The eight features are 288 tile-padded bf16 channels per
        template slot against ``a``'s 64: at 1536 tokens that is 1.27 GiB per slot that
        otherwise sat through the whole trunk, and a real template adds a slot.

        A host feature that is all zero is skipped: the linears carry no bias, so it projects to
        exactly zero. Without a template that is six of the eight. ``restype_ti`` / ``restype_tj``
        are one per-token row broadcast over the pair (``derive_template_feat``), so they are
        projected at [N_t, N, 1, 32] / [N_t, 1, N, 32] and broadcast by the add: the same values
        as projecting the [N_t, N, N, 32] copy, at 1/N of the upload. At 512 tokens the eight
        uploads were 113 MB and 0.30 s of host time per fold."""
        a = None
        for key, w in (("distogram", self.w_dgram), ("pseudo_beta_pair_mask", self.w_pbm),
                       ("restype_ti", self.w_aa1), ("restype_tj", self.w_aa2),
                       ("unit_vec_x", self.w_x), ("unit_vec_y", self.w_y),
                       ("unit_vec_z", self.w_z), ("backbone_frame_pair_mask", self.w_bb)):
            v = feat[key]
            if torch.is_tensor(v):
                full = list(v.shape[:-1])
                if all(s == 0 for s in v.stride()) and v.reshape(-1)[0].item() == 0.0:
                    continue
                v = _unbroadcast(key, v)
                if not v.any():
                    continue
            x = ttnn.from_torch(v.float(), layout=ttnn.TILE_LAYOUT, device=self.device,
                                dtype=ttnn.bfloat16) if torch.is_tensor(v) else v
            y = self._lin(x, w)
            if torch.is_tensor(v):
                ttnn.deallocate(x)
            a = y if a is None else ttnn.add(a, y)
        if a is None:
            # Every feature was zero, so is `a`; project one to get its shape and dtype.
            a = self._lin(ttnn.from_torch(feat["distogram"].float(), layout=ttnn.TILE_LAYOUT,
                                          device=self.device, dtype=ttnn.bfloat16), self.w_dgram)
        elif [int(d) for d in tuple(a.shape)[:-1]] != full:
            # Only broadcast row/col terms contributed and did not expand to full pair shape.
            z0 = ttnn.zeros(full + [int(a.shape[-1])], dtype=a.dtype, layout=ttnn.TILE_LAYOUT,
                            device=self.device)
            a = ttnn.add(z0, a)
        return a

    def __call__(self, feat, z, a=None):
        lin = self._lin
        zln = ttnn.layer_norm(
            z, weight=self.w_lnz, bias=self.b_lnz, epsilon=1e-5,
            compute_kernel_config=self.compute_kernel_config)
        z_bias = lin(zln, self.w_linz)                       # [1, N, N, 64]
        if a is None:
            a = self.features(feat)
        ttnn.deallocate(zln)

        t_embed = ttnn.add(a, z_bias)                        # broadcast over N_templ
        return t_embed, z_bias


class TemplatePairStack(Module):
    """OF3 ``TemplatePairStack`` (leg 2): 2 AF2 PairBlocks + final stack layer_norm.

    Input (device bf16): ``t_embed`` [N_templ, N, N, c_t=64].
    Output: ``t_stack`` [N_templ, N, N, c_t=64] (final-LN'd, per template).

    ``pair_mask``/``attn_mask`` are PairformerLayer's ``mask`` and ``attn_mask_start``/``_end``.
    They are None for a target whose token axis is already a tile multiple, and carry the token
    bucket's pad mask otherwise (OF3Fold.fold). The single-chain golden passes None either way.
    """

    def __init__(self, state_dict, compute_kernel_config, transpose_bias: bool = True):
        super().__init__(state_dict, compute_kernel_config)
        from . import tenstorrent as _T
        remap = remap_template_pair_stack(state_dict, prefix="template_pair_stack")
        ln_w_raw = state_dict["template_pair_stack.layer_norm.weight"]
        self._mirrored_128 = (not _T.is_wormhole()) and int(ln_w_raw.shape[0]) == 64 and not ops.taping()
        blocks_sd = ([_mirror_template_block_64_to_128(b) for b in remap["blocks"]]
                     if self._mirrored_128 else remap["blocks"])
        tri_dims = _TRI_DIMS_128 if self._mirrored_128 else _TRI_DIMS
        self.blocks = [
            PairformerLayer(*tri_dims, None, None, False, b, compute_kernel_config,
                            scale_pair_bias=False, fp32_softmax=True,
                            transpose_bias=transpose_bias,
                            accurate_softmax=accurate_softmax_site("openfold3.template"),
                            tri_att_sdpa_hifi=triatt_sdpa_hifi_site("openfold3.template", True))
            for b in blocks_sd
        ]
        if self._mirrored_128:
            ln_w = torch.cat([ln_w_raw, ln_w_raw], dim=0).float()
            ln_b_raw = state_dict["template_pair_stack.layer_norm.bias"]
            ln_b = torch.cat([ln_b_raw, ln_b_raw], dim=0).float()
            self.ln_w = ttnn.from_torch(ln_w, layout=ttnn.TILE_LAYOUT, device=self.device, dtype=ttnn.bfloat16)
            self.ln_b = ttnn.from_torch(ln_b, layout=ttnn.TILE_LAYOUT, device=self.device, dtype=ttnn.bfloat16)
        else:
            self.ln_w = self.torch_to_tt("template_pair_stack.layer_norm.weight")
            self.ln_b = self.torch_to_tt("template_pair_stack.layer_norm.bias")

    def __call__(self, t_embed, pair_mask=None, attn_mask=None, keep_mirrored: bool = False):
        nt = t_embed.shape[0]
        outs = []
        for t in range(nt):
            v = t_embed[t:t + 1]                            # [1, N, N, c_t]
            if self._mirrored_128:
                v2 = ttnn.concat([v, v], dim=-1)            # [1, N, N, 128]
                v = v2
            for blk in self.blocks:
                v = ops.checkpoint_segment(
                    lambda v_, b=blk: b(None, v_, pair_mask, attn_mask, attn_mask)[1], v)
            v = ttnn.layer_norm(
                v, weight=self.ln_w, bias=self.ln_b, epsilon=1e-5,
                compute_kernel_config=self.compute_kernel_config)
            if self._mirrored_128 and not keep_mirrored:
                N = int(v.shape[1])
                v_cut = ttnn.slice(v, [0, 0, 0, 0], [1, N, N, 64])
                ttnn.deallocate(v)
                v = v_cut
            outs.append(v)
        if len(outs) == 1:
            return outs[0]
        return ttnn.concat(outs, dim=0)                     # [N_templ, N, N, c_t or 128]


class TemplateEmbedder(Module):
    """OF3 ``TemplateEmbedderAllAtom`` full device port (legs 1+2+3).

    Input (device bf16): ``feat`` (per-template feature dict, see
    TemplatePairFeatureEmbedder) + ``z`` [1, N, N, c_z=128].
    Output: ``z_template`` [1, N, N, c_z=128] = linear_t(relu(mean_t(t_stack))).
    """

    def __init__(self, state_dict, compute_kernel_config, transpose_bias: bool = True):
        super().__init__(state_dict, compute_kernel_config)
        self.fe = TemplatePairFeatureEmbedder(
            _sub(state_dict, "template_pair_embedder"), compute_kernel_config)
        self.ps = TemplatePairStack(state_dict, compute_kernel_config,
                                    transpose_bias=transpose_bias)
        if self.ps._mirrored_128:
            w_lt_raw = state_dict["linear_t.weight"].t().float()  # [64, 128]
            w_lt_128 = torch.cat([w_lt_raw, torch.zeros_like(w_lt_raw)], dim=0).contiguous()
            self.w_lt = ttnn.from_torch(w_lt_128, layout=ttnn.TILE_LAYOUT, device=self.device, dtype=ttnn.bfloat16)
        else:
            self.w_lt = self.torch_to_tt("linear_t.weight")

    def features(self, feat):
        """The z-independent half of leg 1, hoistable out of the recycle loop."""
        return self.fe.features(feat)

    def __call__(self, feat, z, slots=None, a=None, pair_mask=None, attn_mask=None):
        """``slots`` maps every original template slot to its row in ``feat`` after
        ``dedup_template_slots``. The aggregation still sums one term per ORIGINAL slot
        and divides by their count, in the original order, so a deduplicated stack is
        bit-identical to the full one: ``((v+v)+v)+v`` packs to bf16 at every step and
        ``3v`` does not fit in 8 mantissa bits, so the sum cannot be collapsed."""
        t_embed, _ = self.fe(feat, z, a)                    # [n_distinct, N, N, 64]
        t_stack = self.ps(t_embed, pair_mask, attn_mask, keep_mirrored=self.ps._mirrored_128)
        if slots is None:
            slots = list(range(int(t_stack.shape[0])))
        if (os.environ["TT_BIO_OF3_TMPL_DEDUP"] == "1" if "TT_BIO_OF3_TMPL_DEDUP" in os.environ else bool(TMPL_DEDUP)) and len(set(slots)) == 1 and (len(slots) & (len(slots) - 1)) == 0:
            u = t_stack if int(t_stack.shape[0]) == 1 else t_stack[slots[0]:slots[0] + 1]
        else:
            u = t_stack[slots[0]:slots[0] + 1]
            for t in slots[1:]:
                u = ttnn.add(u, t_stack[t:t + 1])
            u = ttnn.multiply(u, 1.0 / len(slots))
        u = ttnn.relu(u)
        return self._lin(u, self.w_lt)                      # [1, N, N, 128]
