"""Native Tenstorrent (ttnn) implementation of BioEmu-2 (WH + BH).

Reuses tt-bio's shared ``tenstorrent.py`` primitives (``TriangleMultiplication``,
``Transition``, ``PairWeightedAveraging``, ``OuterProductMean``, ``AttentionPairBias``)
and enforces ``TOKEN_BUCKET = 32`` padding + masking + slicing on the token axis.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
import ttnn
from torch import Tensor

from tt_bio import tenstorrent as tt
from tt_bio.token_axis import TOKEN_BUCKET

from .reference import (
    BioMoaReference,
    broadcast_token_pair_to_atom_window,
    broadcast_tokens_to_atoms,
    build_atom_token_matrices,
    gather_center_tokens_from_atomic,
    window_atom_single_to_pair_keys,
    windowed_atom_pair_geometry,
)
from .weights import BioEmu2Config


def _sub_sd(sd: dict[str, Tensor], prefix: str) -> dict[str, Tensor]:
    n = len(prefix)
    return {k[n:]: v for k, v in sd.items() if k.startswith(prefix)}


def _opm_sd(sd: dict[str, Tensor], prefix: str) -> dict[str, Tensor]:
    """Remap BioEmu-2 OPM ``proj_ab.weight`` -> ``tenstorrent.OuterProductMean`` ``proj_a/proj_b``."""
    sub = _sub_sd(sd, prefix)
    w_ab = sub.pop("proj_ab.weight")
    wa, wb = w_ab.chunk(2, dim=0)
    sub["proj_a.weight"] = wa.contiguous()
    sub["proj_b.weight"] = wb.contiguous()
    return sub


def _apb_sd(sd: dict[str, Tensor], prefix: str) -> dict[str, Tensor]:
    """Remap BioEmu-2 AttentionPairBias ``proj_qkv.weight`` + ``proj_q_bias`` -> ``tenstorrent.AttentionPairBias``."""
    sub = _sub_sd(sd, prefix)
    wqkv = sub.pop("proj_qkv.weight")
    wq, wk, wv = wqkv.chunk(3, dim=0)
    sub["proj_q.weight"] = wq.contiguous()
    sub["proj_k.weight"] = wk.contiguous()
    sub["proj_v.weight"] = wv.contiguous()
    sub["proj_q.bias"] = sub.pop("proj_q_bias")
    # tenstorrent.AttentionPairBias expects proj_z.0.weight (norm_z) + proj_z.1.weight (proj_z)
    # when compute_pair_bias=True; we precompute pair bias once per system, so keep norm_z/proj_z separate.
    sub.pop("norm_z.weight", None)
    sub.pop("proj_z.weight", None)
    return sub


def _to_tt(t: Tensor, device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) -> ttnn.Tensor:
    return ttnn.from_torch(t.contiguous().float(), dtype=dtype, layout=layout, device=device)


def _w_to_tt(w: Tensor, device, dtype=ttnn.bfloat16) -> ttnn.Tensor:
    """Upload a PyTorch Linear weight ``[out, in]`` transposed to ``[in, out]`` in TILE_LAYOUT."""
    return ttnn.from_torch(w.t().contiguous().float(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _v_to_tt(v: Tensor, device, dtype=ttnn.bfloat16) -> ttnn.Tensor:
    return ttnn.from_torch(v.contiguous().float(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _tt_linear(x: ttnn.Tensor, w_t: ttnn.Tensor, b: ttnn.Tensor | None, ckc) -> ttnn.Tensor:
    return ttnn.linear(x, w_t, bias=b, compute_kernel_config=ckc)


def _tt_swiglu(x: ttnn.Tensor, w1_t: ttnn.Tensor, w2_t: ttnn.Tensor, w3_t: ttnn.Tensor, ckc) -> ttnn.Tensor:
    a = ttnn.linear(x, w1_t, activation="silu", compute_kernel_config=ckc)
    b = ttnn.linear(x, w2_t, compute_kernel_config=ckc)
    ab = ttnn.multiply(a, b)
    ttnn.deallocate(a)
    ttnn.deallocate(b)
    out = ttnn.linear(ab, w3_t, compute_kernel_config=ckc)
    ttnn.deallocate(ab)
    return out


def _tt_ada_ln(x: ttnn.Tensor, alpha: ttnn.Tensor, beta: ttnn.Tensor, ckc) -> ttnn.Tensor:
    xn = ttnn.layer_norm(x, epsilon=1e-5, compute_kernel_config=ckc)
    one_p_a = ttnn.add(alpha, 1.0)
    scaled = ttnn.multiply(xn, one_p_a)
    ttnn.deallocate(xn)
    ttnn.deallocate(one_p_a)
    out = ttnn.add(scaled, beta)
    ttnn.deallocate(scaled)
    return out


class _TTPairMixerMSALayer:
    def __init__(self, sd: dict[str, Tensor], prefix: str, ckc):
        self.pwa = tt.PairWeightedAveraging(32, 8, _sub_sd(sd, f"{prefix}.pair_weighted_averaging."), ckc)
        self.msa_tr = tt.Transition(_sub_sd(sd, f"{prefix}.msa_transition."), ckc)
        self.opm = tt.OuterProductMean(_opm_sd(sd, f"{prefix}.outer_product_mean."), ckc, scale_bias=False)
        self.tri_out = tt.TriangleMultiplication(False, _sub_sd(sd, f"{prefix}.tri_mul_out."), ckc)
        self.tri_in = tt.TriangleMultiplication(True, _sub_sd(sd, f"{prefix}.tri_mul_in."), ckc)
        self.z_tr = tt.Transition(_sub_sd(sd, f"{prefix}.z_transition."), ckc)

    def __call__(
        self,
        z: ttnn.Tensor,
        m: ttnn.Tensor,
        pair_mask: ttnn.Tensor,
        token_attn_mask: ttnn.Tensor,
        msa_mask: ttnn.Tensor,
        n_msa: float,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        dm = self.pwa(m, z, attn_mask=token_attn_mask)
        m = ttnn.add_(m, dm)
        ttnn.deallocate(dm)
        m = self.msa_tr(m, add_to_input=True)
        z = self.opm(m, msa_mask=msa_mask, n_msa=n_msa, residual=z)
        z = self.tri_out(z, mask=pair_mask, add_to_input=True)
        z = self.tri_in(z, mask=pair_mask, add_to_input=True)
        z = self.z_tr(z, add_to_input=True)
        return z, m


class _TTPairMixerLayer:
    def __init__(self, sd: dict[str, Tensor], prefix: str, ckc):
        self.tri_out = tt.TriangleMultiplication(False, _sub_sd(sd, f"{prefix}.tri_mul_out."), ckc)
        self.tri_in = tt.TriangleMultiplication(True, _sub_sd(sd, f"{prefix}.tri_mul_in."), ckc)
        self.tr_z = tt.Transition(_sub_sd(sd, f"{prefix}.transition_z."), ckc)

    def __call__(self, z: ttnn.Tensor, pair_mask: ttnn.Tensor) -> ttnn.Tensor:
        z = self.tri_out(z, mask=pair_mask, add_to_input=True)
        z = self.tri_in(z, mask=pair_mask, add_to_input=True)
        z = self.tr_z(z, add_to_input=True)
        return z


class _TTTokenDiffusionBlock:
    """Full token-level ConditionedTransformerLayer on ttnn."""

    def __init__(self, sd: dict[str, Tensor], prefix: str, cfg: BioEmu2Config, device, ckc, dtype=ttnn.bfloat16):
        self.dtype = dtype
        self.ckc = ckc
        self.a_s = cfg.a_s
        self.head_dim = cfg.a_s // cfg.token_attention_heads
        self.cond_ln_w = _v_to_tt(sd[f"{prefix}.cond.0.weight"], device, dtype)
        self.cond_ln_b = _v_to_tt(sd[f"{prefix}.cond.0.bias"], device, dtype)
        self.cond_w = _w_to_tt(sd[f"{prefix}.cond.2.weight"], device, dtype)
        self.cond_b = _v_to_tt(sd[f"{prefix}.cond.2.bias"], device, dtype)

        apb_prefix = f"{prefix}.attention.pair_bias_attn."
        self.norm_z_w = sd[f"{apb_prefix}norm_z.weight"].float()
        self.proj_z_w = sd[f"{apb_prefix}proj_z.weight"].float()
        self.apb = tt.AttentionPairBias(
            head_dim=cfg.a_s // cfg.token_attention_heads,
            n_heads=cfg.token_attention_heads,
            compute_pair_bias=False,
            atom_level=False,
            state_dict=_apb_sd(sd, apb_prefix),
            compute_kernel_config=ckc,
            dtype=dtype,
        )
        self.fc1_w = _w_to_tt(sd[f"{prefix}.transition.fc1.weight"], device, dtype)
        self.fc2_w = _w_to_tt(sd[f"{prefix}.transition.fc2.weight"], device, dtype)
        self.fc3_w = _w_to_tt(sd[f"{prefix}.transition.fc3.weight"], device, dtype)

    def precompute_bias(self, z_cpu: Tensor, token_pad_mask: Tensor, device) -> ttnn.Tensor:
        """Precompute static pair bias ``[1, H, T, T]`` with -1e6 key mask on device.

        ``tenstorrent.AttentionPairBias`` computes ``(q @ k^T + z_bias) * head_dim**-0.5``,
        so pre-scale the additive bias by ``sqrt(head_dim)``.
        """
        zn = F.layer_norm(z_cpu.float(), (z_cpu.shape[-1],), weight=self.norm_z_w, bias=None)
        b = F.linear(zn, self.proj_z_w).permute(0, 3, 1, 2)  # [1, H, T, T]
        b = b.masked_fill(~token_pad_mask[:, None, None, :].bool(), -1e6)
        b = b * math.sqrt(self.head_dim)
        return _to_tt(b, device, dtype=self.dtype)

    def __call__(self, x: ttnn.Tensor, z_bias: ttnn.Tensor, c: ttnn.Tensor) -> ttnn.Tensor:
        cn = ttnn.layer_norm(c, weight=self.cond_ln_w, bias=self.cond_ln_b, epsilon=1e-5, compute_kernel_config=self.ckc)
        cs = ttnn.silu(cn)
        ttnn.deallocate(cn)
        cond6 = ttnn.linear(cs, self.cond_w, bias=self.cond_b, compute_kernel_config=self.ckc)
        ttnn.deallocate(cs)
        T = int(cond6.shape[1])
        d = self.a_s
        aa = ttnn.slice(cond6, [0, 0, 0], [1, T, d])
        ab = ttnn.slice(cond6, [0, 0, d], [1, T, 2 * d])
        ag = ttnn.slice(cond6, [0, 0, 2 * d], [1, T, 3 * d])
        ma = ttnn.slice(cond6, [0, 0, 3 * d], [1, T, 4 * d])
        mb = ttnn.slice(cond6, [0, 0, 4 * d], [1, T, 5 * d])
        mg = ttnn.slice(cond6, [0, 0, 5 * d], [1, T, 6 * d])
        ttnn.deallocate(cond6)

        h = _tt_ada_ln(x, aa, ab, self.ckc)
        ttnn.deallocate(aa)
        ttnn.deallocate(ab)
        attn_out = self.apb(h, z_bias, bias_precomputed=True)
        ttnn.deallocate(h)
        scaled = ttnn.multiply(ag, attn_out)
        ttnn.deallocate(ag)
        ttnn.deallocate(attn_out)
        x = ttnn.add(x, scaled)
        ttnn.deallocate(scaled)

        h2 = _tt_ada_ln(x, ma, mb, self.ckc)
        ttnn.deallocate(ma)
        ttnn.deallocate(mb)
        tr_out = _tt_swiglu(h2, self.fc1_w, self.fc2_w, self.fc3_w, self.ckc)
        ttnn.deallocate(h2)
        scaled2 = ttnn.multiply(mg, tr_out)
        ttnn.deallocate(mg)
        ttnn.deallocate(tr_out)
        x = ttnn.add(x, scaled2)
        ttnn.deallocate(scaled2)
        return x


class _TTAtomDiffusionBlock:
    """Sliding-window atom-level ConditionedSlidingWindowTransformerLayer on ttnn."""

    def __init__(self, sd: dict[str, Tensor], prefix: str, cfg: BioEmu2Config, device, ckc, dtype=ttnn.bfloat16):
        self.dtype = dtype
        self.ckc = ckc
        self.atom_s = cfg.atom_s
        self.heads = cfg.atom_attention_heads
        self.head_dim = cfg.atom_s // cfg.atom_attention_heads
        self.W = cfg.atoms_per_window_queries
        self.H = cfg.atoms_per_window_keys

        tl = f"{prefix}.transformer_layer"
        self.cond_ln_w = _v_to_tt(sd[f"{tl}.cond.0.weight"], device, dtype)
        self.cond_ln_b = _v_to_tt(sd[f"{tl}.cond.0.bias"], device, dtype)
        self.cond_w = _w_to_tt(sd[f"{tl}.cond.2.weight"], device, dtype)
        self.cond_b = _v_to_tt(sd[f"{tl}.cond.2.bias"], device, dtype)

        apb = f"{tl}.attention.attention_layer.pair_bias_attn"
        wq, wk, wv = sd[f"{apb}.proj_qkv.weight"].chunk(3, dim=0)
        self.wq_t = _w_to_tt(wq, device, dtype)
        self.bq = _v_to_tt(sd[f"{apb}.proj_q_bias"], device, dtype)
        self.wk_t = _w_to_tt(wk, device, dtype)
        self.wv_t = _w_to_tt(wv, device, dtype)
        self.wg_t = _w_to_tt(sd[f"{apb}.proj_g.weight"], device, dtype)
        self.wo_t = _w_to_tt(sd[f"{apb}.proj_o.weight"], device, dtype)
        self.norm_z_w = sd[f"{apb}.norm_z.weight"].float()
        self.proj_z_w = sd[f"{apb}.proj_z.weight"].float()

        self.fc1_w = _w_to_tt(sd[f"{tl}.transition.fc1.weight"], device, dtype)
        self.fc2_w = _w_to_tt(sd[f"{tl}.transition.fc2.weight"], device, dtype)
        self.fc3_w = _w_to_tt(sd[f"{tl}.transition.fc3.weight"], device, dtype)

    def precompute_bias(self, p_cpu: Tensor, atom_pad_mask: Tensor, device) -> ttnn.Tensor:
        """Precompute static windowed pair bias ``[NW, heads, W, H]`` with -1e6 key mask on device."""
        B, NW, W, H, _ = p_cpu.shape
        ctx = (H - W) // 2
        pn = F.layer_norm(p_cpu.float(), (p_cpu.shape[-1],), weight=self.norm_z_w, bias=None)
        b = F.linear(pn, self.proj_z_w).permute(0, 1, 4, 2, 3)  # [1, NW, heads, W, H]
        mask_k = F.pad(atom_pad_mask.reshape(B, NW * W), (ctx, ctx)).unfold(1, H, W)  # [1, NW, H]
        b = b.masked_fill(~mask_k[:, :, None, None, :].bool(), -1e6)
        return _to_tt(b.reshape(NW, self.heads, W, H), device, dtype=self.dtype)

    def __call__(self, q: ttnn.Tensor, p_bias: ttnn.Tensor, c_to_q: ttnn.Tensor, shift_gather) -> ttnn.Tensor:
        cn = ttnn.layer_norm(c_to_q, weight=self.cond_ln_w, bias=self.cond_ln_b, epsilon=1e-5, compute_kernel_config=self.ckc)
        cs = ttnn.silu(cn)
        ttnn.deallocate(cn)
        cond6 = ttnn.linear(cs, self.cond_w, bias=self.cond_b, compute_kernel_config=self.ckc)
        ttnn.deallocate(cs)
        N_c = int(cond6.shape[1])
        d = self.atom_s
        aa = ttnn.slice(cond6, [0, 0, 0], [1, N_c, d])
        ab = ttnn.slice(cond6, [0, 0, d], [1, N_c, 2 * d])
        ag = ttnn.slice(cond6, [0, 0, 2 * d], [1, N_c, 3 * d])
        ma = ttnn.slice(cond6, [0, 0, 3 * d], [1, N_c, 4 * d])
        mb = ttnn.slice(cond6, [0, 0, 4 * d], [1, N_c, 5 * d])
        mg = ttnn.slice(cond6, [0, 0, 5 * d], [1, N_c, 6 * d])
        ttnn.deallocate(cond6)

        h = _tt_ada_ln(q, aa, ab, self.ckc)
        ttnn.deallocate(aa)
        ttnn.deallocate(ab)

        # Sliding-window attention on [1, N, atom_s]
        N = int(h.shape[-2])
        NW = N // self.W
        q_p = ttnn.linear(h, self.wq_t, bias=self.bq, compute_kernel_config=self.ckc)
        k_full = ttnn.linear(h, self.wk_t, compute_kernel_config=self.ckc)
        v_full = ttnn.linear(h, self.wv_t, compute_kernel_config=self.ckc)
        g = ttnn.linear(h, self.wg_t, activation="sigmoid", compute_kernel_config=self.ckc)
        ttnn.deallocate(h)

        # Gather sliding key/value windows [NW, H, atom_s] via shift_gather (host/device index)
        k_win, v_win = shift_gather(k_full, v_full)
        ttnn.deallocate(k_full)
        ttnn.deallocate(v_full)

        # Tile-aligned head split: [1, NW*W, 128] -> [NW, heads, W, 32], K/V: [NW, heads, H, 32]
        hd = self.head_dim
        q_w = ttnn.reshape(q_p, (NW, 1, self.W, self.atom_s))
        q_hs = [ttnn.slice(q_w, [0, 0, 0, h * hd], [NW, 1, self.W, (h + 1) * hd]) for h in range(self.heads)]
        qh = ttnn.concat(q_hs, dim=1)
        for t in q_hs:
            ttnn.deallocate(t)
        ttnn.deallocate(q_p)

        k_w = ttnn.reshape(k_win, (NW, 1, self.H, self.atom_s))
        k_hs = [ttnn.slice(k_w, [0, 0, 0, h * hd], [NW, 1, self.H, (h + 1) * hd]) for h in range(self.heads)]
        kh = ttnn.concat(k_hs, dim=1)
        for t in k_hs:
            ttnn.deallocate(t)
        ttnn.deallocate(k_win)

        v_w = ttnn.reshape(v_win, (NW, 1, self.H, self.atom_s))
        v_hs = [ttnn.slice(v_w, [0, 0, 0, h * hd], [NW, 1, self.H, (h + 1) * hd]) for h in range(self.heads)]
        vh = ttnn.concat(v_hs, dim=1)
        for t in v_hs:
            ttnn.deallocate(t)
        ttnn.deallocate(v_win)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = ttnn.matmul(qh, kh, transpose_b=True, compute_kernel_config=self.ckc)
        ttnn.deallocate(qh)
        ttnn.deallocate(kh)
        scores = ttnn.multiply_(scores, scale)
        scores = ttnn.add_(scores, p_bias)
        probs = ttnn.softmax(scores, dim=-1, compute_kernel_config=self.ckc, numeric_stable=True)
        ttnn.deallocate(scores)
        ctx = ttnn.matmul(probs, vh, compute_kernel_config=self.ckc)
        ttnn.deallocate(probs)
        ttnn.deallocate(vh)
        ctx_cat = ttnn.experimental.nlp_concat_heads(ctx)
        ttnn.deallocate(ctx)
        ctx = ttnn.reshape(ctx_cat, (1, N, self.atom_s))
        gated = ttnn.multiply(g, ctx)
        ttnn.deallocate(g)
        ttnn.deallocate(ctx)
        attn_out = ttnn.linear(gated, self.wo_t, compute_kernel_config=self.ckc)
        ttnn.deallocate(gated)

        scaled = ttnn.multiply(ag, attn_out)
        ttnn.deallocate(ag)
        ttnn.deallocate(attn_out)
        q = ttnn.add(q, scaled)
        ttnn.deallocate(scaled)

        h2 = _tt_ada_ln(q, ma, mb, self.ckc)
        ttnn.deallocate(ma)
        ttnn.deallocate(mb)
        tr_out = _tt_swiglu(h2, self.fc1_w, self.fc2_w, self.fc3_w, self.ckc)
        ttnn.deallocate(h2)
        scaled2 = ttnn.multiply(mg, tr_out)
        ttnn.deallocate(mg)
        ttnn.deallocate(tr_out)
        q = ttnn.add(q, scaled2)
        ttnn.deallocate(scaled2)
        return q


class _TTDualStreamCoupling:
    def __init__(self, sd: dict[str, Tensor], prefix: str, cfg: BioEmu2Config, device, ckc, dtype=ttnn.bfloat16):
        self.ckc = ckc
        self.a_s = cfg.a_s
        self.atom_s = cfg.atom_s
        self.tot = cfg.a_s + cfg.atom_s

        self.q_ln_w = _v_to_tt(sd[f"{prefix}.q_coupling_cond.0.weight"], device, dtype)
        self.q_ln_b = _v_to_tt(sd[f"{prefix}.q_coupling_cond.0.bias"], device, dtype)
        self.q_cw = _w_to_tt(sd[f"{prefix}.q_coupling_cond.2.weight"], device, dtype)
        self.q_cb = _v_to_tt(sd[f"{prefix}.q_coupling_cond.2.bias"], device, dtype)

        self.s_ln_w = _v_to_tt(sd[f"{prefix}.s_coupling_cond.0.weight"], device, dtype)
        self.s_ln_b = _v_to_tt(sd[f"{prefix}.s_coupling_cond.0.bias"], device, dtype)
        self.s_cw = _w_to_tt(sd[f"{prefix}.s_coupling_cond.2.weight"], device, dtype)
        self.s_cb = _v_to_tt(sd[f"{prefix}.s_coupling_cond.2.bias"], device, dtype)

        self.s2q_1 = _w_to_tt(sd[f"{prefix}.s_to_q_mixer.fc1.weight"], device, dtype)
        self.s2q_2 = _w_to_tt(sd[f"{prefix}.s_to_q_mixer.fc2.weight"], device, dtype)
        self.s2q_3 = _w_to_tt(sd[f"{prefix}.s_to_q_mixer.fc3.weight"], device, dtype)

        self.q2s_1 = _w_to_tt(sd[f"{prefix}.q_to_s_mixer.fc1.weight"], device, dtype)
        self.q2s_2 = _w_to_tt(sd[f"{prefix}.q_to_s_mixer.fc2.weight"], device, dtype)
        self.q2s_3 = _w_to_tt(sd[f"{prefix}.q_to_s_mixer.fc3.weight"], device, dtype)

    def __call__(self, s: ttnn.Tensor, q: ttnn.Tensor, c: ttnn.Tensor, c_to_q: ttnn.Tensor, bcast_s2q, gather_q2s) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        # q coupling cond
        qn = ttnn.layer_norm(c_to_q, weight=self.q_ln_w, bias=self.q_ln_b, epsilon=1e-5, compute_kernel_config=self.ckc)
        qs = ttnn.silu(qn)
        ttnn.deallocate(qn)
        qcond = ttnn.linear(qs, self.q_cw, bias=self.q_cb, compute_kernel_config=self.ckc)
        ttnn.deallocate(qs)
        a3q = ttnn.slice(qcond, [0, 0, 0], [1, int(qcond.shape[1]), self.tot])
        b3q = ttnn.slice(qcond, [0, 0, self.tot], [1, int(qcond.shape[1]), 2 * self.tot])
        g3q = ttnn.slice(qcond, [0, 0, 2 * self.tot], [1, int(qcond.shape[1]), 2 * self.tot + self.atom_s])
        ttnn.deallocate(qcond)

        # s coupling cond
        sn = ttnn.layer_norm(c, weight=self.s_ln_w, bias=self.s_ln_b, epsilon=1e-5, compute_kernel_config=self.ckc)
        ss = ttnn.silu(sn)
        ttnn.deallocate(sn)
        scond = ttnn.linear(ss, self.s_cw, bias=self.s_cb, compute_kernel_config=self.ckc)
        ttnn.deallocate(ss)
        a3s = ttnn.slice(scond, [0, 0, 0], [1, int(scond.shape[1]), self.tot])
        b3s = ttnn.slice(scond, [0, 0, self.tot], [1, int(scond.shape[1]), 2 * self.tot])
        g3s = ttnn.slice(scond, [0, 0, 2 * self.tot], [1, int(scond.shape[1]), 2 * self.tot + self.a_s])
        ttnn.deallocate(scond)

        s_on_q = bcast_s2q(s)
        cat_q = ttnn.concat([s_on_q, q], dim=-1)
        ttnn.deallocate(s_on_q)
        hq = _tt_ada_ln(cat_q, a3q, b3q, self.ckc)
        ttnn.deallocate(cat_q)
        ttnn.deallocate(a3q)
        ttnn.deallocate(b3q)
        dq = _tt_swiglu(hq, self.s2q_1, self.s2q_2, self.s2q_3, self.ckc)
        ttnn.deallocate(hq)
        dq_s = ttnn.multiply(g3q, dq)
        ttnn.deallocate(g3q)
        ttnn.deallocate(dq)

        q_on_s = gather_q2s(q)
        cat_s = ttnn.concat([q_on_s, s], dim=-1)
        ttnn.deallocate(q_on_s)
        hs = _tt_ada_ln(cat_s, a3s, b3s, self.ckc)
        ttnn.deallocate(cat_s)
        ttnn.deallocate(a3s)
        ttnn.deallocate(b3s)
        ds = _tt_swiglu(hs, self.q2s_1, self.q2s_2, self.q2s_3, self.ckc)
        ttnn.deallocate(hs)
        ds_s = ttnn.multiply(g3s, ds)
        ttnn.deallocate(g3s)
        ttnn.deallocate(ds)

        s_out = ttnn.add(s, ds_s)
        q_out = ttnn.add(q, dq_s)
        ttnn.deallocate(ds_s)
        ttnn.deallocate(dq_s)
        return s_out, q_out


@dataclass
class DeviceStaticContext:
    """Device-resident static context shared across all EDM denoising steps."""

    s_inputs: Tensor
    s_trunk: Tensor
    z_trunk: Tensor
    s_trunk_a_tt: ttnn.Tensor
    s_cond_base_tt: ttnn.Tensor
    q_static_tt: ttnn.Tensor
    z_biases_tt: list[ttnn.Tensor]
    p_biases_tt: list[ttnn.Tensor]
    atom_to_token_ids: Tensor
    is_padded_atom: Tensor
    token_center_atom_index: Tensor
    token_pad_mask: Tensor
    atom_mask: Tensor
    # Pre-built gather index matrices/helpers on device
    bcast_mat_tt: ttnn.Tensor | None = None
    gather_mat_tt: ttnn.Tensor | None = None
    # Captured ttnn trace state for the full 16-layer denoiser step
    trace_id: int | None = None
    trace_f_tt: ttnn.Tensor | None = None
    trace_r_tt: ttnn.Tensor | None = None
    trace_out_tt: ttnn.Tensor | None = None
    trace_failed: bool = False


class BioEmu2Device:
    """Native Tenstorrent (WH + BH) execution engine for BioEmu-2."""

    def __init__(
        self,
        state_dict: dict[str, Tensor],
        cfg: BioEmu2Config | None = None,
        device=None,
        on_device_gather: bool = True,
        use_trace: bool = True,
    ):
        self.cfg = cfg or BioEmu2Config()
        self.device = device if device is not None else tt.get_device(trace="diffusion")
        self.on_device_gather = bool(on_device_gather)
        self.use_trace = bool(use_trace) and self.on_device_gather and (tt.trace_region_size() > 0)
        self.ckc = ttnn.init_device_compute_kernel_config(
            self.device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.dtype = ttnn.bfloat16

        # Host reference holds lightweight input/embedding/conditioning layers (run once per system)
        self.host_ref = BioMoaReference(self.cfg).eval()
        self.host_ref.load_state_dict(state_dict, strict=True)

        # Heavy trunk on device: 4 MSA layers + 48 PairMixer layers
        self.msa_layers = [
            _TTPairMixerMSALayer(state_dict, f"sequence_embedder.msa_module.layers.{i}", self.ckc)
            for i in range(self.cfg.msa_blocks)
        ]
        self.pairmixer_layers = [
            _TTPairMixerLayer(state_dict, f"sequence_embedder.pairmixer_module.layers.{i}", self.ckc)
            for i in range(self.cfg.num_blocks)
        ]
        # Recycling norms & projections on device
        self.z_norm_w = _v_to_tt(state_dict["sequence_embedder.z_norm.weight"], self.device, self.dtype)
        self.z_norm_b = _v_to_tt(state_dict["sequence_embedder.z_norm.bias"], self.device, self.dtype)
        self.z_rec_w = _w_to_tt(state_dict["sequence_embedder.z_recycle.weight"], self.device, self.dtype)
        self.s_proj_w = _w_to_tt(state_dict["sequence_embedder.msa_module.s_proj.weight"], self.device, self.dtype)
        self.msa_proj_w = _w_to_tt(state_dict["sequence_embedder.msa_module.msa_proj.weight"], self.device, self.dtype)

        # Heavy diffusion denoiser on device: 16 DualStreamDiffusionLayers + SingleConditioning transitions + Readout
        self.sc_transitions = [
            tt.Transition(_sub_sd(state_dict, f"structure_module.single_conditioner.transitions.{i}."), self.ckc)
            for i in range(self.cfg.conditioning_transition_layers)
        ]
        self.token_blocks = [
            _TTTokenDiffusionBlock(state_dict, f"structure_module.layers.{i}.token_block", self.cfg, self.device, self.ckc, self.dtype)
            for i in range(self.cfg.diffusion_transformer_depth)
        ]
        self.atom_blocks = [
            _TTAtomDiffusionBlock(state_dict, f"structure_module.layers.{i}.atom_block", self.cfg, self.device, self.ckc, self.dtype)
            for i in range(self.cfg.diffusion_transformer_depth)
        ]
        self.couplings = [
            _TTDualStreamCoupling(state_dict, f"structure_module.layers.{i}.coupling", self.cfg, self.device, self.ckc, self.dtype)
            for i in range(self.cfg.diffusion_transformer_depth)
        ]
        self.r_to_q_w = _w_to_tt(state_dict["structure_module.atom_feature_embedder.r_to_q_trans.weight"], self.device, self.dtype)
        self.r_tok_to_a_w = _w_to_tt(state_dict["structure_module.r_token_to_a.weight"], self.device, self.dtype)
        self.ro_s_w = _w_to_tt(state_dict["structure_module.readout.s_to_hidden.weight"], self.device, self.dtype)
        self.ro_q_w = _w_to_tt(state_dict["structure_module.readout.q_to_hidden.weight"], self.device, self.dtype)
        self.ro_ln_w = _v_to_tt(state_dict["structure_module.readout.to_out.0.weight"], self.device, self.dtype)
        self.ro_out_w = _w_to_tt(state_dict["structure_module.readout.to_out.1.weight"], self.device, self.dtype)

    @torch.no_grad()
    def compute_trunk_and_context(self, feats: dict[str, Tensor], num_steps_recycle: int = 3) -> DeviceStaticContext:
        """Run InputEmbedder + 4-recycle PairMixer trunk on device, and precompute diffusion static context."""
        T = int(feats["token_pad_mask"].shape[1])
        if T % TOKEN_BUCKET != 0:
            raise ValueError(f"Token axis {T} must be a multiple of TOKEN_BUCKET={TOKEN_BUCKET}.")

        # 1. InputEmbedder + initial s_init/z_init on host (fast, runs once per system)
        s_inputs = self.host_ref.input_embedder(feats)
        se = self.host_ref.sequence_embedder
        s_init = se.s_init(s_inputs)
        z_init = se.z_init_1(s_inputs)[:, :, None] + se.z_init_2(s_inputs)[:, None, :]
        if se.use_method_conditioning:
            sm, zm = se.method_conditioning(feats["method_feature"], feats["token_pad_mask"])
            s_init = s_init + sm
            if zm is not None:
                z_init = z_init + zm
        z_init = z_init + se.rel_pos(feats["asym_id"], feats["entity_id"], feats["residue_index"], feats["sym_id"])
        z_init = z_init + se.token_bonds(feats["token_bonds"])
        if se.use_contact_conditioning:
            z_init = z_init + se.contact_conditioning(
                feats["contact_conditioning"], feats["contact_threshold"], feats["token_pad_mask"]
            )

        # Prepare MSA input features (constant across recycles)
        msa_parts = [feats["msa"], feats["has_deletion"].unsqueeze(-1), feats["deletion_value"].unsqueeze(-1)]
        if se.msa_module.use_paired_feature:
            msa_parts.append(feats["msa_paired"].unsqueeze(-1))
        msa_in_cpu = torch.cat(msa_parts, dim=-1).float()
        msa_mask_cpu = feats["msa_mask"].float()
        n_msa = float(msa_mask_cpu.bool().any(dim=-1).sum(dim=1).clamp(min=1).item())

        # Masks on device (3D [1, T, T] pair mask for TriangleMultiplication, [M, T, 1] for OuterProductMean)
        tmask = feats["token_pad_mask"].bool()
        pair_mask_cpu = (tmask.unsqueeze(-1) & tmask.unsqueeze(-2)).float()  # [1, T, T]
        token_attn_mask_cpu = torch.where(tmask, 0.0, -1e9).float()  # [1, T]
        opm_msa_mask_cpu = msa_mask_cpu[0].unsqueeze(-1)  # [M, T, 1]

        z_init_tt = _to_tt(z_init, self.device, self.dtype)
        pair_mask_tt = _to_tt(pair_mask_cpu, self.device, self.dtype)
        token_attn_mask_tt = _to_tt(token_attn_mask_cpu, self.device, self.dtype)
        msa_mask_tt = _to_tt(opm_msa_mask_cpu, self.device, self.dtype)

        # Pre-project m_base = msa_proj(msa_in) + s_proj(s_inputs) on device
        s_in_tt = _to_tt(s_inputs, self.device, self.dtype)
        s_proj_tt = ttnn.linear(s_in_tt, self.s_proj_w, compute_kernel_config=self.ckc)
        ttnn.deallocate(s_in_tt)
        msa_in_tt = _to_tt(msa_in_cpu, self.device, self.dtype)
        m_base_tt = ttnn.linear(msa_in_tt, self.msa_proj_w, compute_kernel_config=self.ckc)
        ttnn.deallocate(msa_in_tt)
        m_base_tt = ttnn.add_(m_base_tt, ttnn.reshape(s_proj_tt, (1, 1, T, self.cfg.msa_s)))
        ttnn.deallocate(s_proj_tt)

        # 2. Recycling loop on device: s is updated on host (tiny [1, T, 384]), z on device ([1, T, T, 256])
        s_cur = torch.zeros_like(s_init)
        z_tt = ttnn.zeros_like(z_init_tt)
        for _ in range(num_steps_recycle + 1):
            s_cur = s_init + se.s_recycle(se.s_norm(s_cur))
            zn = ttnn.layer_norm(z_tt, weight=self.z_norm_w, bias=self.z_norm_b, epsilon=1e-5, compute_kernel_config=self.ckc)
            ttnn.deallocate(z_tt)
            zr = ttnn.linear(zn, self.z_rec_w, compute_kernel_config=self.ckc)
            ttnn.deallocate(zn)
            z_tt = ttnn.add(z_init_tt, zr)
            ttnn.deallocate(zr)

            m_tt = ttnn.clone(m_base_tt)
            for msa_layer in self.msa_layers:
                z_tt, m_tt = msa_layer(z_tt, m_tt, pair_mask_tt, token_attn_mask_tt, msa_mask_tt, n_msa)
            ttnn.deallocate(m_tt)

            for pm_layer in self.pairmixer_layers:
                z_tt = pm_layer(z_tt, pair_mask_tt)

        z_trunk_cpu = ttnn.to_torch(z_tt).float()
        ttnn.deallocate(z_tt)
        ttnn.deallocate(z_init_tt)
        ttnn.deallocate(pair_mask_tt)
        ttnn.deallocate(token_attn_mask_tt)
        ttnn.deallocate(msa_mask_tt)
        ttnn.deallocate(m_base_tt)

        # 3. Static context for diffusion (once per system)
        rel_pos = self.host_ref.rel_pos(feats["asym_id"], feats["entity_id"], feats["residue_index"], feats["sym_id"])
        host_ctx = self.host_ref.structure_module.compute_static_context(s_cur.float(), z_trunk_cpu, rel_pos.float(), feats)

        # Precompute per-layer static pair biases on device (saves 6,400 projections across 200 EDM steps)
        z_biases_tt = [blk.precompute_bias(host_ctx.z, host_ctx.token_pad_mask, self.device) for blk in self.token_blocks]
        p_biases_tt = [blk.precompute_bias(host_ctx.atom_encoder_context.p, host_ctx.atom_pad_mask, self.device) for blk in self.atom_blocks]

        # Precompute step-invariant single representations on device
        s_trunk_a = self.host_ref.structure_module.s_trunk_to_a(s_cur.float())
        sc = self.host_ref.structure_module.single_conditioner
        s_cond_base = sc.single_embed(sc.norm_single(torch.cat((s_cur.float(), s_inputs.float()), dim=-1)))

        bcast_mat_tt = None
        gather_mat_tt = None
        if self.on_device_gather:
            bcast_cpu, gather_cpu = build_atom_token_matrices(
                host_ctx.atom_to_token_ids,
                host_ctx.is_padded_atom,
                host_ctx.token_center_atom_index,
                host_ctx.token_pad_mask,
                T,
            )
            bcast_mat_tt = _to_tt(bcast_cpu, self.device, self.dtype)
            gather_mat_tt = _to_tt(gather_cpu, self.device, self.dtype)

        return DeviceStaticContext(
            s_inputs=s_inputs.float(),
            s_trunk=s_cur.float(),
            z_trunk=z_trunk_cpu,
            s_trunk_a_tt=_to_tt(s_trunk_a, self.device, self.dtype),
            s_cond_base_tt=_to_tt(s_cond_base, self.device, self.dtype),
            q_static_tt=_to_tt(host_ctx.atom_encoder_context.q.float(), self.device, self.dtype),
            z_biases_tt=z_biases_tt,
            p_biases_tt=p_biases_tt,
            atom_to_token_ids=host_ctx.atom_to_token_ids,
            is_padded_atom=host_ctx.is_padded_atom,
            token_center_atom_index=host_ctx.token_center_atom_index,
            token_pad_mask=host_ctx.token_pad_mask,
            atom_mask=host_ctx.atom_mask,
            bcast_mat_tt=bcast_mat_tt,
            gather_mat_tt=gather_mat_tt,
        )

    def _denoise_device_core(
        self,
        ctx: DeviceStaticContext,
        f_time_tt: ttnn.Tensor,
        r_tt: ttnn.Tensor,
        r_tok_tt: ttnn.Tensor | None,
        N: int,
    ) -> ttnn.Tensor:
        """Pure on-device 16-layer denoiser + readout. Does NOT deallocate input slots."""
        W, H = self.cfg.atoms_per_window_queries, self.cfg.atoms_per_window_keys
        ctx_pad = (H - W) // 2
        NW = N // W

        c_tt = ttnn.add(ctx.s_cond_base_tt, f_time_tt)
        for tr in self.sc_transitions:
            c_tt = tr(c_tt, add_to_input=True)

        r_q_tt = ttnn.linear(r_tt, self.r_to_q_w, compute_kernel_config=self.ckc)
        q_tt = ttnn.add(ctx.q_static_tt, r_q_tt)
        ttnn.deallocate(r_q_tt)

        if r_tok_tt is None:
            assert ctx.gather_mat_tt is not None
            r_tok_local = ttnn.matmul(ctx.gather_mat_tt, r_tt, compute_kernel_config=self.ckc)
            r_a_tt = ttnn.linear(r_tok_local, self.r_tok_to_a_w, compute_kernel_config=self.ckc)
            ttnn.deallocate(r_tok_local)
        else:
            r_a_tt = ttnn.linear(r_tok_tt, self.r_tok_to_a_w, compute_kernel_config=self.ckc)
        a_tt = ttnn.add(ctx.s_trunk_a_tt, r_a_tt)
        ttnn.deallocate(r_a_tt)

        # Broadcast c -> c_to_q once per step, and set up token<->atom & sliding-window gathers
        if self.on_device_gather and ctx.bcast_mat_tt is not None and ctx.gather_mat_tt is not None:
            c_to_q_tt = ttnn.matmul(ctx.bcast_mat_tt, c_tt, compute_kernel_config=self.ckc)

            def _bcast_s2q(s_dev: ttnn.Tensor) -> ttnn.Tensor:
                return ttnn.matmul(ctx.bcast_mat_tt, s_dev, compute_kernel_config=self.ckc)

            def _gather_q2s(q_dev: ttnn.Tensor) -> ttnn.Tensor:
                return ttnn.matmul(ctx.gather_mat_tt, q_dev, compute_kernel_config=self.ckc)

            def _shift_gather(k_dev: ttnn.Tensor, v_dev: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
                d_a = self.cfg.atom_s
                kv = ttnn.concat([k_dev, v_dev], dim=-1)
                kv_w = ttnn.reshape(kv, (1, NW, W, 2 * d_a))
                kv_win = tt._atom_shift_gather(kv_w)
                ttnn.deallocate(kv)
                kv_win2 = ttnn.reshape(kv_win, (NW, H, 2 * d_a))
                k_win = ttnn.slice(kv_win2, [0, 0, 0], [NW, H, d_a])
                v_win = ttnn.slice(kv_win2, [0, 0, d_a], [NW, H, 2 * d_a])
                ttnn.deallocate(kv_win)
                return k_win, v_win
        else:
            c_cpu = ttnn.to_torch(c_tt).float()
            c_to_q_tt = _to_tt(broadcast_tokens_to_atoms(c_cpu, ctx.atom_to_token_ids, ctx.is_padded_atom, 1), self.device, self.dtype)

            def _bcast_s2q(s_dev: ttnn.Tensor) -> ttnn.Tensor:
                s_c = ttnn.to_torch(s_dev).float()
                return _to_tt(broadcast_tokens_to_atoms(s_c, ctx.atom_to_token_ids, ctx.is_padded_atom, 1), self.device, self.dtype)

            def _gather_q2s(q_dev: ttnn.Tensor) -> ttnn.Tensor:
                q_c = ttnn.to_torch(q_dev).float()
                return _to_tt(gather_center_tokens_from_atomic(q_c, ctx.token_center_atom_index, ctx.token_pad_mask, 1), self.device, self.dtype)

            def _shift_gather(k_dev: ttnn.Tensor, v_dev: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
                kc = ttnn.to_torch(k_dev).float()
                vc = ttnn.to_torch(v_dev).float()
                kw = F.pad(kc, (0, 0, ctx_pad, ctx_pad)).unfold(1, H, W).transpose(-1, -2).reshape(NW, H, -1)
                vw = F.pad(vc, (0, 0, ctx_pad, ctx_pad)).unfold(1, H, W).transpose(-1, -2).reshape(NW, H, -1)
                return _to_tt(kw, self.device, self.dtype), _to_tt(vw, self.device, self.dtype)

        for i in range(self.cfg.diffusion_transformer_depth):
            q_tt = self.atom_blocks[i](q_tt, ctx.p_biases_tt[i], c_to_q_tt, _shift_gather)
            a_tt = self.token_blocks[i](a_tt, ctx.z_biases_tt[i], c_tt)
            a_tt, q_tt = self.couplings[i](a_tt, q_tt, c_tt, c_to_q_tt, _bcast_s2q, _gather_q2s)

        ttnn.deallocate(c_tt)
        ttnn.deallocate(c_to_q_tt)

        # ReadoutSuperposition
        ah_tt = ttnn.linear(a_tt, self.ro_s_w, compute_kernel_config=self.ckc)
        ttnn.deallocate(a_tt)
        ah_q_tt = _bcast_s2q(ah_tt)
        ttnn.deallocate(ah_tt)
        qh_tt = ttnn.linear(q_tt, self.ro_q_w, compute_kernel_config=self.ckc)
        ttnn.deallocate(q_tt)
        h_ro = ttnn.add(qh_tt, ah_q_tt)
        ttnn.deallocate(qh_tt)
        ttnn.deallocate(ah_q_tt)
        h_ln = ttnn.layer_norm(h_ro, weight=self.ro_ln_w, epsilon=1e-5, compute_kernel_config=self.ckc)
        ttnn.deallocate(h_ro)
        score_tt = ttnn.linear(h_ln, self.ro_out_w, compute_kernel_config=self.ckc)
        ttnn.deallocate(h_ln)
        return score_tt

    @torch.no_grad()
    def denoise_one(self, ctx: DeviceStaticContext, coords: Tensor, sigma: float) -> Tensor:
        """Run one EDM denoising step for a single sample ``[1, N, 3]`` on device."""
        am = ctx.atom_mask
        sig_t = torch.tensor([sigma], dtype=torch.float32)
        c_in = self.host_ref.c_in(sig_t)[:, None, None]
        c_out = self.host_ref.c_out(sig_t)[:, None, None]
        c_skip = self.host_ref.c_skip(sig_t)[:, None, None]
        times = self.host_ref.c_noise(sig_t)

        r_noisy = (c_in * coords.float()).masked_fill(~am[:, :, None], 0.0)
        N = r_noisy.shape[1]
        T = int(ctx.token_pad_mask.shape[1])

        sc = self.host_ref.structure_module.single_conditioner
        f_time = sc.fourier_to_single(sc.norm_fourier(sc.fourier_embed(times)))[:, None, :]  # [1, 1, a_s]
        f_exp = f_time.expand(-1, T, -1).contiguous().float()

        if self.use_trace and not ctx.trace_failed and ctx.bcast_mat_tt is not None and ctx.gather_mat_tt is not None:
            f_host = ttnn.from_torch(f_exp, dtype=self.dtype, layout=ttnn.TILE_LAYOUT)
            r_host = ttnn.from_torch(r_noisy.contiguous().float(), dtype=self.dtype, layout=ttnn.TILE_LAYOUT)
            if ctx.trace_id is None:
                ctx.trace_f_tt = f_host.to(self.device)
                ctx.trace_r_tt = r_host.to(self.device)
                # Warm up program caches eagerly once before trace capture.
                warm_out = self._denoise_device_core(ctx, ctx.trace_f_tt, ctx.trace_r_tt, None, N)
                ttnn.deallocate(warm_out)
                try:
                    tid, out_tt = tt.capture_trace(
                        self.device,
                        lambda: self._denoise_device_core(ctx, ctx.trace_f_tt, ctx.trace_r_tt, None, N),
                    )
                    ctx.trace_id = tid
                    ctx.trace_out_tt = out_tt
                except Exception:
                    ctx.trace_failed = True
                    ttnn.deallocate(ctx.trace_f_tt)
                    ttnn.deallocate(ctx.trace_r_tt)
                    ctx.trace_f_tt = None
                    ctx.trace_r_tt = None

            if ctx.trace_id is not None:
                ttnn.copy_host_to_device_tensor(f_host, ctx.trace_f_tt)
                ttnn.copy_host_to_device_tensor(r_host, ctx.trace_r_tt)
                ttnn.execute_trace(self.device, ctx.trace_id, cq_id=0, blocking=False)
                score = ttnn.to_torch(ctx.trace_out_tt).float()[:, : coords.shape[1], :]
                return c_skip * coords.float() + c_out * score

        f_time_tt = _to_tt(f_exp, self.device, self.dtype)
        r_tt = _to_tt(r_noisy, self.device, self.dtype)
        r_tok_tt = None
        if not (self.on_device_gather and ctx.gather_mat_tt is not None):
            r_tok = gather_center_tokens_from_atomic(r_noisy, ctx.token_center_atom_index, ctx.token_pad_mask, 1)
            r_tok_tt = _to_tt(r_tok, self.device, self.dtype)
        score_tt = self._denoise_device_core(ctx, f_time_tt, r_tt, r_tok_tt, N)
        ttnn.deallocate(f_time_tt)
        ttnn.deallocate(r_tt)
        if r_tok_tt is not None:
            ttnn.deallocate(r_tok_tt)
        score = ttnn.to_torch(score_tt).float()[:, : coords.shape[1], :]
        ttnn.deallocate(score_tt)

        return c_skip * coords.float() + c_out * score

    @torch.no_grad()
    def denoise(self, ctx: DeviceStaticContext, coords: Tensor, sigmas: Tensor) -> Tensor:
        """Denoise a batch of ``M`` samples ``[M, N, 3]``."""
        outs = [self.denoise_one(ctx, coords[i : i + 1], float(sigmas[i].item())) for i in range(coords.shape[0])]
        return torch.cat(outs, dim=0)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | None = None,
        device=None,
    ) -> "BioEmu2Device":
        from tt_bio.bioemu2.weights import load_checkpoint

        sd, cfg = load_checkpoint(checkpoint=checkpoint)
        return cls(sd, cfg=cfg, device=device)

    @torch.no_grad()
    def sample(
        self,
        feats: dict[str, Tensor],
        *,
        num_samples: int = 1,
        num_steps: int = 200,
        step_scale: float = 1.0,
        num_recycles: int = 3,
        seed: int = 42,
        progress_fn=None,
    ) -> Tensor:
        """End-to-end trunk + EDM sampling on device, releasing static context afterward."""
        from tt_bio.bioemu2.sampler import sample_edm

        if progress_fn is not None:
            progress_fn("trunk", 0, num_recycles + 1)
        ctx = self.compute_trunk_and_context(feats, num_steps_recycle=num_recycles)
        if progress_fn is not None:
            progress_fn("trunk", num_recycles + 1, num_recycles + 1)
        try:
            return sample_edm(
                denoise_fn=lambda x, s: self.denoise(ctx, x, s),
                atom_mask=feats["atom_pad_mask"],
                multiplicity=num_samples,
                num_steps=num_steps,
                step_scale=step_scale,
                seed=seed,
                progress_fn=progress_fn,
            )
        finally:
            self.release_context(ctx)

    def release_context(self, ctx: DeviceStaticContext) -> None:
        if ctx.trace_id is not None:
            ttnn.release_trace(self.device, ctx.trace_id)
            ctx.trace_id = None
        for t in (ctx.trace_out_tt, ctx.trace_f_tt, ctx.trace_r_tt):
            if t is not None:
                ttnn.deallocate(t)
        ctx.trace_out_tt = None
        ctx.trace_f_tt = None
        ctx.trace_r_tt = None
        ttnn.deallocate(ctx.s_trunk_a_tt)
        ttnn.deallocate(ctx.s_cond_base_tt)
        ttnn.deallocate(ctx.q_static_tt)
        for t in ctx.z_biases_tt:
            ttnn.deallocate(t)
        for t in ctx.p_biases_tt:
            ttnn.deallocate(t)
        if ctx.bcast_mat_tt is not None:
            ttnn.deallocate(ctx.bcast_mat_tt)
        if ctx.gather_mat_tt is not None:
            ttnn.deallocate(ctx.gather_mat_tt)
