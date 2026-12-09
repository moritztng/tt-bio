"""Standalone pure-PyTorch reference implementation of BioEmu-2 (BioMoaCModel).

Matches ``microsoft/bioemu2`` (MIT license) bit-for-bit on ``bioemu2-preview``
weights with zero external runtime dependencies beyond PyTorch.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from math import pi

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .weights import BioEmu2Config

NUM_METHOD_TYPES = 17
CONTACT_UNSPECIFIED = 0
CONTACT_UNSELECTED = 1
NUM_CONTACT_CLASSES = 5


# ---------------------------------------------------------------------------
# Low-level ops & index helpers
# ---------------------------------------------------------------------------


def ada_ln(x: Tensor, alpha: Tensor, beta: Tensor) -> Tensor:
    return F.layer_norm(x, (x.shape[-1],)) * (1.0 + alpha) + beta


def broadcast_tokens_to_atoms(
    per_token: Tensor,
    atom_to_token_ids: Tensor,
    is_padded_atom: Tensor,
    multiplicity: int = 1,
) -> Tensor:
    B, N = atom_to_token_ids.shape
    M = multiplicity
    T, D = per_token.shape[-2], per_token.shape[-1]
    padded = F.pad(per_token.view(B, M, T, D), (0, 0, 0, 1))
    routed = atom_to_token_ids.masked_fill(is_padded_atom, T)
    idx = routed.view(B, 1, N, 1).expand(B, M, N, D)
    return torch.gather(padded, 2, idx).reshape(B * M, N, D)


def scatter_mean_atoms_to_tokens(
    per_atom: Tensor,
    atom_to_token_ids: Tensor,
    is_padded_atom: Tensor,
    num_tokens: int,
    multiplicity: int = 1,
) -> Tensor:
    B, N = atom_to_token_ids.shape
    M = multiplicity
    D = per_atom.shape[-1]
    routed = atom_to_token_ids.masked_fill(is_padded_atom, num_tokens)
    idx = routed.view(B, 1, N, 1).expand(B, M, N, D)
    agg = torch.zeros(B, M, num_tokens + 1, D, dtype=torch.float32, device=per_atom.device)
    agg.scatter_add_(2, idx, per_atom.view(B, M, N, D).float())
    counts = torch.zeros(B, num_tokens + 1, dtype=per_atom.dtype, device=per_atom.device)
    counts.scatter_add_(1, routed, torch.ones_like(routed, dtype=per_atom.dtype))
    agg, counts = agg[:, :, :num_tokens], counts[:, :num_tokens]
    return (agg / (counts.view(B, 1, num_tokens, 1) + 1e-6)).reshape(B * M, num_tokens, D)


def gather_center_tokens_from_atomic(
    x_atomic: Tensor,
    token_center_atom_index: Tensor,
    token_mask: Tensor,
    multiplicity: int = 1,
) -> Tensor:
    B, T = token_center_atom_index.shape
    M = multiplicity
    N, D = x_atomic.shape[-2], x_atomic.shape[-1]
    idx = token_center_atom_index.view(B, 1, T, 1).expand(B, M, T, D)
    x_tok = torch.gather(x_atomic.view(B, M, N, D), 2, idx)
    x_tok = x_tok.masked_fill(~token_mask.view(B, 1, T, 1), 0.0)
    return x_tok.reshape(B * M, T, D)


def build_atom_token_matrices(
    atom_to_token_ids: Tensor,
    is_padded_atom: Tensor,
    token_center_atom_index: Tensor,
    token_pad_mask: Tensor,
    num_tokens: int,
) -> tuple[Tensor, Tensor]:
    """Build exact 0/1 indicator matrices for on-device token<->atom scatter/gather.

    Returns ``(bcast_mat [1, N, T], gather_mat [1, T, N])`` in float32 such that:
    - ``bcast_mat @ s`` matches ``broadcast_tokens_to_atoms(s, ...)``
    - ``gather_mat @ q`` matches ``gather_center_tokens_from_atomic(q, ...)``
    """
    n_atoms = int(atom_to_token_ids.shape[1])
    n_tokens = int(num_tokens)
    bcast = torch.zeros((1, n_atoms, n_tokens), dtype=torch.float32)
    valid_a = (~is_padded_atom[0].bool()).nonzero(as_tuple=False).squeeze(-1)
    if valid_a.numel() > 0:
        bcast[0, valid_a, atom_to_token_ids[0, valid_a].long()] = 1.0

    gather = torch.zeros((1, n_tokens, n_atoms), dtype=torch.float32)
    valid_t = token_pad_mask[0].bool().nonzero(as_tuple=False).squeeze(-1)
    if valid_t.numel() > 0:
        gather[0, valid_t, token_center_atom_index[0, valid_t].long()] = 1.0
    return bcast, gather


def broadcast_token_pair_to_atom_window(
    z: Tensor,
    atom_to_token_ids: Tensor,
    is_padded_atom: Tensor,
    W: int,
    H: int,
) -> Tensor:
    B, N = atom_to_token_ids.shape
    NW = N // W
    ctx = (H - W) // 2
    tok_q = atom_to_token_ids.view(B, NW, W)
    pad_q = is_padded_atom.view(B, NW, W)
    tok_k = F.pad(atom_to_token_ids, (ctx, ctx), value=-1).unfold(1, H, W)
    pad_k = F.pad(is_padded_atom, (ctx, ctx), value=True).unfold(1, H, W)
    D = z.shape[-1]
    z_flat = z.reshape(B, z.shape[1] * z.shape[2], D)
    flat_idx = tok_q.clamp_min(0).unsqueeze(3) * z.shape[1] + tok_k.clamp_min(0).unsqueeze(2)
    flat_idx = flat_idx.reshape(B, NW * W * H, 1).expand(B, NW * W * H, D)
    out = torch.gather(z_flat, 1, flat_idx).view(B, NW, W, H, D)
    out.masked_fill_(pad_q.view(B, NW, W, 1, 1), 0.0)
    out.masked_fill_(pad_k.view(B, NW, 1, H, 1), 0.0)
    return out


def window_atom_single_to_pair_keys(atom_single: Tensor, W: int, H: int) -> Tensor:
    ctx = (H - W) // 2
    padded = F.pad(atom_single, (0, 0, ctx, ctx))
    keys = padded.unfold(1, H, W)
    return keys.transpose(-1, -2).unsqueeze(2)


def windowed_atom_pair_geometry(
    atom_ref_pos: Tensor,
    atom_mask: Tensor,
    atom_uid: Tensor,
    W: int,
    H: int,
    out_dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor]:
    B, N, _ = atom_ref_pos.shape
    NW = N // W
    ctx = (H - W) // 2
    pos_k = F.pad(atom_ref_pos, (0, 0, ctx, ctx)).unfold(1, H, W).transpose(-1, -2).unsqueeze(2)
    pos_q = atom_ref_pos.view(B, NW, W, 1, 3)
    disp = pos_k - pos_q
    inv_dist = 1.0 / (1.0 + (disp * disp).sum(dim=-1, keepdim=True))
    mask_q = atom_mask.view(B, NW, W, 1).bool()
    uid_q = atom_uid.view(B, NW, W, 1).long()
    uid_k_masked = atom_uid.long().masked_fill(~atom_mask.bool(), -1)
    uid_k = F.pad(uid_k_masked, (ctx, ctx), value=-1).unfold(1, H, W).unsqueeze(2)
    same = (mask_q & (uid_q == uid_k)).unsqueeze(-1).to(out_dtype)
    return disp, inv_dist, same


# ---------------------------------------------------------------------------
# Sub-modules
# ---------------------------------------------------------------------------


class Transition(nn.Module):
    def __init__(self, dim: int, hidden: int, out_dim: int | None = None, use_norm: bool = True):
        super().__init__()
        out_dim = out_dim or dim
        self.use_norm = use_norm
        if use_norm:
            self.norm = nn.LayerNorm(dim, eps=1e-5)
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(dim, hidden, bias=False)
        self.fc3 = nn.Linear(hidden, out_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        if self.use_norm:
            x = self.norm(x)
        return self.fc3(F.silu(self.fc1(x)) * self.fc2(x))


class FourierEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(1, dim)

    def forward(self, times: Tensor) -> Tensor:
        return torch.cos(2.0 * pi * self.proj(times.reshape(-1, 1)))


class MultiExponentialTimeEmbedding(nn.Module):
    def __init__(self, dim: int, t_min: float = 1.0, t_max: float = 1e9):
        super().__init__()
        taus = torch.logspace(math.log10(t_min), math.log10(t_max), steps=dim)
        self.register_buffer("taus", taus)

    def forward(self, times: Tensor) -> Tensor:
        return torch.exp(-times.reshape(-1, 1) / self.taus)


class DampedHarmonicTimeEmbedding(nn.Module):
    QUALITY_FACTORS = (0.25, 0.5, 1.0, 2.0)

    def __init__(self, num_timescales: int, t_min: float = 1.0, t_max: float = 1e9):
        super().__init__()
        taus = torch.logspace(math.log10(t_min), math.log10(t_max), steps=num_timescales)
        self.register_buffer("taus", taus)
        self.register_buffer("quality_factors", torch.tensor(self.QUALITY_FACTORS, dtype=torch.float32))

    @property
    def output_dim(self) -> int:
        return self.taus.shape[0] * (1 + 2 * self.quality_factors.shape[0])

    def forward(self, times: Tensor) -> Tensor:
        scaled = times / self.taus[None, :]
        env = torch.exp(-scaled)
        qf = self.quality_factors.to(dtype=times.dtype)
        phase = 2.0 * pi * qf[None, :, None] * scaled[:, None, :]
        mod = env[:, None, :] * torch.stack((torch.sin(phase), torch.cos(phase)), dim=0)
        sin_f = mod[0].transpose(1, 2).reshape(times.shape[0], -1)
        cos_f = mod[1].transpose(1, 2).reshape(times.shape[0], -1)
        return torch.cat([env, sin_f, cos_f], dim=-1)


class FusedRelativePositionEncoder(nn.Module):
    def __init__(self, token_z: int, r_max: int = 32, s_max: int = 2):
        super().__init__()
        self.r_max = r_max
        self.s_max = s_max
        self.embed_rel_pos = nn.Embedding(2 * r_max + 2, token_z)
        self.embed_rel_token = nn.Embedding(2 * r_max + 2, token_z)
        self.embed_same_entity = nn.Linear(1, token_z, bias=False)
        self.embed_rel_chain = nn.Embedding(2 * s_max + 2, token_z)

    def forward(self, asym_id: Tensor, entity_id: Tensor, residue_index: Tensor, sym_id: Tensor) -> Tensor:
        B, T = asym_id.shape
        token_index = torch.arange(T, device=asym_id.device).expand(B, -1)
        same_chain = asym_id[:, :, None] == asym_id[:, None, :]
        same_res = residue_index[:, :, None] == residue_index[:, None, :]
        same_ent = entity_id[:, :, None] == entity_id[:, None, :]
        d_res = (residue_index[:, :, None] - residue_index[:, None, :] + self.r_max).clamp(0, 2 * self.r_max)
        d_res = torch.where(same_chain, d_res, d_res.new_full((), 2 * self.r_max + 1)).long()
        d_tok = (token_index[:, :, None] - token_index[:, None, :] + self.r_max).clamp(0, 2 * self.r_max)
        d_tok = torch.where(same_chain & same_res, d_tok, d_tok.new_full((), 2 * self.r_max + 1)).long()
        d_ch = (sym_id[:, :, None] - sym_id[:, None, :] + self.s_max).clamp(0, 2 * self.s_max)
        d_ch = torch.where(~same_ent, d_ch.new_full((), 2 * self.s_max + 1), d_ch).long()
        return (
            self.embed_rel_pos(d_res)
            + self.embed_rel_token(d_tok)
            + self.embed_same_entity(same_ent.unsqueeze(-1).to(self.embed_same_entity.weight.dtype))
            + self.embed_rel_chain(d_ch)
        )


class ContactConditioning(nn.Module):
    def __init__(self, token_z: int, cutoff_min: float = 4.0, cutoff_max: float = 20.0):
        super().__init__()
        self.fourier_embedding = FourierEmbedding(token_z)
        self.encoder = nn.Linear(token_z + NUM_CONTACT_CLASSES - 1, token_z)
        self.encoding_unspecified = nn.Parameter(torch.zeros(token_z))
        self.encoding_unselected = nn.Parameter(torch.zeros(token_z))
        self.cutoff_min = cutoff_min
        self.cutoff_max = cutoff_max

    def forward(self, contact_conditioning: Tensor, contact_threshold: Tensor, token_pad_mask: Tensor) -> Tensor:
        cc = contact_conditioning[:, :, :, 2:]
        thresh = (contact_threshold - self.cutoff_min) / (self.cutoff_max - self.cutoff_min)
        fourier = self.fourier_embedding(thresh.flatten()).reshape(*thresh.shape, -1)
        out = self.encoder(torch.cat([cc, thresh.unsqueeze(-1), fourier], dim=-1))
        out = (
            out * (1.0 - contact_conditioning[:, :, :, 0:2].sum(dim=-1, keepdim=True))
            + self.encoding_unspecified * contact_conditioning[:, :, :, 0:1]
            + self.encoding_unselected * contact_conditioning[:, :, :, 1:2]
        )
        pair_mask = token_pad_mask.unsqueeze(-1) & token_pad_mask.unsqueeze(-2)
        return out.masked_fill(~pair_mask.unsqueeze(-1), 0.0)


class MethodConditioning(nn.Module):
    def __init__(self, token_s: int, token_z: int, embed_into_pairs: bool = True):
        super().__init__()
        self.embedding = nn.Embedding(NUM_METHOD_TYPES, token_s)
        self.embed_into_pairs = embed_into_pairs
        self.pair_embedding = nn.Embedding(NUM_METHOD_TYPES, token_z) if embed_into_pairs else None

    def forward(self, method_feature: Tensor, token_pad_mask: Tensor) -> tuple[Tensor, Tensor | None]:
        s = self.embedding(method_feature).masked_fill(~token_pad_mask.unsqueeze(-1), 0.0)
        if not self.embed_into_pairs or self.pair_embedding is None:
            return s, None
        pt = self.pair_embedding(method_feature)
        z = pt[:, :, None] + pt[:, None, :]
        pm = token_pad_mask.unsqueeze(-1) & token_pad_mask.unsqueeze(-2)
        return s, z.masked_fill(~pm.unsqueeze(-1), 0.0)


class TriangleMultiplication(nn.Module):
    def __init__(self, dim: int, mode: str):
        super().__init__()
        self.mode = mode
        self.norm_in = nn.LayerNorm(dim, eps=1e-5)
        self.p_in = nn.Linear(dim, 2 * dim, bias=False)
        self.g_in = nn.Linear(dim, 2 * dim, bias=False)
        self.norm_out = nn.LayerNorm(dim)
        self.p_out = nn.Linear(dim, dim, bias=False)
        self.g_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        x_in = self.norm_in(x)
        proj = self.p_in(x_in) * self.g_in(x_in).sigmoid()
        proj = proj.masked_fill(~mask.bool().unsqueeze(-1), 0.0)
        a, b = proj.float().chunk(2, dim=-1)
        if self.mode == "outgoing":
            out = torch.einsum("bikd,bjkd->bijd", a, b)
        else:
            out = torch.einsum("bkid,bkjd->bijd", a, b)
        return self.p_out(self.norm_out(out)) * self.g_out(x_in).sigmoid()


class PairWeightedAveraging(nn.Module):
    def __init__(self, c_m: int, c_z: int, c_h: int = 32, num_heads: int = 8, inf: float = 1e6):
        super().__init__()
        self.c_h = c_h
        self.num_heads = num_heads
        self.inf = inf
        self.norm_m = nn.LayerNorm(c_m)
        self.norm_z = nn.LayerNorm(c_z, bias=True)
        self.proj_m = nn.Linear(c_m, c_h * num_heads, bias=False)
        self.proj_g = nn.Linear(c_m, c_h * num_heads, bias=False)
        self.proj_z = nn.Linear(c_z, num_heads, bias=False)
        self.proj_o = nn.Linear(c_h * num_heads, c_m, bias=False)

    def forward(self, m: Tensor, z: Tensor, mask: Tensor) -> Tensor:
        m = self.norm_m(m)
        v = self.proj_m(m).reshape(*m.shape[:3], self.num_heads, self.c_h).permute(0, 3, 1, 2, 4)
        b = self.proj_z(self.norm_z(z)).permute(0, 3, 1, 2).float()
        b = b.masked_fill(~mask[:, None].bool(), -self.inf)
        w = torch.softmax(b, dim=-1)
        g = self.proj_g(m).sigmoid()
        o = torch.einsum("bhij,bhsjd->bhsid", w, v)
        o = o.permute(0, 2, 3, 1, 4).reshape(*m.shape[:3], self.num_heads * self.c_h)
        return self.proj_o(g * o)


class OuterProductMean(nn.Module):
    def __init__(self, c_in: int, c_hidden: int, c_out: int):
        super().__init__()
        self.norm = nn.LayerNorm(c_in)
        self.proj_ab = nn.Linear(c_in, 2 * c_hidden, bias=False)
        self.proj_o = nn.Linear(c_hidden * c_hidden, c_out)

    def forward(self, m: Tensor, mask: Tensor) -> Tensor:
        mask = mask.bool()
        mp = self.proj_ab(self.norm(m)).masked_fill(~mask.unsqueeze(-1), 0.0)
        a, b = mp.chunk(2, dim=-1)
        num_valid = mask.any(dim=-1).sum(dim=1).clamp(min=1) if mask.ndim == 3 else torch.ones(m.shape[0], device=m.device)
        z = torch.einsum("bsic,bsjd->bijcd", a.float(), b.float())
        z = z.reshape(*z.shape[:3], -1) / num_valid[:, None, None, None]
        return self.proj_o(z.to(m.dtype))


class PairMixerMSALayer(nn.Module):
    def __init__(self, msa_s: int, token_z: int):
        super().__init__()
        self.msa_transition = Transition(msa_s, msa_s * 4)
        self.pair_weighted_averaging = PairWeightedAveraging(msa_s, token_z, c_h=32, num_heads=8)
        self.tri_mul_out = TriangleMultiplication(token_z, mode="outgoing")
        self.tri_mul_in = TriangleMultiplication(token_z, mode="incoming")
        self.z_transition = Transition(token_z, token_z * 4)
        self.outer_product_mean = OuterProductMean(msa_s, 32, token_z)

    def forward(self, z: Tensor, m: Tensor, token_mask: Tensor, msa_mask: Tensor) -> tuple[Tensor, Tensor]:
        m = m + self.pair_weighted_averaging(m, z, token_mask)
        m = m + self.msa_transition(m)
        z = z + self.outer_product_mean(m, msa_mask)
        z = z + self.tri_mul_out(z, token_mask)
        z = z + self.tri_mul_in(z, token_mask)
        z = z + self.z_transition(z)
        return z, m


class PairMixerMSAModule(nn.Module):
    def __init__(self, s_input_dim: int, msa_s: int, token_z: int, msa_blocks: int, num_tokens: int = 33, use_paired_feature: bool = True):
        super().__init__()
        self.use_paired_feature = use_paired_feature
        self.s_proj = nn.Linear(s_input_dim, msa_s, bias=False)
        self.msa_proj = nn.Linear(num_tokens + 2 + int(use_paired_feature), msa_s, bias=False)
        self.layers = nn.ModuleList([PairMixerMSALayer(msa_s, token_z) for _ in range(msa_blocks)])

    def forward(self, z: Tensor, emb: Tensor, feats: dict[str, Tensor]) -> Tensor:
        parts = [feats["msa"], feats["has_deletion"].unsqueeze(-1), feats["deletion_value"].unsqueeze(-1)]
        if self.use_paired_feature:
            parts.append(feats["msa_paired"].unsqueeze(-1))
        m = self.msa_proj(torch.cat(parts, dim=-1).to(emb.dtype)) + self.s_proj(emb).unsqueeze(1)
        tm = feats["token_pad_mask"]
        token_mask = tm.unsqueeze(-1) & tm.unsqueeze(-2)
        msa_mask = feats["msa_mask"]
        for layer in self.layers:
            z, m = layer(z, m, token_mask, msa_mask)
        return z


class PairMixerLayer(nn.Module):
    def __init__(self, token_z: int):
        super().__init__()
        self.tri_mul_out = TriangleMultiplication(token_z, mode="outgoing")
        self.tri_mul_in = TriangleMultiplication(token_z, mode="incoming")
        self.transition_z = Transition(token_z, token_z * 4)

    def forward(self, z: Tensor, pair_mask: Tensor) -> Tensor:
        z = z + self.tri_mul_out(z, pair_mask)
        z = z + self.tri_mul_in(z, pair_mask)
        z = z + self.transition_z(z)
        return z


class PairMixerModule(nn.Module):
    def __init__(self, token_z: int, num_blocks: int):
        super().__init__()
        self.layers = nn.ModuleList([PairMixerLayer(token_z) for _ in range(num_blocks)])

    def forward(self, s: Tensor, z: Tensor, pair_mask: Tensor) -> tuple[Tensor, Tensor]:
        for layer in self.layers:
            z = layer(z, pair_mask)
        return s, z


class PairMixerSequenceEmbedder(nn.Module):
    def __init__(self, cfg: BioEmu2Config):
        super().__init__()
        self.s_init = nn.Linear(cfg.s_input_dim, cfg.token_s, bias=False)
        self.z_init_1 = nn.Linear(cfg.s_input_dim, cfg.token_z, bias=False)
        self.z_init_2 = nn.Linear(cfg.s_input_dim, cfg.token_z, bias=False)
        self.token_bonds = nn.Linear(1, cfg.token_z, bias=False)
        self.rel_pos = FusedRelativePositionEncoder(cfg.token_z, r_max=cfg.r_max, s_max=cfg.s_max)
        self.use_contact_conditioning = cfg.use_contact_conditioning
        if cfg.use_contact_conditioning:
            self.contact_conditioning = ContactConditioning(cfg.token_z)
        self.use_method_conditioning = cfg.use_method_conditioning
        if cfg.use_method_conditioning:
            self.method_conditioning = MethodConditioning(cfg.token_s, cfg.token_z, cfg.embed_method_into_pairs)
        self.msa_module = PairMixerMSAModule(
            cfg.s_input_dim, cfg.msa_s, cfg.token_z, cfg.msa_blocks, cfg.num_msa_tokens, cfg.use_paired_feature
        )
        self.pairmixer_module = PairMixerModule(cfg.token_z, cfg.num_blocks)
        self.s_recycle = nn.Linear(cfg.token_s, cfg.token_s, bias=False)
        self.z_recycle = nn.Linear(cfg.token_z, cfg.token_z, bias=False)
        self.s_norm = nn.LayerNorm(cfg.token_s)
        self.z_norm = nn.LayerNorm(cfg.token_z)
        self.use_unconditional_branch = cfg.use_unconditional_branch
        if cfg.use_unconditional_branch:
            self.uncond_transition = Transition(cfg.token_z, cfg.token_z * 4)

    def forward(self, s_inputs: Tensor, feats: dict[str, Tensor], num_steps_recycle: int = 3, unconditional: bool = False) -> tuple[Tensor, Tensor]:
        s_init = self.s_init(s_inputs)
        z_init = self.z_init_1(s_inputs)[:, :, None] + self.z_init_2(s_inputs)[:, None, :]
        if self.use_method_conditioning:
            sm, zm = self.method_conditioning(feats["method_feature"], feats["token_pad_mask"])
            s_init = s_init + sm
            if zm is not None:
                z_init = z_init + zm
        z_init = z_init + self.rel_pos(feats["asym_id"], feats["entity_id"], feats["residue_index"], feats["sym_id"])
        z_init = z_init + self.token_bonds(feats["token_bonds"])
        if self.use_contact_conditioning:
            z_init = z_init + self.contact_conditioning(
                feats["contact_conditioning"], feats["contact_threshold"], feats["token_pad_mask"]
            )
        if unconditional:
            return s_init, z_init + self.uncond_transition(self.z_norm(z_init))

        s = torch.zeros_like(s_init)
        z = torch.zeros_like(z_init)
        mask = feats["token_pad_mask"]
        pair_mask = mask.unsqueeze(-1) & mask.unsqueeze(-2)
        for _ in range(num_steps_recycle + 1):
            s = s_init + self.s_recycle(self.s_norm(s))
            z = z_init + self.z_recycle(self.z_norm(z))
            z = self.msa_module(z, s_inputs, feats)
            s, z = self.pairmixer_module(s, z, pair_mask)
        return s, z


# ---------------------------------------------------------------------------
# Attention & Transformer blocks
# ---------------------------------------------------------------------------


class AttentionPairBias(nn.Module):
    def __init__(self, c_s: int, c_z: int, num_heads: int, inf: float = 1e6):
        super().__init__()
        self.c_s = c_s
        self.num_heads = num_heads
        self.head_dim = c_s // num_heads
        self.inf = inf
        self.proj_qkv = nn.Linear(c_s, 3 * c_s, bias=False)
        self.proj_q_bias = nn.Parameter(torch.zeros(c_s))
        self.proj_g = nn.Linear(c_s, c_s, bias=False)
        self.norm_z = nn.LayerNorm(c_z, bias=False)
        self.proj_z = nn.Linear(c_z, num_heads, bias=False)
        self.proj_o = nn.Linear(c_s, c_s, bias=False)

    def forward(self, s: Tensor, z: Tensor, mask: Tensor, multiplicity: int = 1) -> Tensor:
        BM, N, _ = s.shape
        B = z.shape[0]
        qkv = self.proj_qkv(s)
        q, k, v = qkv.chunk(3, dim=-1)
        q = (q + self.proj_q_bias).view(BM, N, self.num_heads, self.head_dim).float()
        k = k.view(BM, N, self.num_heads, self.head_dim).float()
        v = v.view(BM, N, self.num_heads, self.head_dim).float()
        g = self.proj_g(s).sigmoid()
        z_f = self.proj_z(self.norm_z(z)).permute(0, 3, 1, 2).float()  # [B, H, N, N]
        attn = torch.einsum("bihd,bjhd->bhij", q, k) / (self.head_dim ** 0.5)
        if multiplicity > 1:
            attn.view(B, multiplicity, self.num_heads, N, N).add_(z_f.unsqueeze(1))
            attn.view(B, multiplicity, self.num_heads, N, N).masked_fill_(~mask[:, None, None, None, :].bool(), -self.inf)
        else:
            attn = attn + z_f
            attn = attn.masked_fill(~mask[:, None, None, :].bool(), -self.inf)
        attn = attn.softmax(dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", attn, v).to(g.dtype).reshape(BM, N, self.c_s)
        return self.proj_o(g * o)


class AttentionPairBiasSlidingWindow(nn.Module):
    def __init__(self, c_s: int, c_z: int, num_heads: int, window_queries: int = 32, window_keys: int = 128, inf: float = 1e6):
        super().__init__()
        self.c_s = c_s
        self.num_heads = num_heads
        self.head_dim = c_s // num_heads
        self.window_queries = window_queries
        self.window_keys = window_keys
        self.inf = inf
        self.proj_qkv = nn.Linear(c_s, 3 * c_s, bias=False)
        self.proj_q_bias = nn.Parameter(torch.zeros(c_s))
        self.proj_g = nn.Linear(c_s, c_s, bias=False)
        self.norm_z = nn.LayerNorm(c_z, bias=False)
        self.proj_z = nn.Linear(c_z, num_heads, bias=False)
        self.proj_o = nn.Linear(c_s, c_s, bias=False)

    def forward(self, s: Tensor, z: Tensor, mask: Tensor, multiplicity: int = 1) -> Tensor:
        B, NW, W, H, _ = z.shape
        folded = s.shape[0]
        BM = folded // NW
        ctx = (H - W) // 2
        qkv = self.proj_qkv(s)
        q_raw, kv_raw = qkv.split([self.c_s, 2 * self.c_s], dim=-1)
        q = (q_raw + self.proj_q_bias).view(folded, W, self.num_heads, self.head_dim).float()
        g = self.proj_g(s).sigmoid()
        kv = (
            F.pad(kv_raw.reshape(BM, NW * W, 2 * self.c_s), (0, 0, ctx, ctx))
            .unfold(1, H, W)
            .transpose(-1, -2)
            .reshape(folded, H, 2, self.num_heads, self.head_dim)
            .float()
        )
        k, v = kv.unbind(dim=2)
        mask_k = F.pad(mask.reshape(B, NW * W), (ctx, ctx)).unfold(1, H, W)
        z_bias = self.proj_z(self.norm_z(z)).permute(0, 1, 4, 2, 3).float()
        attn = torch.einsum("bihd,bjhd->bhij", q, k) / (self.head_dim ** 0.5)
        attn.view(B, multiplicity, NW, self.num_heads, W, H).add_(z_bias.unsqueeze(1))
        attn.view(B, multiplicity, NW, self.num_heads, W, H).masked_fill_(~mask_k[:, None, :, None, None, :].bool(), -self.inf)
        attn = attn.softmax(dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", attn, v).to(g.dtype).reshape(folded, W, self.c_s)
        return self.proj_o(g * o)


class AttentionLayer(nn.Module):
    def __init__(self, heads: int, dim: int, dim_pairwise: int, is_sliding_window: bool = False, window_queries: int = 32, window_keys: int = 128):
        super().__init__()
        if is_sliding_window:
            self.pair_bias_attn: nn.Module = AttentionPairBiasSlidingWindow(dim, dim_pairwise, heads, window_queries, window_keys)
        else:
            self.pair_bias_attn = AttentionPairBias(dim, dim_pairwise, heads)

    def forward(self, tokens: Tensor, pairs: Tensor, mask: Tensor, multiplicity: int = 1) -> Tensor:
        return self.pair_bias_attn(tokens, pairs, mask, multiplicity=multiplicity)


class SlidingWindowAttentionLayer(nn.Module):
    def __init__(self, window_queries: int, window_keys: int, heads: int, dim: int, dim_pairwise: int):
        super().__init__()
        self.W = window_queries
        self.H = window_keys
        self.attention_layer = AttentionLayer(heads, dim, dim_pairwise, is_sliding_window=True, window_queries=window_queries, window_keys=window_keys)

    def forward(self, tokens: Tensor, pairs: Tensor, mask: Tensor, multiplicity: int = 1) -> Tensor:
        BM, N, D = tokens.shape
        NW = N // self.W
        tok_w = tokens.view(BM * NW, self.W, D)
        mask_w = mask.reshape(pairs.shape[0] * NW, self.W)
        pairs_w = pairs.view(pairs.shape[0], NW, self.W, self.H, -1)
        out = self.attention_layer(tok_w, pairs_w, mask_w, multiplicity=multiplicity)
        return out.view(BM, N, D)


class ConditionedTransformerLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_pairwise: int,
        dim_cond: int,
        heads: int,
        transition_hidden: int,
        is_sliding_window: bool = False,
        window_queries: int = 32,
        window_keys: int = 128,
        lns_scale: float = 1.0,
    ):
        super().__init__()
        self.lns_scale = lns_scale
        self.cond = nn.Sequential(nn.LayerNorm(dim_cond), nn.SiLU(), nn.Linear(dim_cond, 6 * dim))
        if is_sliding_window:
            self.attention: nn.Module = SlidingWindowAttentionLayer(window_queries, window_keys, heads, dim, dim_pairwise)
        else:
            self.attention = AttentionLayer(heads, dim, dim_pairwise)
        self.transition = Transition(dim, transition_hidden, use_norm=False)

    def forward(self, x: Tensor, pairs: Tensor, c: Tensor, mask: Tensor, multiplicity: int = 1) -> Tensor:
        aa, ab, ag, ma, mb, mg = self.cond(c).chunk(6, dim=-1)
        x = x + ag * self.attention(self.lns_scale * ada_ln(x, aa, ab), pairs, mask, multiplicity=multiplicity)
        x = x + mg * self.transition(self.lns_scale * ada_ln(x, ma, mb))
        return x


class ConditionedSlidingWindowTransformerLayer(nn.Module):
    def __init__(self, window_queries: int, window_keys: int, dim: int, dim_pairwise: int, dim_cond: int, heads: int, transition_hidden: int, lns_scale: float = 1.0):
        super().__init__()
        self.transformer_layer = ConditionedTransformerLayer(
            dim, dim_pairwise, dim_cond, heads, transition_hidden,
            is_sliding_window=True, window_queries=window_queries, window_keys=window_keys, lns_scale=lns_scale,
        )

    def forward(self, x: Tensor, pairs: Tensor, c: Tensor, mask: Tensor, multiplicity: int = 1) -> Tensor:
        return self.transformer_layer(x, pairs, c, mask, multiplicity=multiplicity)


# ---------------------------------------------------------------------------
# Atom encoder, InputEmbedder, DualStreamDiffusionModule, BioMoaReference
# ---------------------------------------------------------------------------


@dataclass
class AtomEncoderStaticContext:
    q: Tensor
    c: Tensor
    p: Tensor
    atom_pad_mask: Tensor
    atom_to_token_ids: Tensor
    token_pad_mask: Tensor


class AtomAttentionEncoder(nn.Module):
    def __init__(
        self,
        atom_s: int,
        atom_z: int,
        token_s: int,
        token_z: int,
        W: int = 32,
        H: int = 128,
        atom_encoder_depth: int = 3,
        atom_encoder_heads: int = 4,
        structure_prediction: bool = True,
        use_atom_encoder: bool = True,
        use_atom_to_token_aggregation: bool = True,
        use_dynamics_conditioning: bool = False,
        downscale_condition_contrib: bool = False,
        dt_embed_num_timescales: int = 32,
    ):
        super().__init__()
        self.W = W
        self.H = H
        self.structure_prediction = structure_prediction
        self.use_atom_encoder = use_atom_encoder
        self.use_atom_to_token_aggregation = use_atom_to_token_aggregation
        self.use_dynamics_conditioning = use_dynamics_conditioning and structure_prediction
        self.downscale_condition_contrib = downscale_condition_contrib and self.use_dynamics_conditioning

        self.proj_atom_continuous = nn.Linear(4, atom_s, bias=False)
        self.embed_element = nn.Embedding(128, atom_s)
        self.embed_atom_name_chars = nn.ModuleList([nn.Embedding(64, atom_s) for _ in range(4)])
        self.embed_atompair_ref_pos = nn.Linear(3, atom_z, bias=False)
        self.embed_atompair_ref_dist = nn.Linear(1, atom_z, bias=False)
        self.embed_atompair_mask = nn.Linear(1, atom_z, bias=False)

        if structure_prediction:
            self.s_to_c_trans = nn.Sequential(nn.LayerNorm(token_s), nn.Linear(token_s, atom_s, bias=False))
            self.z_to_p_trans = nn.Sequential(nn.LayerNorm(token_z), nn.Linear(token_z, atom_z, bias=False))
            self.r_to_q_trans = nn.Linear(3, atom_s, bias=False)

        if self.use_dynamics_conditioning:
            self.cond_to_q_trans = nn.Linear(3, atom_s, bias=False)
            if self.downscale_condition_contrib:
                self.dt_gate_embed = MultiExponentialTimeEmbedding(dt_embed_num_timescales)
                self.dt_gate_log_w = nn.Parameter(torch.zeros(dt_embed_num_timescales))

        self.c_to_p_trans_k = nn.Sequential(nn.ReLU(), nn.Linear(atom_s, atom_z, bias=False))
        self.c_to_p_trans_q = nn.Sequential(nn.ReLU(), nn.Linear(atom_s, atom_z, bias=False))
        self.p_mlp = nn.Sequential(
            nn.ReLU(), nn.Linear(atom_z, atom_z, bias=False),
            nn.ReLU(), nn.Linear(atom_z, atom_z, bias=False),
            nn.ReLU(), nn.Linear(atom_z, atom_z, bias=False),
        )
        if use_atom_encoder:
            self.atom_encoder_layers = nn.ModuleList([
                ConditionedSlidingWindowTransformerLayer(W, H, atom_s, atom_z, atom_s, atom_encoder_heads, 4 * atom_s)
                for _ in range(atom_encoder_depth)
            ])
        if use_atom_to_token_aggregation:
            self.atom_to_token_trans = nn.Sequential(
                nn.Linear(atom_s, 2 * token_s if structure_prediction else token_s, bias=False), nn.ReLU()
            )

    def compute_static_context(self, feats: dict[str, Tensor], s_trunk: Tensor | None = None, z: Tensor | None = None) -> AtomEncoderStaticContext:
        ref_pos = feats["template_coords"]
        B, N, _ = ref_pos.shape
        atom_pad_mask = feats["atom_pad_mask"].bool()
        is_padded = ~atom_pad_mask
        c = self.proj_atom_continuous(torch.cat([ref_pos, feats["charge"].unsqueeze(-1)], dim=-1))
        c = c + self.embed_element(feats["element"])
        for i, emb in enumerate(self.embed_atom_name_chars):
            c = c + emb(feats["name_encoding"][:, :, i])
        c = c.masked_fill(is_padded.unsqueeze(-1), 0.0)
        NW = N // self.W
        disp, inv_d, same = windowed_atom_pair_geometry(ref_pos, atom_pad_mask, feats["ref_space_uid"], self.W, self.H, c.dtype)
        p = self.embed_atompair_ref_pos(disp) + self.embed_atompair_ref_dist(inv_d) + self.embed_atompair_mask(same)
        p = p.masked_fill(~same.bool(), 0.0)
        q = c
        if self.structure_prediction:
            assert s_trunk is not None and z is not None
            c = c + broadcast_tokens_to_atoms(self.s_to_c_trans(s_trunk), feats["token_idx_at_atom"], is_padded)
            p = p + broadcast_token_pair_to_atom_window(self.z_to_p_trans(z), feats["token_idx_at_atom"], is_padded, self.W, self.H)
        p = p + self.c_to_p_trans_q(c.view(B, NW, self.W, 1, -1))
        p = p + self.c_to_p_trans_k(window_atom_single_to_pair_keys(c, self.W, self.H))
        p = p + self.p_mlp(p)
        return AtomEncoderStaticContext(q, c, p, atom_pad_mask, feats["token_idx_at_atom"], feats["token_pad_mask"].bool())

    def apply_dynamic(
        self,
        ctx: AtomEncoderStaticContext,
        r: Tensor | None,
        multiplicity: int = 1,
        coords_cond: Tensor | None = None,
        is_dynamics_conditioned: Tensor | None = None,
        dt: Tensor | None = None,
    ) -> tuple[Tensor | None, Tensor, Tensor, Tensor]:
        q, c, p = ctx.q, ctx.c, ctx.p
        if self.structure_prediction:
            assert r is not None
            q = q.repeat_interleave(multiplicity, 0) + self.r_to_q_trans(r)
            if self.use_dynamics_conditioning and coords_cond is not None and is_dynamics_conditioned is not None:
                cond_c = self.cond_to_q_trans(coords_cond)
                if self.downscale_condition_contrib:
                    assert dt is not None
                    decay = self.dt_gate_embed(dt.expand(-1, multiplicity).reshape(-1, 1))
                    gate = (decay * F.softplus(self.dt_gate_log_w)).sum(-1, keepdim=True)
                    cond_c = cond_c * gate.unsqueeze(-1)
                cond_mask = ~is_dynamics_conditioned.expand(-1, multiplicity).reshape(-1, 1, 1)
                q = q + cond_c.masked_fill(cond_mask, 0.0)
        c = c.repeat_interleave(multiplicity, 0)
        if self.use_atom_encoder:
            for layer in self.atom_encoder_layers:
                q = layer(q, p, c, mask=ctx.atom_pad_mask, multiplicity=multiplicity)
        a = None
        if self.use_atom_to_token_aggregation:
            a = scatter_mean_atoms_to_tokens(
                self.atom_to_token_trans(q), ctx.atom_to_token_ids, ~ctx.atom_pad_mask,
                num_tokens=ctx.token_pad_mask.shape[1], multiplicity=multiplicity,
            )
        return a, q, c, p


class InputEmbedder(nn.Module):
    def __init__(self, cfg: BioEmu2Config):
        super().__init__()
        self.num_token_types = cfg.num_token_types
        self.num_pocket_classes = cfg.num_pocket_classes
        self.atom_attention_encoder = AtomAttentionEncoder(
            cfg.atom_s, cfg.atom_z, cfg.token_s, cfg.token_z,
            cfg.atoms_per_window_queries, cfg.atoms_per_window_keys,
            atom_encoder_depth=3, atom_encoder_heads=4, structure_prediction=False,
        )

    def forward(self, feats: dict[str, Tensor]) -> Tensor:
        ctx = self.atom_attention_encoder.compute_static_context(feats)
        a, _, _, _ = self.atom_attention_encoder.apply_dynamic(ctx, r=None, multiplicity=1)
        assert a is not None
        res_oh = F.one_hot(feats["res_type"], num_classes=self.num_token_types).to(a.dtype)
        poc_oh = F.one_hot(feats["pocket_feature"], num_classes=self.num_pocket_classes).to(a.dtype)
        return torch.cat([a, res_oh, feats["profile"].to(a.dtype), feats["deletion_mean"].to(a.dtype).unsqueeze(-1), poc_oh], dim=-1)


class DistogramModule(nn.Module):
    def __init__(self, token_z: int, num_bins: int):
        super().__init__()
        self.distogram = nn.Linear(token_z, num_bins)

    def forward(self, z: Tensor) -> Tensor:
        return self.distogram(z + z.transpose(1, 2))


class SingleConditioning(nn.Module):
    def __init__(self, cfg: BioEmu2Config):
        super().__init__()
        in_dim = cfg.token_s + cfg.s_input_dim
        self.norm_single = nn.LayerNorm(in_dim)
        self.single_embed = nn.Linear(in_dim, cfg.a_s)
        self.fourier_embed = FourierEmbedding(cfg.dim_fourier)
        self.norm_fourier = nn.LayerNorm(cfg.dim_fourier)
        self.fourier_to_single = nn.Linear(cfg.dim_fourier, cfg.a_s, bias=False)
        self.use_dt_conditioning = cfg.use_dynamics_conditioning
        if self.use_dt_conditioning:
            self.dt_embed = DampedHarmonicTimeEmbedding(cfg.dt_embed_num_timescales)
            self.dt_embed_to_single = nn.Linear(self.dt_embed.output_dim, cfg.a_s, bias=False)
        self.transitions = nn.ModuleList([Transition(cfg.a_s, 2 * cfg.a_s) for _ in range(cfg.conditioning_transition_layers)])

    def forward(self, times: Tensor, s_trunk: Tensor, s_inputs: Tensor, dt: Tensor | None = None, is_dyn: Tensor | None = None) -> Tensor:
        s = self.single_embed(self.norm_single(torch.cat((s_trunk, s_inputs), dim=-1)))
        f = self.fourier_to_single(self.norm_fourier(self.fourier_embed(times)))
        s = s + f[:, None, :]
        if self.use_dt_conditioning and dt is not None and is_dyn is not None:
            dt_e = self.dt_embed(dt)
            s = s + (self.dt_embed_to_single(dt_e) * is_dyn.to(dt_e.dtype))[:, None, :]
        for tr in self.transitions:
            s = s + tr(s)
        return s


class PairwiseConditioning(nn.Module):
    def __init__(self, cfg: BioEmu2Config):
        super().__init__()
        self.dim_pairwise_init_proj = nn.Sequential(
            nn.LayerNorm(cfg.token_z + cfg.token_z),
            nn.Linear(cfg.token_z + cfg.token_z, cfg.a_z, bias=False),
        )
        self.transitions = nn.ModuleList([Transition(cfg.a_z, 2 * cfg.a_z) for _ in range(cfg.conditioning_transition_layers)])

    def forward(self, z_trunk: Tensor, rel_pos: Tensor) -> Tensor:
        z = self.dim_pairwise_init_proj(torch.cat((z_trunk, rel_pos), dim=-1))
        for tr in self.transitions:
            z = z + tr(z)
        return z


class ReadoutSuperposition(nn.Module):
    def __init__(self, atom_s: int, token_s: int, hidden_dim: int = 384):
        super().__init__()
        self.s_to_hidden = nn.Linear(token_s, hidden_dim, bias=False)
        self.q_to_hidden = nn.Linear(atom_s, hidden_dim, bias=False)
        self.to_out = nn.Sequential(nn.LayerNorm(hidden_dim, bias=False), nn.Linear(hidden_dim, 3, bias=False))

    def forward(self, a: Tensor, q: Tensor, atom_to_token_ids: Tensor, is_padded_atom: Tensor, multiplicity: int = 1) -> Tensor:
        a_to_q = broadcast_tokens_to_atoms(self.s_to_hidden(a), atom_to_token_ids, is_padded_atom, multiplicity)
        return self.to_out(self.q_to_hidden(q) + a_to_q)


class DualStreamCoupling(nn.Module):
    def __init__(self, a_s: int, atom_s: int, lns_scale: float = 1.0):
        super().__init__()
        self.lns_scale = lns_scale
        self.s_to_q_mixer = Transition(a_s + atom_s, 2 * (a_s + atom_s), out_dim=atom_s, use_norm=False)
        self.q_to_s_mixer = Transition(a_s + atom_s, 2 * (a_s + atom_s), out_dim=a_s, use_norm=False)
        self.q_coupling_cond = nn.Sequential(nn.LayerNorm(a_s), nn.SiLU(), nn.Linear(a_s, 3 * atom_s + 2 * a_s))
        self.s_coupling_cond = nn.Sequential(nn.LayerNorm(a_s), nn.SiLU(), nn.Linear(a_s, 3 * a_s + 2 * atom_s))

    def forward(
        self,
        s: Tensor,
        q: Tensor,
        c: Tensor,
        c_to_q: Tensor,
        atom_to_token_ids: Tensor,
        is_padded_atom: Tensor,
        token_center_atom_index: Tensor,
        token_pad_mask: Tensor,
        multiplicity: int = 1,
    ) -> tuple[Tensor, Tensor]:
        a_s, atom_s = s.shape[-1], q.shape[-1]
        a3q, b3q, g3q = self.q_coupling_cond(c_to_q).split([a_s + atom_s, a_s + atom_s, atom_s], dim=-1)
        a3s, b3s, g3s = self.s_coupling_cond(c).split([a_s + atom_s, a_s + atom_s, a_s], dim=-1)
        s_to_q = torch.cat([broadcast_tokens_to_atoms(s, atom_to_token_ids, is_padded_atom, multiplicity), q], dim=-1)
        s_to_q = g3q * self.s_to_q_mixer(self.lns_scale * ada_ln(s_to_q, a3q, b3q))
        q_to_s = torch.cat([gather_center_tokens_from_atomic(q, token_center_atom_index, token_pad_mask, multiplicity), s], dim=-1)
        q_to_s = g3s * self.q_to_s_mixer(self.lns_scale * ada_ln(q_to_s, a3s, b3s))
        return s + q_to_s, q + s_to_q


class DualStreamDiffusionLayer(nn.Module):
    def __init__(self, cfg: BioEmu2Config, layer_index: int):
        super().__init__()
        lns = 1.0 / math.sqrt(layer_index + 1) if cfg.use_lns else 1.0
        self.coupling = DualStreamCoupling(cfg.a_s, cfg.atom_s, lns_scale=lns)
        self.atom_block = ConditionedSlidingWindowTransformerLayer(
            cfg.atoms_per_window_queries, cfg.atoms_per_window_keys,
            cfg.atom_s, cfg.atom_z, cfg.a_s, cfg.atom_attention_heads, 4 * cfg.atom_s, lns_scale=lns,
        )
        self.token_block = ConditionedTransformerLayer(
            cfg.a_s, cfg.a_z, cfg.a_s, cfg.token_attention_heads, 4 * cfg.a_s, is_sliding_window=False, lns_scale=lns,
        )

    def forward(
        self,
        s: Tensor,
        z: Tensor,
        q: Tensor,
        p: Tensor,
        c: Tensor,
        atom_mask: Tensor,
        token_pad_mask: Tensor,
        atom_to_token_ids: Tensor,
        is_padded_atom: Tensor,
        token_center_atom_index: Tensor,
        multiplicity: int = 1,
    ) -> tuple[Tensor, Tensor]:
        c_to_q = broadcast_tokens_to_atoms(c, atom_to_token_ids, is_padded_atom, multiplicity)
        q = self.atom_block(q, p, c_to_q, mask=atom_mask, multiplicity=multiplicity)
        s = self.token_block(s, z, c, mask=token_pad_mask, multiplicity=multiplicity)
        return self.coupling(s, q, c, c_to_q, atom_to_token_ids, is_padded_atom, token_center_atom_index, token_pad_mask, multiplicity)


@dataclass
class StaticContext:
    z: Tensor
    atom_encoder_context: AtomEncoderStaticContext
    atom_mask: Tensor
    atom_pad_mask: Tensor
    token_pad_mask: Tensor
    atom_to_token_ids: Tensor
    is_padded_atom: Tensor
    token_center_atom_index: Tensor
    coords_cond: Tensor | None = None
    is_dynamics_conditioned: Tensor | None = None
    dt: Tensor | None = None


@dataclass
class TrunkEmbeddings:
    s_inputs: Tensor
    single: Tensor
    pair: Tensor
    relative_position_encoding: Tensor
    distogram: Tensor


class DualStreamDiffusionModule(nn.Module):
    def __init__(self, cfg: BioEmu2Config):
        super().__init__()
        self.cfg = cfg
        self.s_trunk_to_a = nn.Sequential(nn.LayerNorm(cfg.token_s), nn.Linear(cfg.token_s, cfg.a_s, bias=False))
        self.single_conditioner = SingleConditioning(cfg)
        self.pairwise_conditioner = PairwiseConditioning(cfg)
        self.atom_feature_embedder = AtomAttentionEncoder(
            cfg.atom_s, cfg.atom_z, cfg.token_s, cfg.token_z,
            cfg.atoms_per_window_queries, cfg.atoms_per_window_keys,
            structure_prediction=True, use_atom_encoder=False, use_atom_to_token_aggregation=False,
            use_dynamics_conditioning=cfg.use_dynamics_conditioning,
            downscale_condition_contrib=cfg.downscale_condition_contrib,
            dt_embed_num_timescales=cfg.dt_embed_num_timescales,
        )
        self.layers = nn.ModuleList([DualStreamDiffusionLayer(cfg, i) for i in range(cfg.diffusion_transformer_depth)])
        self.r_token_to_a = nn.Linear(3, cfg.a_s, bias=False)
        self.readout = ReadoutSuperposition(cfg.atom_s, cfg.a_s)

    def compute_static_context(self, s_trunk: Tensor, z_trunk: Tensor, rel_pos: Tensor, feats: dict[str, Tensor]) -> StaticContext:
        z = self.pairwise_conditioner(z_trunk, rel_pos)
        aec = self.atom_feature_embedder.compute_static_context(feats, s_trunk=s_trunk, z=z_trunk)
        apm = feats["atom_pad_mask"].bool()
        return StaticContext(
            z=z,
            atom_encoder_context=aec,
            atom_mask=feats["atom_mask"].bool(),
            atom_pad_mask=apm,
            token_pad_mask=feats["token_pad_mask"].bool(),
            atom_to_token_ids=feats["token_idx_at_atom"],
            is_padded_atom=~apm,
            token_center_atom_index=feats["token_center_atom_index"],
            coords_cond=feats.get("coords_cond"),
            is_dynamics_conditioned=feats.get("is_dynamics_conditioned"),
            dt=feats.get("dt"),
        )

    def denoise(self, ctx: StaticContext, s_inputs: Tensor, s_trunk: Tensor, r_noisy: Tensor, times: Tensor, multiplicity: int = 1) -> Tensor:
        am = ctx.atom_mask.repeat_interleave(multiplicity, 0)
        r_noisy = r_noisy.masked_fill(~am[:, :, None], 0.0)
        dt = ctx.dt.expand(-1, multiplicity).reshape(-1, 1) if (self.cfg.use_dynamics_conditioning and ctx.dt is not None) else None
        is_dyn = ctx.is_dynamics_conditioned.expand(-1, multiplicity).reshape(-1, 1) if (self.cfg.use_dynamics_conditioning and ctx.is_dynamics_conditioned is not None) else None
        c = self.single_conditioner(times, s_trunk.repeat_interleave(multiplicity, 0), s_inputs.repeat_interleave(multiplicity, 0), dt=dt, is_dyn=is_dyn)
        cc = ctx.coords_cond
        if cc is not None and cc.shape[0] == ctx.atom_pad_mask.shape[0]:
            cc = cc.repeat_interleave(multiplicity, 0)
        _, q, _, p = self.atom_feature_embedder.apply_dynamic(
            ctx.atom_encoder_context, r=r_noisy, multiplicity=multiplicity,
            coords_cond=cc, is_dynamics_conditioned=ctx.is_dynamics_conditioned, dt=ctx.dt,
        )
        a = self.s_trunk_to_a(s_trunk).repeat_interleave(multiplicity, 0)
        a = a + self.r_token_to_a(gather_center_tokens_from_atomic(r_noisy, ctx.token_center_atom_index, ctx.token_pad_mask, multiplicity))
        for layer in self.layers:
            a, q = layer(a, ctx.z, q, p, c, ctx.atom_pad_mask, ctx.token_pad_mask, ctx.atom_to_token_ids, ctx.is_padded_atom, ctx.token_center_atom_index, multiplicity)
        return self.readout(a, q, ctx.atom_to_token_ids, ctx.is_padded_atom, multiplicity)


class BioMoaReference(nn.Module):
    """Pure-PyTorch BioMoaCModel reference matching microsoft/bioemu2."""

    def __init__(self, cfg: BioEmu2Config | None = None):
        super().__init__()
        self.cfg = cfg or BioEmu2Config()
        self.sequence_embedder = PairMixerSequenceEmbedder(self.cfg)
        self.input_embedder = InputEmbedder(self.cfg)
        self.rel_pos = FusedRelativePositionEncoder(self.cfg.token_z, r_max=self.cfg.r_max, s_max=self.cfg.s_max)
        self.token_bonds = nn.Linear(1, self.cfg.token_z, bias=False)
        self.distogram_module = DistogramModule(self.cfg.token_z, self.cfg.num_bins_distogram)
        self.structure_module = DualStreamDiffusionModule(self.cfg)

    def c_in(self, sigma: Tensor) -> Tensor:
        return 1.0 / torch.sqrt(sigma ** 2 + self.cfg.sigma_data ** 2)

    def c_out(self, sigma: Tensor) -> Tensor:
        return sigma * self.cfg.sigma_data / torch.sqrt(self.cfg.sigma_data ** 2 + sigma ** 2)

    def c_skip(self, sigma: Tensor) -> Tensor:
        return (self.cfg.sigma_data ** 2) / (sigma ** 2 + self.cfg.sigma_data ** 2)

    def c_noise(self, sigma: Tensor) -> Tensor:
        return torch.log(sigma / self.cfg.sigma_data) * 0.25

    @torch.no_grad()
    def compute_trunk_embeddings(self, feats: dict[str, Tensor], num_steps_recycle: int = 3) -> TrunkEmbeddings:
        s_inputs = self.input_embedder(feats)
        s, z = self.sequence_embedder(s_inputs, feats, num_steps_recycle=num_steps_recycle)
        rel_pos = self.rel_pos(feats["asym_id"], feats["entity_id"], feats["residue_index"], feats["sym_id"])
        distogram = self.distogram_module(z)
        return TrunkEmbeddings(s_inputs=s_inputs, single=s, pair=z, relative_position_encoding=rel_pos, distogram=distogram)

    @torch.no_grad()
    def compute_static_context(self, feats: dict[str, Tensor], trunk: TrunkEmbeddings) -> StaticContext:
        return self.structure_module.compute_static_context(trunk.single.float(), trunk.pair.float(), trunk.relative_position_encoding.float(), feats)

    @torch.no_grad()
    def denoise(self, ctx: StaticContext, trunk: TrunkEmbeddings, coords: Tensor, sigmas: Tensor) -> tuple[Tensor, Tensor]:
        B = ctx.token_pad_mask.shape[0]
        M = coords.shape[0] // B
        pre_coords = self.c_in(sigmas)[:, None, None] * coords
        times = self.c_noise(sigmas)
        score = self.structure_module.denoise(ctx, trunk.s_inputs.float(), trunk.single.float(), pre_coords.float(), times.float(), multiplicity=M)
        score = score[:, : coords.shape[1]]
        denoised = self.c_skip(sigmas)[:, None, None] * coords + self.c_out(sigmas)[:, None, None] * score
        return score, denoised
