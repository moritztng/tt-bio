"""Pure-PyTorch fp32/bf16 reference implementation of Gemma 4 E4B (google/cellgemma-e4b).

Loads safetensors checkpoints directly so parity verification never depends on a
specific transformers dev wheel. Cross-validated against transformers.Gemma4ForCausalLM.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import safetensors.torch
import torch
import torch.nn.functional as F
from torch import nn

from tt_bio.cellgemma.config import CellGemmaConfig


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    x_f32 = x.float()
    mean_sq = x_f32.pow(2).mean(dim=-1, keepdim=True) + eps
    out = x_f32 * torch.pow(mean_sq, -0.5)
    if weight is not None:
        out = out * weight.float()
    return out.to(x.dtype)


def compute_rope_inv_freq(
    head_dim: int,
    rope_theta: float,
    rope_type: str = "default",
    partial_rotary_factor: float = 1.0,
) -> torch.Tensor:
    if rope_type == "proportional":
        rope_angles = int(partial_rotary_factor * head_dim // 2)
        inv_freq_rot = 1.0 / (
            rope_theta ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / head_dim)
        )
        nope_angles = head_dim // 2 - rope_angles
        if nope_angles > 0:
            return torch.cat([inv_freq_rot, torch.zeros(nope_angles, dtype=torch.float32)], dim=0)
        return inv_freq_rot
    return 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))


def build_rope_cos_sin(
    inv_freq: torch.Tensor, position_ids: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    # position_ids: [B, S]
    freqs = torch.einsum("bs,d->bsd", position_ids.float(), inv_freq.to(position_ids.device))
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    # x: [B, S, H, D], cos/sin: [B, S, D]
    c = cos.unsqueeze(2)
    s = sin.unsqueeze(2)
    return (x * c) + (rotate_half(x) * s)


def gelu_pytorch_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


class RefRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, with_scale: bool = True):
        super().__init__()
        self.eps = eps
        self.with_scale = with_scale
        if with_scale:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps)


class RefAttention(nn.Module):
    def __init__(self, cfg: CellGemmaConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.layer_type = cfg.layer_type(layer_idx)
        self.is_sliding = self.layer_type == "sliding_attention"
        self.sliding_window = cfg.sliding_window if self.is_sliding else None
        self.head_dim = cfg.layer_head_dim(layer_idx)
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.is_kv_shared = cfg.is_kv_shared_layer(layer_idx)
        self.stores_shared_kv = cfg.stores_shared_kv(layer_idx)

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.q_norm = RefRMSNorm(self.head_dim, eps=cfg.rms_norm_eps, with_scale=True)
        if not self.is_kv_shared:
            self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
            self.k_norm = RefRMSNorm(self.head_dim, eps=cfg.rms_norm_eps, with_scale=True)
            self.v_norm = RefRMSNorm(self.head_dim, eps=cfg.rms_norm_eps, with_scale=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        shared_kv: dict[str, tuple[torch.Tensor, torch.Tensor]],
        kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim)
        q = self.q_norm(q)
        q = apply_rope(q, cos, sin).transpose(1, 2)  # [B, Hq, S, D]

        if self.is_kv_shared:
            k, v = shared_kv[self.layer_type]
        else:
            k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            k = self.k_norm(k)
            k = apply_rope(k, cos, sin).transpose(1, 2)  # [B, Hkv, S, D]
            v = self.v_norm(v).transpose(1, 2)
            if kv_cache is not None:
                if self.layer_idx in kv_cache:
                    pk, pv = kv_cache[self.layer_idx]
                    k = torch.cat([pk, k], dim=2)
                    v = torch.cat([pv, v], dim=2)
                kv_cache[self.layer_idx] = (k, v)
            if self.stores_shared_kv:
                shared_kv[self.layer_type] = (k, v)

        # GQA repeat
        k_exp = k.repeat_interleave(self.num_kv_groups, dim=1)
        v_exp = v.repeat_interleave(self.num_kv_groups, dim=1)

        # Attention scaling is 1.0 in Gemma 4 (QK-norm replaces 1/sqrt(d))
        scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1))
        if attention_mask is not None:
            scores = scores + attention_mask.float()
        probs = F.softmax(scores, dim=-1).to(q.dtype)
        out = torch.matmul(probs, v_exp)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


class RefMLP(nn.Module):
    def __init__(self, cfg: CellGemmaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(gelu_pytorch_tanh(self.gate_proj(x)) * self.up_proj(x))


class RefDecoderLayer(nn.Module):
    def __init__(self, cfg: CellGemmaConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.self_attn = RefAttention(cfg, layer_idx)
        self.mlp = RefMLP(cfg)
        self.input_layernorm = RefRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = RefRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.pre_feedforward_layernorm = RefRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_feedforward_layernorm = RefRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.register_buffer("layer_scalar", torch.ones(1))

        if cfg.hidden_size_per_layer_input:
            self.per_layer_input_gate = nn.Linear(
                cfg.hidden_size, cfg.hidden_size_per_layer_input, bias=False
            )
            self.per_layer_projection = nn.Linear(
                cfg.hidden_size_per_layer_input, cfg.hidden_size, bias=False
            )
            self.post_per_layer_input_norm = RefRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        per_layer_input: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        shared_kv: dict[str, tuple[torch.Tensor, torch.Tensor]],
        kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        h = self.self_attn(h, cos, sin, shared_kv, kv_cache=kv_cache, attention_mask=attention_mask)
        h = self.post_attention_layernorm(h)
        hidden_states = residual + h

        residual = hidden_states
        h = self.pre_feedforward_layernorm(hidden_states)
        h = self.mlp(h)
        h = self.post_feedforward_layernorm(h)
        hidden_states = residual + h

        if self.cfg.hidden_size_per_layer_input and per_layer_input is not None:
            residual = hidden_states
            h = gelu_pytorch_tanh(self.per_layer_input_gate(hidden_states))
            h = h * per_layer_input
            h = self.per_layer_projection(h)
            h = self.post_per_layer_input_norm(h)
            hidden_states = residual + h

        return hidden_states * self.layer_scalar.to(hidden_states.dtype)


class CellGemmaReference(nn.Module):
    """Pure-PyTorch Gemma 4 E4B CausalLM reference."""

    def __init__(self, cfg: CellGemmaConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_token_id)
        self.layers = nn.ModuleList([RefDecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = RefRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        if cfg.hidden_size_per_layer_input:
            ple_total = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input
            self.embed_tokens_per_layer = nn.Embedding(
                cfg.vocab_size_per_layer_input, ple_total, padding_idx=cfg.pad_token_id
            )
            self.per_layer_model_projection = nn.Linear(cfg.hidden_size, ple_total, bias=False)
            self.per_layer_projection_norm = RefRMSNorm(
                cfg.hidden_size_per_layer_input, eps=cfg.rms_norm_eps
            )

        # Precompute inv_freq per layer type
        for lt in ("sliding_attention", "full_attention"):
            if lt not in cfg.rope_parameters:
                continue
            rp = cfg.rope_parameters[lt]
            # Find head_dim for this layer type
            hd = cfg.head_dim
            for idx, t in enumerate(cfg.layer_types):
                if t == lt:
                    hd = cfg.layer_head_dim(idx)
                    break
            inv_freq = compute_rope_inv_freq(
                head_dim=hd,
                rope_theta=float(rp["rope_theta"]),
                rope_type=str(rp.get("rope_type", "default")),
                partial_rotary_factor=float(rp.get("partial_rotary_factor", 1.0)),
            )
            self.register_buffer(f"inv_freq_{lt}", inv_freq, persistent=False)

    def _build_masks(
        self, seq_len: int, past_len: int, device: torch.device, dtype: torch.dtype
    ) -> dict[str, torch.Tensor]:
        total_len = past_len + seq_len
        q_pos = torch.arange(past_len, total_len, device=device)[:, None]
        k_pos = torch.arange(total_len, device=device)[None, :]
        neg_inf = torch.finfo(dtype).min

        full_invalid = k_pos > q_pos
        full_mask = torch.zeros((1, 1, seq_len, total_len), device=device, dtype=dtype)
        full_mask.masked_fill_(full_invalid[None, None, :, :], neg_inf)

        sw = self.cfg.sliding_window
        sliding_invalid = (k_pos > q_pos) | ((q_pos - k_pos) >= sw)
        sliding_mask = torch.zeros((1, 1, seq_len, total_len), device=device, dtype=dtype)
        sliding_mask.masked_fill_(sliding_invalid[None, None, :, :], neg_inf)
        return {"full_attention": full_mask, "sliding_attention": sliding_mask}

    def compute_ple(self, input_ids: torch.Tensor, inputs_embeds: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        bsz, seq_len = input_ids.shape
        ple_tok = self.embed_tokens_per_layer(input_ids) * (cfg.hidden_size_per_layer_input**0.5)
        ple_tok = ple_tok.view(bsz, seq_len, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input)

        ple_proj = self.per_layer_model_projection(inputs_embeds) * (cfg.hidden_size**-0.5)
        ple_proj = ple_proj.view(bsz, seq_len, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input)
        ple_proj = self.per_layer_projection_norm(ple_proj)
        return (ple_proj + ple_tok) * (2.0**-0.5)

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_intermediates: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cfg = self.cfg
        bsz, seq_len = input_ids.shape
        past_len = 0
        if kv_cache and 0 in kv_cache:
            past_len = kv_cache[0][0].shape[2]

        position_ids = torch.arange(past_len, past_len + seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        dtype = self.embed_tokens.weight.dtype
        embed_scale = torch.tensor(cfg.hidden_size**0.5, dtype=dtype, device=input_ids.device)
        hidden_states = self.embed_tokens(input_ids) * embed_scale

        intermediates: dict[str, torch.Tensor] = {}
        if return_intermediates:
            intermediates["embed"] = hidden_states.detach().clone()

        ple = self.compute_ple(input_ids, hidden_states) if cfg.hidden_size_per_layer_input else None
        if return_intermediates and ple is not None:
            intermediates["ple"] = ple.detach().clone()

        rope_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for lt in set(cfg.layer_types):
            inv_freq = getattr(self, f"inv_freq_{lt}")
            rope_cache[lt] = build_rope_cos_sin(inv_freq, position_ids, dtype)

        masks = self._build_masks(seq_len, past_len, input_ids.device, dtype)
        shared_kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        for i, layer in enumerate(self.layers):
            lt = cfg.layer_type(i)
            cos, sin = rope_cache[lt]
            ple_i = ple[:, :, i, :] if ple is not None else None
            hidden_states = layer(
                hidden_states,
                ple_i,
                cos,
                sin,
                shared_kv,
                kv_cache=kv_cache,
                attention_mask=masks[lt],
            )
            if return_intermediates:
                intermediates[f"layer_{i}"] = hidden_states.detach().clone()

        hidden_states = self.norm(hidden_states)
        if return_intermediates:
            intermediates["final_norm"] = hidden_states.detach().clone()

        logits = F.linear(hidden_states, self.embed_tokens.weight)
        if cfg.final_logit_softcapping:
            cap = float(cfg.final_logit_softcapping)
            logits = torch.tanh(logits / cap) * cap
        if return_intermediates:
            return logits, intermediates
        return logits

    @classmethod
    def from_checkpoint_dir(
        cls, model_dir: str | Path, dtype: torch.dtype = torch.float32
    ) -> "CellGemmaReference":
        model_dir = Path(model_dir)
        cfg = CellGemmaConfig.from_json(model_dir / "config.json")
        model = cls(cfg).to(dtype)
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.exists():
            with open(index_path, encoding="utf-8") as f:
                weight_map = json.load(f)["weight_map"]
            shards = sorted(set(weight_map.values()))
        else:
            shards = ["model.safetensors"]

        state: dict[str, torch.Tensor] = {}
        for shard in shards:
            raw = safetensors.torch.load_file(str(model_dir / shard), device="cpu")
            for k, v in raw.items():
                clean_k = k[len("model.") :] if k.startswith("model.") else k
                state[clean_k] = v.to(dtype)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"Missing keys loading CellGemmaReference: {missing[:10]}")
        if unexpected:
            raise RuntimeError(f"Unexpected keys loading CellGemmaReference: {unexpected[:10]}")
        return model.eval()
