"""Self-contained ttnn Gemma 4 E4B engine for CellGemma on Tenstorrent Blackhole.

Zero tt-metal source-tree coupling: uses ttnn ops directly.
Implements:
- Token-axis bucketing (PAD_MULTIPLE = 32: pad + mask + slice back)
- Per-Layer Embeddings (PLE)
- 42 decoder layers (35 sliding window=512 head_dim=256 + 7 global head_dim=512)
- 18 KV-shared layers (layers 24..41 reuse layer 22/23 KV)
- GQA 8Q/2KV, QK-norm + unscaled V-norm, scaling=1.0
- Proportional RoPE (0.25) on global layers, standard RoPE on sliding layers
- Sandwich RMSNorm, GeGLU (gelu_pytorch_tanh), layer_scalar
- Tied lm_head (vocab_size=282240) + final logit softcapping 30.0
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import safetensors.torch
import torch
import torch.nn.functional as F
import ttnn

from tt_bio.cellgemma.config import CellGemmaConfig, PAD_MULTIPLE
from tt_bio.cellgemma.reference import build_rope_cos_sin, compute_rope_inv_freq


def _compute_config(device: Any = None) -> Any:
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def _to_tt(
    t: torch.Tensor,
    device: Any,
    dtype: Any = ttnn.bfloat16,
    layout: Any = ttnn.TILE_LAYOUT,
) -> Any:
    return ttnn.from_torch(
        t.contiguous(),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _to_torch(t: Any, shape: tuple[int, ...] | None = None) -> torch.Tensor:
    out = ttnn.to_torch(t)
    if shape is not None:
        slices = tuple(slice(0, s) for s in shape)
        out = out[slices]
    return out


def _linear(x: Any, w_t: Any, compute_cfg: Any) -> Any:
    return ttnn.matmul(
        x,
        w_t,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        compute_kernel_config=compute_cfg,
    )


def _rms_norm(x: Any, weight: Any | None, eps: float, compute_cfg: Any) -> Any:
    return ttnn.rms_norm(
        x,
        epsilon=eps,
        weight=weight,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        compute_kernel_config=compute_cfg,
    )


def _rotate_half_tt(x: Any, head_dim: int) -> Any:
    # x: [B, H, S, D]
    half = head_dim // 2
    b, h, s, d = x.shape
    x1 = ttnn.slice(x, [0, 0, 0, 0], [b, h, s, half])
    x2 = ttnn.slice(x, [0, 0, 0, half], [b, h, s, d])
    neg_x2 = ttnn.neg(x2)
    out = ttnn.concat([neg_x2, x1], dim=-1)
    ttnn.deallocate(x1)
    ttnn.deallocate(x2)
    ttnn.deallocate(neg_x2)
    return out


def _apply_rope_tt(x: Any, cos: Any, sin: Any, head_dim: int) -> Any:
    # x: [B, H, S, D], cos/sin: [B, 1, S, D]
    rot = _rotate_half_tt(x, head_dim)
    a = ttnn.mul(x, cos)
    b = ttnn.mul(rot, sin)
    out = ttnn.add(a, b)
    ttnn.deallocate(rot)
    ttnn.deallocate(a)
    ttnn.deallocate(b)
    return out


def _pad_to_multiple(n: int, multiple: int = PAD_MULTIPLE) -> int:
    return ((n + multiple - 1) // multiple) * multiple


class _TTLayerWeights:
    """Device-resident weights for a single Gemma 4 E4B decoder layer."""

    def __init__(
        self,
        cfg: CellGemmaConfig,
        layer_idx: int,
        state: dict[str, torch.Tensor],
        device: Any,
        weight_dtype: Any = ttnn.bfloat16,
    ):
        self.layer_idx = layer_idx
        self.layer_type = cfg.layer_type(layer_idx)
        self.is_sliding = self.layer_type == "sliding_attention"
        self.head_dim = cfg.layer_head_dim(layer_idx)
        self.is_kv_shared = cfg.is_kv_shared_layer(layer_idx)
        self.stores_shared_kv = cfg.stores_shared_kv(layer_idx)

        p = f"layers.{layer_idx}."
        self.input_layernorm = _to_tt(state[p + "input_layernorm.weight"], device, ttnn.bfloat16)
        self.post_attention_layernorm = _to_tt(state[p + "post_attention_layernorm.weight"], device, ttnn.bfloat16)
        self.pre_feedforward_layernorm = _to_tt(state[p + "pre_feedforward_layernorm.weight"], device, ttnn.bfloat16)
        self.post_feedforward_layernorm = _to_tt(state[p + "post_feedforward_layernorm.weight"], device, ttnn.bfloat16)
        self.layer_scalar = float(state[p + "layer_scalar"].item())

        self.q_proj_t = _to_tt(state[p + "self_attn.q_proj.weight"].t(), device, weight_dtype)
        self.q_norm = _to_tt(state[p + "self_attn.q_norm.weight"], device, ttnn.bfloat16)
        if not self.is_kv_shared:
            self.k_proj_t = _to_tt(state[p + "self_attn.k_proj.weight"].t(), device, weight_dtype)
            self.v_proj_t = _to_tt(state[p + "self_attn.v_proj.weight"].t(), device, weight_dtype)
            self.k_norm = _to_tt(state[p + "self_attn.k_norm.weight"], device, ttnn.bfloat16)
        else:
            self.k_proj_t = None
            self.v_proj_t = None
            self.k_norm = None
        self.o_proj_t = _to_tt(state[p + "self_attn.o_proj.weight"].t(), device, weight_dtype)

        self.gate_proj_t = _to_tt(state[p + "mlp.gate_proj.weight"].t(), device, weight_dtype)
        self.up_proj_t = _to_tt(state[p + "mlp.up_proj.weight"].t(), device, weight_dtype)
        self.down_proj_t = _to_tt(state[p + "mlp.down_proj.weight"].t(), device, weight_dtype)

        if cfg.hidden_size_per_layer_input:
            self.per_layer_input_gate_t = _to_tt(
                state[p + "per_layer_input_gate.weight"].t(), device, weight_dtype
            )
            self.per_layer_projection_t = _to_tt(
                state[p + "per_layer_projection.weight"].t(), device, weight_dtype
            )
            self.post_per_layer_input_norm = _to_tt(
                state[p + "post_per_layer_input_norm.weight"], device, ttnn.bfloat16
            )


class CellGemmaTTNN:
    """Self-contained ttnn Gemma 4 E4B CausalLM engine on Tenstorrent Blackhole."""

    def __init__(
        self,
        cfg: CellGemmaConfig,
        state: dict[str, torch.Tensor],
        device: Any,
        weight_dtype: Any = ttnn.bfloat16,
    ):
        self.cfg = cfg
        self.device = device
        self.compute_cfg = _compute_config(device)
        self.weight_dtype = weight_dtype

        # Keep large token embedding tables on host bf16 (lookup is O(S), saves ~7.5 GB DRAM)
        self.embed_tokens_weight = state["embed_tokens.weight"].to(torch.bfloat16).contiguous()
        self.embed_scale = float(cfg.hidden_size**0.5)

        if cfg.hidden_size_per_layer_input:
            self.embed_tokens_per_layer_weight = (
                state["embed_tokens_per_layer.weight"].to(torch.bfloat16).contiguous()
            )
            self.ple_embed_scale = float(cfg.hidden_size_per_layer_input**0.5)
            self.ple_proj_scale = float(cfg.hidden_size**-0.5)
            self.ple_combine_scale = float(2.0**-0.5)
            self.per_layer_model_projection_t = _to_tt(
                state["per_layer_model_projection.weight"].t(), device, weight_dtype
            )
            self.per_layer_projection_norm = _to_tt(
                state["per_layer_projection_norm.weight"], device, ttnn.bfloat16
            )

        self.layers = [
            _TTLayerWeights(cfg, i, state, device, weight_dtype=weight_dtype)
            for i in range(cfg.num_hidden_layers)
        ]
        self.norm = _to_tt(state["norm.weight"], device, ttnn.bfloat16)

        # Tied lm_head on device (chunked if needed; 282240 x 2560 bf16 = 1.44 GB)
        self.lm_head_t = _to_tt(self.embed_tokens_weight.t(), device, ttnn.bfloat16)

        # Precompute RoPE inv_freq per layer type on host
        self.inv_freq: dict[str, torch.Tensor] = {}
        for lt in ("sliding_attention", "full_attention"):
            if lt not in cfg.rope_parameters:
                continue
            rp = cfg.rope_parameters[lt]
            hd = cfg.head_dim
            for idx, t in enumerate(cfg.layer_types):
                if t == lt:
                    hd = cfg.layer_head_dim(idx)
                    break
            self.inv_freq[lt] = compute_rope_inv_freq(
                head_dim=hd,
                rope_theta=float(rp["rope_theta"]),
                rope_type=str(rp.get("rope_type", "default")),
                partial_rotary_factor=float(rp.get("partial_rotary_factor", 1.0)),
            )

    @classmethod
    def from_checkpoint_dir(
        cls,
        model_dir: str | Path,
        device: Any,
        weight_dtype: Any = ttnn.bfloat16,
    ) -> "CellGemmaTTNN":
        model_dir = Path(model_dir)
        cfg = CellGemmaConfig.from_json(model_dir / "config.json")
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
                state[clean_k] = v.to(torch.bfloat16)
        return cls(cfg, state, device, weight_dtype=weight_dtype)

    def _build_prefill_masks_tt(
        self, seq_len: int, seq_pad: int
    ) -> dict[str, Any]:
        q_pos = torch.arange(seq_pad)[:, None]
        k_pos = torch.arange(seq_pad)[None, :]
        neg_inf = -1e9

        # Valid query rows attend causally to valid keys; padded query rows attend to key 0 (no NaN)
        valid_q = q_pos < seq_len
        valid_k = k_pos < seq_len

        full_invalid = torch.where(
            valid_q,
            (~valid_k) | (k_pos > q_pos),
            k_pos != 0,
        )
        full_mask = torch.zeros((1, 1, seq_pad, seq_pad), dtype=torch.bfloat16)
        full_mask.masked_fill_(full_invalid[None, None, :, :], neg_inf)

        sw = self.cfg.sliding_window
        sliding_invalid = torch.where(
            valid_q,
            (~valid_k) | (k_pos > q_pos) | ((q_pos - k_pos) >= sw),
            k_pos != 0,
        )
        sliding_mask = torch.zeros((1, 1, seq_pad, seq_pad), dtype=torch.bfloat16)
        sliding_mask.masked_fill_(sliding_invalid[None, None, :, :], neg_inf)

        return {
            "full_attention": _to_tt(full_mask, self.device, ttnn.bfloat16),
            "sliding_attention": _to_tt(sliding_mask, self.device, ttnn.bfloat16),
        }

    def _build_decode_masks_tt(
        self, past_len: int, total_pad: int
    ) -> dict[str, Any]:
        # Single decode token at position `past_len` (padded to 32 on Q? No, Q=1 works with matmul/softmax)
        total_len = past_len + 1
        k_pos = torch.arange(total_pad)[None, :]
        neg_inf = -1e9

        full_invalid = k_pos >= total_len
        full_mask = torch.zeros((1, 1, 1, total_pad), dtype=torch.bfloat16)
        full_mask.masked_fill_(full_invalid[None, None, :, :], neg_inf)

        sw = self.cfg.sliding_window
        sliding_invalid = (k_pos >= total_len) | ((past_len - k_pos) >= sw)
        sliding_mask = torch.zeros((1, 1, 1, total_pad), dtype=torch.bfloat16)
        sliding_mask.masked_fill_(sliding_invalid[None, None, :, :], neg_inf)

        return {
            "full_attention": _to_tt(full_mask, self.device, ttnn.bfloat16),
            "sliding_attention": _to_tt(sliding_mask, self.device, ttnn.bfloat16),
        }

    def _compute_ple_tt(
        self, input_ids_pad: torch.Tensor, hidden_states_tt: Any
    ) -> Any:
        cfg = self.cfg
        bsz, seq_pad = input_ids_pad.shape
        # Host lookup for token-identity PLE
        ple_tok = F.embedding(input_ids_pad, self.embed_tokens_per_layer_weight)
        ple_tok = (ple_tok * self.ple_embed_scale).view(
            bsz, seq_pad, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input
        )
        ple_tok_tt = _to_tt(ple_tok, self.device, ttnn.bfloat16)

        # Device projection for context PLE
        ple_proj = _linear(hidden_states_tt, self.per_layer_model_projection_t, self.compute_cfg)
        ple_proj = ttnn.mul(ple_proj, self.ple_proj_scale)
        ple_proj = ttnn.reshape(
            ple_proj,
            (bsz, seq_pad, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input),
        )
        ple_proj = _rms_norm(ple_proj, self.per_layer_projection_norm, cfg.rms_norm_eps, self.compute_cfg)

        combined = ttnn.add(ple_proj, ple_tok_tt)
        out = ttnn.mul(combined, self.ple_combine_scale)
        ttnn.deallocate(ple_tok_tt)
        ttnn.deallocate(ple_proj)
        ttnn.deallocate(combined)
        return out

    def _attention(
        self,
        lw: _TTLayerWeights,
        h: Any,
        cos_tt: Any,
        sin_tt: Any,
        mask_tt: Any,
        shared_kv: dict[str, tuple[Any, Any]],
        kv_cache: dict[int, tuple[Any, Any]] | None,
        bsz: int,
        seq_q: int,
        valid_seq: int | None,
    ) -> Any:
        cfg = self.cfg
        hq = cfg.num_attention_heads
        hkv = cfg.num_key_value_heads
        hd = lw.head_dim
        groups = hq // hkv

        q = _linear(h, lw.q_proj_t, self.compute_cfg)
        q = ttnn.reshape(q, (bsz, seq_q, hq, hd))
        q = _rms_norm(q, lw.q_norm, cfg.rms_norm_eps, self.compute_cfg)
        q = ttnn.permute(q, (0, 2, 1, 3))  # [B, Hq, S, D]
        q = _apply_rope_tt(q, cos_tt, sin_tt, hd)

        if lw.is_kv_shared:
            k, v = shared_kv[lw.layer_type]
        else:
            k = _linear(h, lw.k_proj_t, self.compute_cfg)
            v = _linear(h, lw.v_proj_t, self.compute_cfg)
            k = ttnn.reshape(k, (bsz, seq_q, hkv, hd))
            v = ttnn.reshape(v, (bsz, seq_q, hkv, hd))
            k = _rms_norm(k, lw.k_norm, cfg.rms_norm_eps, self.compute_cfg)
            k = ttnn.permute(k, (0, 2, 1, 3))  # [B, Hkv, S, D]
            k = _apply_rope_tt(k, cos_tt, sin_tt, hd)

            v = _rms_norm(v, None, cfg.rms_norm_eps, self.compute_cfg)
            v = ttnn.permute(v, (0, 2, 1, 3))  # [B, Hkv, S, D]

            if kv_cache is not None:
                k_rm = ttnn.to_layout(k, ttnn.ROW_MAJOR_LAYOUT)
                v_rm = ttnn.to_layout(v, ttnn.ROW_MAJOR_LAYOUT)
                if valid_seq is not None and valid_seq < seq_q:
                    k_store = ttnn.slice(k_rm, [0, 0, 0, 0], [bsz, hkv, valid_seq, hd])
                    v_store = ttnn.slice(v_rm, [0, 0, 0, 0], [bsz, hkv, valid_seq, hd])
                    ttnn.deallocate(k_rm)
                    ttnn.deallocate(v_rm)
                else:
                    k_store, v_store = k_rm, v_rm
                if lw.layer_idx in kv_cache:
                    pk, pv = kv_cache[lw.layer_idx]
                    k_cat = ttnn.concat([pk, k_store], dim=2)
                    v_cat = ttnn.concat([pv, v_store], dim=2)
                    ttnn.deallocate(pk)
                    ttnn.deallocate(pv)
                    ttnn.deallocate(k_store)
                    ttnn.deallocate(v_store)
                    kv_cache[lw.layer_idx] = (k_cat, v_cat)
                    ttnn.deallocate(k)
                    ttnn.deallocate(v)
                    k, v = k_cat, v_cat
                else:
                    kv_cache[lw.layer_idx] = (k_store, v_store)
            if lw.stores_shared_kv:
                shared_kv[lw.layer_type] = (k, v)

        # Pad k/v along seq dim to match mask_tt if needed (decode path)
        kv_len = k.shape[2]
        mask_k = mask_tt.shape[3]
        if kv_len < mask_k:
            k_p = ttnn.pad(k, [(0, 0), (0, 0), (0, mask_k - kv_len), (0, 0)], 0.0)
            v_p = ttnn.pad(v, [(0, 0), (0, 0), (0, mask_k - kv_len), (0, 0)], 0.0)
            k_attn = ttnn.to_layout(k_p, ttnn.TILE_LAYOUT)
            v_attn = ttnn.to_layout(v_p, ttnn.TILE_LAYOUT)
            ttnn.deallocate(k_p)
            ttnn.deallocate(v_p)
        elif k.layout != ttnn.TILE_LAYOUT:
            k_attn = ttnn.to_layout(k, ttnn.TILE_LAYOUT)
            v_attn = ttnn.to_layout(v, ttnn.TILE_LAYOUT)
        else:
            k_attn, v_attn = k, v

        # GQA repeat_interleave: [B, Hkv, Sk, D] -> [B, Hq, Sk, D]
        if groups > 1:
            k_rep = ttnn.repeat_interleave(k_attn, groups, dim=1)
            v_rep = ttnn.repeat_interleave(v_attn, groups, dim=1)
        else:
            k_rep, v_rep = k_attn, v_attn

        # Explicit attention with scale=1.0 (works for both head_dim=256 and head_dim=512)
        k_t = ttnn.permute(k_rep, (0, 1, 3, 2))
        scores = ttnn.matmul(q, k_t, compute_kernel_config=self.compute_cfg)
        scores = ttnn.add(scores, mask_tt)
        probs = ttnn.softmax(scores, dim=-1, compute_kernel_config=self.compute_cfg)
        out = ttnn.matmul(probs, v_rep, compute_kernel_config=self.compute_cfg)

        out = ttnn.permute(out, (0, 2, 1, 3))
        out = ttnn.reshape(out, (bsz, seq_q, hq * hd))
        out = _linear(out, lw.o_proj_t, self.compute_cfg)

        ttnn.deallocate(q)
        ttnn.deallocate(k_t)
        ttnn.deallocate(scores)
        ttnn.deallocate(probs)
        if groups > 1:
            ttnn.deallocate(k_rep)
            ttnn.deallocate(v_rep)
        if k_attn is not k:
            ttnn.deallocate(k_attn)
            ttnn.deallocate(v_attn)
        return out

    def _mlp(self, lw: _TTLayerWeights, h: Any) -> Any:
        gate = _linear(h, lw.gate_proj_t, self.compute_cfg)
        gate = ttnn.gelu(gate, fast_and_approximate_mode=True)
        up = _linear(h, lw.up_proj_t, self.compute_cfg)
        prod = ttnn.mul(gate, up)
        out = _linear(prod, lw.down_proj_t, self.compute_cfg)
        ttnn.deallocate(gate)
        ttnn.deallocate(up)
        ttnn.deallocate(prod)
        return out

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: dict[int, tuple[Any, Any]] | None = None,
        last_token_only: bool = False,
        return_intermediates: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run prefill (seq_len > 1, bucketed to PAD_MULTIPLE=32) or decode (seq_len == 1)."""
        cfg = self.cfg
        bsz, seq_len = input_ids.shape
        past_len = 0
        if kv_cache and 0 in kv_cache:
            past_len = int(kv_cache[0][0].shape[2])

        is_decode = seq_len == 1 and past_len > 0
        if is_decode:
            seq_pad = 1
            input_ids_pad = input_ids
            total_pad = _pad_to_multiple(past_len + 1, PAD_MULTIPLE)
            masks = self._build_decode_masks_tt(past_len, total_pad)
            position_ids = torch.full((bsz, 1), past_len, dtype=torch.long)
        else:
            seq_pad = _pad_to_multiple(seq_len, PAD_MULTIPLE)
            if seq_pad > seq_len:
                pad_tail = torch.full((bsz, seq_pad - seq_len), cfg.pad_token_id, dtype=input_ids.dtype)
                input_ids_pad = torch.cat([input_ids, pad_tail], dim=1)
            else:
                input_ids_pad = input_ids
            masks = self._build_prefill_masks_tt(seq_len, seq_pad)
            position_ids = torch.arange(past_len, past_len + seq_pad, dtype=torch.long).unsqueeze(0).expand(bsz, -1)

        # Host embedding lookup -> device
        embeds = F.embedding(input_ids_pad, self.embed_tokens_weight) * self.embed_scale
        hidden_states = _to_tt(embeds, self.device, ttnn.bfloat16)

        intermediates: dict[str, torch.Tensor] = {}
        if return_intermediates:
            intermediates["embed"] = _to_torch(hidden_states, (bsz, seq_len, cfg.hidden_size))

        ple_tt = self._compute_ple_tt(input_ids_pad, hidden_states) if cfg.hidden_size_per_layer_input else None
        if return_intermediates and ple_tt is not None:
            intermediates["ple"] = _to_torch(
                ple_tt, (bsz, seq_len, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input)
            )

        # Upload RoPE cos/sin per layer type: [B, 1, seq_pad, D]
        rope_tt: dict[str, tuple[Any, Any]] = {}
        for lt, inv_f in self.inv_freq.items():
            c, s = build_rope_cos_sin(inv_f, position_ids, torch.bfloat16)
            rope_tt[lt] = (
                _to_tt(c.unsqueeze(1), self.device, ttnn.bfloat16),
                _to_tt(s.unsqueeze(1), self.device, ttnn.bfloat16),
            )

        shared_kv: dict[str, tuple[Any, Any]] = {}

        for i, lw in enumerate(self.layers):
            cos_tt, sin_tt = rope_tt[lw.layer_type]
            mask_tt = masks[lw.layer_type]

            # Attention block
            h = _rms_norm(hidden_states, lw.input_layernorm, cfg.rms_norm_eps, self.compute_cfg)
            attn_out = self._attention(
                lw,
                h,
                cos_tt,
                sin_tt,
                mask_tt,
                shared_kv,
                kv_cache,
                bsz,
                seq_pad,
                valid_seq=None if is_decode else seq_len,
            )
            ttnn.deallocate(h)
            attn_out = _rms_norm(attn_out, lw.post_attention_layernorm, cfg.rms_norm_eps, self.compute_cfg)
            h_next = ttnn.add(hidden_states, attn_out)
            ttnn.deallocate(hidden_states)
            ttnn.deallocate(attn_out)
            hidden_states = h_next

            # MLP block
            h = _rms_norm(hidden_states, lw.pre_feedforward_layernorm, cfg.rms_norm_eps, self.compute_cfg)
            mlp_out = self._mlp(lw, h)
            ttnn.deallocate(h)
            mlp_out = _rms_norm(mlp_out, lw.post_feedforward_layernorm, cfg.rms_norm_eps, self.compute_cfg)
            h_next = ttnn.add(hidden_states, mlp_out)
            ttnn.deallocate(hidden_states)
            ttnn.deallocate(mlp_out)
            hidden_states = h_next

            # PLE residual block
            if ple_tt is not None:
                ple_i = ttnn.slice(
                    ple_tt,
                    [0, 0, i, 0],
                    [bsz, seq_pad, i + 1, cfg.hidden_size_per_layer_input],
                )
                ple_i = ttnn.reshape(ple_i, (bsz, seq_pad, cfg.hidden_size_per_layer_input))
                gate = _linear(hidden_states, lw.per_layer_input_gate_t, self.compute_cfg)
                gate = ttnn.gelu(gate, fast_and_approximate_mode=True)
                gated = ttnn.mul(gate, ple_i)
                proj = _linear(gated, lw.per_layer_projection_t, self.compute_cfg)
                proj = _rms_norm(proj, lw.post_per_layer_input_norm, cfg.rms_norm_eps, self.compute_cfg)
                h_next = ttnn.add(hidden_states, proj)
                ttnn.deallocate(ple_i)
                ttnn.deallocate(gate)
                ttnn.deallocate(gated)
                ttnn.deallocate(proj)
                ttnn.deallocate(hidden_states)
                hidden_states = h_next

            # Layer scalar
            if lw.layer_scalar != 1.0:
                h_scaled = ttnn.mul(hidden_states, lw.layer_scalar)
                ttnn.deallocate(hidden_states)
                hidden_states = h_scaled

            if return_intermediates:
                intermediates[f"layer_{i}"] = _to_torch(hidden_states, (bsz, seq_len, cfg.hidden_size))

        # Final norm
        hidden_states = _rms_norm(hidden_states, self.norm, cfg.rms_norm_eps, self.compute_cfg)
        if return_intermediates:
            intermediates["final_norm"] = _to_torch(hidden_states, (bsz, seq_len, cfg.hidden_size))

        # Slice back to valid tokens (or last token only)
        if last_token_only:
            hs_out = ttnn.slice(hidden_states, [0, seq_len - 1, 0], [bsz, seq_len, cfg.hidden_size])
            out_seq = 1
        elif seq_pad > seq_len:
            hs_out = ttnn.slice(hidden_states, [0, 0, 0], [bsz, seq_len, cfg.hidden_size])
            out_seq = seq_len
        else:
            hs_out = hidden_states
            out_seq = seq_len

        logits_tt = _linear(hs_out, self.lm_head_t, self.compute_cfg)
        if cfg.final_logit_softcapping:
            cap = float(cfg.final_logit_softcapping)
            scaled = ttnn.mul(logits_tt, 1.0 / cap)
            th = ttnn.tanh(scaled)
            logits_capped = ttnn.mul(th, cap)
            ttnn.deallocate(logits_tt)
            ttnn.deallocate(scaled)
            ttnn.deallocate(th)
            logits_tt = logits_capped

        logits = _to_torch(logits_tt, (bsz, out_seq, cfg.vocab_size)).float()

        # Cleanup temporaries
        ttnn.deallocate(logits_tt)
        if hs_out is not hidden_states:
            ttnn.deallocate(hs_out)
        ttnn.deallocate(hidden_states)
        if ple_tt is not None:
            ttnn.deallocate(ple_tt)
        for m in masks.values():
            ttnn.deallocate(m)
        for c, s in rope_tt.values():
            ttnn.deallocate(c)
            ttnn.deallocate(s)

        if return_intermediates:
            return logits, intermediates
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 8192,
        temperature: float = 0.7,
        eos_token_ids: tuple[int, ...] = (1,),
        seed: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive generation with KV cache and deterministic optional seed."""
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)

        bsz = input_ids.shape[0]
        kv_cache: dict[int, tuple[Any, Any]] = {}
        generated = input_ids.clone()
        finished = torch.zeros(bsz, dtype=torch.bool)
        eos_set = set(eos_token_ids)

        logits = self.forward(input_ids, kv_cache=kv_cache, last_token_only=True)
        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :]
            if temperature <= 0.0:
                next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1, generator=gen)
            generated = torch.cat([generated, next_tok], dim=1)
            for b in range(bsz):
                if int(next_tok[b, 0].item()) in eos_set:
                    finished[b] = True
            if bool(finished.all()):
                break
            logits = self.forward(next_tok, kv_cache=kv_cache, last_token_only=True)

        # Free KV cache tensors on device
        for k, v in kv_cache.values():
            ttnn.deallocate(k)
            ttnn.deallocate(v)
        return generated
