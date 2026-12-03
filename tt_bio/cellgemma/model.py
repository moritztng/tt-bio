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
- High-throughput static tiled KV cache + FlashAttention-2 prefill + tile-packed
  batched Flash-Decode (B on tile M-axis) + optional bfp8 weights/KV cache.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import safetensors.torch
import torch
import torch.nn.functional as F
import ttnn

from tt_bio.cellgemma.config import CellGemmaConfig, PAD_MULTIPLE
from tt_bio.cellgemma.reference import build_rope_cos_sin, compute_rope_inv_freq


def _compute_config(
    device: Any = None,
    math_fidelity: Any = ttnn.MathFidelity.HiFi4,
) -> Any:
    arch = device.arch()
    if arch == ttnn.device.Arch.WORMHOLE_B0 and math_fidelity == ttnn.MathFidelity.HiFi4:
        math_fidelity = ttnn.MathFidelity.HiFi3
    return ttnn.init_device_compute_kernel_config(
        arch,
        math_fidelity=math_fidelity,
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
    if (
        dtype == ttnn.bfloat8_b
        and layout == ttnn.TILE_LAYOUT
        and t.ndim >= 2
        and t.shape[-2] % 32 == 0
        and t.shape[-1] % 32 == 0
        and t.numel() >= 65536
    ):
        rm = ttnn.from_torch(
            t.to(torch.bfloat16).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        tl = ttnn.to_layout(
            rm, ttnn.TILE_LAYOUT, dtype=dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        ttnn.deallocate(rm)
        return tl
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


def _linear(
    x: Any,
    w_t: Any,
    compute_cfg: Any,
    activation: str | None = None,
    memory_config: Any = ttnn.DRAM_MEMORY_CONFIG,
) -> Any:
    kwargs: dict[str, Any] = dict(
        memory_config=memory_config,
        compute_kernel_config=compute_cfg,
    )
    if activation is not None:
        kwargs["activation"] = activation
    return ttnn.matmul(x, w_t, **kwargs)


def _rms_norm(
    x: Any,
    weight: Any | None,
    eps: float,
    compute_cfg: Any,
    memory_config: Any = ttnn.DRAM_MEMORY_CONFIG,
) -> Any:
    return ttnn.rms_norm(
        x,
        epsilon=eps,
        weight=weight,
        memory_config=memory_config,
        compute_kernel_config=compute_cfg,
    )


def _rotate_half_tt(x: Any, head_dim: int) -> Any:
    half = head_dim // 2
    d0, d1, d2, d = x.shape
    x1 = ttnn.slice(x, [0, 0, 0, 0], [d0, d1, d2, half])
    x2 = ttnn.slice(x, [0, 0, 0, half], [d0, d1, d2, d])
    neg_x2 = ttnn.neg(x2)
    out = ttnn.concat([neg_x2, x1], dim=-1)
    ttnn.deallocate(x1)
    ttnn.deallocate(x2)
    ttnn.deallocate(neg_x2)
    return out


def _apply_rope_tt(x: Any, cos: Any, sin: Any, head_dim: int) -> Any:
    rot = _rotate_half_tt(x, head_dim)
    a = ttnn.mul(x, cos)
    b = ttnn.mul(rot, sin)
    out = ttnn.add(a, b)
    ttnn.deallocate(rot)
    ttnn.deallocate(a)
    ttnn.deallocate(b)
    return out



def _kv_shard_config(bsz: int, head_dim: int, max_x: int = 10) -> Any:
    # Height-shard [1, B, Hkv, head_dim] onto B cores (each core holds [32, head_dim])
    if bsz <= max_x:
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(bsz - 1, 0))})
    else:
        full_rows = bsz // max_x
        rem = bsz % max_x
        ranges = set()
        if full_rows > 0:
            ranges.add(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(max_x - 1, full_rows - 1)))
        if rem > 0:
            ranges.add(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
        grid = ttnn.CoreRangeSet(ranges)
    shard_spec = ttnn.ShardSpec(grid, (32, head_dim), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)

def _pad_to_multiple(n: int, multiple: int = PAD_MULTIPLE) -> int:
    return ((n + multiple - 1) // multiple) * multiple


class CellGemmaKVCache:
    """Static pre-allocated tiled KV cache for non-shared layers (0..23)."""

    def __init__(
        self,
        cfg: CellGemmaConfig,
        batch_size: int,
        max_cache_len: int,
        device: Any,
        dtype: Any = ttnn.bfloat8_b,
    ):
        self.cfg = cfg
        self.batch_size = batch_size
        self.max_cache_len = _pad_to_multiple(max_cache_len, 64)
        self.device = device
        self.dtype = dtype
        self.cur_pos = 0
        self.chunk_size = 64 if batch_size > 64 and batch_size % 64 == 0 else batch_size
        self.num_chunks = batch_size // self.chunk_size
        self.layers: dict[int, tuple[Any, Any]] = {}
        self.chunked_layers: dict[int, list[tuple[Any, Any]]] = {}
        hkv = cfg.num_key_value_heads
        for i in range(cfg.num_hidden_layers):
            if cfg.is_kv_shared_layer(i):
                continue
            hd = cfg.layer_head_dim(i)
            if self.num_chunks == 1:
                zeros = torch.zeros(
                    (batch_size, hkv, self.max_cache_len, hd), dtype=torch.bfloat16
                )
                k_buf = _to_tt(zeros, device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
                v_buf = _to_tt(zeros, device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
                self.layers[i] = (k_buf, v_buf)
            else:
                chunks = []
                zeros = torch.zeros(
                    (self.chunk_size, hkv, self.max_cache_len, hd), dtype=torch.bfloat16
                )
                for _ in range(self.num_chunks):
                    k_buf = _to_tt(zeros, device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
                    v_buf = _to_tt(zeros, device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
                    chunks.append((k_buf, v_buf))
                self.chunked_layers[i] = chunks

    def deallocate(self) -> None:
        for k, v in self.layers.values():
            ttnn.deallocate(k)
            ttnn.deallocate(v)
        self.layers.clear()
        for chunks in self.chunked_layers.values():
            for k, v in chunks:
                ttnn.deallocate(k)
                ttnn.deallocate(v)
        self.chunked_layers.clear()


class _TTLayerWeights:
    """Device-resident weights for a single Gemma 4 E4B decoder layer."""

    def __init__(
        self,
        cfg: CellGemmaConfig,
        layer_idx: int,
        state: dict[str, torch.Tensor],
        device: Any,
        weight_dtype: Any = ttnn.bfloat8_b,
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
            k_t = state[p + "self_attn.k_proj.weight"].t()
            v_t = state[p + "self_attn.v_proj.weight"].t()
            self.k_proj_t = _to_tt(k_t, device, weight_dtype)
            self.v_proj_t = _to_tt(v_t, device, weight_dtype)
            self.kv_proj_t = _to_tt(torch.cat([k_t, v_t], dim=-1), device, weight_dtype)
            self.k_norm = _to_tt(state[p + "self_attn.k_norm.weight"], device, ttnn.bfloat16)
        else:
            self.k_proj_t = None
            self.v_proj_t = None
            self.kv_proj_t = None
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
        weight_dtype: Any = ttnn.bfloat8_b,
        kv_cache_dtype: Any = ttnn.bfloat8_b,
        math_fidelity: Any = ttnn.MathFidelity.HiFi4,
        lm_head_dtype: Any | None = None,
    ):
        self.cfg = cfg
        self.device = device
        self.compute_cfg = _compute_config(device, math_fidelity=math_fidelity)
        self.prefill_mm_cfg = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        self.sdpa_decode_compute_cfg = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        self.decode_mm_cfg = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        self.sdpa_prefill_compute_cfg = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        self.weight_dtype = weight_dtype
        self.kv_cache_dtype = kv_cache_dtype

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
        # Map each layer to its KV cache source layer index
        self.kv_source_layer: dict[int, int] = {}
        last_by_type: dict[str, int] = {}
        for i, lw in enumerate(self.layers):
            if not lw.is_kv_shared:
                self.kv_source_layer[i] = i
                last_by_type[lw.layer_type] = i
            else:
                self.kv_source_layer[i] = last_by_type[lw.layer_type]

        self.norm = _to_tt(state["norm.weight"], device, ttnn.bfloat16)

        # Tied lm_head on device
        lh_dt = lm_head_dtype if lm_head_dtype is not None else weight_dtype
        self.lm_head_t = _to_tt(self.embed_tokens_weight.t(), device, lh_dt)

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
        weight_dtype: Any = ttnn.bfloat8_b,
        kv_cache_dtype: Any = ttnn.bfloat8_b,
        math_fidelity: Any = ttnn.MathFidelity.HiFi4,
        lm_head_dtype: Any | None = None,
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
        return cls(
            cfg,
            state,
            device,
            weight_dtype=weight_dtype,
            kv_cache_dtype=kv_cache_dtype,
            math_fidelity=math_fidelity,
            lm_head_dtype=lm_head_dtype,
        )

    def allocate_kv_cache(
        self, batch_size: int, max_cache_len: int
    ) -> CellGemmaKVCache:
        return CellGemmaKVCache(
            self.cfg,
            batch_size=batch_size,
            max_cache_len=max_cache_len,
            device=self.device,
            dtype=self.kv_cache_dtype,
        )

    def _compute_ple_tt(
        self, input_ids_pad: torch.Tensor, hidden_states_tt: Any, is_decode_packed: bool = False
    ) -> Any:
        cfg = self.cfg
        if is_decode_packed:
            # input_ids_pad: [B_pad], hidden_states_tt: [1, 1, B_pad, H]
            b_pad = input_ids_pad.shape[0]
            ple_tok = F.embedding(input_ids_pad, self.embed_tokens_per_layer_weight)
            ple_tok = (ple_tok * self.ple_embed_scale).view(
                1, b_pad, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input
            )
            ple_tok_tt = _to_tt(ple_tok, self.device, ttnn.bfloat16)

            ple_proj = _linear(hidden_states_tt, self.per_layer_model_projection_t, self.compute_cfg)
            ple_proj = ttnn.mul(ple_proj, self.ple_proj_scale)
            ple_proj = ttnn.reshape(
                ple_proj,
                (1, b_pad, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input),
            )
            ple_proj = _rms_norm(ple_proj, self.per_layer_projection_norm, cfg.rms_norm_eps, self.compute_cfg)
        else:
            bsz, seq_pad = input_ids_pad.shape
            ple_tok = F.embedding(input_ids_pad, self.embed_tokens_per_layer_weight)
            ple_tok = (ple_tok * self.ple_embed_scale).view(
                bsz, seq_pad, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input
            )
            ple_tok_tt = _to_tt(ple_tok, self.device, ttnn.bfloat16)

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

    def _mlp(
        self,
        lw: _TTLayerWeights,
        h: Any,
        mm_cfg: Any | None = None,
        memory_config: Any = ttnn.DRAM_MEMORY_CONFIG,
    ) -> Any:
        cfg = mm_cfg if mm_cfg is not None else self.compute_cfg
        gate = _linear(h, lw.gate_proj_t, cfg, activation="gelu", memory_config=memory_config)
        up = _linear(h, lw.up_proj_t, cfg, memory_config=memory_config)
        prod = ttnn.mul(gate, up, memory_config=memory_config)
        ttnn.deallocate(gate)
        ttnn.deallocate(up)
        out = _linear(prod, lw.down_proj_t, cfg, memory_config=memory_config)
        ttnn.deallocate(prod)
        return out

    def _lm_head_and_softcap(self, hs: Any) -> Any:
        logits_tt = _linear(hs, self.lm_head_t, self.compute_cfg)
        if self.cfg.final_logit_softcapping:
            cap = float(self.cfg.final_logit_softcapping)
            scaled = ttnn.mul(logits_tt, 1.0 / cap)
            th = ttnn.tanh(scaled)
            logits_capped = ttnn.mul(th, cap)
            ttnn.deallocate(logits_tt)
            ttnn.deallocate(scaled)
            ttnn.deallocate(th)
            logits_tt = logits_capped
        return logits_tt

    def _attention_prefill(
        self,
        lw: _TTLayerWeights,
        h: Any,
        cos_tt: Any,
        sin_tt: Any,
        shared_kv: dict[str, tuple[Any, Any]],
        static_cache: CellGemmaKVCache | None,
        bsz: int,
        seq_pad: int,
    ) -> Any:
        cfg = self.cfg
        hq = cfg.num_attention_heads
        hkv = cfg.num_key_value_heads
        hd = lw.head_dim

        q_raw = _linear(h, lw.q_proj_t, self.prefill_mm_cfg)
        q_4d = ttnn.reshape(q_raw, (bsz, 1, seq_pad, hq * hd))
        if lw.is_kv_shared:
            q, _, _ = ttnn.experimental.nlp_create_qkv_heads(
                q_4d, None, num_heads=hq, num_kv_heads=0, transpose_k_heads=False, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            ttnn.deallocate(q_raw)
            q = _rms_norm(q, lw.q_norm, cfg.rms_norm_eps, self.compute_cfg)
            q = ttnn.experimental.rotary_embedding(q, cos_tt, sin_tt)
            k, v = shared_kv[lw.layer_type]
            k_owned = False
        else:
            kv_raw = _linear(h, lw.kv_proj_t, self.prefill_mm_cfg)
            kv_4d = ttnn.reshape(kv_raw, (bsz, 1, seq_pad, 2 * hkv * hd))
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                q_4d, kv_4d, num_heads=hq, num_kv_heads=hkv, transpose_k_heads=False, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            ttnn.deallocate(q_raw)
            ttnn.deallocate(kv_raw)
            q = _rms_norm(q, lw.q_norm, cfg.rms_norm_eps, self.compute_cfg)
            q = ttnn.experimental.rotary_embedding(q, cos_tt, sin_tt)
            k = _rms_norm(k, lw.k_norm, cfg.rms_norm_eps, self.compute_cfg)
            k = ttnn.experimental.rotary_embedding(k, cos_tt, sin_tt)
            v = _rms_norm(v, None, cfg.rms_norm_eps, self.compute_cfg)
            k_owned = not lw.stores_shared_kv

            if static_cache is not None:
                k_cache, v_cache = static_cache.layers[lw.layer_idx]
                k_cast = ttnn.typecast(k, static_cache.dtype) if k.dtype != static_cache.dtype else k
                v_cast = ttnn.typecast(v, static_cache.dtype) if v.dtype != static_cache.dtype else v
                for b in range(bsz):
                    if bsz == 1:
                        ttnn.fill_cache(k_cache, k_cast, 0)
                        ttnn.fill_cache(v_cache, v_cast, 0)
                    else:
                        kb = ttnn.slice(k_cast, [b, 0, 0, 0], [b + 1, hkv, seq_pad, hd])
                        vb = ttnn.slice(v_cast, [b, 0, 0, 0], [b + 1, hkv, seq_pad, hd])
                        ttnn.fill_cache(k_cache, kb, b)
                        ttnn.fill_cache(v_cache, vb, b)
                        ttnn.deallocate(kb)
                        ttnn.deallocate(vb)
                if k_cast is not k:
                    ttnn.deallocate(k_cast)
                    ttnn.deallocate(v_cast)

            if lw.stores_shared_kv:
                shared_kv[lw.layer_type] = (k, v)

        # FlashAttention-2 prefill (handles GQA, causal mask, and sliding window natively)
        grid = self.device.compute_with_storage_grid_size()
        qcs = 128 if hd <= 256 and seq_pad >= 128 else (64 if seq_pad >= 64 else 32)
        kcs = 128 if hd <= 256 and seq_pad >= 128 else (64 if seq_pad >= 64 else 32)
        sdpa_kwargs: dict[str, Any] = dict(
            is_causal=True,
            scale=1.0,
            compute_kernel_config=self.sdpa_prefill_compute_cfg,
            program_config=ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=grid,
                q_chunk_size=qcs,
                k_chunk_size=kcs,
            ),
        )
        if lw.is_sliding:
            sdpa_kwargs["sliding_window_size"] = cfg.sliding_window
        from tt_bio.tenstorrent import fused_sdpa
        out = fused_sdpa(q, k, v, **sdpa_kwargs)

        out = ttnn.transformer.concatenate_heads(out)
        out = ttnn.reshape(out, (bsz, seq_pad, hq * hd))
        out = _linear(out, lw.o_proj_t, self.prefill_mm_cfg)

        ttnn.deallocate(q)
        if k_owned:
            ttnn.deallocate(k)
            ttnn.deallocate(v)
        return out

    def _attention_decode(
        self,
        lw: _TTLayerWeights,
        h: Any,
        cos_tt: Any,
        sin_tt: Any,
        static_cache: CellGemmaKVCache,
        cur_pos: int,
        cur_pos_tt: Any,
        bsz: int,
        b_pad: int,
    ) -> Any:
        """Tile-packed batched decode attention: h is [1, 1, B_pad, H]."""
        cfg = self.cfg
        hq = cfg.num_attention_heads
        hkv = cfg.num_key_value_heads
        hd = lw.head_dim

        q = _linear(h, lw.q_proj_t, self.decode_mm_cfg)
        q = ttnn.reshape(q, (1, b_pad, hq, hd))
        q = _rms_norm(q, lw.q_norm, cfg.rms_norm_eps, self.compute_cfg)
        if isinstance(cos_tt, tuple):
            q = ttnn.experimental.rotary_embedding(q, cos_tt[0], sin_tt[0])
            if q.shape[2] != hq:
                q = ttnn.slice(q, [0, 0, 0, 0], [1, b_pad, hq, hd])
        else:
            q = _apply_rope_tt(q, cos_tt, sin_tt, hd)

        src_idx = self.kv_source_layer[lw.layer_idx]
        if static_cache.num_chunks > 1:
            chunks = static_cache.chunked_layers[src_idx]
            cs = static_cache.chunk_size
            sh_cfg = _kv_shard_config(cs, hd, max_x=self.device.compute_with_storage_grid_size().x)
            if not lw.is_kv_shared:
                k = _linear(h, lw.k_proj_t, self.decode_mm_cfg)
                v = _linear(h, lw.v_proj_t, self.decode_mm_cfg)
                k = ttnn.reshape(k, (1, b_pad, hkv, hd))
                v = ttnn.reshape(v, (1, b_pad, hkv, hd))
                k = _rms_norm(k, lw.k_norm, cfg.rms_norm_eps, self.compute_cfg)
                if isinstance(cos_tt, tuple):
                    k = ttnn.experimental.rotary_embedding(k, cos_tt[1], sin_tt[1])
                    if k.shape[2] != hkv:
                        k = ttnn.slice(k, [0, 0, 0, 0], [1, b_pad, hkv, hd])
                else:
                    k = _apply_rope_tt(k, cos_tt, sin_tt, hd)
                v = _rms_norm(v, None, cfg.rms_norm_eps, self.compute_cfg)
                for ci, (kc, vc) in enumerate(chunks):
                    c0, c1 = ci * cs, (ci + 1) * cs
                    cp_c = cur_pos_tt[ci] if isinstance(cur_pos_tt, list) else cur_pos_tt
                    k_c = ttnn.slice(k, [0, c0, 0, 0], [1, c1, hkv, hd])
                    v_c = ttnn.slice(v, [0, c0, 0, 0], [1, c1, hkv, hd])
                    k_sh = ttnn.to_memory_config(k_c, sh_cfg)
                    v_sh = ttnn.to_memory_config(v_c, sh_cfg)
                    ttnn.experimental.paged_update_cache(kc, k_sh, update_idxs_tensor=cp_c)
                    ttnn.experimental.paged_update_cache(vc, v_sh, update_idxs_tensor=cp_c)
                    ttnn.deallocate(k_c); ttnn.deallocate(v_c)
                    ttnn.deallocate(k_sh); ttnn.deallocate(v_sh)
                ttnn.deallocate(k)
                ttnn.deallocate(v)

            outs = []
            for ci, (kc, vc) in enumerate(chunks):
                c0, c1 = ci * cs, (ci + 1) * cs
                cp_c = cur_pos_tt[ci] if isinstance(cur_pos_tt, list) else cur_pos_tt
                q_c = ttnn.slice(q, [0, c0, 0, 0], [1, c1, hq, hd])
                sdpa_kwargs: dict[str, Any] = dict(
                    is_causal=True,
                    cur_pos_tensor=cp_c,
                    scale=1.0,
                    compute_kernel_config=self.sdpa_decode_compute_cfg,
                    program_config=ttnn.SDPAProgramConfig(
                        compute_with_storage_grid_size=self.device.compute_with_storage_grid_size(),
                        q_chunk_size=32,
                        k_chunk_size=64,
                    ),
                )
                if lw.is_sliding:
                    sdpa_kwargs["sliding_window_size"] = cfg.sliding_window
                o_c = ttnn.transformer.scaled_dot_product_attention_decode(q_c, kc, vc, **sdpa_kwargs)
                ttnn.deallocate(q_c)
                outs.append(o_c)
            ttnn.deallocate(q)
            out = ttnn.concat(outs, dim=1)
            for o_c in outs:
                ttnn.deallocate(o_c)
        else:
            k_cache, v_cache = static_cache.layers[src_idx]

            if not lw.is_kv_shared:
                k = _linear(h, lw.k_proj_t, self.decode_mm_cfg)
                v = _linear(h, lw.v_proj_t, self.decode_mm_cfg)
                k = ttnn.reshape(k, (1, b_pad, hkv, hd))
                v = ttnn.reshape(v, (1, b_pad, hkv, hd))
                k = _rms_norm(k, lw.k_norm, cfg.rms_norm_eps, self.compute_cfg)
                if isinstance(cos_tt, tuple):
                    k = ttnn.experimental.rotary_embedding(k, cos_tt[1], sin_tt[1])
                    if k.shape[2] != hkv:
                        k = ttnn.slice(k, [0, 0, 0, 0], [1, b_pad, hkv, hd])
                else:
                    k = _apply_rope_tt(k, cos_tt, sin_tt, hd)
                v = _rms_norm(v, None, cfg.rms_norm_eps, self.compute_cfg)

                k_b = ttnn.slice(k, [0, 0, 0, 0], [1, bsz, hkv, hd]) if bsz < b_pad else k
                v_b = ttnn.slice(v, [0, 0, 0, 0], [1, bsz, hkv, hd]) if bsz < b_pad else v
                sh_cfg = _kv_shard_config(bsz, hd, max_x=self.device.compute_with_storage_grid_size().x)
                k_sh = ttnn.to_memory_config(k_b, sh_cfg)
                v_sh = ttnn.to_memory_config(v_b, sh_cfg)
                ttnn.experimental.paged_update_cache(k_cache, k_sh, update_idxs_tensor=cur_pos_tt)
                ttnn.experimental.paged_update_cache(v_cache, v_sh, update_idxs_tensor=cur_pos_tt)
                ttnn.deallocate(k_sh)
                ttnn.deallocate(v_sh)
                if k_b is not k:
                    ttnn.deallocate(k_b)
                    ttnn.deallocate(v_b)
                ttnn.deallocate(k)
                ttnn.deallocate(v)

            q_in = ttnn.slice(q, [0, 0, 0, 0], [1, bsz, hq, hd]) if bsz < b_pad else q
            sdpa_kwargs = dict(
                is_causal=True,
                cur_pos_tensor=cur_pos_tt,
                scale=1.0,
                compute_kernel_config=self.sdpa_decode_compute_cfg,
                program_config=ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=self.device.compute_with_storage_grid_size(),
                    q_chunk_size=32,
                    k_chunk_size=64,
                ),
            )
            if lw.is_sliding:
                sdpa_kwargs["sliding_window_size"] = cfg.sliding_window
            out = ttnn.transformer.scaled_dot_product_attention_decode(
                q_in, k_cache, v_cache, **sdpa_kwargs
            )
            if q_in is not q:
                ttnn.deallocate(q_in)
            ttnn.deallocate(q)

        if bsz == b_pad:
            out_t = ttnn.transpose(out, 1, 2)
            ttnn.deallocate(out)
            out = ttnn.transformer.concatenate_heads(out_t)
            ttnn.deallocate(out_t)
        else:
            out = ttnn.reshape(out, (1, 1, bsz, hq * hd))
        if bsz < b_pad:
            out_pad = ttnn.pad(out, [(0, 0), (0, 0), (0, b_pad - bsz), (0, 0)], 0.0)
            ttnn.deallocate(out)
            out = out_pad
        out = _linear(out, lw.o_proj_t, self.decode_mm_cfg)
        return out

    def prefill(
        self,
        input_ids: torch.Tensor,
        static_cache: CellGemmaKVCache | None = None,
        last_token_only: bool = False,
        return_intermediates: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Prefill [B, S] (bucketed to PAD_MULTIPLE=32) with FlashAttention-2."""
        cfg = self.cfg
        bsz, seq_len = input_ids.shape
        seq_pad = _pad_to_multiple(seq_len, PAD_MULTIPLE)
        if seq_pad > seq_len:
            pad_tail = torch.full((bsz, seq_pad - seq_len), cfg.pad_token_id, dtype=input_ids.dtype)
            input_ids_pad = torch.cat([input_ids, pad_tail], dim=1)
        else:
            input_ids_pad = input_ids

        position_ids = torch.arange(0, seq_pad, dtype=torch.long).unsqueeze(0)
        embeds = F.embedding(input_ids_pad, self.embed_tokens_weight) * self.embed_scale
        hidden_states = _to_tt(embeds, self.device, ttnn.bfloat16)

        intermediates: dict[str, torch.Tensor] = {}
        if return_intermediates:
            intermediates["embed"] = _to_torch(hidden_states, (bsz, seq_len, cfg.hidden_size))

        ple_tt = (
            self._compute_ple_tt(input_ids_pad, hidden_states, is_decode_packed=False)
            if cfg.hidden_size_per_layer_input
            else None
        )
        if return_intermediates and ple_tt is not None:
            intermediates["ple"] = _to_torch(
                ple_tt, (bsz, seq_len, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input)
            )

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

            h = _rms_norm(hidden_states, lw.input_layernorm, cfg.rms_norm_eps, self.compute_cfg)
            attn_out = self._attention_prefill(
                lw, h, cos_tt, sin_tt, shared_kv, static_cache, bsz, seq_pad
            )
            ttnn.deallocate(h)
            attn_out = _rms_norm(attn_out, lw.post_attention_layernorm, cfg.rms_norm_eps, self.compute_cfg)
            h_next = ttnn.add(hidden_states, attn_out)
            ttnn.deallocate(hidden_states)
            ttnn.deallocate(attn_out)
            hidden_states = h_next

            h = _rms_norm(hidden_states, lw.pre_feedforward_layernorm, cfg.rms_norm_eps, self.compute_cfg)
            mlp_out = self._mlp(lw, h, mm_cfg=self.prefill_mm_cfg)
            ttnn.deallocate(h)
            mlp_out = _rms_norm(mlp_out, lw.post_feedforward_layernorm, cfg.rms_norm_eps, self.compute_cfg)
            h_next = ttnn.add(hidden_states, mlp_out)
            ttnn.deallocate(hidden_states)
            ttnn.deallocate(mlp_out)
            hidden_states = h_next

            if ple_tt is not None:
                ple_i = ttnn.slice(
                    ple_tt,
                    [0, 0, i, 0],
                    [bsz, seq_pad, i + 1, cfg.hidden_size_per_layer_input],
                )
                ple_i = ttnn.reshape(ple_i, (bsz, seq_pad, cfg.hidden_size_per_layer_input))
                gate = _linear(hidden_states, lw.per_layer_input_gate_t, self.prefill_mm_cfg, activation="gelu")
                gated = ttnn.mul(gate, ple_i)
                proj = _linear(gated, lw.per_layer_projection_t, self.prefill_mm_cfg)
                proj = _rms_norm(proj, lw.post_per_layer_input_norm, cfg.rms_norm_eps, self.compute_cfg)
                h_next = ttnn.add(hidden_states, proj)
                ttnn.deallocate(ple_i)
                ttnn.deallocate(gate)
                ttnn.deallocate(gated)
                ttnn.deallocate(proj)
                ttnn.deallocate(hidden_states)
                hidden_states = h_next

            if lw.layer_scalar != 1.0:
                h_scaled = ttnn.mul(hidden_states, lw.layer_scalar)
                ttnn.deallocate(hidden_states)
                hidden_states = h_scaled

            if return_intermediates:
                intermediates[f"layer_{i}"] = _to_torch(hidden_states, (bsz, seq_len, cfg.hidden_size))

        if static_cache is not None:
            static_cache.cur_pos = seq_len

        hidden_states = _rms_norm(hidden_states, self.norm, cfg.rms_norm_eps, self.compute_cfg)
        if return_intermediates:
            intermediates["final_norm"] = _to_torch(hidden_states, (bsz, seq_len, cfg.hidden_size))

        if last_token_only:
            hs_out = ttnn.slice(hidden_states, [0, seq_len - 1, 0], [bsz, seq_len, cfg.hidden_size])
            out_seq = 1
        elif seq_pad > seq_len:
            hs_out = ttnn.slice(hidden_states, [0, 0, 0], [bsz, seq_len, cfg.hidden_size])
            out_seq = seq_len
        else:
            hs_out = hidden_states
            out_seq = seq_len

        logits_tt = self._lm_head_and_softcap(hs_out)
        logits = _to_torch(logits_tt, (bsz, out_seq, cfg.vocab_size)).float()

        ttnn.deallocate(logits_tt)
        if hs_out is not hidden_states:
            ttnn.deallocate(hs_out)
        ttnn.deallocate(hidden_states)
        if ple_tt is not None:
            ttnn.deallocate(ple_tt)
        for k_s, v_s in shared_kv.values():
            ttnn.deallocate(k_s)
            ttnn.deallocate(v_s)
        for c, s in rope_tt.values():
            ttnn.deallocate(c)
            ttnn.deallocate(s)

        if return_intermediates:
            return logits, intermediates
        return logits

    def decode_step(
        self,
        token_ids: torch.Tensor,
        static_cache: CellGemmaKVCache,
    ) -> torch.Tensor:
        """Tile-packed batched decode step: token_ids [B, 1] -> logits [B, 1, V]."""
        cfg = self.cfg
        bsz = token_ids.shape[0]
        b_pad = _pad_to_multiple(bsz, PAD_MULTIPLE)
        cur_pos = static_cache.cur_pos

        tok_1d = token_ids[:, 0]
        if b_pad > bsz:
            tok_pad = torch.cat(
                [tok_1d, torch.full((b_pad - bsz,), cfg.pad_token_id, dtype=tok_1d.dtype)], dim=0
            )
        else:
            tok_pad = tok_1d

        embeds = (F.embedding(tok_pad, self.embed_tokens_weight) * self.embed_scale).view(
            1, 1, b_pad, cfg.hidden_size
        )
        hidden_states = _to_tt(embeds, self.device, ttnn.bfloat16)

        ple_tt = (
            self._compute_ple_tt(tok_pad, hidden_states, is_decode_packed=True)
            if cfg.hidden_size_per_layer_input
            else None
        )

        pos_ids = torch.full((1, 1), cur_pos, dtype=torch.long)
        rope_tt: dict[str, tuple[Any, Any]] = {}
        for lt, inv_f in self.inv_freq.items():
            c, s = build_rope_cos_sin(inv_f, pos_ids, torch.bfloat16)
            rope_tt[lt] = (
                _to_tt(c.view(1, 1, 1, -1), self.device, ttnn.bfloat16),
                _to_tt(s.view(1, 1, 1, -1), self.device, ttnn.bfloat16),
            )

        cur_pos_tt = ttnn.from_torch(
            torch.full((bsz,), cur_pos, dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
        )

        for i, lw in enumerate(self.layers):
            cos_tt, sin_tt = rope_tt[lw.layer_type]

            h = _rms_norm(hidden_states, lw.input_layernorm, cfg.rms_norm_eps, self.compute_cfg)
            attn_out = self._attention_decode(
                lw, h, cos_tt, sin_tt, static_cache, cur_pos, cur_pos_tt, bsz, b_pad
            )
            ttnn.deallocate(h)
            attn_out = _rms_norm(attn_out, lw.post_attention_layernorm, cfg.rms_norm_eps, self.compute_cfg)
            h_next = ttnn.add(hidden_states, attn_out)
            ttnn.deallocate(hidden_states)
            ttnn.deallocate(attn_out)
            hidden_states = h_next

            h = _rms_norm(hidden_states, lw.pre_feedforward_layernorm, cfg.rms_norm_eps, self.compute_cfg)
            mlp_out = self._mlp(lw, h, mm_cfg=self.decode_mm_cfg)
            ttnn.deallocate(h)
            mlp_out = _rms_norm(mlp_out, lw.post_feedforward_layernorm, cfg.rms_norm_eps, self.compute_cfg)
            h_next = ttnn.add(hidden_states, mlp_out)
            ttnn.deallocate(hidden_states)
            ttnn.deallocate(mlp_out)
            hidden_states = h_next

            if ple_tt is not None:
                ple_i = ttnn.slice(
                    ple_tt,
                    [0, 0, i, 0],
                    [1, b_pad, i + 1, cfg.hidden_size_per_layer_input],
                )
                ple_i = ttnn.reshape(ple_i, (1, 1, b_pad, cfg.hidden_size_per_layer_input))
                gate = _linear(hidden_states, lw.per_layer_input_gate_t, self.compute_cfg)
                gate = ttnn.gelu(gate, fast_and_approximate_mode=True)
                gated = ttnn.mul(gate, ple_i)
                proj = _linear(gated, lw.per_layer_projection_t, self.decode_mm_cfg)
                proj = _rms_norm(proj, lw.post_per_layer_input_norm, cfg.rms_norm_eps, self.compute_cfg)
                h_next = ttnn.add(hidden_states, proj)
                ttnn.deallocate(ple_i)
                ttnn.deallocate(gate)
                ttnn.deallocate(gated)
                ttnn.deallocate(proj)
                ttnn.deallocate(hidden_states)
                hidden_states = h_next

            if lw.layer_scalar != 1.0:
                h_scaled = ttnn.mul(hidden_states, lw.layer_scalar)
                ttnn.deallocate(hidden_states)
                hidden_states = h_scaled

        static_cache.cur_pos = cur_pos + 1

        hidden_states = _rms_norm(hidden_states, self.norm, cfg.rms_norm_eps, self.compute_cfg)
        logits_tt = self._lm_head_and_softcap(hidden_states)
        logits = _to_torch(logits_tt, (1, 1, bsz, cfg.vocab_size))[0, 0].unsqueeze(1).float()

        ttnn.deallocate(logits_tt)
        ttnn.deallocate(hidden_states)
        ttnn.deallocate(cur_pos_tt)
        if ple_tt is not None:
            ttnn.deallocate(ple_tt)
        for c, s in rope_tt.values():
            ttnn.deallocate(c)
            ttnn.deallocate(s)

        return logits


    def _decode_body_tt(
        self,
        hidden_states: Any,
        ple_tok_tt: Any | None,
        rope_tt: dict[str, tuple[Any, Any]],
        cur_pos_tt: Any,
        static_cache: CellGemmaKVCache,
        cur_pos: int,
        bsz: int,
        b_pad: int,
        return_topk: bool = False,
    ) -> Any:
        cfg = self.cfg
        if ple_tok_tt is not None:
            ple_proj = _linear(hidden_states, self.per_layer_model_projection_t, self.compute_cfg)
            ple_proj = ttnn.mul(ple_proj, self.ple_proj_scale)
            ple_proj = ttnn.reshape(
                ple_proj,
                (1, b_pad, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input),
            )
            ple_proj = _rms_norm(ple_proj, self.per_layer_projection_norm, cfg.rms_norm_eps, self.compute_cfg)
            combined = ttnn.add(ple_proj, ple_tok_tt)
            ple_tt = ttnn.mul(combined, self.ple_combine_scale)
            ttnn.deallocate(ple_proj)
            ttnn.deallocate(combined)
        else:
            ple_tt = None

        act_mem = ttnn.L1_MEMORY_CONFIG if b_pad <= 32 else ttnn.DRAM_MEMORY_CONFIG
        hs = hidden_states
        for i, lw in enumerate(self.layers):
            cos_tt, sin_tt = rope_tt[lw.layer_type]

            h = _rms_norm(hs, lw.input_layernorm, cfg.rms_norm_eps, self.compute_cfg, memory_config=act_mem)
            attn_out = self._attention_decode(
                lw, h, cos_tt, sin_tt, static_cache, cur_pos, cur_pos_tt, bsz, b_pad
            )
            ttnn.deallocate(h)
            attn_out = _rms_norm(attn_out, lw.post_attention_layernorm, cfg.rms_norm_eps, self.compute_cfg, memory_config=act_mem)
            h_next = ttnn.add(hs, attn_out, memory_config=act_mem)
            if hs is not hidden_states:
                ttnn.deallocate(hs)
            ttnn.deallocate(attn_out)
            hs = h_next

            h = _rms_norm(hs, lw.pre_feedforward_layernorm, cfg.rms_norm_eps, self.compute_cfg, memory_config=act_mem)
            mlp_out = self._mlp(lw, h, mm_cfg=self.decode_mm_cfg, memory_config=act_mem)
            ttnn.deallocate(h)
            mlp_out = _rms_norm(mlp_out, lw.post_feedforward_layernorm, cfg.rms_norm_eps, self.compute_cfg, memory_config=act_mem)
            h_next = ttnn.add(hs, mlp_out, memory_config=act_mem)
            ttnn.deallocate(hs)
            ttnn.deallocate(mlp_out)
            hs = h_next

            if ple_tt is not None:
                ple_i = ttnn.slice(
                    ple_tt,
                    [0, 0, i, 0],
                    [1, b_pad, i + 1, cfg.hidden_size_per_layer_input],
                )
                ple_i = ttnn.reshape(ple_i, (1, 1, b_pad, cfg.hidden_size_per_layer_input))
                gate = _linear(hs, lw.per_layer_input_gate_t, self.decode_mm_cfg, activation="gelu", memory_config=act_mem)
                gated = ttnn.mul(gate, ple_i, memory_config=act_mem)
                proj = _linear(gated, lw.per_layer_projection_t, self.decode_mm_cfg, memory_config=act_mem)
                proj = _rms_norm(proj, lw.post_per_layer_input_norm, cfg.rms_norm_eps, self.compute_cfg, memory_config=act_mem)
                h_next = ttnn.add(hs, proj, memory_config=act_mem)
                ttnn.deallocate(ple_i)
                ttnn.deallocate(gate)
                ttnn.deallocate(gated)
                ttnn.deallocate(proj)
                ttnn.deallocate(hs)
                hs = h_next

            if lw.layer_scalar != 1.0:
                h_scaled = ttnn.mul(hs, lw.layer_scalar, memory_config=act_mem)
                ttnn.deallocate(hs)
                hs = h_scaled

        if ple_tt is not None:
            ttnn.deallocate(ple_tt)

        hs_norm = _rms_norm(hs, self.norm, cfg.rms_norm_eps, self.compute_cfg)
        ttnn.deallocate(hs)
        if return_topk and cfg.vocab_size == 282240:
            # 282240 = 63 * 4480 (4480 = 140 * 32, tile-aligned).
            # Softcap (30 * tanh(x/30)) is strictly monotonic, so topk before softcap
            # is mathematically identical and avoids softcap + 36 MB readback on full vocab.
            logits_tt = _linear(hs_norm, self.lm_head_t, self.decode_mm_cfg)
            ttnn.deallocate(hs_norm)
            logits_chunked = ttnn.reshape(logits_tt, (1, b_pad, 63, 4480))
            vals_tt, idxs_tt = ttnn.topk(logits_chunked, k=32, dim=-1)
            ttnn.deallocate(logits_tt)
            return vals_tt, idxs_tt
        logits_tt = self._lm_head_and_softcap(hs_norm)
        ttnn.deallocate(hs_norm)
        return logits_tt

    def capture_decode_trace(
        self,
        static_cache: CellGemmaKVCache,
        return_topk: bool = False,
    ) -> dict[str, Any]:
        cfg = self.cfg
        bsz = static_cache.batch_size
        b_pad = _pad_to_multiple(bsz, PAD_MULTIPLE)

        hs_in = _to_tt(torch.zeros((1, 1, b_pad, cfg.hidden_size), dtype=torch.bfloat16), self.device, ttnn.bfloat16)
        ple_tok_in = (
            _to_tt(
                torch.zeros((1, b_pad, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input), dtype=torch.bfloat16),
                self.device,
                ttnn.bfloat16,
            )
            if cfg.hidden_size_per_layer_input
            else None
        )
        hq = cfg.num_attention_heads
        hkv = cfg.num_key_value_heads
        rope_in: dict[str, tuple[Any, Any]] = {}
        for lt, inv_f in self.inv_freq.items():
            hd = inv_f.shape[0] * 2
            rope_in[lt] = (
                (
                    _to_tt(torch.ones((1, 1, hq, hd), dtype=torch.bfloat16), self.device, ttnn.bfloat16),
                    _to_tt(torch.ones((1, 1, hkv, hd), dtype=torch.bfloat16), self.device, ttnn.bfloat16),
                ),
                (
                    _to_tt(torch.zeros((1, 1, hq, hd), dtype=torch.bfloat16), self.device, ttnn.bfloat16),
                    _to_tt(torch.zeros((1, 1, hkv, hd), dtype=torch.bfloat16), self.device, ttnn.bfloat16),
                ),
            )
        if static_cache.num_chunks > 1:
            cur_pos_in = [
                ttnn.from_torch(
                    torch.zeros((static_cache.chunk_size,), dtype=torch.int32),
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.device,
                )
                for _ in range(static_cache.num_chunks)
            ]
        else:
            cur_pos_in = ttnn.from_torch(
                torch.zeros((bsz,), dtype=torch.int32),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device,
            )

        # Warmup outside trace
        warm_out = self._decode_body_tt(
            hs_in, ple_tok_in, rope_in, cur_pos_in, static_cache, 0, bsz, b_pad, return_topk=return_topk
        )
        if return_topk:
            ttnn.deallocate(warm_out[0])
            ttnn.deallocate(warm_out[1])
        else:
            ttnn.deallocate(warm_out)
        ttnn.synchronize_device(self.device)

        # Capture trace
        trace_id = ttnn.begin_trace_capture(self.device, cq_id=0)
        out = self._decode_body_tt(
            hs_in, ple_tok_in, rope_in, cur_pos_in, static_cache, 0, bsz, b_pad, return_topk=return_topk
        )
        ttnn.end_trace_capture(self.device, trace_id, cq_id=0)

        return {
            "trace_id": trace_id,
            "hs_in": hs_in,
            "ple_tok_in": ple_tok_in,
            "rope_in": rope_in,
            "cur_pos_in": cur_pos_in,
            "logits_out": None if return_topk else out,
            "topk_vals_out": out[0] if return_topk else None,
            "topk_idxs_out": out[1] if return_topk else None,
            "return_topk": return_topk,
            "bsz": bsz,
            "b_pad": b_pad,
        }

    def execute_decode_trace(
        self,
        trace_state: dict[str, Any],
        token_ids: torch.Tensor,
        static_cache: CellGemmaKVCache,
    ) -> torch.Tensor:
        cfg = self.cfg
        bsz = trace_state["bsz"]
        b_pad = trace_state["b_pad"]
        cur_pos = static_cache.cur_pos
        tok_1d = token_ids[:, 0]
        if b_pad > bsz:
            tok_pad = torch.cat(
                [tok_1d, torch.full((b_pad - bsz,), cfg.pad_token_id, dtype=tok_1d.dtype)], dim=0
            )
        else:
            tok_pad = tok_1d

        embeds = (F.embedding(tok_pad, self.embed_tokens_weight) * self.embed_scale).view(
            1, 1, b_pad, cfg.hidden_size
        ).contiguous()
        hs_host = ttnn.from_torch(embeds, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(hs_host, trace_state["hs_in"])

        if trace_state["ple_tok_in"] is not None:
            ple_tok = (F.embedding(tok_pad, self.embed_tokens_per_layer_weight) * self.ple_embed_scale).view(
                1, b_pad, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input
            ).contiguous()
            ple_host = ttnn.from_torch(ple_tok, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            ttnn.copy_host_to_device_tensor(ple_host, trace_state["ple_tok_in"])

        hq = cfg.num_attention_heads
        hkv = cfg.num_key_value_heads
        pos_ids = torch.full((1, 1), cur_pos, dtype=torch.long)
        for lt, inv_f in self.inv_freq.items():
            c, s = build_rope_cos_sin(inv_f, pos_ids, torch.bfloat16)
            c_q = ttnn.from_torch(c.view(1, 1, 1, -1).expand(1, 1, hq, -1).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            c_k = ttnn.from_torch(c.view(1, 1, 1, -1).expand(1, 1, hkv, -1).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            s_q = ttnn.from_torch(s.view(1, 1, 1, -1).expand(1, 1, hq, -1).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            s_k = ttnn.from_torch(s.view(1, 1, 1, -1).expand(1, 1, hkv, -1).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            ttnn.copy_host_to_device_tensor(c_q, trace_state["rope_in"][lt][0][0])
            ttnn.copy_host_to_device_tensor(c_k, trace_state["rope_in"][lt][0][1])
            ttnn.copy_host_to_device_tensor(s_q, trace_state["rope_in"][lt][1][0])
            ttnn.copy_host_to_device_tensor(s_k, trace_state["rope_in"][lt][1][1])

        if isinstance(trace_state["cur_pos_in"], list):
            cs = static_cache.chunk_size
            cp_host = ttnn.from_torch(
                torch.full((cs,), cur_pos, dtype=torch.int32),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            for cp_dev in trace_state["cur_pos_in"]:
                ttnn.copy_host_to_device_tensor(cp_host, cp_dev)
        else:
            cp_host = ttnn.from_torch(
                torch.full((bsz,), cur_pos, dtype=torch.int32),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            ttnn.copy_host_to_device_tensor(cp_host, trace_state["cur_pos_in"])

        ttnn.execute_trace(self.device, trace_state["trace_id"], cq_id=0, blocking=True)
        static_cache.cur_pos = cur_pos + 1
        if trace_state.get("return_topk"):
            vals = _to_torch(trace_state["topk_vals_out"], (1, bsz, 63, 32))[0]
            idxs = _to_torch(trace_state["topk_idxs_out"], (1, bsz, 63, 32))[0].to(torch.int64)
            chunk_offsets = torch.arange(63, dtype=torch.int64).view(1, 63, 1) * 4480
            global_idxs = (idxs + chunk_offsets).reshape(bsz, 63 * 32)
            vals_flat = vals.reshape(bsz, 63 * 32).float()
            if cfg.final_logit_softcapping:
                cap = float(cfg.final_logit_softcapping)
                vals_flat = torch.tanh(vals_flat / cap) * cap
            return vals_flat, global_idxs
        return _to_torch(trace_state["logits_out"], (1, 1, bsz, cfg.vocab_size))[0, 0].unsqueeze(1)

    def release_decode_trace(self, trace_state: dict[str, Any]) -> None:
        ttnn.release_trace(self.device, trace_state["trace_id"])
        ttnn.deallocate(trace_state["hs_in"])
        if trace_state["ple_tok_in"] is not None:
            ttnn.deallocate(trace_state["ple_tok_in"])
        for c, s in trace_state["rope_in"].values():
            if isinstance(c, tuple):
                for t in c: ttnn.deallocate(t)
                for t in s: ttnn.deallocate(t)
            else:
                ttnn.deallocate(c)
                ttnn.deallocate(s)
        if isinstance(trace_state["cur_pos_in"], list):
            for cp_dev in trace_state["cur_pos_in"]:
                ttnn.deallocate(cp_dev)
        else:
            ttnn.deallocate(trace_state["cur_pos_in"])
        if trace_state.get("return_topk"):
            ttnn.deallocate(trace_state["topk_vals_out"])
            ttnn.deallocate(trace_state["topk_idxs_out"])
        elif trace_state["logits_out"] is not None:
            ttnn.deallocate(trace_state["logits_out"])

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: dict[Any, Any] | CellGemmaKVCache | None = None,
        last_token_only: bool = False,
        return_intermediates: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Backwards-compatible forward supporting both dict kv_cache and CellGemmaKVCache."""
        if isinstance(kv_cache, CellGemmaKVCache):
            if input_ids.shape[1] == 1 and kv_cache.cur_pos > 0:
                return self.decode_step(input_ids, kv_cache)
            return self.prefill(
                input_ids,
                static_cache=kv_cache,
                last_token_only=last_token_only,
                return_intermediates=return_intermediates,
            )

        if kv_cache is not None:
            if "_static" not in kv_cache:
                bsz, seq_len = input_ids.shape
                kv_cache["_static"] = self.allocate_kv_cache(
                    batch_size=bsz, max_cache_len=max(seq_len + 256, 512)
                )
            sc: CellGemmaKVCache = kv_cache["_static"]
            if input_ids.shape[1] == 1 and sc.cur_pos > 0:
                return self.decode_step(input_ids, sc)
            return self.prefill(
                input_ids,
                static_cache=sc,
                last_token_only=last_token_only,
                return_intermediates=return_intermediates,
            )

        return self.prefill(
            input_ids,
            static_cache=None,
            last_token_only=last_token_only,
            return_intermediates=return_intermediates,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 8192,
        temperature: float = 0.7,
        eos_token_ids: tuple[int, ...] = (1,),
        seed: int | None = None,
        step_cb: Callable[[int, int], None] | None = None,
    ) -> torch.Tensor:
        """Autoregressive batched generation with static KV cache and deterministic seed."""
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)

        bsz, seq_len = input_ids.shape
        static_cache = self.allocate_kv_cache(
            batch_size=bsz, max_cache_len=seq_len + max_new_tokens
        )
        generated = input_ids.clone()
        finished = torch.zeros(bsz, dtype=torch.bool)
        eos_set = set(eos_token_ids)

        trace_state: dict[str, Any] | None = None
        try:
            logits = self.prefill(input_ids, static_cache=static_cache, last_token_only=True)
            use_topk_trace = max_new_tokens > 1 and self.cfg.vocab_size == 282240
            if max_new_tokens > 1:
                try:
                    trace_state = self.capture_decode_trace(static_cache, return_topk=use_topk_trace)
                except Exception:
                    trace_state = None
            topk_cand: tuple[torch.Tensor, torch.Tensor] | None = None
            last_cb_t = time.monotonic()
            for step in range(max_new_tokens):
                if topk_cand is not None:
                    cand_vals, cand_idxs = topk_cand
                    if temperature <= 0.0:
                        sel = torch.argmax(cand_vals, dim=-1, keepdim=True)
                    else:
                        probs = F.softmax(cand_vals / temperature, dim=-1)
                        sel = torch.multinomial(probs, num_samples=1, generator=gen)
                    next_tok = cand_idxs.gather(1, sel)
                else:
                    next_logits = logits[:, -1, :]
                    if temperature <= 0.0:
                        next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
                    else:
                        probs = F.softmax(next_logits.float() / temperature, dim=-1)
                        next_tok = torch.multinomial(probs, num_samples=1, generator=gen)
                generated = torch.cat([generated, next_tok], dim=1)
                for b in range(bsz):
                    if int(next_tok[b, 0].item()) in eos_set:
                        finished[b] = True
                done_now = bool(finished.all())
                if step_cb is not None:
                    now = time.monotonic()
                    if step == 0 or done_now or (step + 1) == max_new_tokens or (now - last_cb_t) >= 5.0:
                        step_cb(step + 1, max_new_tokens)
                        last_cb_t = now
                if done_now:
                    break
                if trace_state is not None:
                    res = self.execute_decode_trace(trace_state, next_tok, static_cache)
                    if trace_state.get("return_topk"):
                        topk_cand = res
                    else:
                        logits = res
                        topk_cand = None
                else:
                    logits = self.decode_step(next_tok, static_cache)
                    topk_cand = None
        finally:
            if trace_state is not None:
                self.release_decode_trace(trace_state)
            static_cache.deallocate()
        return generated
