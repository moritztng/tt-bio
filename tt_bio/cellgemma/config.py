"""Configuration and constants for CellGemma (google/cellgemma-e4b)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MODEL_ID = "google/cellgemma-e4b"

# Standing token-axis bucketing rule (tt_bio/token_axis.py): pad sequence axis to multiple of 32.
PAD_MULTIPLE = 32

DECODER_NAMES: tuple[str, ...] = (
    "dong",
    "emeraldbay",
    "hepg2",
    "jurkat",
    "k562",
    "l1000",
    "norman",
    "parse",
    "rpe1",
    "sciplex",
    "tahoe",
    "tisch",
    "vcc",
)


def _default_layer_types() -> list[str]:
    return [
        "full_attention" if (i % 6 == 5) else "sliding_attention"
        for i in range(42)
    ]


def _default_per_layer_config() -> dict[str, dict[str, int]]:
    return {f"{i:02d}": {"head_dim": 512} for i in range(5, 42, 6)}


def _default_rope_parameters() -> dict[str, dict[str, Any]]:
    return {
        "full_attention": {
            "partial_rotary_factor": 0.25,
            "rope_theta": 1_000_000.0,
            "rope_type": "proportional",
        },
        "sliding_attention": {
            "rope_theta": 10_000.0,
            "rope_type": "default",
        },
    }


@dataclass
class CellGemmaConfig:
    """Architecture configuration for Gemma 4 E4B (google/cellgemma-e4b)."""

    vocab_size: int = 282240
    vocab_size_per_layer_input: int = 282240
    hidden_size: int = 2560
    intermediate_size: int = 10240
    num_hidden_layers: int = 42
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 256
    hidden_size_per_layer_input: int = 256
    num_kv_shared_layers: int = 18
    sliding_window: int = 512
    rms_norm_eps: float = 1e-6
    final_logit_softcapping: float = 30.0
    max_position_embeddings: int = 131072
    bos_token_id: int = 2
    eos_token_id: int = 1
    pad_token_id: int = 0
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    attention_k_eq_v: bool = False
    use_double_wide_mlp: bool = False
    enable_moe_block: bool = False
    hidden_activation: str = "gelu_pytorch_tanh"
    layer_types: list[str] = field(default_factory=_default_layer_types)
    per_layer_config: dict[str, dict[str, int]] = field(
        default_factory=_default_per_layer_config
    )
    rope_parameters: dict[str, dict[str, Any]] = field(
        default_factory=_default_rope_parameters
    )

    @property
    def first_kv_shared_layer_idx(self) -> int:
        return self.num_hidden_layers - self.num_kv_shared_layers

    def is_kv_shared_layer(self, layer_idx: int) -> bool:
        return (
            self.num_kv_shared_layers > 0
            and layer_idx >= self.first_kv_shared_layer_idx
        )

    def layer_head_dim(self, layer_idx: int) -> int:
        key = f"{layer_idx:02d}"
        if key in self.per_layer_config and "head_dim" in self.per_layer_config[key]:
            return int(self.per_layer_config[key]["head_dim"])
        str_key = str(layer_idx)
        if str_key in self.per_layer_config and "head_dim" in self.per_layer_config[str_key]:
            return int(self.per_layer_config[str_key]["head_dim"])
        return self.head_dim

    def layer_type(self, layer_idx: int) -> str:
        return self.layer_types[layer_idx]

    def kv_source_layer(self, layer_idx: int) -> int:
        """Return the layer index whose KV cache `layer_idx` uses."""
        if not self.is_kv_shared_layer(layer_idx):
            return layer_idx
        target_type = self.layer_type(layer_idx)
        prev = self.layer_types[: self.first_kv_shared_layer_idx]
        for idx in range(len(prev) - 1, -1, -1):
            if prev[idx] == target_type:
                return idx
        raise ValueError(f"No prior layer of type {target_type} before {self.first_kv_shared_layer_idx}")

    def stores_shared_kv(self, layer_idx: int) -> bool:
        if self.is_kv_shared_layer(layer_idx) or self.num_kv_shared_layers <= 0:
            return False
        prev = self.layer_types[: self.first_kv_shared_layer_idx]
        t = self.layer_type(layer_idx)
        last_idx = len(prev) - 1 - prev[::-1].index(t)
        return layer_idx == last_idx

    @classmethod
    def from_json(cls, path: str | Path) -> "CellGemmaConfig":
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in raw.items() if k in valid}
        return cls(**filtered)
