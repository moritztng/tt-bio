"""Performance and traced-decode parity tests for CellGemma on Tenstorrent."""

from __future__ import annotations

import time

import pytest
import torch

from tt_bio.cellgemma.config import CellGemmaConfig, PAD_MULTIPLE
from tt_bio.cellgemma.reference import CellGemmaReference


def _tiny_cfg() -> CellGemmaConfig:
    layer_types = [
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ]
    return CellGemmaConfig(
        vocab_size=256,
        vocab_size_per_layer_input=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        hidden_size_per_layer_input=32,
        num_kv_shared_layers=3,
        sliding_window=8,
        rms_norm_eps=1e-6,
        final_logit_softcapping=30.0,
        layer_types=layer_types,
        per_layer_config={"02": {"head_dim": 128}, "05": {"head_dim": 128}},
        rope_parameters={
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1_000_000.0,
                "rope_type": "proportional",
            },
            "sliding_attention": {
                "rope_theta": 10_000.0,
                "rope_type": "default",
            },
        },
    )


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    return float(torch.corrcoef(torch.stack([af, bf]))[0, 1].item())


def test_batched_traced_decode_parity_and_throughput():
    """Verify B=32 traced decode matches eager decode_step and achieves positive throughput."""
    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio.cellgemma.model import CellGemmaTTNN

    ensure_p300_mesh_descriptor()
    import ttnn

    torch.manual_seed(42)
    cfg = _tiny_cfg()
    ref = CellGemmaReference(cfg).eval()
    bsz = PAD_MULTIPLE  # 32
    prompt_len = 16
    decode_steps = 8

    device = ttnn.open_device(device_id=0, trace_region_size=64 * 1024 * 1024)
    try:
        tt_model = CellGemmaTTNN(cfg, ref.state_dict(), device)
        prompt_ids = torch.randint(3, 250, (bsz, prompt_len))
        step_ids = torch.randint(3, 250, (bsz, 1))

        # Eager static-KV reference
        eager_cache = tt_model.allocate_kv_cache(batch_size=bsz, max_cache_len=prompt_len + decode_steps + 4)
        try:
            tt_model.prefill(prompt_ids, static_cache=eager_cache, last_token_only=True)
            eager_logits = tt_model.decode_step(step_ids, eager_cache)
        finally:
            eager_cache.deallocate()

        # Traced static-KV path
        traced_cache = tt_model.allocate_kv_cache(batch_size=bsz, max_cache_len=prompt_len + decode_steps + 4)
        trace_state = None
        try:
            tt_model.prefill(prompt_ids, static_cache=traced_cache, last_token_only=True)
            trace_state = tt_model.capture_decode_trace(traced_cache, return_topk=False)
            traced_logits = tt_model.execute_decode_trace(trace_state, step_ids, traced_cache)
            assert torch.isfinite(traced_logits).all()
            assert _pcc(eager_logits, traced_logits) > 0.999

            # Timed throughput loop
            t0 = time.perf_counter()
            for _ in range(decode_steps - 1):
                _ = tt_model.execute_decode_trace(trace_state, step_ids, traced_cache)
            dt = time.perf_counter() - t0
            tok_per_s = (bsz * (decode_steps - 1)) / max(dt, 1e-6)
            assert tok_per_s > 0.0
        finally:
            if trace_state is not None:
                tt_model.release_decode_trace(trace_state)
            traced_cache.deallocate()
    finally:
        from tt_bio import tenstorrent
        tenstorrent._close_device_locked(device)
