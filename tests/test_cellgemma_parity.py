"""Parity tests for CellGemma pure-torch reference and ttnn Blackhole engine."""

from __future__ import annotations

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


def test_reference_fp32_matches_upstream():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Gemma4ForCausalLM"):
        pytest.skip("transformers lacks Gemma4ForCausalLM")
    torch.manual_seed(42)
    cfg = _tiny_cfg()
    hf_cfg = transformers.Gemma4TextConfig(
        vocab_size=cfg.vocab_size,
        vocab_size_per_layer_input=cfg.vocab_size_per_layer_input,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        hidden_size_per_layer_input=cfg.hidden_size_per_layer_input,
        num_kv_shared_layers=cfg.num_kv_shared_layers,
        sliding_window=cfg.sliding_window,
        rms_norm_eps=cfg.rms_norm_eps,
        final_logit_softcapping=cfg.final_logit_softcapping,
        layer_types=cfg.layer_types,
        per_layer_config=cfg.per_layer_config,
        rope_parameters=cfg.rope_parameters,
        tie_word_embeddings=True,
    )
    hf_model = transformers.Gemma4ForCausalLM(hf_cfg).eval()
    ref = CellGemmaReference(cfg).eval()
    sd = {k[6:]: v for k, v in hf_model.state_dict().items() if k.startswith("model.")}
    ref.load_state_dict(sd, strict=True)

    ids = torch.randint(3, 250, (2, 19))
    with torch.no_grad():
        hf_logits = hf_model(ids).logits
        ref_logits = ref(ids)
    assert (hf_logits - ref_logits).abs().max().item() < 1e-4


@pytest.fixture(scope="module")
def tt_device():
    from tt_bio.main import ensure_p300_mesh_descriptor

    ensure_p300_mesh_descriptor()
    ttnn = pytest.importorskip("ttnn")
    device = ttnn.open_device(device_id=0)
    try:
        yield device
    finally:
        from tt_bio import tenstorrent

        tenstorrent._close_device_locked(device)


def _check_non_multiple_of_32_prompt_length_parity(device):
    from tt_bio.cellgemma.model import CellGemmaTTNN

    assert PAD_MULTIPLE == 32
    torch.manual_seed(42)
    cfg = _tiny_cfg()
    ref = CellGemmaReference(cfg).eval()
    tt_model = CellGemmaTTNN(cfg, ref.state_dict(), device)
    ids = torch.randint(3, 250, (1, 19))  # non-multiple of 32
    with torch.no_grad():
        ref_logits, ref_inter = ref(ids, return_intermediates=True)
        tt_logits, tt_inter = tt_model.forward(ids, return_intermediates=True)
    for k in ref_inter:
        assert _pcc(ref_inter[k], tt_inter[k]) > 0.99, f"Component {k} PCC < 0.99"
    assert _pcc(ref_logits, tt_logits) > 0.999

    # KV-cached decode step
    ref_kv, tt_kv = {}, {}
    with torch.no_grad():
        ref(ids[:, :-1], kv_cache=ref_kv)
        ref_dec = ref(ids[:, -1:], kv_cache=ref_kv)
        tt_model.forward(ids[:, :-1], kv_cache=tt_kv, last_token_only=True)
        tt_dec = tt_model.forward(ids[:, -1:], kv_cache=tt_kv, last_token_only=True)
    assert _pcc(ref_dec, tt_dec) > 0.999


def test_non_multiple_of_32_prompt_length_parity(tt_device):
    _check_non_multiple_of_32_prompt_length_parity(tt_device)


def test_ttnn_component_and_end_to_end_parity(tt_device):
    _check_non_multiple_of_32_prompt_length_parity(tt_device)


def test_ranked_residual_deg_generation():
    from tt_bio.cellgemma.decoders import parse_genes

    gene_to_idx = {"MYC": 0, "TP53": 1, "CDK2": 2}
    up, down = parse_genes("+TP53 +UNKNOWN -MYC -CDK2", gene_to_idx)
    assert up == ["TP53"]
    assert down == ["MYC", "CDK2"]


def test_wormhole_smoke_if_available(tt_device):
    ttnn = pytest.importorskip("ttnn")
    arch = str(ttnn.get_arch_name()).lower()
    if "wormhole" not in arch:
        pytest.skip(f"Wormhole device not available (detected arch={arch})")

    from tt_bio.cellgemma.model import CellGemmaTTNN

    torch.manual_seed(42)
    cfg = _tiny_cfg()
    ref = CellGemmaReference(cfg).eval()
    tt_model = CellGemmaTTNN(cfg, ref.state_dict(), tt_device)
    ids = torch.randint(3, 250, (1, 16))
    with torch.no_grad():
        ref_logits = ref(ids)
        tt_logits = tt_model.forward(ids)
    assert torch.isfinite(tt_logits).all()
    assert _pcc(ref_logits, tt_logits) > 0.99
