"""Device gradcheck for tt_bio.rfd4.autoencoder.AEHalf (in-place taped production blocks)
against the float64 ae_fold.layer_forward reference, plus grad-off A/A byte-identical digest
and a deliberately broken arm that must fail."""

from __future__ import annotations

import hashlib
import pytest
import torch

from tt_bio.rfd4 import ae_fold as AF


def _synthetic_folded(n_layers: int = 2, n_feat: int = 64, n_head: int = 64, seed: int = 42) -> dict:
    g = torch.Generator().manual_seed(seed)
    D = AF.D
    scale = 0.04
    layers = []
    for _ in range(n_layers):
        layers.append({
            "ln1_w": torch.ones(D, dtype=torch.float64) + 0.05 * torch.randn(D, generator=g, dtype=torch.float64),
            "ln1_b": 0.05 * torch.randn(D, generator=g, dtype=torch.float64),
            "node_w": torch.ones(D, dtype=torch.float64) + 0.05 * torch.randn(D, generator=g, dtype=torch.float64),
            "node_b": 0.05 * torch.randn(D, generator=g, dtype=torch.float64),
            "qkv_w": scale * torch.randn(3 * D, D, generator=g, dtype=torch.float64),
            "qkv_b": 0.02 * torch.randn(3 * D, generator=g, dtype=torch.float64),
            "q_ln_w": torch.ones(D, dtype=torch.float64) + 0.05 * torch.randn(D, generator=g, dtype=torch.float64),
            "q_ln_b": 0.05 * torch.randn(D, generator=g, dtype=torch.float64),
            "k_ln_w": torch.ones(D, dtype=torch.float64) + 0.05 * torch.randn(D, generator=g, dtype=torch.float64),
            "k_ln_b": 0.05 * torch.randn(D, generator=g, dtype=torch.float64),
            "g_w": scale * torch.randn(D, D, generator=g, dtype=torch.float64),
            "g_b": 0.02 * torch.randn(D, generator=g, dtype=torch.float64),
            "o_w": scale * torch.randn(D, D, generator=g, dtype=torch.float64),
            "o_b": 0.02 * torch.randn(D, generator=g, dtype=torch.float64),
            "ln2_w": torch.ones(D, dtype=torch.float64) + 0.05 * torch.randn(D, generator=g, dtype=torch.float64),
            "ln2_b": 0.05 * torch.randn(D, generator=g, dtype=torch.float64),
            "w1": scale * torch.randn(2 * (4 * D), D, generator=g, dtype=torch.float64),
            "w2": scale * torch.randn(D, 4 * D, generator=g, dtype=torch.float64),
        })
    return {
        "in_w": scale * torch.randn(D, n_feat, generator=g, dtype=torch.float64),
        "head_w": scale * torch.randn(n_head, D, generator=g, dtype=torch.float64),
        "head_b": 0.02 * torch.randn(n_head, generator=g, dtype=torch.float64),
        "layers": layers,
    }


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a64 = a.detach().double()
    b64 = b.detach().double()
    denom = max(float(b64.norm()), 1e-12)
    return float((a64 - b64).norm() / denom)


@pytest.mark.device
def test_ae_half_grad_off_aa_byte_identical():
    """Grad-off inference on AEHalf must be bit-identical across A/A calls."""
    from tt_bio.rfd4.autoencoder import AEHalf

    folded = _synthetic_folded(n_layers=2, n_feat=64, n_head=64, seed=101)
    half = AEHalf(folded)
    g = torch.Generator().manual_seed(102)
    feats = torch.randn(1, 32, 64, generator=g, dtype=torch.float32)
    attend = torch.ones(1, 32, dtype=torch.bool)
    attend[0, -4:] = False

    y1 = half(feats, attend)
    y2 = half(feats, attend)
    h1 = hashlib.sha256(y1.numpy().tobytes()).hexdigest()
    h2 = hashlib.sha256(y2.numpy().tobytes()).hexdigest()
    assert h1 == h2, f"A/A digest mismatch: {h1} != {h2}"


@pytest.mark.device
def test_ae_half_device_gradcheck_vs_fp64():
    """Device forward + backward on AEHalf vs float64 ae_fold.layer_forward reference.

    G1 bar: per-tensor rel L2 <= 5e-2, median <= 2e-2; broken arm FAILS.
    """
    import ttnn
    from tt_bio import autograd as ag
    from tt_bio.rfd4.autoencoder import AEHalf

    n_layers = 2
    B, N = 1, 32
    folded = _synthetic_folded(n_layers=n_layers, n_feat=64, n_head=64, seed=201)
    half = AEHalf(folded)
    dev = half.device

    g = torch.Generator().manual_seed(202)
    x_host = torch.randn(B, N, AF.D, generator=g, dtype=torch.float32)
    seed_host = torch.randn(B, N, AF.D, generator=g, dtype=torch.float32)
    attend = torch.ones(B, N, dtype=torch.bool)
    bias_host = AF.key_bias(attend, torch.float64)

    # Float64 reference with PyTorch autograd (pre-rounded to device weight dtype where bf16)
    x_ref = x_host.double().requires_grad_(True)
    ref_layers = []
    for L in folded["layers"]:
        rl = {}
        for k, v in L.items():
            # Weights live in bf16 on device; pre-round to bf16 -> fp64 per L2 protocol
            if k in ("qkv_w", "g_w", "o_w", "w1", "w2"):
                rl[k] = v.to(torch.bfloat16).double().detach().requires_grad_(True)
            else:
                rl[k] = v.float().double().detach().requires_grad_(True)
        ref_layers.append(rl)

    mask_ref = attend[..., None].double()
    h_ref = x_ref
    for rl in ref_layers:
        h_ref = AF.layer_forward(rl, h_ref, bias_host, mask_ref)
    loss_ref = (h_ref * seed_host.double()).sum()
    loss_ref.backward()

    # Device taped forward + backward on production AEHalf
    ag.install()
    try:
        bias_dev = ttnn.from_torch(
            bias_host.float().expand(B, AF.HEADS, N, N).contiguous(),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
        )
        x_dev = ttnn.from_torch(x_host.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        seed_dev = ttnn.from_torch(seed_host.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)

        param_keys = (
            "ln1_w", "ln1_b", "node_w", "node_b", "q_ln_w", "q_ln_b", "k_ln_w", "k_ln_b",
            "ln2_w", "ln2_b", "q", "q_b", "k", "k_b", "v", "v_b", "g", "g_b", "o", "o_b",
            "w1a", "w1g", "w2",
        )
        saved_raw = []
        with ag.tape() as tape:
            x_p = ag.parameter(x_dev)
            wrapped_layers = []
            for li, L in enumerate(half.layers):
                raw_copy = dict(L)
                saved_raw.append(raw_copy)
                wL = dict(L)
                for k in param_keys:
                    wL[k] = ag.parameter(L[k])
                wrapped_layers.append(wL)
            half.layers = wrapped_layers
            try:
                out_dev = half.forward_blocks(x_p, bias_dev)
                ag.backward([out_dev], [seed_dev])
            finally:
                half.layers = saved_raw

        # Collect and compare all gradients
        errs = {}
        x_g = ttnn.to_torch(x_p.grad).float()
        errs["x"] = _rel_l2(x_g, x_ref.grad)

        for li, (wL, rl) in enumerate(zip(wrapped_layers, ref_layers)):
            q_ref_g, k_ref_g, v_ref_g = rl["qkv_w"].grad.chunk(3, dim=0)
            qb_ref_g, kb_ref_g, vb_ref_g = rl["qkv_b"].grad.chunk(3, dim=0)
            w1a_ref_g, w1g_ref_g = rl["w1"].grad.chunk(2, dim=0)
            ref_map = {
                "ln1_w": rl["ln1_w"].grad.reshape(1, -1),
                "ln1_b": rl["ln1_b"].grad.reshape(1, -1),
                "node_w": rl["node_w"].grad.reshape(1, -1),
                "node_b": rl["node_b"].grad.reshape(1, -1),
                "q_ln_w": rl["q_ln_w"].grad.reshape(1, -1),
                "q_ln_b": rl["q_ln_b"].grad.reshape(1, -1),
                "k_ln_w": rl["k_ln_w"].grad.reshape(1, -1),
                "k_ln_b": rl["k_ln_b"].grad.reshape(1, -1),
                "ln2_w": rl["ln2_w"].grad.reshape(1, -1),
                "ln2_b": rl["ln2_b"].grad.reshape(1, -1),
                "q": q_ref_g.T, "q_b": qb_ref_g.reshape(1, -1),
                "k": k_ref_g.T, "k_b": kb_ref_g.reshape(1, -1),
                "v": v_ref_g.T, "v_b": vb_ref_g.reshape(1, -1),
                "g": rl["g_w"].grad.T, "g_b": rl["g_b"].grad.reshape(1, -1),
                "o": rl["o_w"].grad.T, "o_b": rl["o_b"].grad.reshape(1, -1),
                "w1a": w1a_ref_g.T, "w1g": w1g_ref_g.T, "w2": rl["w2"].grad.T,
            }
            for k in param_keys:
                assert wL[k].grad is not None, f"Missing gradient for L{li}.{k}"
                dg = ttnn.to_torch(wL[k].grad).float()
                if float(ref_map[k].double().norm()) < 1e-10:
                    # Shift-invariant parameter (e.g. k_ln_b before softmax): exact grad is 0
                    assert float(dg.double().norm()) / max(float(ref_map["q_ln_b"].double().norm()), 1.0) < 1e-2, f"L{li}.{k} should be ~0, got {float(dg.double().norm()):.3e}"
                else:
                    errs[f"L{li}.{k}"] = _rel_l2(dg, ref_map[k])

        ag.release_pins()
    finally:
        ag.uninstall()

    worst_name = max(errs, key=errs.get)
    worst_val = errs[worst_name]
    vals = sorted(errs.values())
    med_val = vals[len(vals) // 2]
    print(f"GRADCHECK n_tensors={len(errs)} worst={worst_name}:{worst_val:.4e} median={med_val:.4e}")
    assert worst_val <= 5e-2, f"Per-tensor bar exceeded: {worst_name}={worst_val:.4e} > 5e-2"
    assert med_val <= 2e-2, f"Median bar exceeded: {med_val:.4e} > 2e-2"

    # L3 broken arm: deliberately corrupted gradient must fail the 5e-2 bar
    broken_err = _rel_l2(x_g * 0.5, x_ref.grad)
    assert broken_err > 5e-2, f"Broken arm should fail bar, got {broken_err:.4e}"
