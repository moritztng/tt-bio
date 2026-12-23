"""Parity + microbench for sparse_atom_sdpa_v4 (interleaved 128B gather + packed [16, 128] softmax)."""

import time
import torch
import ttnn

from tt_bio import sparse_atom_sdpa_v4 as S4
from tt_bio.tenstorrent import get_device


def _bench(dev, fn, warm=3, reps=25):
    for _ in range(warm):
        o = fn()
        ttnn.deallocate(o)
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(reps):
        o = fn()
        ttnn.deallocate(o)
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t0) * 1e6 / reps


def test_sparse_atom_sdpa_v4():
    dev = get_device()
    print(f"arch={dev.arch()} grid={dev.compute_with_storage_grid_size()}")
    H, L, n_key, D, K = 4, 6051, 6080, 32, 128
    scale = D ** -0.5
    torch.manual_seed(0)

    q_t = torch.randn(1, H, n_key, D, dtype=torch.bfloat16)
    k_t = torch.randn(1, H, n_key, D, dtype=torch.bfloat16)
    v_t = torch.randn(1, H, n_key, D, dtype=torch.bfloat16)
    b_t = torch.randn(1, H, n_key, K, dtype=torch.bfloat16) * 0.5
    idx_list = [torch.randperm(L)[:K].sort().values for _ in range(L)]
    idx_t = torch.stack(idx_list, dim=0).to(torch.int32).reshape(1, 1, L, K)

    q_f, k_f, v_f, b_f = q_t.float(), k_t.float(), v_t.float(), b_t.float()
    idx_l = idx_t.long()[0, 0]
    ref = torch.zeros(1, H, L, D, dtype=torch.float32)
    for r0 in range(0, L, 256):
        r1 = min(r0 + 256, L)
        ii = idx_l[r0:r1]
        for h in range(H):
            kh = k_f[0, h][ii]
            vh = v_f[0, h][ii]
            qh = q_f[0, h, r0:r1].unsqueeze(1)
            sc = (qh @ kh.transpose(-1, -2)).squeeze(1) * scale + b_f[0, h, r0:r1]
            at = torch.softmax(sc, dim=-1)
            ref[0, h, r0:r1] = (at.unsqueeze(1) @ vh).squeeze(1)

    q_dev = ttnn.from_torch(q_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    k_dev = ttnn.from_torch(k_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    v_dev = ttnn.from_torch(v_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    b_dev = ttnn.from_torch(b_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    idx_rm = ttnn.from_torch(idx_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)

    assert S4.eligible(q_dev, k_dev, v_dev, b_dev, idx_rm, L)
    print(f"L1 bytes={S4._l1_bytes(n_key // 32, K, 4, 16)}")

    configs = [
        ("v4_hifi4", ttnn.MathFidelity.HiFi4, False, 0, 0),
        ("v4_diag4_init", ttnn.MathFidelity.HiFi4, False, 4, 0),
        ("v4_l1_diag4", ttnn.MathFidelity.HiFi4, False, 4, 1),
        ("v4_l1_hifi4", ttnn.MathFidelity.HiFi4, False, 0, 1),
        ("v4_l1_hifi4_ea", ttnn.MathFidelity.HiFi4, True, 0, 1),
        ("v4_l2_diag4", ttnn.MathFidelity.HiFi4, False, 4, 2),
        ("v4_l2_hifi4", ttnn.MathFidelity.HiFi4, False, 0, 2),
        ("v4_l2_hifi4_ea", ttnn.MathFidelity.HiFi4, True, 0, 2),
        ("v4_l2_lofi_ea", ttnn.MathFidelity.LoFi, True, 0, 2),
        ("v4_l4_diag4", ttnn.MathFidelity.HiFi4, False, 4, 4),
        ("v4_l4_hifi4", ttnn.MathFidelity.HiFi4, False, 0, 4),
        ("v4_l4_hifi4_ea", ttnn.MathFidelity.HiFi4, True, 0, 4),
        ("v4_l4_lofi_ea", ttnn.MathFidelity.LoFi, True, 0, 4),
    ]
    for name, fid, ea, dg, nl in configs:
        extra = ""
        if dg == 0:
            o = S4.sdpa_tile(
                q_dev, k_dev, v_dev, b_dev, idx_rm, L, scale,
                fidelity=fid, exp_approx=ea, diag=0, n_leaders=nl,
            )
            g = ttnn.to_torch(o)[:, :, :L, :].float()
            ttnn.deallocate(o)
            diff = (g - ref).abs()
            rel = float(diff.norm() / ref.norm())
            pcc = float(torch.corrcoef(torch.stack([g.flatten(), ref.flatten()]))[0, 1])
            n_nan = int(torch.isnan(g).sum())
            extra = f" pcc={pcc:.6f} rel={rel:.5f} max={float(diff.max()):.4f} nan={n_nan}"
        us = _bench(
            dev,
            lambda fid=fid, ea=ea, dg=dg, nl=nl: S4.sdpa_tile(
                q_dev, k_dev, v_dev, b_dev, idx_rm, L, scale,
                fidelity=fid, exp_approx=ea, diag=dg, n_leaders=nl,
            ),
        )
        print(f"[{name:18s}] kern={us:.1f}us x9={us*9/1000:.2f}ms/step{extra}")


if __name__ == "__main__":
    test_sparse_atom_sdpa_v4()
