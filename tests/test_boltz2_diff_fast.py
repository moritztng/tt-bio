"""CPU unit tests for Boltz-2 B=1 fast traced diffusion host kernels (bit-exactness vs PyTorch)."""
import numpy as np
import pytest
import torch

import tt_bio.boltz2 as B2


@pytest.mark.parametrize("all_ones", [True, False])
@pytest.mark.parametrize("N", [37, 256, 4070])
def test_numba_diff_step_bit_exact(all_ones, N):
    if not B2._NUMBA_DIFF_OK:
        pytest.skip("numba unavailable")
    g = torch.Generator().manual_seed(1234 + N + int(all_ones))
    noisy = torch.randn((1, N, 3), generator=g, dtype=torch.float32)
    r_upd = torch.randn((1, N, 3), generator=g, dtype=torch.float32)
    if all_ones:
        mask = torch.ones((1, N), dtype=torch.float32)
        weights = torch.ones((1, N), dtype=torch.float32)
    else:
        mask = (torch.rand((1, N), generator=g) > 0.15).float()
        mask[0, :8] = 1.0
        weights = mask.clone()
    w = (mask * weights).unsqueeze(-1)
    w_sum = w.sum(dim=-2, keepdim=True)

    c_skip, c_out, t_hat, euler_s, c_in = 0.7123, 0.4289, 1.3579, -0.1842, 0.6143
    R, tr = B2.compute_random_augmentation(1, device=noisy.device, dtype=noisy.dtype)
    eps = 0.25 * torch.randn((1, N, 3), generator=g, dtype=torch.float32)

    with B2.serial_host():
        # Reference PyTorch path (exact operations from AtomDiffusion.sample)
        ref_den = c_skip * noisy + c_out * r_upd
        ref_aligned = B2.weighted_rigid_align(
            noisy, ref_den, weights, mask, precomputed_w=(w, w_sum)
        )
        ref_d = (ref_aligned - ref_den) / t_hat
        ref_nxt = ref_aligned + euler_s * ref_d
        ref_ctr = ref_nxt - ref_nxt.mean(dim=-2, keepdim=True)
        ref_noisy_next = B2.rotate_points(ref_ctr, R) + tr + eps
        ref_r_noisy_next = c_in * ref_noisy_next

        # L5 Numba + PyTorch reduction path
        b_cskip = torch.empty_like(noisy)
        b_tc = torch.empty_like(noisy)
        b_den = torch.empty_like(noisy)
        b_pc = torch.empty_like(noisy)
        b_nxt = torch.empty_like(noisy)
        b_noisy_next = torch.empty_like(noisy)
        b_r_noisy_next = torch.empty_like(noisy)
        b_wtmp = None if all_ones else torch.empty_like(noisy)
        b_tsum = torch.empty((1, 1, 3), dtype=torch.float32)
        b_psum = torch.empty((1, 1, 3), dtype=torch.float32)
        b_msum = torch.empty((1, 1, 3), dtype=torch.float32)
        b_cov = torch.empty((1, 3, 3), dtype=torch.float32)
        pc_np = np.empty(3, dtype=np.float32)
        w_sum_f = float(w_sum.item())
        v_w = None if all_ones else w[0, :, 0].contiguous().numpy()

        if all_ones:
            torch.sum(noisy, dim=-2, keepdim=True, out=b_tsum)
        else:
            B2._diff_mul_w(noisy[0].numpy(), v_w, b_wtmp[0].numpy())
            torch.sum(b_wtmp, dim=-2, keepdim=True, out=b_tsum)
        B2._diff_prep_noisy(noisy[0].numpy(), b_tsum[0, 0].numpy(), w_sum_f, c_skip, b_cskip[0].numpy(), b_tc[0].numpy())
        B2._diff_denoised_add(b_cskip[0].numpy(), r_upd[0].numpy(), c_out, b_den[0].numpy())
        if all_ones:
            torch.sum(b_den, dim=-2, keepdim=True, out=b_psum)
            B2._diff_pred_center_ones(b_den[0].numpy(), b_psum[0, 0].numpy(), w_sum_f, b_pc[0].numpy(), pc_np)
        else:
            B2._diff_mul_w(b_den[0].numpy(), v_w, b_wtmp[0].numpy())
            torch.sum(b_wtmp, dim=-2, keepdim=True, out=b_psum)
            B2._diff_pred_center_weighted(b_den[0].numpy(), v_w, b_psum[0, 0].numpy(), w_sum_f, b_pc[0].numpy(), pc_np)
        torch.bmm(b_pc.transpose(1, 2), b_tc, out=b_cov)
        U, S, Vh = torch.linalg.svd(b_cov)
        det = torch.det(torch.bmm(U, Vh))
        U[:, :, -1] *= det.unsqueeze(-1)
        rot = torch.bmm(U, Vh)
        B2._diff_rot_euler(b_tc[0].numpy(), rot[0].numpy(), pc_np, b_den[0].numpy(), t_hat, euler_s, b_nxt[0].numpy())
        torch.sum(b_nxt, dim=-2, keepdim=True, out=b_msum)
        B2._diff_aug_precond(
            b_nxt[0].numpy(), b_msum[0, 0].numpy(), float(N),
            R[0].numpy(), tr[0, 0].numpy(), eps[0].numpy(),
            c_in, b_noisy_next[0].numpy(), b_r_noisy_next[0].numpy(),
        )

    assert torch.equal(b_den, ref_den), f"den max diff {(b_den - ref_den).abs().max()}"
    assert torch.equal(b_nxt, ref_nxt), f"nxt max diff {(b_nxt - ref_nxt).abs().max()}"
    assert torch.equal(b_noisy_next, ref_noisy_next), f"noisy_next max diff {(b_noisy_next - ref_noisy_next).abs().max()}"
    assert torch.equal(b_r_noisy_next, ref_r_noisy_next), f"r_noisy_next max diff {(b_r_noisy_next - ref_r_noisy_next).abs().max()}"
