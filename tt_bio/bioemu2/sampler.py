"""EDM reverse-diffusion sampler with host fp32 Kabsch rigid alignment for BioEmu-2."""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor


def edm_sample_schedule(
    num_steps: int,
    sigma_min: float = 0.0004,
    sigma_max: float = 160.0,
    sigma_data: float = 16.0,
    rho: int = 7,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Karras et al. EDM sigma schedule in angstroms, padded with terminal 0.0."""
    if num_steps < 2:
        raise ValueError(f"num_steps must be at least 2, got {num_steps}.")
    inv_rho = 1.0 / rho
    steps = torch.arange(num_steps, device=device, dtype=torch.float32)
    sigmas = (
        sigma_max**inv_rho + steps / (num_steps - 1) * (sigma_min**inv_rho - sigma_max**inv_rho)
    ) ** rho
    sigmas = sigmas * sigma_data
    return F.pad(sigmas, (0, 1), value=0.0)


def _random_quaternions(n: int, generator: torch.Generator | None = None) -> Tensor:
    q = torch.randn((n, 4), dtype=torch.float32, generator=generator)
    norm = torch.sqrt((q * q).sum(dim=1))
    signs_differ = (norm < 0) != (q[:, 0] < 0)
    denom = torch.where(signs_differ, -norm, norm)
    return q / denom[:, None]


def _quaternion_to_matrix(q: Tensor) -> Tensor:
    r, i, j, k = torch.unbind(q, dim=-1)
    two_s = 2.0 / (q * q).sum(dim=-1)
    m = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        dim=-1,
    )
    return m.reshape(*q.shape[:-1], 3, 3)


def compute_random_augmentation(
    multiplicity: int,
    s_trans: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    rot = _quaternion_to_matrix(_random_quaternions(multiplicity, generator=generator))
    trans = torch.randn((multiplicity, 1, 3), dtype=torch.float32, generator=generator) * s_trans
    return rot, trans


def augment_coordinates(coords: Tensor, rotation: Tensor, translation: Tensor, atom_mask: Tensor) -> Tensor:
    mask = atom_mask.float()[..., None]
    centered = coords - (coords * mask).sum(dim=-2, keepdim=True) / mask.sum(dim=-2, keepdim=True).clamp(min=1.0)
    return torch.einsum("...md,...ds->...ms", centered, rotation) + translation


def weighted_rigid_align(source_coords: Tensor, dest_coords: Tensor, atom_mask: Tensor) -> Tensor:
    """Host fp32 Kabsch rigid alignment (enforces det(R) = +1)."""
    src = source_coords.float()
    dst = dest_coords.float()
    w = atom_mask.float().unsqueeze(-1)
    wsum = w.sum(dim=1, keepdim=True).clamp(min=1e-8)
    src_c = (src * w).sum(dim=1, keepdim=True) / wsum
    dst_c = (dst * w).sum(dim=1, keepdim=True) / wsum
    src_0 = src - src_c
    dst_0 = dst - dst_c
    cov = torch.einsum("bni,bnj->bij", w * dst_0, src_0)
    try:
        U, _, Vh = torch.linalg.svd(cov)
    except RuntimeError:
        return (src_0 + dst_c).detach()
    V = Vh.mH
    rot = (U[..., :, None, :] * V[..., None, :, :]).sum(dim=-1)
    sign_corr = torch.sign(torch.det(rot)) - 1.0
    rot = rot + sign_corr[:, None, None] * (U[:, :, -1:] * V[:, :, -1:].transpose(-1, -2))
    aligned = (src_0[..., :, None, :] * rot[..., None, :, :]).sum(dim=-1) + dst_c
    return aligned.detach()


def sample_edm(
    denoise_fn: Callable[[Tensor, Tensor], Tensor],
    atom_mask: Tensor,
    *,
    num_steps: int = 200,
    multiplicity: int = 1,
    step_scale: float = 1.0,
    noise_scale: float = 1.0,
    rho: int = 7,
    gamma_0: float = 0.8,
    gamma_min: float = 1.0,
    sigma_min: float = 0.0004,
    sigma_max: float = 160.0,
    sigma_data: float = 16.0,
    alignment_reverse_diff: bool = True,
    seed: int | None = None,
    progress_fn: Callable[[str, int, int], None] | None = None,
) -> Tensor:
    """Run Karras EDM reverse diffusion calling ``denoise_fn(noisy_coords, sigmas) -> denoised_coords``.

    Uses an explicit CPU ``torch.Generator`` when ``seed`` is provided so CPU reference and
    Tenstorrent device runs share identical RNG draws for parity verification.
    """
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(int(seed))
    else:
        gen.seed()

    am = atom_mask.bool().cpu()
    if am.ndim == 1:
        am = am.unsqueeze(0)
    am_rep = am.repeat_interleave(multiplicity, dim=0)
    N = am_rep.shape[1]
    M = am_rep.shape[0]

    sigmas = edm_sample_schedule(num_steps, sigma_min=sigma_min, sigma_max=sigma_max, sigma_data=sigma_data, rho=rho)
    gammas = torch.where(sigmas > gamma_min, gamma_0, 0.0)

    coords = sigmas[0].item() * torch.randn((M, N, 3), dtype=torch.float32, generator=gen)

    for i in range(num_steps):
        sigma_tm = float(sigmas[i].item())
        sigma_t = float(sigmas[i + 1].item())
        gamma = float(gammas[i + 1].item())

        rot, tr = compute_random_augmentation(M, s_trans=1.0, generator=gen)
        coords = augment_coordinates(coords, rot, tr, am_rep)

        t_hat = sigma_tm * (1.0 + gamma)
        noise_std = noise_scale * math.sqrt(max(t_hat * t_hat - sigma_tm * sigma_tm, 0.0))
        eps = noise_std * torch.randn((M, N, 3), dtype=torch.float32, generator=gen)
        coords_noisy = coords + eps

        sigmas_step = torch.full((M,), t_hat, dtype=torch.float32)
        coords_denoised = denoise_fn(coords_noisy, sigmas_step).float().cpu()

        if alignment_reverse_diff:
            coords_noisy = weighted_rigid_align(coords_noisy, coords_denoised, am_rep)

        d = (coords_noisy - coords_denoised) / t_hat
        coords = coords_noisy + step_scale * (sigma_t - t_hat) * d
        if progress_fn is not None:
            progress_fn("diffusion", i + 1, num_steps)

    # Center final coordinates on valid atoms
    mask = am_rep.float().unsqueeze(-1)
    coords = coords - (coords * mask).sum(dim=1, keepdim=True) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    return coords
