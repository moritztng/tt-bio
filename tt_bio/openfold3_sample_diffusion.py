"""OpenFold3 ``SampleDiffusion`` (AF3 Algorithm 18) device sampler -- the EDM sampler
loop around the gated ``OF3DiffusionModule``.

This is the P9 leg-2 sub-leg: a host-orchestrated rollout that, per step ``tau``,
runs the gated ``OF3DiffusionConditioning`` (with the step's t-dependent Fourier noise
embedding) + the gated ``OF3DiffusionModule`` to denoise the atom positions, then
applies the EDM update. The random per-step artefacts (``centre_random_augmentation``
rotation/translation, the additive noise) are replayed from a reference golden
(``scripts/of3_sample_diffusion_golden.py`` -> ``sample_diffusion_rollout_real``) so the
gate isolates the device conditioning+DiffusionModule precision from the random host
math -- the same isolation discipline as the other OF3 golden legs. The Fourier noise
embedding ``n = fourier_emb(0.25 * log(t / sigma_data))`` is computed on host
(``fourier_emb.w``/``b`` are in the checkpoint; the host computation is bit-exact vs the
reference, verified) and fed to the conditioning.

Topology (reference ``openfold3.core.model.structure.diffusion_module.SampleDiffusion``):

    xl = noise_schedule[0] * randn
    for tau, c_tau in noise_schedule[1:]:
        xl_aug = centre_random_augmentation(xl, atom_mask)          # replayed (rots, trans)
        t = noise_schedule[tau] * (gamma_0 + 1)                     # gamma_0 if c_tau > gamma_min
        noise = noise_scale * sqrt(t^2 - noise_schedule[tau]^2) * randn_like(xl)   # replayed
        xl_noisy = xl_aug + noise
        si, zij = DiffusionConditioning(si_input, si_trunk, zij_trunk, t)          # device, per step
        xl_denoised = DiffusionModule(xl_noisy, t, si, zij, ...)                   # device, per step
        delta = (xl_noisy - xl_denoised) / t
        xl = xl_noisy + step_scale * (c_tau - t) * delta

This is a reduced-step rollout gate (4 steps, 1 sample) -- it proves the EDM loop +
per-step conditioning compose on device. It is NOT the full ``fold()`` Kabsch merge
gate (the full production rollout is 200 steps x 5 samples = 1000 DiffusionModule
forwards; ``fold()`` additionally runs the trunk + confidence heads -- see
``tt_bio/openfold3_fold.py`` and ``docs/openfold3-port.md``).
"""
from __future__ import annotations

import math
import os

import torch
import ttnn

from .envflags import env_flag
from . import tenstorrent as _T

COMPACT_MEAN = False
EDM_FUSED = False
EDM_BULK = False
NZ_BF16 = False
STAGE_MODE = "h2d"
SINGLE_MANY = False     # a one-sample rollout takes the cross-fold step at B=1 (`_rollout_single_many`)
from .tenstorrent import _dtype, dram_peak, pad_dim, trace_region_size
from .openfold3_diffusion import OF3DiffusionConditioning
from .openfold3_diffusion_module import OF3DiffusionModule
from .openfold3_weights import _sub
from .eltwise_fusion import _taping
from .edm_device import edm_step_scalars, matmul_f32 as _matmul_f32  # noqa: F401 (tests import them here)
from .runtime import serial_host
from .sample_chunks import denoise_in_chunks, resolve_sample_chunk_width

# Replay the rollout's per-step device work from a ttnn trace when the device reserved a region
# (`_traceable`). OF3_DIFFUSION_TRACE=0 runs every step eagerly.
TRACE = env_flag("OF3_DIFFUSION_TRACE", True)


def _free_cached(obj):
    """Free a cache entry: tensors, and the tuples/lists of tensors the hoists store.

    A TAPED tensor is a leaf here, not a container. `tt_bio.autograd.Tensor` answers
    `__getitem__` with a slice of ITSELF, so `for v in obj` on one never ends: it recursed 982
    frames and raised `RecursionError` the first time the shipped sampler ran under the tape
    shim, which is what `tt_bio.train` does on every step. The type is matched by module name
    because nothing under `tt_bio/` imports `autograd`, and that is exactly what keeps an
    inference fold from reaching the tape at all.
    """
    if isinstance(obj, ttnn.Tensor) or type(obj).__module__ == "tt_bio.autograd":
        ttnn.deallocate(obj)
    else:
        for v in obj:
            _free_cached(v)


def _copy_tree(src, dst):
    """Copy matching tensor leaves of ``src`` into ``dst`` in place (for persistent trace refresh)."""
    if isinstance(dst, ttnn.Tensor):
        if not isinstance(src, ttnn.Tensor):
            return False
        if (tuple(src.shape) != tuple(dst.shape)
                or src.dtype != dst.dtype
                or src.layout != dst.layout):
            return False
        ttnn.copy(src, dst)
        return True
    if dst is None or type(dst) in (int, float, bool, str):
        return src == dst
    if isinstance(dst, (tuple, list)):
        if not isinstance(src, (tuple, list)) or len(src) != len(dst):
            return False
        return all(_copy_tree(a, b) for a, b in zip(src, dst))
    return False


def _superset_w(kidx_host, nb: int, nq: int = 32, nk: int = 128):
    """Compute the atom-transformer superset width ``W`` from host ``key_block_idxs``, or None."""
    if not isinstance(kidx_host, (list, tuple)) or not kidx_host:
        return None
    leads = []
    arange_nb = torch.arange(nb) * nq
    arange_nk = torch.arange(nk)
    for src_k in kidx_host:
        if not isinstance(src_k, torch.Tensor):
            return None
        idx = src_k.reshape(nb, nk).long()
        ws = idx[:, 0]
        off_k = ws - arange_nb
        if not torch.equal(idx, ws[:, None] + arange_nk) or int(off_k.max()) > 0:
            return None
        leads.append(-(int(off_k.min()) // nq) * nq)
    return max(leads) + nk


def _free_many_entry(dev, entry, release_dev: bool = True):
    if release_dev and entry.get("tid") is not None:
        try:
            ttnn.release_trace(dev, entry["tid"])
        except Exception:
            pass
    if release_dev:
        inv = entry.get("inv_cache")
        if inv:
            _free_cached(inv.values())
        for t in entry.get("bufs", {}).values():
            if isinstance(t, ttnn.Tensor):
                ttnn.deallocate(t)
            elif isinstance(t, (list, tuple)):
                for x in t:
                    if isinstance(x, ttnn.Tensor):
                        ttnn.deallocate(x)


def fourier_noise_emb(t: float, sigma_data: float, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Host replication of OF3 ``FourierEmbedding``: ``n = 0.25*log(t/sigma_data)`` ->
    ``cos(2*pi*(n*w + b))`` -> [c_fourier_emb=256]. Bit-exact vs the reference
    (``fourier_emb.w``/``b`` come from the checkpoint)."""
    n = 0.25 * math.log(t / sigma_data)
    return torch.cos(2.0 * math.pi * (n * w + b)).float()           # [256]


def edm_device_step_reference(x, m, rot, trans, noise, scalars, denoise):
    """Pure-torch mirror of one ``edm_device`` step, op for op in the device order.

    ``x`` [NP, 3] (pad rows zero), ``m`` [NP] 0/1 mask, ``rot`` [3, 3], ``trans`` [3],
    ``noise`` [NP, 3], ``scalars`` from `edm_step_scalars`, ``denoise(rl) -> rl_update``
    [NP, 3]. Returns the next ``x``. The host path (`OF3SampleDiffusion._augment` + the EDM
    step) is the same function up to the order of float operations: it divides where this
    multiplies by a reciprocal and takes the mean as sum / count.
    """
    inv_s, c_skip, c_out, inv_t, h = scalars
    mc = m[:, None]
    mrow = (m / m.sum().clamp_min(1.0))[None, :]
    mean = mrow @ x                                   # [1, 3]
    xn = ((x - mean) @ rot.t() + trans) * mc + noise
    xnm = xn * mc
    ru = denoise(xnm * inv_s)
    xd = (xnm * c_skip + ru * c_out) * mc
    return xn + ((xn - xd) * inv_t) * h


class OF3SampleDiffusion:
    """Device EDM sampler loop around ``OF3DiffusionConditioning`` + ``OF3DiffusionModule``.

    Constructed once with the ``diffusion_module`` sub-dict + compute config + the host
    Fourier embedding buffers. ``__call__`` runs the full rollout, replaying the per-step
    ``(rots, trans, noise, t, c_tau)`` from the golden (host) and the fixed trunk /
    ref-atom / mask aux on device. Returns the final ``xl`` [1, n_atom, 3] on device.

    The fixed device inputs (si_trunk, si_input, zij_trunk, relpos, token_mask, cl0,
    plm0, atom masks, gather aux, atom_to_token_mean) are passed once; only the
    per-step ``(xl, t)`` evolve. The conditioned ``(si, zij)`` are recomputed each step
    (the Fourier noise embedding depends on ``t``).
    """

    def __init__(self, state_dict, compute_kernel_config, fourier_w: torch.Tensor,
                 fourier_b: torch.Tensor, sigma_data: float):
        # state_dict is already the diffusion_module sub-dict.
        self._act_dtype = _dtype(ttnn.bfloat16)
        self.dc = OF3DiffusionConditioning(_sub(state_dict, "diffusion_conditioning"),
                                           compute_kernel_config)
        self.dm = OF3DiffusionModule(state_dict, compute_kernel_config)
        self.fourier_w = fourier_w
        self.fourier_b = fourier_b
        self.sigma_data = sigma_data
        self.ckc = compute_kernel_config
        self.device = self.dc.device

    def to_act_dtype(self, x):
        """The fp32-diffusion boundary, as a method so both callers cross it the same way.

        `OF3_DIFFUSION_FP32_DEVICE` (default on) builds this module's weights in fp32 while
        the trunk stays bf16, so every trunk-side tensor is upcast once before any diffusion
        op sees it. The rollout does it inline; a TRAINING forward that drives `dc`/`dm`
        directly has to do exactly the same thing, and a second copy of the rule is how the
        two drift into handing fp32 weights bf16 activations. Same op, same order, so the
        shipped rollout is unchanged.
        """
        return ttnn.typecast(x, self._act_dtype) if x.dtype == ttnn.bfloat16 else x

    def _to_dev(self, x, dtype=None, layout=ttnn.TILE_LAYOUT):
        if dtype is None:
            dtype = self._act_dtype
        return ttnn.from_torch(x, layout=layout, device=self.device, dtype=dtype)

    @serial_host()  # the per-step host math (augmentation, EDM step) is atom-sized
    def __call__(self, xl_init_dev, si_trunk_dev, si_input_dev, zij_trunk_dev, relpos_dev,
                 token_mask_dev, pair_mask_dev, tok_mask_dev, cl0_dev, plm0_dev,
                 atom_mask_col_dev, atom_mask_col_na_dev, atom_to_token_idx_tt,
                 npe_flat_idx_tt, npe_zij_mask, enc_key_block_idxs_tt, enc_valid_mask,
                 enc_mask_bias, enc_pair_mask, atom_to_token_mean_tt,
                 token_mask_pad_tt, tok_mask_col_pad_tt,
                 n_atom, NP, nb, n_token, n_tok_pad,
                 noise_schedule, rots_list, trans_list, noise_list, t_list, c_tau_list,
                 step_scale, progress_fn=None, max_parallel_samples=None, many_host=None):
        """Run the rollout. Per-step host artefacts (rots/trans/noise/t/c_tau) are
        python lists of host tensors/floats from the golden. Returns final xl [1, n_atom, 3] device.

        ``xl_init_dev`` may instead be a list, one start per sample, with ``rots_list``,
        ``trans_list`` and ``noise_list`` lists of per-sample lists; the return is then a list
        in the same order. The samples step together: a step's conditioning depends on ``t``
        alone, so it is built once for all of them, and the samples go through the diffusion
        module ``max_parallel_samples`` at a time, one token-DiT call per chunk
        (``denoise_in_chunks``, which narrows the chunk if DRAM refuses it). Each sample keeps
        its own draws, so the arithmetic of a sample does not depend on the chunk width.

        ``many_host`` holds the host copies `rollout_many` needs (`_rollout_single_many`)."""
        many = isinstance(xl_init_dev, (list, tuple))
        if not many:
            xl_init_dev, rots_list, trans_list, noise_list = (
                [xl_init_dev], [rots_list], [trans_list], [noise_list])
        S = len(xl_init_dev)
        pair_inputs = (zij_trunk_dev, relpos_dev)
        if self._act_dtype != ttnn.bfloat16:
            _c = self.to_act_dtype
            si_trunk_dev, si_input_dev = _c(si_trunk_dev), _c(si_input_dev)
            zij_trunk_dev, relpos_dev = _c(zij_trunk_dev), _c(relpos_dev)
            cl0_dev, plm0_dev = _c(cl0_dev), _c(plm0_dev)
            atom_mask_col_dev = _c(atom_mask_col_dev)
            atom_mask_col_na_dev = _c(atom_mask_col_na_dev)
            enc_mask_bias, enc_pair_mask = _c(enc_mask_bias), _c(enc_pair_mask)
            token_mask_pad_tt = _c(token_mask_pad_tt)
            tok_mask_col_pad_tt = _c(tok_mask_col_pad_tt)
            atom_to_token_mean_tt = _c(atom_to_token_mean_tt)
            npe_zij_mask = _c(npe_zij_mask)

        atom_mask_host = ttnn.to_torch(atom_mask_col_na_dev).float().reshape(n_atom)  # [n_atom]
        xl_host = torch.stack([ttnn.to_torch(x).float().reshape(n_atom, 3)
                               for x in xl_init_dev])                            # [S, n_atom, 3]

        # Loop invariants. Only the single conditioning branch and the atom-level legs see
        # the noise level; the pair branch, its fp32 cast, and every value downstream that
        # is a pure function of (zij, cl0, plm0, si_trunk) are the same on all 200 steps.
        # inv_cache holds the deep ones (the DiT per-block pair bias); it owns them, so no
        # consumer deallocates a cached tensor. Freed together after the loop.
        zij_dev = self.dc.pair(zij_trunk_dev, relpos_dev, pair_mask_dev)
        # The pair branch is their only reader, so its fp32 casts go now rather than riding the
        # whole rollout beside the conditioned pair: 2.7 GB at 1536 tokens, where this chip
        # refused the next pair op. The caller's bf16 originals are the caller's.
        for t, orig in zip((zij_trunk_dev, relpos_dev), pair_inputs):
            if t is not orig:
                ttnn.deallocate(t)
        n_pair = int(zij_dev.shape[1])
        if n_pair != n_token:
            # The pair came in at the token bucket (already n_tok_pad wide): zero its pad, which
            # is what padding the n_token result would have left there.
            zij_dev = ttnn.multiply_(zij_dev, pair_mask_dev if self._act_dtype == ttnn.bfloat16
                                     else self.to_act_dtype(pair_mask_dev))
        zij_pad = pad_dim(zij_dev, self._act_dtype, n_pair, n_tok_pad, dims=2)
        if zij_pad is not zij_dev:
            ttnn.deallocate(zij_dev)
        inv_cache: dict = {}
        dram_peak("of3 sampler: conditioning pair built")
        width = resolve_sample_chunk_width(S, max_parallel_samples)

        dm_args = (si_trunk_dev, None, zij_pad, cl0_dev, plm0_dev, None, None,
                   atom_mask_col_dev, atom_mask_col_na_dev, atom_to_token_idx_tt,
                   npe_flat_idx_tt, npe_zij_mask, enc_key_block_idxs_tt, enc_valid_mask,
                   enc_mask_bias, enc_pair_mask, atom_to_token_mean_tt,
                   token_mask_pad_tt, tok_mask_col_pad_tt,
                   n_atom, NP, nb, n_token, n_tok_pad)
        if self._single_many(S, many_host) and self._traceable(S, width):
            xl_host = self._rollout_single_many(
                xl_host, atom_mask_host, rots_list, trans_list, noise_list, t_list, c_tau_list,
                step_scale, progress_fn, dm_args, (si_trunk_dev, si_input_dev, tok_mask_dev),
                n_atom, NP, nb, n_token, n_tok_pad, many_host)
        elif self._traceable(S, width):
            xl_host = self._rollout_traced(
                xl_host, atom_mask_host, rots_list, trans_list, noise_list, t_list, c_tau_list,
                step_scale, progress_fn, dm_args, inv_cache,
                (si_trunk_dev, si_input_dev, tok_mask_dev), n_atom, NP, n_token, n_tok_pad)
        else:
            for tau in range(len(t_list)):
                if progress_fn:
                    progress_fn("diffusion", step=tau, total=len(t_list))
                t = float(t_list[tau])
                xl_noisy = self._augment(xl_host, atom_mask_host, rots_list, trans_list,
                                         noise_list, tau)
                # per-step conditioning: host n_emb(t) -> device single branch -> si, one for every
                # sample (the pair branch and zij_pad are loop-invariant and were hoisted above).
                n_emb = fourier_noise_emb(t, self.sigma_data, self.fourier_w, self.fourier_b)
                si_dev = self.dc.single(si_trunk_dev, si_input_dev,
                                        self._to_dev(n_emb.reshape(1, 1, 256)), tok_mask_dev,
                                        cache=inv_cache)
                si_pad = pad_dim(si_dev, self._act_dtype, n_token, n_tok_pad)
                if si_pad is not si_dev:
                    ttnn.deallocate(si_dev)

                def denoise(chunk, _w, t=t, si_pad=si_pad):
                    # rl_noisy = xl_noisy * atom_mask / sqrt(t^2 + sigma_data^2) (host -> device);
                    # the device returns rl_update and the EDM scaling stays on the host in fp32.
                    rls = [self._to_dev(self._pad_atoms_host(
                               x * atom_mask_host[:, None] / math.sqrt(t * t + self.sigma_data ** 2),
                               n_atom, NP)) for x in chunk]
                    outs = self.dm(*dm_args, None, self.sigma_data, cache=inv_cache, edm=False,
                                   samples=[(si_pad, rl, None, None) for rl in rls])
                    ru = torch.stack([ttnn.to_torch(o).float().reshape(n_atom, 3) for o in outs])
                    for y in (*outs, *rls):
                        ttnn.deallocate(y)
                    return self._edm_host(chunk, ru, atom_mask_host, t, self.sigma_data)

                xl_denoised, width = denoise_in_chunks(xl_noisy, width, denoise, tag="of3 diffusion")
                ttnn.deallocate(si_pad)
                # EDM step (host).
                delta = (xl_noisy - xl_denoised) / t
                dt = float(c_tau_list[tau]) - t
                xl_host = xl_noisy + step_scale * dt * delta

        ttnn.deallocate(zij_pad)
        _free_cached(inv_cache.values())
        # Coordinates leave in fp32: the act dtype (bf16 under diffusion_bf16) would round every
        # atom to a grid that coarsens with its distance from the origin (0.5 A at 64-128 A).
        out = [self._to_dev(x.unsqueeze(0), ttnn.float32) for x in xl_host]
        return out if many else out[0]

    @staticmethod
    def _edm_host(xl_noisy, rl_update, atom_mask_host, t, sigma_data):
        """EDM output scaling on the host in fp32, ``(c_skip * x + c_out * rl_update)``, masked.
        It combines absolute coordinates, so it never runs in the act dtype: bf16 there rounds
        every atom to a grid that coarsens with its distance from the origin."""
        mask = atom_mask_host[:, None]
        sd2 = sigma_data ** 2
        c_skip = sd2 / (sd2 + t * t)
        c_out = sigma_data * t / math.sqrt(sd2 + t * t)
        return ((xl_noisy * mask) * c_skip + rl_update * c_out) * mask

    @staticmethod
    def _augment(xl_host, atom_mask_host, rots_list, trans_list, noise_list, tau):
        """centre_random_augmentation + the step's noise, on the host, each sample its own draws."""
        xl_noisy = torch.empty_like(xl_host)
        for k in range(xl_host.shape[0]):
            x = xl_host[k]
            rots = rots_list[k][tau].to(x.dtype)             # [3, 3]
            trans = trans_list[k][tau].to(x.dtype)           # [3]
            mean_xl = (x * atom_mask_host[:, None]).sum(0) / atom_mask_host.sum().clamp_min(1.0)
            xl_aug = (x - mean_xl) @ rots.t() + trans
            xl_aug = xl_aug * atom_mask_host[:, None]
            xl_noisy[k] = xl_aug + noise_list[k][tau].to(x.dtype)
        return xl_noisy

    def _traceable(self, S, width):
        """Replay one captured step instead of dispatching ~1,500 ops 200 times. Needs the trace
        region reserved at device open and every sample in one call (a chunked step has a short
        tail). Both the fp32 and the bf16 (`diffusion_bf16`) module pad atoms on device."""
        return TRACE and trace_region_size() > 0 and width >= S

    def _single_many(self, S, many_host) -> bool:
        """Whether this rollout is one sample that goes through `rollout_many` at B=1. That step
        needs the superset key window of both atom transformers and whole tiles of atoms."""
        return (S == 1 and many_host is not None
                and env_flag("TT_BIO_OF3_SINGLE_MANY", SINGLE_MANY or _T.lever("of3_single_many"))
                and _T.lever("edm_device") and not _taping()
                and self.dm.enc_at._sdpa32 and self.dm.dec.at._sdpa32)

    def _rollout_single_many(self, xl_host, atom_mask_host, rots_list, trans_list, noise_list,
                             t_list, c_tau_list, step_scale, progress_fn, dm_args, single_args,
                             n_atom, NP, nb, n_token, n_tok_pad, many_host):
        """One fold through the cross-fold step: atoms stay padded to NP from end to end, where
        `_rollout_edm_device` crops them to n_atom and pads them back four times a step, and the
        sparse atom->token product, the precomputed noise projection and the fused EDM step apply."""
        (si_trunk, _, zij_pad, cl0, plm0, _, _, amc, _, idx_tt, flat_tt, zij_mask, kidx_tt,
         valid, mask_bias, pair_mask, _, tok_pad, tok_col_pad) = dm_args[:19]
        _, si_input, tok_mask = single_args
        cl_pad, plm = self.dm._invariants(cl0, plm0, si_trunk, zij_pad, amc, idx_tt, flat_tt,
                                          zij_mask, kidx_tt, valid, pair_mask, NP, nb)
        try:
            out = self.rollout_many(
                [xl_host[0]], [atom_mask_host], [si_trunk], [si_input], [zij_pad], [cl_pad], [plm],
                [amc], [many_host["atom_to_token_index"]], [kidx_tt], [valid], [mask_bias],
                [many_host["atom_to_token_mean"]], [tok_mask], [tok_pad], [tok_col_pad],
                [n_atom], NP, nb, n_token, n_tok_pad, rots_list, trans_list, noise_list,
                t_list, c_tau_list, step_scale, progress_fn=progress_fn,
                kidx_host=[many_host["key_block_idxs"]], tok_masks_host=[many_host["token_mask"]],
                single_many=True)
        finally:
            ttnn.deallocate(cl_pad)
            ttnn.deallocate(plm)
        return torch.stack(out)

    def _rollout_traced(self, xl_host, atom_mask_host, rots_list, trans_list, noise_list,
                        t_list, c_tau_list, step_scale, progress_fn, dm_args, inv_cache,
                        single_args, n_atom, NP, n_token, n_tok_pad):
        """The rollout with the device half of every step replayed from one ttnn trace.

        A step's device work is conditioning ``single`` -> diffusion module up to the decoder's
        ``rl_update``; its only per-step inputs are the noise embedding and each sample's
        scaled noisy coordinates, staged into persistent buffers before each replay. ``t``
        enters only the EDM scaling, which runs here on the host in fp32 next to the update
        it feeds. Step 0 runs eagerly (it compiles every program and fills the rollout cache),
        the step is captured right behind step 0's dispatch (so the capture's host time overlaps
        step 0 on the device) and every step from 1 on replays it (a capture that fails, e.g. on a
        trace region too small for the step, leaves every step eager). Between replays nothing but
        the staging copies and the output reads touch the device, and the trace is released
        before the cache it reads is freed.
        """
        if _T.lever("edm_device"):
            return self._rollout_edm_device(
                xl_host, atom_mask_host, rots_list, trans_list, noise_list, t_list, c_tau_list,
                step_scale, progress_fn, dm_args, inv_cache, single_args, n_atom, NP, n_token,
                n_tok_pad)
        S = xl_host.shape[0]
        mask = atom_mask_host[:, None]
        si_trunk_dev, si_input_dev, tok_mask_dev = single_args
        dev = self.device
        host = lambda x: ttnn.from_torch(x.float(), layout=ttnn.TILE_LAYOUT,
                                         dtype=self._act_dtype)
        n_buf = self._to_dev(torch.zeros(1, 1, 256))
        rl_bufs = [self._to_dev(torch.zeros(1, NP, 3)) for _ in range(S)]

        def step():
            si = self.dc.single(si_trunk_dev, si_input_dev, n_buf, tok_mask_dev, cache=inv_cache)
            si_pad = pad_dim(si, self._act_dtype, n_token, n_tok_pad)
            if si_pad is not si:
                ttnn.deallocate(si)
            outs = self.dm(*dm_args, None, self.sigma_data, cache=inv_cache, edm=False,
                           samples=[(si_pad, rl, None, None) for rl in rl_bufs])
            ttnn.deallocate(si_pad)
            return outs

        tid = outs = None
        traced = True
        try:
            for tau in range(len(t_list)):
                if progress_fn:
                    progress_fn("diffusion", step=tau, total=len(t_list))
                t = float(t_list[tau])
                xl_noisy = self._augment(xl_host, atom_mask_host, rots_list, trans_list,
                                         noise_list, tau)
                n_emb = fourier_noise_emb(t, self.sigma_data, self.fourier_w, self.fourier_b)
                ttnn.copy_host_to_device_tensor(host(n_emb.reshape(1, 1, 256)), n_buf)
                for k in range(S):
                    rl = xl_noisy[k] * mask / math.sqrt(t * t + self.sigma_data ** 2)
                    ttnn.copy_host_to_device_tensor(host(self._pad_atoms_host(rl, n_atom, NP)),
                                                    rl_bufs[k])
                if tid is not None:
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                    res = outs
                else:                           # step 0, or the capture failed: the same program
                    res = step()
                if tid is None and traced and tau + 1 < len(t_list):
                    # Record the replayed step now, behind step 0's eager dispatch and before
                    # its read: capture is host work only (nothing executes), so it overlaps
                    # the device still running step 0 instead of idling it. It reads the
                    # staging buffers, which the next step refills after this step's read.
                    tid = ttnn.begin_trace_capture(dev, cq_id=0)
                    try:
                        outs = step()
                        ttnn.end_trace_capture(dev, tid, cq_id=0)
                    except Exception as e:      # e.g. the step outgrew the trace region
                        print(f"  [of3 diffusion] trace capture failed, steps run eagerly: {e}")
                        try:
                            ttnn.end_trace_capture(dev, tid, cq_id=0)
                        except Exception:
                            pass
                        ttnn.release_trace(dev, tid)
                        tid = outs = None
                        traced = False
                rl_update = torch.stack([ttnn.to_torch(o).float().reshape(n_atom, 3)
                                         for o in res])
                if res is not outs:
                    for o in res:
                        ttnn.deallocate(o)
                xl_denoised = self._edm_host(xl_noisy, rl_update, atom_mask_host, t, self.sigma_data)
                delta = (xl_noisy - xl_denoised) / t
                xl_host = xl_noisy + step_scale * (float(c_tau_list[tau]) - t) * delta
        finally:
            if tid is not None:
                ttnn.release_trace(dev, tid)
            for o in (outs or ()):
                ttnn.deallocate(o)
            ttnn.deallocate(n_buf)
            for b in rl_bufs:
                ttnn.deallocate(b)
        return xl_host

    def _rollout_edm_device(self, xl_host, atom_mask_host, rots_list, trans_list, noise_list,
                            t_list, c_tau_list, step_scale, progress_fn, dm_args, inv_cache,
                            single_args, n_atom, NP, n_token, n_tok_pad):
        """`_rollout_traced` with the coordinates resident on the card (lever ``edm_device``).

        Every per-step host artefact -- each sample's rotation, translation and noise (drawn by
        the caller, in the caller's order, so the random stream is the one the host path reads),
        the fourier embedding of ``t`` and the step's scalars (`edm_step_scalars`) -- is built on
        the host once before the loop. A captured step then does `edm_device_step_reference` in
        fp32 on the card: masked mean, centre, rotate, translate, mask, add noise, scale to
        ``rl``, conditioning + diffusion module, EDM output scaling and the EDM step, writing the
        new coordinates back into a persistent buffer. Between replays the host only writes step
        ``tau``'s inputs into the staging buffers the trace reads; nothing is read back until the
        last step. A failed capture leaves every step eager, still on the card.
        """
        S = xl_host.shape[0]
        T = len(t_list)
        dev, f32, act = self.device, ttnn.float32, self._act_dtype
        si_trunk_dev, si_input_dev, tok_mask_dev = single_args
        sd = self.sigma_data
        up = lambda x, dt=f32: ttnn.from_torch(x.float().contiguous(), layout=ttnn.TILE_LAYOUT,
                                               device=dev, dtype=dt)
        ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
            packer_l1_acc=False)
        m_np = self._pad_atoms_host(atom_mask_host[:, None], n_atom, NP)        # [1, NP, 1]
        m_dev = up(m_np)
        mrow_dev = up((m_np / atom_mask_host.sum().clamp_min(1.0)).transpose(1, 2))  # [1, 1, NP]
        xl_bufs = [up(self._pad_atoms_host(xl_host[k], n_atom, NP)) for k in range(S)]
        # Per-step inputs, built once on the host and written into the staging buffers the
        # captured step reads, one step at a time. Holding all 200 steps on the card cost ~42 MB
        # and 1,600 small buffers at 1,568 tokens, the headroom OpenBind-0's warm fold ran out of.
        # The noise travels dense, row-major [1, NP/32, 96] fp32: a TILE [1, NP, 3] pads its 3
        # columns to 32.
        host = lambda x, dt=f32: ttnn.from_torch(x.float().contiguous(), layout=ttnn.TILE_LAYOUT,
                                                 dtype=dt)
        sched_key = (T, float(sd), float(step_scale), act,
                     tuple(float(x) for x in t_list), tuple(float(x) for x in c_tau_list))
        sched_cache = self.__dict__.setdefault("_edm_sched_cache", {})
        cached_sched = sched_cache.get(sched_key)
        if cached_sched is None:
            sc = [edm_step_scalars(float(t_list[i]), float(c_tau_list[i]), sd, step_scale)
                  for i in range(T)]
            pre_sc = [[host(torch.tensor(v, dtype=torch.float64).reshape(1, 1, 1)) for v in row]
                      for row in sc]
            pre_emb = [host(fourier_noise_emb(float(t_list[i]), sd, self.fourier_w,
                                              self.fourier_b).reshape(1, 1, 256), act)
                       for i in range(T)]
            sched_cache[sched_key] = (pre_sc, pre_emb)
        else:
            pre_sc, pre_emb = cached_sched
        pre_smp = [[(host(rots_list[k][i].float().t().reshape(1, 3, 3)),
                     host(trans_list[k][i].float().reshape(1, 1, 3)),
                     ttnn.from_torch(self._pad_atoms_host(noise_list[k][i].float(), n_atom, NP)
                                     .reshape(1, NP // 32, 96).contiguous(),
                                     layout=ttnn.ROW_MAJOR_LAYOUT, dtype=f32))
                    for i in range(T)] for k in range(S)]
        # Staging buffers the captured step reads (refilled before every replay).
        st_sc = [ttnn.to_device(x, dev) for x in pre_sc[0]]
        st_emb = ttnn.to_device(pre_emb[0], dev)
        st_smp = [tuple(ttnn.to_device(x, dev) for x in pre_smp[k][0]) for k in range(S)]

        def stage(i):
            for src, dst in zip(pre_sc[i], st_sc):
                ttnn.copy_host_to_device_tensor(src, dst)
            ttnn.copy_host_to_device_tensor(pre_emb[i], st_emb)
            for k in range(S):
                for src, dst in zip(pre_smp[k][i], st_smp[k]):
                    ttnn.copy_host_to_device_tensor(src, dst)

        def step():
            inv_s, c_skip, c_out, inv_t, h = st_sc
            xns, rls = [], []
            for k in range(S):
                rt, tr, nz_rm = st_smp[k]
                nz = ttnn.to_layout(ttnn.reshape(nz_rm, (1, NP, 3)), ttnn.TILE_LAYOUT)
                x = xl_bufs[k]
                mean = _matmul_f32(mrow_dev, x, ckc)                         # [1, 1, 3]
                xc = ttnn.subtract(x, mean)
                xr = _matmul_f32(xc, rt, ckc)                                # [1, NP, 3]
                xa = ttnn.add(xr, tr)
                xam = ttnn.multiply(xa, m_dev)
                xn = ttnn.add(xam, nz)
                xnm = ttnn.multiply(xn, m_dev)
                rl = ttnn.multiply(xnm, inv_s)
                rl_a = ttnn.typecast(rl, act) if act != f32 else rl
                for y in (mean, xc, xr, xa, xam, nz):
                    ttnn.deallocate(y)
                if rl_a is not rl:
                    ttnn.deallocate(rl)
                xns.append((xn, xnm))
                rls.append(rl_a)
            si = self.dc.single(si_trunk_dev, si_input_dev, st_emb, tok_mask_dev, cache=inv_cache)
            si_pad = pad_dim(si, act, n_token, n_tok_pad)
            if si_pad is not si:
                ttnn.deallocate(si)
            outs = self.dm(*dm_args, None, sd, cache=inv_cache, edm=False,
                           samples=[(si_pad, rl, None, None) for rl in rls])
            ttnn.deallocate(si_pad)
            for rl in rls:
                ttnn.deallocate(rl)
            for k, (o, (xn, xnm)) in enumerate(zip(outs, xns)):
                ru = ttnn.typecast(o, f32) if o.dtype != f32 else o
                if ru is not o:
                    ttnn.deallocate(o)
                if NP > n_atom:
                    # Row-major pad: a TILE-layout ttnn.pad of a computed [1, n_atom, 3] at an
                    # unaligned n_atom diverged the rollout on p300c (probe edm_probe2.py).
                    rr = ttnn.to_layout(ru, ttnn.ROW_MAJOR_LAYOUT)
                    ttnn.deallocate(ru)
                    rp = ttnn.pad(rr, padding=[(0, 0), (0, NP - n_atom), (0, 0)], value=0.0)
                    ttnn.deallocate(rr)
                    ru = ttnn.to_layout(rp, ttnn.TILE_LAYOUT)
                    ttnn.deallocate(rp)
                a = ttnn.multiply(xnm, c_skip)
                b = ttnn.multiply(ru, c_out)
                xd0 = ttnn.add(a, b)
                xd = ttnn.multiply(xd0, m_dev)
                d0 = ttnn.subtract(xn, xd)
                d = ttnn.multiply(d0, inv_t)
                hd = ttnn.multiply(d, h)
                xnew = ttnn.add(xn, hd)
                ttnn.copy(xnew, xl_bufs[k])
                for y in (ru, a, b, xd0, xd, d0, d, hd, xnew, xn, xnm):
                    ttnn.deallocate(y)

        tid = None
        traced = True
        try:
            for tau in range(T):
                if progress_fn:
                    progress_fn("diffusion", step=tau, total=T)
                stage(tau)
                if tid is not None:
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                else:
                    step()
                if tid is None and traced and tau + 1 < T:
                    tid = ttnn.begin_trace_capture(dev, cq_id=0)
                    try:
                        step()
                        ttnn.end_trace_capture(dev, tid, cq_id=0)
                    except Exception as e:
                        print(f"  [of3 diffusion] edm_device trace capture failed, steps run "
                              f"eagerly: {e}")
                        try:
                            ttnn.end_trace_capture(dev, tid, cq_id=0)
                        except Exception:
                            pass
                        ttnn.release_trace(dev, tid)
                        tid = None
                        traced = False
            out = torch.stack([ttnn.to_torch(b).float().reshape(NP, 3)[:n_atom]
                               for b in xl_bufs])
        finally:
            if tid is not None:
                ttnn.release_trace(dev, tid)
            for y in [m_dev, mrow_dev, st_emb, *xl_bufs, *st_sc,
                      *(x for st in st_smp for x in st)]:
                ttnn.deallocate(y)
        return out

    def pack_rollout_many_steps(self, rots_list, trans_list, noise_list, n_atoms, NP):
        B = len(rots_list)
        T = len(rots_list[0])
        f32 = ttnn.float32
        host = lambda x: ttnn.from_torch(x.float().contiguous(), layout=ttnn.TILE_LAYOUT, dtype=f32)
        pre_smp = []
        for i in range(T):
            rt_B = torch.stack([rots_list[k][i].float().t() for k in range(B)], dim=0)
            tr_B = torch.stack([trans_list[k][i].float().reshape(1, 3) for k in range(B)], dim=0)
            nz_B = torch.cat([self._pad_atoms_host(noise_list[k][i].float(), n_atoms[k], NP)
                              for k in range(B)], dim=0).reshape(B, NP // 32, 96).contiguous()
            _nz_b16 = os.environ["TT_BIO_OF3_NZ_BF16"] == "1" if "TT_BIO_OF3_NZ_BF16" in os.environ else bool(NZ_BF16)
            nz_dt = ttnn.bfloat16 if _nz_b16 else f32
            pre_smp.append((host(rt_B), host(tr_B),
                            ttnn.from_torch(nz_B, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=nz_dt)))
        return pre_smp

    def release_many_trace_cache(self):
        """Release all persistent ``rollout_many`` traces and static device buffers."""
        cache = self.__dict__.get("_many_trace_cache")
        if not cache:
            return
        cur_gen = _T.device_generation()
        for key, entry in list(cache.items()):
            _free_many_entry(self.device, entry, release_dev=(key[0] == cur_gen))
        cache.clear()

    def _get_edm_sched_dev(self, sched_key, pre_sc, pre_emb):
        """Device-resident schedule scalars + precomputed ``dc.project_noise(emb)`` for all T steps."""
        gen = _T.device_generation()
        dev = self.device
        dev_key = (gen, id(dev), sched_key)
        dcache = self.__dict__.setdefault("_edm_sched_dev_cache", {})
        for k in list(dcache.keys()):
            if k[0] != gen:
                dcache.pop(k, None)
        entry = dcache.get(dev_key)
        if entry is None:
            T = len(pre_emb)
            pre_sc_dev = [[ttnn.to_device(x, dev) for x in pre_sc[i]] for i in range(T)]
            pre_nproj_dev = []
            for i in range(T):
                emb_d = ttnn.to_device(pre_emb[i], dev)
                pre_nproj_dev.append(self.dc.project_noise(emb_d))
                ttnn.deallocate(emb_d)
            entry = (pre_sc_dev, pre_nproj_dev)
            dcache[dev_key] = entry
        return entry

    def _get_edm_nproj_bulk(self, sched_key, pre_emb):
        """Cached [T, 32, 384] bf16 TILE buffer holding ``dc.project_noise(pre_emb[i])`` at row 0 of slice i."""
        gen = _T.device_generation()
        dev = self.device
        bkey = (gen, id(dev), sched_key, self.dc.w_lin_n.buffer_address(), self.dc.ln_n.buffer_address())
        cache = self.__dict__.setdefault("_edm_nproj_bulk_cache", {})
        for k in list(cache.keys()):
            if k[0] != gen:
                cache.pop(k, None)
        t = cache.get(bkey)
        if t is None:
            T = len(pre_emb)
            np_all = torch.zeros((T, 32, 384), dtype=torch.bfloat16)
            for i in range(T):
                emb_d = ttnn.to_device(pre_emb[i], dev)
                np_d = self.dc.project_noise(emb_d)
                np_all[i, 0, :] = torch.Tensor(ttnn.to_torch(np_d)).to(torch.bfloat16).reshape(384)
                ttnn.deallocate(emb_d)
                ttnn.deallocate(np_d)
            t = ttnn.from_torch(np_all, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)
            cache[bkey] = t
        return t

    def rollout_many(self, xl_inits, atom_masks_host, si_trunks, si_inputs, zij_pads,
                     cl_pads, plms, amcs, idxs_host, kidx_list, valid_list, mb_list,
                     means_host, tok_masks, tok_pads, tok_col_pads,
                     n_atoms, NP, nb, n_token, n_tok_pad,
                     rots_list, trans_list, noise_list, t_list, c_tau_list,
                     step_scale, progress_fn=None, pre_smp=None, kidx_host=None, tok_masks_host=None,
                     single_many=False):
        """Batched cross-fold rollout: B distinct folds in ONE traced [B, NP, 3] edm_device loop.

        All B folds share `(n_token, n_tok_pad, NP, nb)` and step schedule, while each fold keeps
        its own `n_atom`, masks, trunk conditioning, atom-to-token maps, and RNG draws. Returns a
        list of B host fp32 [n_atoms[k], 3] coordinate tensors.

        Supports:
          - Opt-in persistent cross-call trace reuse (`OF3_DIFFUSION_PERSIST_TRACE=1`, default `0`;
            kept off because `_refresh_entry` is slower than step-0+capture and triggers pLDDT/slot-0
            corruption on CALL 1+/2+ at B=4/B=6).
          - Block-sparse atom->token aggregation (`dit_sparse_a2t` via `tt_bio.sparse_bmm`).
          - Opt-in device-resident schedule scalars + precomputed `n_proj[0..T-1]` + bulk-uploaded RNG
            draws (`TT_BIO_OF3_STAGE_MODE=dev|dev_sc|h2d`, default `h2d`).

        `single_many`: this call is a one-sample fold taking the cross-fold step at B=1
        (`_rollout_single_many`). Only there do the `edm_fused` / `edm_bulk` / `edm_stage_dev` /
        `edm_compact_mean` levers raise the defaults below, because that is the shape their
        11-complex Blackhole --fast grade covered (one sample, OpenBind-0); a multi-sample
        rollout keeps the graded `h2d` path until it has a grade of its own."""
        B = len(xl_inits)
        T = len(t_list)
        dev, f32, act = self.device, ttnn.float32, self._act_dtype
        sd = self.sigma_data
        host = lambda x, dt=f32: ttnn.from_torch(x.float().contiguous(), layout=ttnn.TILE_LAYOUT,
                                                 dtype=dt)
        ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
            packer_l1_acc=False)

        _c = (lambda t: self.to_act_dtype(t)) if act != ttnn.bfloat16 else (lambda t: t)
        cat0 = lambda xs: ttnn.concat(xs, dim=0) if len(xs) > 1 else xs[0]
        si_trunk_B = cat0([_c(x) for x in si_trunks])
        si_input_B = cat0([_c(x) for x in si_inputs])
        zij_B = cat0([_c(x) for x in zij_pads])
        cl_pad_B = cat0([_c(x) for x in cl_pads])
        plm_B = cat0([_c(x) for x in plms])
        amc_B = cat0([_c(x) for x in amcs])
        valid_B = cat0([_c(x) for x in valid_list])
        mb_c = [_c(x) for x in mb_list]
        tok_mask_B = cat0([_c(x) for x in tok_masks])
        tok_pad_B = cat0([_c(x) for x in tok_pads])
        tok_col_pad_B = cat0([_c(x) for x in tok_col_pads])

        # Per-fold decoder gather index [1, B*NP] with + k*n_tok_pad offsets
        idx_parts = []
        for k in range(B):
            ik = idxs_host[k].long().reshape(-1)
            if NP > ik.shape[0]:
                ik = torch.nn.functional.pad(ik, (0, NP - ik.shape[0]), value=0)
            idx_parts.append((ik + k * n_tok_pad).to(torch.int32))
        idx_host_tt = ttnn.from_torch(torch.cat(idx_parts, dim=0).reshape(1, B * NP).contiguous(),
                                      dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

        # Per-fold atom->token mean matrix padded to [B, n_token, NP]
        mean_parts = []
        for k in range(B):
            mk = means_host[k].float()  # [n_token, n_atoms[k]]
            if NP > n_atoms[k]:
                mk = torch.nn.functional.pad(mk, (0, NP - n_atoms[k]), value=0.0)
            mean_parts.append(mk)
        mean_stacked = torch.stack(mean_parts, dim=0)  # [B, n_token, NP]

        # B2: optional exact block-sparse atom->token aggregation (dit_sparse_a2t)
        use_sparse = (act == ttnn.bfloat16 and _T.lever("dit_sparse_a2t"))
        sp_buf_host = None
        sp_kspan = 0
        mean_upload = mean_stacked
        _lv = (lambda n: single_many and _T.lever(n))
        _compact_mean = ((os.environ["TT_BIO_OF3_COMPACT_MEAN"] == "1" if "TT_BIO_OF3_COMPACT_MEAN" in os.environ
                          else (COMPACT_MEAN or _lv("edm_compact_mean")))
                         or env_flag("TT_BIO_OF3_SKIP_DENSE_MEAN", False))
        if use_sparse:
            from . import sparse_bmm as _sbmm
            _sp_buf, _sp_ks = _sbmm.window_starts(mean_stacked)
            if _sp_buf is not None:
                sp_buf_host = ttnn.from_torch(_sp_buf, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
                sp_kspan = int(_sp_ks)
                if _compact_mean:
                    mean_upload = _sbmm.pack_windows(mean_stacked, _sp_buf, sp_kspan)

        # Stacked masks and initial coords [B, NP, ...]
        m_np = torch.cat([self._pad_atoms_host(atom_masks_host[k][:, None], n_atoms[k], NP)
                          for k in range(B)], dim=0)  # [B, NP, 1]
        mrow_parts = [(self._pad_atoms_host(atom_masks_host[k][:, None], n_atoms[k], NP)
                       / atom_masks_host[k].sum().clamp_min(1.0)).transpose(1, 2)
                      for k in range(B)]
        mrow_np = torch.cat(mrow_parts, dim=0)  # [B, 1, NP]
        xl0 = torch.cat([self._pad_atoms_host(xl_inits[k].float(), n_atoms[k], NP)
                         for k in range(B)], dim=0)  # [B, NP, 3]

        # Cached schedule scalars + fourier embeddings (+ device-resident pre_sc_dev / pre_nproj_dev)
        sched_key = (T, float(sd), float(step_scale), act,
                     tuple(float(x) for x in t_list), tuple(float(x) for x in c_tau_list))
        sched_cache = self.__dict__.setdefault("_edm_sched_cache", {})
        cached_sched = sched_cache.get(sched_key)
        if cached_sched is None:
            sc = [edm_step_scalars(float(t_list[i]), float(c_tau_list[i]), sd, step_scale)
                  for i in range(T)]
            pre_sc = [[host(torch.tensor(v, dtype=torch.float64).reshape(1, 1, 1)) for v in row]
                      for row in sc]
            pre_emb = [host(fourier_noise_emb(float(t_list[i]), sd, self.fourier_w,
                                              self.fourier_b).reshape(1, 1, 256), act)
                       for i in range(T)]
            sched_cache[sched_key] = (pre_sc, pre_emb)
        else:
            pre_sc, pre_emb = cached_sched

        use_edm_fused = (
            (os.environ["TT_BIO_OF3_EDM_FUSED"] == "1" if "TT_BIO_OF3_EDM_FUSED" in os.environ
             else bool(EDM_FUSED) or _lv("edm_fused"))
            and act == ttnn.bfloat16 and NP % 32 == 0 and B >= 1
        )
        use_edm_bulk = (
            use_edm_fused
            and (env_flag("TT_BIO_OF3_EDM_BULK", False) if "TT_BIO_OF3_EDM_BULK" in os.environ
                 else bool(EDM_BULK) or _lv("edm_bulk"))
            and not _T.CAPTURING[0]
        )
        stage_mode = (os.environ["TT_BIO_OF3_STAGE_MODE"] if "TT_BIO_OF3_STAGE_MODE" in os.environ
                      else ("dev" if _lv("edm_stage_dev") else STAGE_MODE))
        if stage_mode not in ("dev", "dev_sc", "h2d"):
            stage_mode = "dev"
        pre_sc_dev = pre_nproj_dev = None
        nproj_bulk_dev = None
        if use_edm_bulk:
            nproj_bulk_dev = self._get_edm_nproj_bulk(sched_key, pre_emb)
        elif stage_mode in ("dev", "dev_sc"):
            pre_sc_dev, pre_nproj_dev = self._get_edm_sched_dev(sched_key, pre_sc, pre_emb)

        # Stack per-step RNG draws across B folds (skipped completely in bulk mode!)
        if not use_edm_bulk and pre_smp is None:
            pre_smp = self.pack_rollout_many_steps(rots_list, trans_list, noise_list, n_atoms, NP)

        use_nproj_pre = _T.lever("of3_nproj_pre")
        pre_nproj = None
        if use_nproj_pre and not use_edm_bulk and stage_mode not in ("dev", "dev_sc"):
            np_cache = self.__dict__.setdefault("_edm_nproj_cache", {})
            np_key = (sched_key, id(dev), self.dc.w_lin_n.buffer_address(), self.dc.ln_n.buffer_address())
            pre_nproj = np_cache.get(np_key)
            if pre_nproj is None and not _T.CAPTURING[0]:
                pre_nproj = []
                for _i in range(T):
                    _ne = ttnn.to_device(pre_emb[_i], dev)
                    _np = self.dc.project_noise(_ne)
                    pre_nproj.append(ttnn.from_device(_np))
                    ttnn.deallocate(_ne); ttnn.deallocate(_np)
                np_cache[np_key] = pre_nproj
        use_alg_upd = _T.lever("of3_alg_update")
        pre_ab = None
        if use_alg_upd:
            ab_cache = self.__dict__.setdefault("_edm_ab_cache", {})
            pre_ab = ab_cache.get(sched_key)
            if pre_ab is None:
                _sc_raw = [edm_step_scalars(float(t_list[i]), float(c_tau_list[i]), sd, step_scale)
                           for i in range(T)]
                pre_ab = [
                    (host(torch.tensor(1.0 + _h * _it * (1.0 - _cs), dtype=torch.float64).reshape(1, 1, 1)),
                     host(torch.tensor(-_h * _it * _co, dtype=torch.float64).reshape(1, 1, 1)))
                    for (_is, _cs, _co, _it, _h) in _sc_raw
                ]
                ab_cache[sched_key] = pre_ab
        pre_meta = None
        meta_bulk_dev = nz_bulk_dev = step_idx_dev = None
        if use_edm_bulk:
            _sc_raw_m = [edm_step_scalars(float(t_list[i]), float(c_tau_list[i]), sd, step_scale)
                         for i in range(T)]
            _m_inv_b = [1.0 / float(atom_masks_host[k].sum().clamp_min(1.0).item()) for k in range(B)]
            _mb = torch.empty((T * B, 20), dtype=torch.float32)
            _nb = torch.zeros((T * B, NP, 3), dtype=torch.float32)
            for _i in range(T):
                _is, _cs, _co, _it, _h = _sc_raw_m[_i]
                _al = 1.0 + _h * _it * (1.0 - _cs)
                _be = -_h * _it * _co
                _base = _i * B
                for _k in range(B):
                    _mt = _mb[_base + _k]
                    _mt[0:9] = rots_list[_k][_i].float().t().reshape(9)
                    _mt[9:12] = trans_list[_k][_i].float().reshape(3)
                    _mt[12] = float(_is)
                    _mt[13] = _m_inv_b[_k]
                    _mt[14] = float(_cs)
                    _mt[15] = float(_co)
                    _mt[16] = float(_it)
                    _mt[17] = float(_h)
                    _mt[18] = float(_al)
                    _mt[19] = float(_be)
                    _nk = n_atoms[_k]
                    _nb[_base + _k, :_nk] = noise_list[_k][_i].float()
            _nz_dt = ttnn.bfloat16 if (os.environ["TT_BIO_OF3_NZ_BF16"] == "1" if "TT_BIO_OF3_NZ_BF16" in os.environ else bool(NZ_BF16)) else f32
            meta_bulk_dev = ttnn.from_torch(_mb, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=f32, device=dev)
            nz_bulk_dev = ttnn.from_torch(_nb.reshape(T * B, NP // 32, 96).contiguous(),
                                          layout=ttnn.ROW_MAJOR_LAYOUT, dtype=_nz_dt, device=dev)
            step_idx_dev = ttnn.from_torch(torch.zeros((1, 32), dtype=torch.int32),
                                           layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint32, device=dev)
        elif use_edm_fused:
            _sc_raw_m = [edm_step_scalars(float(t_list[i]), float(c_tau_list[i]), sd, step_scale)
                         for i in range(T)]
            _m_inv_b = [1.0 / float(atom_masks_host[k].sum().clamp_min(1.0).item()) for k in range(B)]
            _rm_f32 = lambda x: ttnn.from_torch(x.contiguous(), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=f32)
            pre_meta = []
            for _i in range(T):
                _is, _cs, _co, _it, _h = _sc_raw_m[_i]
                _al = 1.0 + _h * _it * (1.0 - _cs)
                _be = -_h * _it * _co
                _mt = torch.empty((B, 20), dtype=torch.float32)
                for _k in range(B):
                    _mt[_k, 0:9] = rots_list[_k][_i].float().t().reshape(9)
                    _mt[_k, 9:12] = trans_list[_k][_i].float().reshape(3)
                    _mt[_k, 12] = float(_is)
                    _mt[_k, 13] = _m_inv_b[_k]
                    _mt[_k, 14] = float(_cs)
                    _mt[_k, 15] = float(_co)
                    _mt[_k, 16] = float(_it)
                    _mt[_k, 17] = float(_h)
                    _mt[_k, 18] = float(_al)
                    _mt[_k, 19] = float(_be)
                pre_meta.append(_rm_f32(_mt))
        pre_ab_dev = None
        if use_alg_upd and not use_edm_bulk and stage_mode in ("dev", "dev_sc"):
            abd_cache = self.__dict__.setdefault("_edm_ab_dev_cache", {})
            abd_key = (_T.device_generation(), id(dev), sched_key)
            for _k in list(abd_cache.keys()):
                if _k[0] != _T.device_generation():
                    abd_cache.pop(_k, None)
            pre_ab_dev = abd_cache.get(abd_key)
            if pre_ab_dev is None:
                pre_ab_dev = [(ttnn.to_device(a, dev), ttnn.to_device(b, dev)) for (a, b) in pre_ab]
                abd_cache[abd_key] = pre_ab_dev
        # Pre-upload per-step RNG draws to device when stage_mode == "dev" (zero H2D in loop!)
        rt_dev = tr_dev = nz_dev = meta_dev = None
        if not use_edm_bulk and stage_mode == "dev":
            if use_edm_fused:
                meta_dev = [ttnn.to_device(pre_meta[i], dev) for i in range(T)]
            else:
                rt_dev = [ttnn.to_device(pre_smp[i][0], dev) for i in range(T)]
                tr_dev = [ttnn.to_device(pre_smp[i][1], dev) for i in range(T)]
            nz_dev = [ttnn.to_device(pre_smp[i][2], dev) for i in range(T)]

        # B1: Check persistent cross-call trace cache eligibility
        traced = TRACE and trace_region_size() > 0
        persist_on = (
            traced
            and env_flag("OF3_DIFFUSION_PERSIST_TRACE", False) and not use_nproj_pre and not use_alg_upd and not use_edm_fused and not use_edm_bulk
            and kidx_host is not None
            and self.dm.enc_at._sdpa32
            and self.dm.dec.at._sdpa32
        )
        sup_w = _superset_w(kidx_host, nb) if persist_on else None
        if sup_w is None:
            persist_on = False
        rows_dit = _T.sdpa32_rows(n_tok_pad) if self.dm.dit.blocks[0].sdpa32 else n_tok_pad
        # Persistent cache stores at most 2 shapes (prevents DRAM growth in variable-length serving)
        max_persist = max(1, int(os.environ.get("OF3_DIFFUSION_PERSIST_MAX", "2")))
        p_cache = self.__dict__.setdefault("_many_trace_cache", {})
        cur_gen = _T.device_generation()
        for k in [k for k in p_cache if k[0] != cur_gen]:
            _free_many_entry(dev, p_cache.pop(k), release_dev=False)

        use_nproj_buf = (stage_mode in ("dev", "dev_sc"))
        p_key = None
        hit_entry = None
        if persist_on:
            # Build lever fingerprint lazily via sorted enabled set if available, else env string
            _lv_fn = getattr(_T, "enabled_levers", None)
            _lv_fp = tuple(sorted(_lv_fn())) if callable(_lv_fn) else os.environ.get("TT_BIO_LEVERS", "")
            p_key = (
                cur_gen, id(dev), B, n_token, n_tok_pad, NP, nb, sup_w,
                sp_kspan, bool(_compact_mean and sp_kspan > 0), bool(use_nproj_buf), act, _lv_fp,
                str(self.dm.dit.blocks[0].l1(cl_pad_B).get("memory_config", "DRAM")),
            )
            hit_entry = p_cache.get(p_key)

        def _refresh_entry(entry):
            bufs = entry["bufs"]
            inv = entry["inv_cache"]
            # Copy per-call host inputs into static buffers (fixed device addresses)
            ttnn.copy_host_to_device_tensor(host(m_np), bufs["m_dev"])
            ttnn.copy_host_to_device_tensor(host(mrow_np), bufs["mrow_dev"])
            ttnn.copy_host_to_device_tensor(host(xl0), bufs["xl_buf"])
            ttnn.copy_host_to_device_tensor(idx_host_tt, bufs["idx_B"])
            if bufs["mean_B"] is not None:
                ttnn.copy_host_to_device_tensor(host(mean_upload, act), bufs["mean_B"])
            if sp_buf_host is not None:
                ttnn.copy_host_to_device_tensor(sp_buf_host, bufs["sp_starts_B"])
            # Copy per-call device tensors into static buffers (pure DRAM->DRAM, zero malloc)
            for name, src_t in (
                ("cl_pad_B", cl_pad_B),
                ("plm_B", plm_B),
                ("amc_B", amc_B),
                ("tok_pad_B", tok_pad_B),
                ("tok_col_pad_B", tok_col_pad_B),
                ("tok_mask_B", tok_mask_B),
            ):
                if not _copy_tree(src_t, bufs[name]):
                    return False
            # Refresh dc.single_proj
            sp_key = (id(self.dc), "single_proj")
            if sp_key in inv:
                new_sp = self.dc.single_proj(si_trunk_B, si_input_B)
                ok = _copy_tree(new_sp, inv[sp_key])
                ttnn.deallocate(new_sp)
                if not ok:
                    return False
            # Refresh token DiT masks + pair_bias32 (chunk-by-chunk copy into static buffers)
            dit = self.dm.dit
            mk_key = (id(dit), "masks", rows_dit)
            if mk_key not in inv:
                return False
            N_mk = int(tok_pad_B.shape[-1])
            new_mk = dit._masks(tok_pad_B, N_mk, N_mk, rows_dit, token_mask_host=tm_host_B)
            ok = _copy_tree(new_mk, inv[mk_key])
            _free_cached(new_mk)
            if not ok:
                return False
            tok_ones = dit._tok_ones.get(rows_dit, False)
            if not dit._populate_pair_bias32(zij_B, inv[mk_key][0], inv, tok_ones, copy_into=True):
                return False
            # Refresh encoder + decoder atom-transformer invariants + superset
            for at in (self.dm.enc_at, self.dm.dec.at):
                bi_key = (id(at), "block_invariants")
                sup_key = (id(at), "superset")
                if bi_key not in inv or sup_key not in inv:
                    return False
                new_bi = at._invariants(cl_pad_B, plm_B, kidx_list, valid_B, nb, sup_only=True)
                ok = _copy_tree(new_bi, inv[bi_key])
                if not ok:
                    _free_cached(new_bi)
                    return False
                new_sup = at._superset(new_bi[0], mb_c, kidx_list, cl_pad_B, nb, kidx_host=kidx_host)
                _free_cached(new_bi)
                ok = bool(new_sup) and _copy_tree(new_sup, inv[sup_key])
                if new_sup:
                    _free_cached(new_sup)
                if not ok:
                    return False
            return True

        reused = False
        if hit_entry is not None:
            if _refresh_entry(hit_entry):
                reused = True
                tid = hit_entry["tid"]
                bufs = hit_entry["bufs"]
                inv_cache = hit_entry["inv_cache"]
            else:
                _free_many_entry(dev, p_cache.pop(p_key), release_dev=True)
                hit_entry = None

        if not reused:
            # Evict oldest persistent entries before allocating a fresh trace
            if persist_on:
                while len(p_cache) >= max_persist:
                    old_k = next(iter(p_cache))
                    _free_many_entry(dev, p_cache.pop(old_k), release_dev=True)
            idx_B_d = ttnn.to_device(idx_host_tt, dev)
            mean_B_d = _T.upload(mean_upload, act, dev)
            sp_starts_d = ttnn.to_device(sp_buf_host, dev) if sp_buf_host is not None else None
            if use_edm_fused:
                m_dev_d = ttnn.to_device(ttnn.from_torch(m_np.reshape(B, NP // 32, 32).float().contiguous(),
                                                         layout=ttnn.ROW_MAJOR_LAYOUT, dtype=f32), dev)
                mrow_dev_d = None
                xl_buf_d = ttnn.to_device(ttnn.from_torch(xl0.reshape(B, NP // 32, 96).float().contiguous(),
                                                          layout=ttnn.ROW_MAJOR_LAYOUT, dtype=f32), dev)
                st_sc_d = []
                st_alpha_d = st_beta_d = None
                st_rt_d = st_tr_d = None
                st_meta_d = (ttnn.allocate_tensor_on_device(ttnn.Shape([B, 20]), f32,
                                                       ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
                         if use_edm_bulk else ttnn.to_device(pre_meta[0], dev))
                xn_buf_d = ttnn.allocate_tensor_on_device(ttnn.Shape([B, NP // 32, 96]), f32,
                                                          ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
                xnm_buf_d = ttnn.allocate_tensor_on_device(ttnn.Shape([B, NP // 32, 96]), f32,
                                                           ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
                rl_buf_d = ttnn.allocate_tensor_on_device(ttnn.Shape([B, NP, 3]), act,
                                                          ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            else:
                m_dev_d = ttnn.to_device(host(m_np), dev)
                mrow_dev_d = ttnn.to_device(host(mrow_np), dev)
                xl_buf_d = ttnn.to_device(host(xl0), dev)
                st_sc_d = [ttnn.to_device(x, dev) for x in pre_sc[0]]
                st_alpha_d = ttnn.to_device(pre_ab[0][0], dev) if use_alg_upd else None
                st_beta_d = ttnn.to_device(pre_ab[0][1], dev) if use_alg_upd else None
                st_rt_d, st_tr_d = (ttnn.to_device(x, dev) for x in pre_smp[0][:2])
                st_meta_d = xn_buf_d = xnm_buf_d = rl_buf_d = None
            if use_edm_bulk:
                st_emb_d = None
                st_nproj_d = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 384]), act,
                                                            ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
                st_nz_d = None
            else:
                st_emb_d = None if use_nproj_buf else ttnn.to_device(pre_nproj[0] if pre_nproj is not None else pre_emb[0], dev)
                st_nproj_d = ttnn.clone(pre_nproj_dev[0]) if use_nproj_buf else None
                st_nz_d = ttnn.to_device(pre_smp[0][2], dev)
            # For persistent traces, own dedicated static copies of per-call device tensors
            if persist_on:
                s_cl = ttnn.clone(cl_pad_B)
                s_plm = ttnn.clone(plm_B)
                s_amc = ttnn.clone(amc_B)
                s_tpad = ttnn.clone(tok_pad_B)
                s_tcpad = ttnn.clone(tok_col_pad_B)
                s_tmask = ttnn.clone(tok_mask_B)
            else:
                s_cl, s_plm, s_amc, s_tpad, s_tcpad, s_tmask = (
                    cl_pad_B, plm_B, amc_B, tok_pad_B, tok_col_pad_B, tok_mask_B)
            bufs = {
                "m_dev": m_dev_d, "mrow_dev": mrow_dev_d, "xl_buf": xl_buf_d,
                "idx_B": idx_B_d, "mean_B": mean_B_d, "sp_starts_B": sp_starts_d,
                "st_sc": st_sc_d, "st_emb": st_emb_d, "st_nproj": st_nproj_d, "st_alpha": st_alpha_d, "st_beta": st_beta_d,
                "st_rt": st_rt_d, "st_tr": st_tr_d, "st_nz": st_nz_d,
                "st_meta": st_meta_d, "xn_buf": xn_buf_d, "xnm_buf": xnm_buf_d, "rl_buf": rl_buf_d,
                "cl_pad_B": s_cl, "plm_B": s_plm, "amc_B": s_amc,
                "tok_pad_B": s_tpad, "tok_col_pad_B": s_tcpad, "tok_mask_B": s_tmask,
            }
            inv_cache = {}
            tid = None

        m_dev = bufs["m_dev"]
        mrow_dev = bufs["mrow_dev"]
        xl_buf = bufs["xl_buf"]
        idx_B = bufs["idx_B"]
        mean_B = bufs["mean_B"]
        sp_meta = (bufs["sp_starts_B"], sp_kspan) if (bufs["sp_starts_B"] is not None and sp_kspan > 0) else None
        tm_host_B = None
        if tok_masks_host is not None and env_flag("TT_BIO_OF3_HOST_TM", True):
            tm_host_B = torch.zeros(B, n_tok_pad, dtype=torch.float32)
            for _k in range(B):
                _tmk = tok_masks_host[_k].float().reshape(-1)
                tm_host_B[_k, :_tmk.numel()] = _tmk
        st_sc = bufs["st_sc"]
        st_emb = bufs["st_emb"]
        st_nproj = bufs["st_nproj"]
        st_alpha = bufs["st_alpha"]
        st_beta = bufs["st_beta"]
        st_rt = bufs["st_rt"]
        st_tr = bufs["st_tr"]
        st_nz = bufs["st_nz"]
        st_meta = bufs.get("st_meta")
        xn_buf = bufs.get("xn_buf")
        xnm_buf = bufs.get("xnm_buf")
        rl_buf = bufs.get("rl_buf")
        s_cl = bufs["cl_pad_B"]
        s_plm = bufs["plm_B"]
        s_amc = bufs["amc_B"]
        s_tpad = bufs["tok_pad_B"]
        s_tcpad = bufs["tok_col_pad_B"]
        s_tmask = bufs["tok_mask_B"]

        def stage(i):
            if use_edm_bulk:
                return
            if use_edm_fused:
                if meta_dev is not None:
                    ttnn.copy(meta_dev[i], st_meta)
                else:
                    ttnn.copy_host_to_device_tensor(pre_meta[i], st_meta)
                if pre_sc_dev is not None:
                    ttnn.copy(pre_nproj_dev[i], st_nproj)
                else:
                    ttnn.copy_host_to_device_tensor(pre_nproj[i] if pre_nproj is not None else pre_emb[i], st_emb)
                if nz_dev is not None:
                    ttnn.copy(nz_dev[i], st_nz)
                else:
                    ttnn.copy_host_to_device_tensor(pre_smp[i][2], st_nz)
                return
            if pre_sc_dev is not None:
                if pre_ab_dev is not None:
                    ttnn.copy(pre_sc_dev[i][0], st_sc[0])
                    ttnn.copy(pre_ab_dev[i][0], st_alpha)
                    ttnn.copy(pre_ab_dev[i][1], st_beta)
                else:
                    for src, dst in zip(pre_sc_dev[i], st_sc):
                        ttnn.copy(src, dst)
                ttnn.copy(pre_nproj_dev[i], st_nproj)
            else:
                if use_alg_upd:
                    ttnn.copy_host_to_device_tensor(pre_sc[i][0], st_sc[0])
                    ttnn.copy_host_to_device_tensor(pre_ab[i][0], st_alpha)
                    ttnn.copy_host_to_device_tensor(pre_ab[i][1], st_beta)
                else:
                    for src, dst in zip(pre_sc[i], st_sc):
                        ttnn.copy_host_to_device_tensor(src, dst)
                ttnn.copy_host_to_device_tensor(pre_nproj[i] if pre_nproj is not None else pre_emb[i], st_emb)
            if rt_dev is not None:
                ttnn.copy(rt_dev[i], st_rt)
                ttnn.copy(tr_dev[i], st_tr)
                ttnn.copy(nz_dev[i], st_nz)
            else:
                ttnn.copy_host_to_device_tensor(pre_smp[i][0], st_rt)
                ttnn.copy_host_to_device_tensor(pre_smp[i][1], st_tr)
                ttnn.copy_host_to_device_tensor(pre_smp[i][2], st_nz)


        def step():
            if use_edm_fused:
                from .of3_edm_step import of3_edm_pre, of3_edm_post
                if use_edm_bulk:
                    of3_edm_pre(xl_buf, m_dev, nz_bulk_dev, meta_bulk_dev, xn_buf, xnm_buf, rl_buf, B, NP,
                                bulk=(step_idx_dev, st_meta, nproj_bulk_dev, st_nproj, 12))
                else:
                    of3_edm_pre(xl_buf, m_dev, st_nz, st_meta, xn_buf, xnm_buf, rl_buf, B, NP)
                si = self.dc.single(si_trunk_B, si_input_B, st_emb, s_tmask,
                                    cache=inv_cache,
                                    n_proj=st_nproj if st_nproj is not None else (st_emb if pre_nproj is not None else None))
                si_pad = pad_dim(si, act, n_token, n_tok_pad)
                if si_pad is not si:
                    ttnn.deallocate(si)
                o = self.dm.denoise_cross_fold(
                    rl_buf, si_pad, s_cl, s_plm, zij_B, s_amc,
                    idx_B, kidx_list, valid_B, mb_c, mean_B,
                    s_tpad, s_tcpad, NP, nb, n_token, n_tok_pad, inv_cache,
                    kidx_host=kidx_host, sp_meta=sp_meta, token_mask_host=tm_host_B)
                ttnn.deallocate(si_pad)
                if use_edm_bulk:
                    of3_edm_post(o, xn_buf, xnm_buf, m_dev, st_meta, xl_buf, B, NP,
                                 alg_upd=use_alg_upd, step_idx=step_idx_dev)
                else:
                    of3_edm_post(o, xn_buf, xnm_buf, m_dev, st_meta, xl_buf, B, NP, alg_upd=use_alg_upd)
                ttnn.deallocate(o)
                return
            inv_s, c_skip, c_out, inv_t, h = st_sc
            nz_rm = ttnn.reshape(st_nz, (B, NP, 3))
            nz_t = ttnn.to_layout(nz_rm, ttnn.TILE_LAYOUT)
            if nz_t.dtype != f32:
                nz = ttnn.typecast(nz_t, f32)
                ttnn.deallocate(nz_t)
            else:
                nz = nz_t
            mean = _matmul_f32(mrow_dev, xl_buf, ckc)                   # [B, 1, 3]
            xc = ttnn.subtract(xl_buf, mean)
            xr = _matmul_f32(xc, st_rt, ckc)                            # [B, NP, 3]
            xa = ttnn.add(xr, st_tr)
            xam = ttnn.multiply(xa, m_dev)
            xn = ttnn.add(xam, nz)
            xnm = ttnn.multiply(xn, m_dev)
            rl = ttnn.multiply(xnm, inv_s)
            rl_a = ttnn.typecast(rl, act) if act != f32 else rl
            for y in (mean, xc, xr, xa, xam, nz):
                ttnn.deallocate(y)
            if rl_a is not rl:
                ttnn.deallocate(rl)

            si = self.dc.single(si_trunk_B, si_input_B, st_emb, s_tmask,
                                cache=inv_cache,
                                n_proj=st_nproj if st_nproj is not None else (st_emb if pre_nproj is not None else None))
            si_pad = pad_dim(si, act, n_token, n_tok_pad)
            if si_pad is not si:
                ttnn.deallocate(si)
            o = self.dm.denoise_cross_fold(
                rl_a, si_pad, s_cl, s_plm, zij_B, s_amc,
                idx_B, kidx_list, valid_B, mb_c, mean_B,
                s_tpad, s_tcpad, NP, nb, n_token, n_tok_pad, inv_cache,
                kidx_host=kidx_host, sp_meta=sp_meta, token_mask_host=tm_host_B)
            ttnn.deallocate(si_pad); ttnn.deallocate(rl_a)

            ru = ttnn.typecast(o, f32) if o.dtype != f32 else o
            if ru is not o:
                ttnn.deallocate(o)
            if use_alg_upd:
                rum = ttnn.multiply(ru, m_dev)
                axn = ttnn.multiply(xnm, st_alpha)
                bru = ttnn.multiply(rum, st_beta)
                xnew = ttnn.add(axn, bru)
                ttnn.copy(xnew, xl_buf)
                for y in (ru, rum, axn, bru, xnew, xn, xnm):
                    ttnn.deallocate(y)
            else:
                a = ttnn.multiply(xnm, c_skip)
                b = ttnn.multiply(ru, c_out)
                xd0 = ttnn.add(a, b)
                xd = ttnn.multiply(xd0, m_dev)
                d0 = ttnn.subtract(xn, xd)
                d = ttnn.multiply(d0, inv_t)
                hd = ttnn.multiply(d, h)
                xnew = ttnn.add(xn, hd)
                ttnn.copy(xnew, xl_buf)
                for y in (ru, a, b, xd0, xd, d0, d, hd, xnew, xn, xnm):
                    ttnn.deallocate(y)

        stored_persist = reused
        unroll = max(1, int(os.environ.get("TT_BIO_OF3_TRACE_UNROLL", "1"))) if (use_edm_bulk and traced) else 1
        try:
            if unroll > 1:
                tau = 0
                if progress_fn:
                    progress_fn("diffusion", step=0, total=T)
                step()
                tau = 1
                if traced and tau + unroll <= T:
                    tid = ttnn.begin_trace_capture(dev, cq_id=0)
                    try:
                        for _ in range(unroll):
                            step()
                        ttnn.end_trace_capture(dev, tid, cq_id=0)
                    except Exception as e:
                        print(f"  [of3 diffusion] rollout_many unroll={unroll} trace capture failed, fallback unroll=1: {e}")
                        try:
                            ttnn.end_trace_capture(dev, tid, cq_id=0)
                        except Exception:
                            pass
                        ttnn.release_trace(dev, tid)
                        tid = None
                        unroll = 1
                while tau + unroll <= T and tid is not None:
                    if progress_fn:
                        progress_fn("diffusion", step=tau, total=T)
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                    tau += unroll
                while tau < T:
                    if progress_fn:
                        progress_fn("diffusion", step=tau, total=T)
                    step()
                    tau += 1
            else:
                for tau in range(T):
                    if progress_fn:
                        progress_fn("diffusion", step=tau, total=T)
                    stage(tau)
                    if tid is not None:
                        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                    else:
                        step()
                    if tid is None and traced and tau + 1 < T:
                        tid = ttnn.begin_trace_capture(dev, cq_id=0)
                        try:
                            step()
                            ttnn.end_trace_capture(dev, tid, cq_id=0)
                        except Exception as e:
                            print(f"  [of3 diffusion] rollout_many trace capture failed, eager: {e}")
                            try:
                                ttnn.end_trace_capture(dev, tid, cq_id=0)
                            except Exception:
                                pass
                            ttnn.release_trace(dev, tid)
                            tid = None
                            traced = False
            if persist_on and not reused and tid is not None:
                p_cache[p_key] = {"tid": tid, "bufs": bufs, "inv_cache": inv_cache}
                stored_persist = True
            xl_all = torch.Tensor(ttnn.to_torch(xl_buf)).float().reshape(B, NP, 3)
            out = [xl_all[k, :n_atoms[k]].clone() for k in range(B)]
        finally:
            for y in (meta_bulk_dev, nz_bulk_dev, step_idx_dev):
                if y is not None:
                    ttnn.deallocate(y)
            for grp in (rt_dev, tr_dev, nz_dev, meta_dev):
                if grp is not None:
                    for y in grp:
                        ttnn.deallocate(y)
            if not stored_persist:
                if tid is not None:
                    ttnn.release_trace(dev, tid)
                _free_cached(inv_cache.values())
                for name, y in bufs.items():
                    if y is None:
                        continue
                    if not persist_on and name in ("cl_pad_B", "plm_B", "amc_B", "tok_pad_B", "tok_col_pad_B", "tok_mask_B"):
                        continue
                    if isinstance(y, ttnn.Tensor):
                        ttnn.deallocate(y)
                    elif isinstance(y, (list, tuple)):
                        for z in y:
                            if isinstance(z, ttnn.Tensor):
                                ttnn.deallocate(z)
            if B > 1:
                for y in (si_trunk_B, si_input_B, zij_B, cl_pad_B, plm_B, amc_B,
                          valid_B, tok_mask_B, tok_pad_B, tok_col_pad_B):
                    ttnn.deallocate(y)
        return out

    @staticmethod
    def _pad_atoms_host(x, n_atom, NP):
        if NP > n_atom:
            x = torch.nn.functional.pad(x, (0, 0, 0, NP - n_atom))
        return x.unsqueeze(0)

