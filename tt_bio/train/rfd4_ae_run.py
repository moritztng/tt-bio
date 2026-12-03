"""Full RFD4-Proteina autoencoder (encoder + decoder) training loop on Tenstorrent devices.

Tapes the production ``tt_bio.rfd4.autoencoder.AEHalf`` blocks in place (no taped twin),
computes the upstream float64 VAE + all-atom reconstruction + sequence CE + atom-presence BCE
objective (tt_bio.train.rfd4_ae_objective), steps with device-resident ``DeviceOptimizer``
(or optional host-master fallback), enforces all-trainable-params gradient coverage (with
derived shift-invariant exemptions), and supports bit-exact checkpoint/resume + ZeRO-1/SPMD DP.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from ..rfd4 import ae_fold as AF
from ..token_axis import TILE, bucketed_width
from . import rfd4_ae_objective as ae_obj

__all__ = [
    "DEVICE_PARAM_KEYS",
    "DERIVED_EXEMPT_SUFFIXES",
    "AETrainer",
    "main",
]

#: Device parameters in each ``AEHalf`` transformer block.
DEVICE_PARAM_KEYS = (
    "ln1_w", "ln1_b", "node_w", "node_b", "q_ln_w", "q_ln_b", "k_ln_w", "k_ln_b",
    "ln2_w", "ln2_b", "q", "q_b", "k", "k_b", "v", "v_b", "g", "g_b", "o", "o_b",
    "w1a", "w1g", "w2",
)

#: Derived mathematically zero-gradient parameters: ``k_ln_b`` is a constant added to all keys
#: before softmax, and softmax is shift-invariant (``softmax(q.(k + b)) == softmax(q.k)``).
DERIVED_EXEMPT_SUFFIXES = (".k_ln_b",)

_BF16_KEYS = frozenset({"q", "k", "v", "g", "o", "w1a", "w1g", "w2"})


def _is_exempt(name: str) -> bool:
    return any(name.endswith(s) for s in DERIVED_EXEMPT_SUFFIXES)


def _tensor_digest(masters: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(masters):
        h.update(k.encode("utf-8"))
        h.update(np.ascontiguousarray(masters[k], dtype=np.float32).tobytes())
    return h.hexdigest()


class AETrainer:
    """End-to-end RFD4 autoencoder trainer (encoder + decoder) on a TT device."""

    def __init__(
        self,
        folded_enc: dict,
        folded_dec: dict,
        *,
        lr: float = 1e-4,
        optimizer: str = "muon",
        kl_weight: float = 1e-4,
        struct_type: str = "l2",
        balanced_fraction: float = 0.25,
        resident: bool = True,
        bf16_mixed: bool = True,
        shard_rank: int = 0,
        shard_world: int = 1,
    ):
        import ttnn
        from ..rfd4.autoencoder import AEHalf
        from .device_optim import DeviceOptimizer

        self.tab = AF.tables()
        self.ram = self.tab["atom_mask"].numpy()
        self.enc_emb = folded_enc.get("emb", {})
        self.dec_emb = folded_dec.get("emb", {})
        self.enc = AEHalf(folded_enc)
        self.dec = AEHalf(folded_dec)
        self.device = self.enc.device
        self.kl_weight = float(kl_weight)
        self.struct_type = str(struct_type)
        self.balanced_fraction = float(balanced_fraction)
        self.resident = bool(resident)
        self.bf16_mixed = bool(bf16_mixed)
        self.step_idx = 0
        self.lr = float(lr)
        self.optimizer_name = str(optimizer)
        self.clip_norm = float(ae_obj.UPDATE_RULE["gradient_clip_val"])

        if self.bf16_mixed:
            ckc = ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=True,
            )
            for half in (self.enc, self.dec):
                half._train_dtype = ttnn.bfloat16
                half._train_ckc = ckc
                half._train_sdpa = True

        self._dev_locs: dict[str, tuple[str, int, str]] = {}
        self._edge_dev: dict[str, object] = {}
        for part, half in (("encoder", self.enc), ("decoder", self.dec)):
            for li, L in enumerate(half.layers):
                for k in DEVICE_PARAM_KEYS:
                    self._dev_locs[f"{part}.L{li}.{k}"] = (part, li, k)

        if self.resident:
            init_dev: dict[str, object] = {}
            for part, half in (("encoder", self.enc), ("decoder", self.dec)):
                init_dev[f"{part}.in_w"] = ttnn.from_torch(
                    half.in_w.detach().cpu().float().contiguous(),
                    dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device,
                )
                init_dev[f"{part}.head_w"] = ttnn.from_torch(
                    half.head_w.detach().cpu().float().contiguous(),
                    dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device,
                )
                init_dev[f"{part}.head_b"] = ttnn.from_torch(
                    half.head_b.detach().cpu().float().reshape(1, -1).contiguous(),
                    dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device,
                )
                for li, L in enumerate(half.layers):
                    for k in DEVICE_PARAM_KEYS:
                        init_dev[f"{part}.L{li}.{k}"] = L[k]
            self.dev_opt = DeviceOptimizer(
                init_dev,
                self.device,
                lr=self.lr,
                clip_norm=self.clip_norm,
                ema_decay=None,
                shard_rank=shard_rank,
                shard_world=shard_world,
            )
            self._param_names = tuple(self.dev_opt.master.keys())
            self._grad_hits: dict[str, int] = {k: 0 for k in self._param_names}
            self._sync_dev_weights_from_master()
            self._masters_dict: Optional[dict[str, np.ndarray]] = None
        else:
            self.dev_opt = None
            self.masters: dict[str, np.ndarray] = {}
            for part, half in (("encoder", self.enc), ("decoder", self.dec)):
                self.masters[f"{part}.in_w"] = half.in_w.detach().cpu().float().numpy().copy()
                self.masters[f"{part}.head_w"] = half.head_w.detach().cpu().float().numpy().copy()
                self.masters[f"{part}.head_b"] = half.head_b.detach().cpu().float().numpy().copy()
                for li, L in enumerate(half.layers):
                    for k in DEVICE_PARAM_KEYS:
                        name = f"{part}.L{li}.{k}"
                        self.masters[name] = ttnn.to_torch(L[k]).float().numpy().copy()
            self._param_names = tuple(self.masters.keys())
            self._m: dict[str, np.ndarray] = {k: np.zeros_like(v, dtype=np.float32) for k, v in self.masters.items()}
            self._v: dict[str, np.ndarray] = {k: np.zeros_like(v, dtype=np.float32) for k, v in self.masters.items()}
            self._grad_hits = {k: 0 for k in self._param_names}

    @property
    def masters(self) -> dict[str, np.ndarray]:
        if not self.resident:
            return self._host_masters
        return self._export_masters_numpy()

    @masters.setter
    def masters(self, val: dict[str, np.ndarray]) -> None:
        self._host_masters = val

    def _export_masters_numpy(self) -> dict[str, np.ndarray]:
        import ttnn

        if not self.resident:
            return self.masters
        out: dict[str, np.ndarray] = {}
        for k, t in self.dev_opt.master.items():
            arr = ttnn.to_torch(t).float().numpy().copy()
            if k.endswith(".head_b") and arr.ndim == 2 and arr.shape[0] == 1:
                arr = arr.reshape(-1)
            out[k] = arr
        return out

    def _sync_dev_weights_from_master(self) -> None:
        import ttnn

        w_dt = ttnn.bfloat16 if self.bf16_mixed else ttnn.float32
        for name, (part, li, k) in self._dev_locs.items():
            half = self.enc if part == "encoder" else self.dec
            m = self.dev_opt.master[name]
            old = half.layers[li][k]
            target_dt = ttnn.bfloat16 if k in _BF16_KEYS else ttnn.float32
            if target_dt == ttnn.bfloat16:
                half.layers[li][k] = ttnn.typecast(m, ttnn.bfloat16)
            else:
                half.layers[li][k] = m
            if old is not m and old is not half.layers[li][k]:
                try:
                    ttnn.deallocate(old)
                except Exception:
                    pass
        for part in ("encoder", "decoder"):
            for key in ("in_w", "head_w", "head_b"):
                name = f"{part}.{key}"
                m = self.dev_opt.master[name]
                old = self._edge_dev.get(name)
                if key in ("in_w", "head_w") and w_dt == ttnn.bfloat16:
                    self._edge_dev[name] = ttnn.typecast(m, ttnn.bfloat16)
                else:
                    self._edge_dev[name] = m
                if old is not None and old is not m and old is not self._edge_dev[name]:
                    try:
                        ttnn.deallocate(old)
                    except Exception:
                        pass

    def _sync_masters_to_device(self) -> None:
        import ttnn

        if self.resident:
            self._sync_dev_weights_from_master()
            return
        self.enc.in_w = torch.from_numpy(self.masters["encoder.in_w"]).float().contiguous()
        self.enc.head_w = torch.from_numpy(self.masters["encoder.head_w"]).float().contiguous()
        self.enc.head_b = torch.from_numpy(self.masters["encoder.head_b"]).float().contiguous()
        self.dec.in_w = torch.from_numpy(self.masters["decoder.in_w"]).float().contiguous()
        self.dec.head_w = torch.from_numpy(self.masters["decoder.head_w"]).float().contiguous()
        self.dec.head_b = torch.from_numpy(self.masters["decoder.head_b"]).float().contiguous()

        for name, (part, li, k) in self._dev_locs.items():
            half = self.enc if part == "encoder" else self.dec
            dt = ttnn.bfloat16 if k in _BF16_KEYS else ttnn.float32
            t = torch.from_numpy(self.masters[name]).float().contiguous()
            half.layers[li][k] = ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=self.device)

    def _run_half_taped_resident(
        self,
        half,
        part: str,
        feats: torch.Tensor,
        attend: torch.Tensor,
        att_dev,
        bias_dev,
        *,
        need_d_feats: bool,
        on_head_out: Callable[[torch.Tensor], tuple[torch.Tensor, dict]],
    ) -> tuple[dict, dict[str, object], Optional[torch.Tensor]]:
        """Run one taped AEHalf wholly on device (in_w + blocks + head_w/head_b)."""
        import ttnn
        from .. import autograd as ag

        B, N, F = feats.shape
        Np = bucketed_width(N, TILE)
        dt = ttnn.bfloat16 if self.bf16_mixed else ttnn.float32

        feats_pad = torch.zeros(B, Np, F, dtype=torch.float32)
        feats_pad[:, :N] = feats.detach().float()
        feats_dev = ttnn.from_torch(feats_pad.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=self.device)

        saved_raw = [dict(L) for L in half.layers]
        grads: dict[str, object] = {}

        with ag.tape():
            f_p = ag.parameter(feats_dev) if need_d_feats else feats_dev
            in_w_p = ag.parameter(self._edge_dev[f"{part}.in_w"])
            head_w_p = ag.parameter(self._edge_dev[f"{part}.head_w"])
            head_b_p = ag.parameter(self._edge_dev[f"{part}.head_b"])

            wrapped = []
            for li, L in enumerate(half.layers):
                wL = dict(L)
                for k in DEVICE_PARAM_KEYS:
                    wL[k] = ag.parameter(L[k])
                wrapped.append(wL)
            half.layers = wrapped
            try:
                raw_head_dev = half.forward_full_taped(
                    f_p, in_w_p, att_dev, bias_dev, head_w_p, head_b_p, dt
                )

                raw_head_host = ttnn.to_torch(raw_head_dev.value).float()[:, :N]
                d_raw_host, aux = on_head_out(raw_head_host)

                H = d_raw_host.shape[-1]
                d_raw_pad = torch.zeros(B, Np, H, dtype=torch.float32)
                d_raw_pad[:, :N] = d_raw_host.detach().float()
                d_raw_dev = ttnn.from_torch(
                    d_raw_pad.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device
                )

                ag.backward([raw_head_dev], [d_raw_dev])

                d_feats = ttnn.to_torch(f_p.grad).float()[:, :N] if need_d_feats else None
                for nm, p_node in (
                    (f"{part}.in_w", in_w_p),
                    (f"{part}.head_w", head_w_p),
                    (f"{part}.head_b", head_b_p),
                ):
                    g = p_node.grad
                    if g is None:
                        raise RuntimeError(f"Missing device gradient for {nm}")
                    grads[nm] = ttnn.typecast(g, ttnn.float32) if g.dtype != ttnn.float32 else g

                for li, wL in enumerate(wrapped):
                    for k in DEVICE_PARAM_KEYS:
                        g = wL[k].grad
                        if g is None:
                            raise RuntimeError(f"Missing device gradient for {part}.L{li}.{k}")
                        grads[f"{part}.L{li}.{k}"] = (
                            ttnn.typecast(g, ttnn.float32) if g.dtype != ttnn.float32 else g
                        )
            finally:
                half.layers = saved_raw
                ag.release_pins()

        try:
            ttnn.deallocate(feats_dev)
        except Exception:
            pass
        return aux, grads, d_feats

    def _run_half_taped(
        self,
        half,
        part: str,
        feats: torch.Tensor,
        attend: torch.Tensor,
        bias_dev,
        *,
        on_head_out: Callable[[torch.Tensor], tuple[torch.Tensor, dict]],
    ) -> tuple[dict, dict[str, np.ndarray], torch.Tensor]:
        """Run one taped AEHalf (host in_w -> device blocks -> host head) and backprop."""
        import ttnn
        from .. import autograd as ag

        B, N, _ = feats.shape
        Np = bucketed_width(N, TILE)
        att_f = attend[..., None].float()

        in_w_t = torch.from_numpy(self.masters[f"{part}.in_w"]).float().requires_grad_(True)
        feats_t = feats.detach().float().requires_grad_(True)
        x_valid = (feats_t @ in_w_t) * att_f
        x_pad = torch.zeros(B, Np, AF.D, dtype=torch.float32)
        x_pad[:, :N] = x_valid.detach()

        x_dev = ttnn.from_torch(x_pad.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
        saved_raw = [dict(L) for L in half.layers]
        grads: dict[str, np.ndarray] = {}

        with ag.tape():
            x_p = ag.parameter(x_dev)
            wrapped = []
            for li, L in enumerate(half.layers):
                wL = dict(L)
                for k in DEVICE_PARAM_KEYS:
                    wL[k] = ag.parameter(L[k])
                wrapped.append(wL)
            half.layers = wrapped
            try:
                out_dev = half.forward_blocks(x_p, bias_dev)
                out_host = ttnn.to_torch(out_dev.value).float()[:, :N].detach().requires_grad_(True)

                head_w_t = torch.from_numpy(self.masters[f"{part}.head_w"]).float().requires_grad_(True)
                head_b_t = torch.from_numpy(self.masters[f"{part}.head_b"]).float().requires_grad_(True)
                raw_head = AF._ln(out_host) @ head_w_t + head_b_t

                d_raw_head, aux = on_head_out(raw_head)
                raw_head.backward(d_raw_head)

                grads[f"{part}.head_w"] = head_w_t.grad.detach().cpu().numpy().copy()
                grads[f"{part}.head_b"] = head_b_t.grad.detach().cpu().numpy().copy()

                d_out_pad = torch.zeros(B, Np, AF.D, dtype=torch.float32)
                d_out_pad[:, :N] = out_host.grad.detach()
                d_out_dev = ttnn.from_torch(
                    d_out_pad.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device
                )
                ag.backward([out_dev], [d_out_dev])

                d_x_pad = ttnn.to_torch(x_p.grad).float()[:, :N]
                for li, wL in enumerate(wrapped):
                    for k in DEVICE_PARAM_KEYS:
                        if wL[k].grad is None:
                            raise RuntimeError(f"Missing device gradient for {part}.L{li}.{k}")
                        grads[f"{part}.L{li}.{k}"] = ttnn.to_torch(wL[k].grad).float().numpy().copy()
            finally:
                half.layers = saved_raw
                ag.release_pins()

        x_valid.backward(d_x_pad)
        grads[f"{part}.in_w"] = in_w_t.grad.detach().cpu().numpy().copy()
        d_feats = feats_t.grad.detach()
        return aux, grads, d_feats

    def _apply_optimizer(self, grads: dict[str, np.ndarray]) -> float:
        self.step_idx += 1
        t = self.step_idx
        b1, b2, eps = 0.9, 0.999, 1e-8

        sq = sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values())
        gnorm = float(np.sqrt(sq))
        scale = min(1.0, self.clip_norm / max(gnorm, 1e-12))

        for name, g in grads.items():
            if float(np.max(np.abs(g))) > 0.0:
                self._grad_hits[name] += 1
            gs = (g * scale).astype(np.float32)
            m = self._m[name] = b1 * self._m[name] + (1.0 - b1) * gs
            v = self._v[name] = b2 * self._v[name] + (1.0 - b2) * (gs * gs)
            m_hat = m / (1.0 - b1 ** t)
            v_hat = v / (1.0 - b2 ** t)
            self.masters[name] = self.masters[name] - self.lr * m_hat / (np.sqrt(v_hat) + eps)

        self._sync_masters_to_device()
        return gnorm

    def step(
        self,
        batch: dict,
        *,
        enc_feats: Optional[torch.Tensor] = None,
        dec_feats_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        noise: Optional[torch.Tensor] = None,
        corrupt_grad_param: Optional[str] = None,
        compute_digest: bool = True,
        reduce_fn=None,
        norm_reduce_fn=None,
        gather_fn=None,
    ) -> dict:
        """Run one full encoder -> latent -> decoder -> loss -> backward -> optimizer step."""
        import ttnn
        from .. import autograd as ag

        attend, emit = AF.ae_masks(batch)
        B, N = attend.shape
        Np = bucketed_width(N, TILE)
        att_pad = torch.zeros(B, Np, dtype=torch.bool)
        att_pad[:, :N] = attend
        bias_dt = ttnn.bfloat16 if self.bf16_mixed else ttnn.float32
        bias = AF.key_bias(att_pad, torch.float32).expand(B, AF.HEADS, Np, Np).contiguous()
        bias_dev = ttnn.from_torch(bias, dtype=bias_dt, layout=ttnn.TILE_LAYOUT, device=self.device)
        att_dev = None
        if self.resident:
            att_dev = ttnn.from_torch(
                att_pad[..., None].float().contiguous(),
                dtype=bias_dt, layout=ttnn.TILE_LAYOUT, device=self.device,
            )

        if enc_feats is None:
            enc_feats = AF.encoder_features(batch, self.enc_emb).float()
        if noise is None:
            g = torch.Generator().manual_seed(0xAE0000 + self.step_idx)
            noise = torch.randn(B, N, AF.LATENT, generator=g, dtype=torch.float32)

        em = emit[..., None].float()
        ca_nm = (
            batch["ca_coors_nm"].float()
            if "ca_coors_nm" in batch
            else (batch["coords"].float() / 10.0)[..., 1, :]
        )
        batch_np = {
            k: (v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v))
            for k, v in batch.items()
        }

        ag.install()
        try:
            dec_holder: dict = {}

            def _enc_head_and_dec(raw_enc: torch.Tensor):
                mean, log_scale = (raw_enc * em).chunk(2, -1)
                z = (mean + noise * torch.exp(log_scale)) * em
                z_det = z.detach().requires_grad_(True)

                if dec_feats_fn is not None:
                    dec_feats = dec_feats_fn(z_det)
                else:
                    b_dec = dict(batch)
                    b_dec["z_latent"] = z_det
                    b_dec["ca_coors_nm"] = ca_nm
                    dec_feats = AF.decoder_features(b_dec, self.dec_emb, self.tab["mask_token"]).float()

                def _dec_head(raw_dec: torch.Tensor):
                    s = AF.HEAD_SLICES
                    logits = raw_dec[..., s["logits"][0]:s["logits"][1]] * em
                    coords_rel = raw_dec[..., s["coords"][0]:s["coords"][1]] * em
                    presence = raw_dec[..., s["presence"][0]:s["presence"][1]]
                    if "token_type" in batch:
                        allowed = self.tab["allowed"][batch["token_type"].long()] | ~emit[..., None]
                        logits_masked = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
                    else:
                        logits_masked = logits
                    c = coords_rel.reshape(B, N, 37, 3).clone()
                    c[..., 1, :] = 0.0
                    coors_nm = (c + ca_nm[:, :, None, :]) * emit[..., None, None]

                    outputs_np = {
                        "mean": mean.detach().cpu().numpy(),
                        "log_scale": log_scale.detach().cpu().numpy(),
                        "coors_nm": coors_nm.detach().cpu().numpy(),
                        "seq_logits": logits_masked.detach().cpu().numpy(),
                        "atom_presence_logits": presence.detach().cpu().numpy(),
                    }
                    total, losses, obj_grads = ae_obj.rfd4_ae_loss(
                        outputs_np,
                        batch_np,
                        self.ram,
                        kl_weight=self.kl_weight,
                        struct_type=self.struct_type,
                        balanced_fraction=self.balanced_fraction,
                    )
                    dec_holder["total"] = total
                    dec_holder["losses"] = {k: float(v.mean()) for k, v in losses.items()}
                    dec_holder["obj_grads"] = obj_grads

                    d_raw = torch.zeros_like(raw_dec)
                    d_logits = torch.from_numpy(obj_grads["seq_logits"]).float()
                    if "token_type" in batch:
                        d_logits = d_logits * allowed.float()
                    d_raw[..., s["logits"][0]:s["logits"][1]] = d_logits * em

                    d_coors = torch.from_numpy(obj_grads["coors_nm"]).float() * emit[..., None, None].float()
                    d_coors[..., 1, :] = 0.0
                    d_raw[..., s["coords"][0]:s["coords"][1]] = d_coors.reshape(B, N, 111) * em

                    d_raw[..., s["presence"][0]:s["presence"][1]] = (
                        torch.from_numpy(obj_grads["atom_presence_logits"]).float()
                    )
                    return d_raw, {}

                if self.resident:
                    _, dec_grads, d_dec_feats = self._run_half_taped_resident(
                        self.dec, "decoder", dec_feats, attend, att_dev, bias_dev,
                        need_d_feats=True, on_head_out=_dec_head,
                    )
                else:
                    _, dec_grads, d_dec_feats = self._run_half_taped(
                        self.dec, "decoder", dec_feats, attend, bias_dev, on_head_out=_dec_head
                    )
                dec_holder["dec_grads"] = dec_grads

                dec_feats.backward(d_dec_feats)
                d_z = z_det.grad.detach() * em

                obj_grads = dec_holder["obj_grads"]
                d_mean = torch.from_numpy(obj_grads["mean"]).float() + d_z
                d_log_scale = (
                    torch.from_numpy(obj_grads["log_scale"]).float()
                    + d_z * noise * torch.exp(log_scale.detach())
                )
                d_raw_enc = torch.cat([d_mean, d_log_scale], dim=-1) * em
                return d_raw_enc, {}

            if self.resident:
                _, enc_grads, _ = self._run_half_taped_resident(
                    self.enc, "encoder", enc_feats, attend, att_dev, bias_dev,
                    need_d_feats=False, on_head_out=_enc_head_and_dec,
                )
            else:
                _, enc_grads, _ = self._run_half_taped(
                    self.enc, "encoder", enc_feats, attend, bias_dev, on_head_out=_enc_head_and_dec
                )
        finally:
            ag.uninstall()
            try:
                ttnn.deallocate(bias_dev)
                if att_dev is not None:
                    ttnn.deallocate(att_dev)
            except Exception:
                pass

        all_grads = {**enc_grads, **dec_holder["dec_grads"]}
        if self.resident:
            if corrupt_grad_param is not None:
                old_g = all_grads[corrupt_grad_param]
                all_grads[corrupt_grad_param] = ttnn.zeros_like(old_g)
                try:
                    ttnn.deallocate(old_g)
                except Exception:
                    pass
            self.step_idx += 1
            self.dev_opt.step(
                all_grads,
                reduce_fn=reduce_fn,
                norm_reduce_fn=norm_reduce_fn,
                gather_fn=gather_fn,
                free_grads=True,
            )
            dead = self.dev_opt.last_dead_grads
            for nm in self._param_names:
                if nm not in dead:
                    self._grad_hits[nm] += 1
            self._sync_dev_weights_from_master()
            gnorm = float(self.dev_opt.last_grad_norm)
            digest = _tensor_digest(self._export_masters_numpy()) if compute_digest else ""
        else:
            if corrupt_grad_param is not None:
                all_grads[corrupt_grad_param] = np.zeros_like(all_grads[corrupt_grad_param])
            gnorm = self._apply_optimizer(all_grads)
            digest = _tensor_digest(self.masters) if compute_digest else ""

        return {
            "step": self.step_idx,
            "loss": dec_holder["total"],
            "grad_norm": gnorm,
            "terms": dec_holder["losses"],
            "digest": digest,
        }

    def assert_every_param_trained(self) -> list[str]:
        """Assert every non-exempt trainable parameter received a non-zero gradient."""
        dead = [k for k, hits in self._grad_hits.items() if hits == 0 and not _is_exempt(k)]
        if dead:
            raise AssertionError(f"{len(dead)} trainable parameters received zero gradients: {dead[:8]}")
        return sorted(k for k in self._grad_hits if _is_exempt(k))

    def save_checkpoint(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if self.resident:
            torch.save(
                {
                    "step_idx": self.step_idx,
                    "resident": True,
                    "opt_state": self.dev_opt.state_dict(),
                    "host_master": self.dev_opt.host_master(),
                    "state_families": self.dev_opt.state_families(),
                    "grad_hits": self._grad_hits,
                },
                p,
            )
        else:
            torch.save(
                {
                    "step_idx": self.step_idx,
                    "resident": False,
                    "masters": self.masters,
                    "m": self._m,
                    "v": self._v,
                    "grad_hits": self._grad_hits,
                },
                p,
            )
        return p

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.step_idx = int(ckpt["step_idx"])
        self._grad_hits = dict(ckpt["grad_hits"])
        if self.resident:
            self.dev_opt.load_host_state(ckpt["host_master"], ckpt["state_families"])
            self.dev_opt.load_state_dict(ckpt["opt_state"])
            self._sync_dev_weights_from_master()
        else:
            self.masters = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in ckpt["masters"].items()}
            self._m = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in ckpt["m"].items()}
            self._v = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in ckpt["v"].items()}
            self._sync_masters_to_device()


def main(argv: Optional[list[str]] = None, on_step: Optional[Callable[[dict], None]] = None) -> int:
    """CLI entry point invoked by ``tt_bio.train.rfd4_ae_tier0``."""
    import argparse

    ap = argparse.ArgumentParser(prog="rfd4_ae_run")
    ap.add_argument("--batch", required=True, help="Comma-separated .pt/.npz batch files")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--checkpoint", default="", help="RFD4 AE .ckpt path")
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--no-resident", action="store_true", help="Use host-master fallback")
    ap.add_argument("--fp32", action="store_true", help="Disable bf16 mixed precision")
    ap.add_argument("--no-digest", action="store_true", help="Skip per-step host master digest")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [Path(x) for x in args.batch.split(",") if x]

    if not args.checkpoint:
        raise ValueError("--checkpoint is required to load RFD4 AE weights")
    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    trainer = AETrainer(
        AF.fold(sd, "encoder", torch.float32),
        AF.fold(sd, "decoder", torch.float32),
        lr=args.lr,
        resident=not args.no_resident,
        bf16_mixed=not args.fp32,
    )
    if args.resume:
        trainer.load_checkpoint(args.resume)

    for s in range(args.steps):
        bpath = files[s % len(files)]
        batch = torch.load(bpath, map_location="cpu", weights_only=False) if bpath.suffix == ".pt" else dict(np.load(bpath))
        row = trainer.step(batch, compute_digest=not args.no_digest)
        if on_step is not None:
            on_step(row)
        print(json.dumps(row), flush=True)
        if args.save_every and (trainer.step_idx % args.save_every == 0):
            trainer.save_checkpoint(out_dir / f"step_{trainer.step_idx:06d}.pt")
    return 0
