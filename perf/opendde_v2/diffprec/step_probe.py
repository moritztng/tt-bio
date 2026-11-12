"""One-step bisection of the radial bond error: the device token DiT against the same DiT in host float64.

Loaded into every interpreter by probe_site/sitecustomize.py (see step_probe.sh), the spawned fold worker included. At the sampling steps PROBE_STEPS names, sample 0's denoise runs
twice from the same x_noisy, t_hat and conditioning: once as shipped (device DiT) and once with the 24-block DiT on
the host in float64, everything else unchanged. Both denoised coordinate sets go to PROBE_OUT/step<k>.npz with the
atom->token map; step_grade.py splits their difference into a rigid per-token part and an intra-token rest by radius.
A radial rigid part of the size the final structures show means the DiT is the site; none means it is upstream or
downstream of it. Needs a host pair_z (TT_BIO_LEVERS without pz_device, e.g. none). Perf tool, engine untouched.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

import tt_bio.protenix as P

STEPS = {int(s) for s in os.environ.get("PROBE_STEPS", "100,150,180,195,199").split(",") if s}
OUT = os.environ["PROBE_OUT"]
# Fold arm: from this sampling step on, every denoise runs the engine's own fp32 host DiT (device_dit=False). If the
# finished structure loses its radial inter-residue error, the device DiT of those steps is the site.
HOST_DIT_FROM = int(os.environ.get("PROBE_HOST_DIT_FROM", "100000"))


def _dit_f64(D, a_h, s_h, pair_z, extra):
    nbk, hd, nh = D.DIT_BLOCKS, D.DIT_HEAD_DIM, D.DIT_N_HEADS
    NT = a_h.shape[0]
    g = lambda k: D._w["diffusion_transformer." + k].double()
    z_h = F.layer_norm(pair_z.double(), (pair_z.shape[-1],))

    def adaln(a, s, pre):
        an = F.layer_norm(a, (a.shape[-1],))
        sn = F.layer_norm(s, (s.shape[-1],)) * g(pre + "layernorm_s.weight")
        return (torch.sigmoid(F.linear(sn, g(pre + "linear_s.weight"), g(pre + "linear_s.bias"))) * an
                + F.linear(sn, g(pre + "linear_nobias_s.weight")))

    for b in range(nbk):
        A = f"blocks.{b}.attention_pair_bias."; C = f"blocks.{b}.conditioned_transition_block."
        bias = F.linear(F.layer_norm(z_h, (z_h.shape[-1],)) * g(A + "layernorm_z.weight"),
                        g(A + "linear_nobias_z.weight")).permute(2, 0, 1)
        if extra is not None:
            bias = bias + extra.double().unsqueeze(0)
        an = adaln(a_h, s_h, A + "layernorm_a.")
        Q = F.linear(an, g(A + "attention.linear_q.weight"), g(A + "attention.linear_q.bias")).reshape(NT, nh, hd).permute(1, 0, 2)
        K = F.linear(an, g(A + "attention.linear_k.weight")).reshape(NT, nh, hd).permute(1, 0, 2)
        V = F.linear(an, g(A + "attention.linear_v.weight")).reshape(NT, nh, hd).permute(1, 0, 2)
        o = torch.einsum("hij,hjd->hid", torch.softmax(torch.einsum("hid,hjd->hij", Q, K) / hd ** 0.5 + bias, -1), V)
        o = o.permute(1, 0, 2).reshape(NT, nh * hd) * torch.sigmoid(F.linear(an, g(A + "attention.linear_g.weight")))
        ao = torch.sigmoid(F.linear(s_h, g(A + "linear_a_last.weight"), g(A + "linear_a_last.bias"))) \
            * F.linear(o, g(A + "attention.linear_o.weight")) + a_h
        an2 = adaln(ao, s_h, C + "adaln.")
        bb = F.silu(F.linear(an2, g(C + "linear_nobias_a1.weight"))) * F.linear(an2, g(C + "linear_nobias_a2.weight"))
        a_h = torch.sigmoid(F.linear(s_h, g(C + "linear_s.weight"), g(C + "linear_s.bias"))) \
            * F.linear(bb, g(C + "linear_nobias_b.weight")) + ao
    return a_h


_ORIG = {"denoise": P.DiffusionModule.denoise, "denoise_traced": P.DiffusionModule.denoise_traced}


def _probe(name):
    def step(self, x_noisy, t_hat, cond):
        if self.__dict__.get("_probe_in"):                  # denoise_traced's own fallback to denoise
            return _ORIG[name](self, x_noisy, t_hat, cond)
        self._probe_in = True
        try:
            return _step(self, name, x_noisy, t_hat, cond)
        finally:
            self._probe_in = False
    return step


def _step(self, name, x_noisy, t_hat, cond):
    k = self.__dict__.setdefault("_probe_k", 0)
    self._probe_k = k + 1
    if k >= HOST_DIT_FROM:
        return _host_dit_step(self, x_noisy, t_hat, cond)
    out = _ORIG[name](self, x_noisy, t_hat, cond)
    if k not in STEPS or cond.get("pair_z") is None:
        return out
    try:
        _compare(self, k, x_noisy, t_hat, cond, out)
    except Exception:                                       # a probe bug must not cost the fold its window
        import traceback
        print(f"PROBE step {k} FAILED\n{traceback.format_exc()}", flush=True)
    return out


def _host_dit_step(self, x_noisy, t_hat, cond):
    if "dit_biases" not in cond:                            # fp32 host pair biases, built once per fold
        cond["dit_biases"] = self._dit_pair_biases(cond["pair_z"].float(), cond.get("structural_pair_attn_bias"))
    keep_dd, self.device_dit = self.device_dit, False
    try:
        return _ORIG["denoise"](self, x_noisy, t_hat, cond)
    finally:
        self.device_dit = keep_dd


def _compare(self, k, x_noisy, t_hat, cond, out):
    x0 = x_noisy[:1]
    plain = _ORIG["denoise"]
    dev = plain(self, x0, t_hat, cond)                      # device DiT, untraced, sample 0
    keep_dd = self.device_dit
    extra = cond.get("structural_pair_attn_bias")
    self.device_dit = False
    self._token_dit = lambda a, s, biases, NT: _dit_f64(self, a.double(), s.double(), cond["pair_z"], extra).float()
    hold = cond.pop("dit_biases", None)
    cond["dit_biases"] = [None]                             # truthy: skip the fp32 host bias build
    try:
        ref = plain(self, x0, t_hat, cond)
    finally:
        self.device_dit = keep_dd
        del self._token_dit
        cond.pop("dit_biases")
        if hold is not None:
            cond["dit_biases"] = hold
    S = cond["S"].float()
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, f"step{k}.npz"), x_noisy=x0[0].double().numpy(), t_hat=float(t_hat.reshape(-1)[0]),
             dev=dev[0].double().numpy(), ref=ref[0].double().numpy(), out=out[0].double().numpy(),
             a2t=S.argmax(1).numpy(), has_tok=(S.sum(1) > 0).numpy())
    print(f"PROBE step {k} t_hat {float(t_hat.reshape(-1)[0]):.4f} saved", flush=True)


P.DiffusionModule.denoise = _probe("denoise")
P.DiffusionModule.denoise_traced = _probe("denoise_traced")
