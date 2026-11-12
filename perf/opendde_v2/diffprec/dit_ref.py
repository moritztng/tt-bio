"""The Protenix-family 24-block token DiT in float64, with an optional rounding hook to model a device format.

The reference step_probe.py compares the device DiT against, and dit_emul.py replays card-free on captured inputs.
The pair-bias path stays float64 under rounding: it is built from pair_z, which carries no absolute position.
"""
import torch
import torch.nn.functional as F


def dit(D, a_h, s_h, pair_z, extra, rnd=None, softmax=None, recentre=False, res=None):
    """D carries DIT_BLOCKS, DIT_HEAD_DIM, DIT_N_HEADS and _w. rnd, if given, rounds every stored tensor (weights,
    linear outputs, layer norms, the residual stream) to a device format; accumulation stays float64. softmax, if
    given, replaces the attention's float64 softmax over the last axis (to model a device normalisation). recentre adds
    (1 - P1) v_i to P V with P the probabilities as used: the error left is sum_j dp_ij (v_j - v_i). res, if given,
    rounds the residual stream (a_h, ao: the gated adds and the layer norms' inputs) instead of rnd, which then covers
    only the branch compute: res=fp32 with rnd=bf16 is the narrowed DiT, fp32 where absolute position lives."""
    nbk, hd, nh = D.DIT_BLOCKS, D.DIT_HEAD_DIM, D.DIT_N_HEADS
    NT = a_h.shape[0]
    r = rnd or (lambda t: t)
    rr = res or r
    g = lambda k: r(D._w["diffusion_transformer." + k].double())  # noqa: E731
    lin = lambda x, w, b=None: r(F.linear(x, g(w), g(b) if b else None))  # noqa: E731
    ln = lambda x: r(F.layer_norm(x, (x.shape[-1],)))  # noqa: E731
    g64 = lambda k: D._w["diffusion_transformer." + k].double()  # noqa: E731
    z_h = F.layer_norm(pair_z.double(), (pair_z.shape[-1],))

    def adaln(a, s, pre):
        an = ln(a)
        sn = r(ln(s) * g(pre + "layernorm_s.weight"))
        return r(torch.sigmoid(lin(sn, pre + "linear_s.weight", pre + "linear_s.bias")) * an
                 + lin(sn, pre + "linear_nobias_s.weight"))

    for b in range(nbk):
        A = f"blocks.{b}.attention_pair_bias."; C = f"blocks.{b}.conditioned_transition_block."
        bias = F.linear(F.layer_norm(z_h, (z_h.shape[-1],)) * g64(A + "layernorm_z.weight"),
                        g64(A + "linear_nobias_z.weight")).permute(2, 0, 1)
        if extra is not None:
            bias = bias + extra.double().unsqueeze(0)
        an = adaln(a_h, s_h, A + "layernorm_a.")
        Q = lin(an, A + "attention.linear_q.weight", A + "attention.linear_q.bias").reshape(NT, nh, hd).permute(1, 0, 2)
        K = lin(an, A + "attention.linear_k.weight").reshape(NT, nh, hd).permute(1, 0, 2)
        V = lin(an, A + "attention.linear_v.weight").reshape(NT, nh, hd).permute(1, 0, 2)
        P = (softmax or (lambda x: torch.softmax(x, -1)))(torch.einsum("hid,hjd->hij", Q, K) / hd ** 0.5 + bias)
        o = torch.einsum("hij,hjd->hid", P, V)
        if recentre:
            o = o + (1.0 - P.sum(-1, keepdim=True)) * V
        o = r(o)
        o = r(o.permute(1, 0, 2).reshape(NT, nh * hd) * torch.sigmoid(lin(an, A + "attention.linear_g.weight")))
        ao = rr(torch.sigmoid(lin(s_h, A + "linear_a_last.weight", A + "linear_a_last.bias"))
              * lin(o, A + "attention.linear_o.weight") + a_h)
        an2 = adaln(ao, s_h, C + "adaln.")
        bb = r(F.silu(lin(an2, C + "linear_nobias_a1.weight")) * lin(an2, C + "linear_nobias_a2.weight"))
        a_h = rr(torch.sigmoid(lin(s_h, C + "linear_s.weight", C + "linear_s.bias"))
               * lin(bb, C + "linear_nobias_b.weight") + ao)
    return a_h
