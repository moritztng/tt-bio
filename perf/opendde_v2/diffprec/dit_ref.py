"""The Protenix-family 24-block token DiT in float64, with optional rounding hooks to model a device format.

The reference step_probe.py compares the device DiT against, and dit_emul.py / diffcost's dit_narrow.py replay card-free
on captured inputs. The pair-bias path stays float64 under `rnd`: it is built from pair_z, which carries no absolute
position. The `z` and `bias` sites round it only when named in `sites`.
"""
import torch
import torch.nn.functional as F

# Where a stored tensor is rounded. `sites` maps any of these to a rounding function; the rest take `rnd`.
#   w    weights                      act  each adaLN's output (q/k/v, gate and swiglu input)
#   qkv  q, k, v                      o    the attention output (after the recentre)
#   mid  o * gate and the swiglu product   out  the two output projections (W_o, linear_nobias_b)
#   s    the s-path terms (adaLN scale/shift, sigmoid gates)   res  the residual stream (the gated adds)
#   q    q once more, as the score matmul reads it    p    the probabilities as the PV matmul reads them
#   z    the stored pair: pair_z, its LN (the DiT's z input) and each block's LN of it   bias  each block's pair bias
SITES = ("w", "act", "qkv", "o", "mid", "out", "s", "res", "q", "p")
PAIR_SITES = ("z", "bias")


def dit(D, a_h, s_h, pair_z, extra, rnd=None, softmax=None, recentre=False, sites=None):
    """D carries DIT_BLOCKS, DIT_HEAD_DIM, DIT_N_HEADS and _w. rnd, if given, rounds every stored tensor to a device
    format; accumulation stays float64. sites overrides rnd per site (SITES). softmax, if given, replaces the
    attention's float64 softmax over the last axis (to model a device normalisation). recentre adds (1 - P1) v_i to
    P V with P the probabilities as used: the error left is sum_j dp_ij (v_j - v_i). recentre="scale" multiplies P V
    by (2 - P1) instead, first order in 1 - P1 of dividing by P1: the error left is sum_j dp_ij (v_j - o_i)."""
    nbk, hd, nh = D.DIT_BLOCKS, D.DIT_HEAD_DIM, D.DIT_N_HEADS
    NT = a_h.shape[0]
    ident = lambda t: t  # noqa: E731
    R = {k: (sites or {}).get(k, rnd or ident) for k in SITES}
    R.update({k: (sites or {}).get(k, ident) for k in PAIR_SITES})
    unknown = set(sites or {}) - set(SITES) - set(PAIR_SITES)
    assert not unknown, unknown
    # The s-path weights stay at the s format (the device uploads them with the s terms); the rest take "w".
    g = lambda k, at="out": (R["s"] if at == "s" else R["w"])(D._w["diffusion_transformer." + k].double())  # noqa: E731
    lin = lambda x, w, b=None, at="out": R[at](F.linear(x, g(w, at), g(b, at) if b else None))  # noqa: E731
    g64 = lambda k: D._w["diffusion_transformer." + k].double()  # noqa: E731
    z_h = R["z"](F.layer_norm(R["z"](pair_z.double()), (pair_z.shape[-1],)))

    def adaln(a, s, pre):
        an = F.layer_norm(a, (a.shape[-1],))
        sn = F.layer_norm(s, (s.shape[-1],)) * g(pre + "layernorm_s.weight", "s")
        return R["act"](R["s"](torch.sigmoid(lin(sn, pre + "linear_s.weight", pre + "linear_s.bias", "s"))) * an
                        + lin(sn, pre + "linear_nobias_s.weight", at="s"))

    gate = lambda w, b: R["s"](torch.sigmoid(lin(s_h, w, b, "s")))  # noqa: E731
    for b in range(nbk):
        A = f"blocks.{b}.attention_pair_bias."; C = f"blocks.{b}.conditioned_transition_block."
        bias = F.linear(R["z"](F.layer_norm(z_h, (z_h.shape[-1],)) * g64(A + "layernorm_z.weight")),
                        g64(A + "linear_nobias_z.weight")).permute(2, 0, 1)
        if extra is not None:
            bias = bias + extra.double().unsqueeze(0)
        bias = R["bias"](bias)
        an = adaln(a_h, s_h, A + "layernorm_a.")
        Q = R["q"](lin(an, A + "attention.linear_q.weight", A + "attention.linear_q.bias", "qkv")).reshape(NT, nh, hd).permute(1, 0, 2)
        K = lin(an, A + "attention.linear_k.weight", at="qkv").reshape(NT, nh, hd).permute(1, 0, 2)
        V = lin(an, A + "attention.linear_v.weight", at="qkv").reshape(NT, nh, hd).permute(1, 0, 2)
        P = R["p"]((softmax or (lambda x: torch.softmax(x, -1)))(torch.einsum("hid,hjd->hij", Q, K) / hd ** 0.5 + bias))
        o = torch.einsum("hij,hjd->hid", P, V)
        if recentre == "scale":
            o = o * (2.0 - P.sum(-1, keepdim=True))
        elif recentre:
            o = o + (1.0 - P.sum(-1, keepdim=True)) * V
        o = R["o"](o)
        o = R["mid"](o.permute(1, 0, 2).reshape(NT, nh * hd)
                     * R["s"](torch.sigmoid(lin(an, A + "attention.linear_g.weight", at="act"))))
        ao = R["res"](gate(A + "linear_a_last.weight", A + "linear_a_last.bias")
                      * lin(o, A + "attention.linear_o.weight") + a_h)
        an2 = adaln(ao, s_h, C + "adaln.")
        bb = R["mid"](F.silu(lin(an2, C + "linear_nobias_a1.weight", at="act"))
                      * lin(an2, C + "linear_nobias_a2.weight", at="act"))
        a_h = R["res"](gate(C + "linear_s.weight", C + "linear_s.bias") * lin(bb, C + "linear_nobias_b.weight") + ao)
    return a_h
