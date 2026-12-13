"""dit_kc / dit_kl1 vs today's Wormhole fp32 DiT attention (k chunk 32), card-free, both against float64.

Flash-style online softmax over k chunks as `_sdpa32` runs it: QK^T and PV on 19-bit operands (fp32 read, truncated)
with fp32 accumulation, the running max / sum / output rescaled per chunk in fp32. today = k chunk 32, kc = the full
k chunk (256 at 512 tokens) with PV in the fp32 dest, kl1 = the same chunk with each key tile's PV summed in L1 at fp32
(the emulation cannot see a packer format below fp32, so kl1 differs from kc only by summation order).
usage: python kchunk_f64.py [N] [heads] [head_dim] [samples]"""
import json
import sys

import torch

N, H, D, S = (int(a) for a in (sys.argv[1:] + ["512", "16", "48", "2"][len(sys.argv) - 1:]))


def tf32(t):
    return (t.float().contiguous().view(torch.int32) & ~0x1FFF).view(torch.float32)


def flash(q, k, v, bias, kc, l1=False):
    sc = D ** -0.5
    m = torch.full(q.shape[:-1] + (1,), -torch.inf)
    l = torch.zeros_like(m)
    o = torch.zeros(q.shape[:-1] + (D,))
    for j in range(0, N, kc):
        s = tf32(q) @ tf32(k[..., j:j + kc, :]).transpose(-1, -2) * sc + bias[..., j:j + kc]
        mn = torch.maximum(m, s.amax(-1, keepdim=True))
        p = torch.exp(s - mn)
        a = torch.exp(m - mn)
        if l1:
            pv = sum(tf32(p[..., t:t + 32]) @ tf32(v[..., j + t:j + t + 32, :]) for t in range(0, p.shape[-1], 32))
        else:
            pv = tf32(p) @ tf32(v[..., j:j + kc, :])
        l = l * a + p.sum(-1, keepdim=True)
        o = o * a + pv
        m = mn
    return o / l


torch.manual_seed(0)
for s_i in range(S):
    q, k, v = (torch.randn(H, N, D) * 1.5 for _ in range(3))
    bias = torch.randn(H, N, N) * 2.0
    ref = torch.softmax((q.double() @ k.double().transpose(-1, -2)) * D ** -0.5 + bias.double(), -1) @ v.double()
    out = {"today": flash(q, k, v, bias, 32), "kc": flash(q, k, v, bias, min(256, N)),
           "kl1": flash(q, k, v, bias, min(256, N), l1=True)}
    rr = lambda y: float((y.double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())  # noqa: E731
    mx = lambda y: float((y.double() - ref).abs().max())  # noqa: E731
    base = rr(out["today"])
    print(json.dumps({"N": N, "sample": s_i, **{f"{a}_rel_rms": rr(y) for a, y in out.items()},
                      **{f"{a}_max_err": mx(y) for a, y in out.items()},
                      "kc_ratio": rr(out["kc"]) / base, "kl1_ratio": rr(out["kl1"]) / base}))
