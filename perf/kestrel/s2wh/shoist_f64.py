"""dit_shoist vs today's per-block adaLN conditioning on Wormhole normal, card-free, both against float64.

Today each block's adaLN computes sigmoid(LN(s; gamma) @ Ws + bs) and LN(s; gamma) @ Wb. dit_shoist folds gamma into
the weights on the host (AdaLN.folded_weights) and runs LN(s) @ (gamma * W) for all blocks as one wide linear. The gate
linear is the same product either way. WH normal runs the DiT in fp32; the Wormhole FPU reads fp32 operands at 19 bits
(10 mantissa bits, truncated) and accumulates in the fp32 dest, which is what `tf32` below emulates.
Weights: bf16 like the checkpoint, s like the DiT's token conditioning. Prints one JSON line per term.
usage: python shoist_f64.py [N] [blocks]"""
import json
import sys

import torch

N = int(sys.argv[1]) if len(sys.argv) > 1 else 512
B = int(sys.argv[2]) if len(sys.argv) > 2 else 8
C, W = 384, 768


def tf32(t):
    f = t.float().contiguous()
    return (f.view(torch.int32) & ~0x1FFF).view(torch.float32)


def mm(x, w):  # fp32 dest, operands at the FPU's 19 bits
    return tf32(x) @ tf32(w)


torch.manual_seed(0)
s = torch.randn(N, C) * 2.0 + torch.randn(1, C)
ln = lambda x: torch.nn.functional.layer_norm(x, (C,), eps=1e-5)  # noqa: E731
for b in range(B):
    g = (1.0 + 0.3 * torch.randn(C)).bfloat16().float()
    ws = (torch.randn(C, W) / C ** 0.5).bfloat16().float()
    bs = (0.1 * torch.randn(W)).bfloat16().float()
    wb = (torch.randn(C, W) / C ** 0.5).bfloat16().float()
    s64, sh64 = s.double(), ln(s.double())
    ref = {"scale": torch.sigmoid((sh64 * g.double()) @ ws.double() + bs.double()), "shift": (sh64 * g.double()) @ wb.double()}
    sh = ln(s)
    sn = sh * g  # today: the norm's gamma per activation element, fp32
    today = {"scale": torch.sigmoid(mm(sn, ws) + bs), "shift": mm(sn, wb)}
    fold_s, fold_b = (ws * g[:, None]).float(), (wb * g[:, None]).float()  # host fold, stored at the DiT dtype (fp32)
    hoist = {"scale": torch.sigmoid(mm(sh, fold_s) + bs), "shift": mm(sh, fold_b)}
    for k in ref:
        r = ref[k]
        def err(y):
            d = y.double() - r
            return float(d.pow(2).mean().sqrt() / r.pow(2).mean().sqrt()), float(d.abs().max())
        (rt, mt), (rh, mh) = err(today[k]), err(hoist[k])
        print(json.dumps({"N": N, "block": b, "term": k, "today_rel_rms": rt, "today_max_err": mt, "shoist_rel_rms": rh,
                          "shoist_max_err": mh, "ratio_rel_rms": rh / rt, "max_vs_today": float((hoist[k] - today[k]).abs().max())}))
