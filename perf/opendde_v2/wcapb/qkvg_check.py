"""apb_qkvg against the shipped token-DiT attention block, op for op, at OpenDDE v2's served shapes (BH normal levers).

Shipped: qkv = lp.linear(s, W_qkv, b) at lp.qkv, `_sdpa32_fused`, the recentre program, g = lp.linear(s, W_g) fp32,
multiply(o, g, sigmoid) -> lp.mid, lp.linear(., W_o) -> lp.out. apb_qkvg: one lp.linear(s, [W_qkv | W_g]), the same
SDPA at the wider row, the recentre program with the gate in place and an lp.mid output, the same out projection.
Reports per N: q|k|v columns equal, the block output's max difference between the arms, each arm's rel_rms and max
error against a float64 block of the same device inputs (real token rows), and ms a block (30 calls, one sync) with
AICLK sampled during. Usage (p300: TT_VISIBLE_DEVICES=<card>): python qkvg_check.py OUT.jsonl [N ...]
"""
import json
import os
import sys
import time

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch  # noqa: E402
import ttnn  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import clocksample  # noqa: E402
import tt_bio.tenstorrent as T  # noqa: E402
import tt_bio.opendde as O  # noqa: E402
from tt_bio.recentre import recentre_at  # noqa: E402

H, P, D, B, C = 16, 64, 48, 5, 768
HP = H * P
REAL = {2048: 1924, 512: 462, 1024: 926}
T._LEVERS = frozenset(O.BH_NORMAL_LEVERS) | {"apb_qkvg"}
dev = T.get_device()
ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                             packer_l1_acc=False)
lp = T.dit_lowp(ttnn.float32, ckc)
FID = lp.ckc.math_fidelity
out_f = open(sys.argv[1], "a")
sizes = [int(a) for a in sys.argv[2:]] or [512, 2048]
up = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
f64 = lambda t: ttnn.to_torch(t).double()  # noqa: E731
print(json.dumps({"lp": [str(x) for x in (lp.w, lp.act, lp.mid, lp.out, lp.qkv)], "fid": str(FID)}), flush=True)

g = torch.Generator().manual_seed(7)


def lanes(w, axis):
    """Zero each head's pad lanes (P - D of P) along `axis` of a [.., H*P] weight, ones lane bias handled apart."""
    w = w.clone()
    sh = list(w.shape)
    v = w.reshape(sh[:axis] + [H, P] + sh[axis + 1:]) if axis >= 0 else None
    idx = [slice(None)] * len(v.shape)
    idx[axis + 1] = slice(D, P)
    v[tuple(idx)] = 0.0
    return v.reshape(sh)


Wqkv = torch.cat([lanes(torch.randn(C, HP, generator=g) * C ** -0.5, 1) for _ in range(3)], dim=1)
bqkv = torch.zeros(3 * HP)
bqkv[2 * HP + D::P] = 1.0                       # the recentre's ones lane in v
Wg = lanes(torch.randn(C, HP, generator=g) * 2.0 * C ** -0.5, 1)
Wo = lanes(torch.randn(HP, C, generator=g) * HP ** -0.5, 0)
W = {k: up(v.to(torch.bfloat16), lp.w) for k, v in (("qkv", Wqkv), ("g", Wg), ("o", Wo),
                                                    ("qkvg", torch.cat([Wqkv, Wg], dim=1)))}
bq = up(bqkv.to(torch.bfloat16), ttnn.bfloat16)
bqg = up(torch.cat([bqkv, torch.zeros(HP)]).to(torch.bfloat16), ttnn.bfloat16)


def shipped(s, mask):
    qkv = lp.linear(s, W["qkv"], bq, dtype=lp.qkv)
    o = T._sdpa32_fused(ttnn.unsqueeze(qkv, 1), mask, D ** -0.5, H)
    r = recentre_at(o, ttnn.unsqueeze(qkv, 1), 2 * HP, H, P, D, FID)
    ttnn.deallocate(o)
    gg = lp.linear(s, W["g"], dtype=r.dtype)
    m = ttnn.multiply(ttnn.reshape(r, tuple(gg.shape)), gg, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID],
                      dtype=lp.mid)
    for t in (r, gg, qkv):
        ttnn.deallocate(t)
    x = lp.linear(m, W["o"], dtype=lp.out)
    ttnn.deallocate(m)
    return x


def qkvg(s, mask, keep=False):
    q = lp.linear(s, W["qkvg"], bqg, dtype=lp.qkv)
    o = T._sdpa32_fused(ttnn.unsqueeze(q, 1), mask, D ** -0.5, H, out_w=HP)
    r = recentre_at(o, ttnn.unsqueeze(q, 1), 2 * HP, H, P, D, FID, g_off=3 * HP, out_dtype=lp.mid)
    assert r is not None, "recentre_at declined the in-place gate"
    ttnn.deallocate(o)
    x = lp.linear(ttnn.reshape(r, (B, int(s.shape[1]), HP)), W["o"], dtype=lp.out)
    ttnn.deallocate(r)
    if keep:
        return x, q
    ttnn.deallocate(q)
    return x


def timed(fn, n=30):
    for _ in range(2):
        ttnn.deallocate(fn())
    ttnn.synchronize_device(dev)
    with clocksample.during(period=0.2) as clk:
        t = time.perf_counter()
        for _ in range(n):
            ttnn.deallocate(fn())
        ttnn.synchronize_device(dev)
        ms = (time.perf_counter() - t) / n * 1e3
    return ms, clk.summary()


def reference(s64, m64, n):
    w = lambda k: f64(W[k])  # noqa: E731
    qkv = s64 @ w("qkv") + f64(bq).reshape(-1)
    rnd = lambda x, dt: f64(up(x.float(), dt))  # noqa: E731
    qkv = rnd(qkv, lp.qkv)                       # the attention reads q, k, v at lp.qkv in both arms
    o = torch.zeros(B, n, HP, dtype=torch.float64)
    for h in range(H):
        q, k, v = (qkv[:, :n, (j * H + h) * P:(j * H + h + 1) * P] for j in range(3))
        a = torch.softmax((q @ k.transpose(-1, -2) + m64[0, h, :n, :n]) * D ** -0.5, dim=-1) @ v
        a = a + (1.0 - a[..., D:D + 1]) * torch.cat([v[..., :D], torch.zeros_like(v[..., D:])], dim=-1)
        o[..., h * P:(h + 1) * P] = a
    gate = torch.sigmoid(s64[:, :n] @ w("g"))
    return (o * gate) @ w("o")


torch.manual_seed(0)
for N in sizes:
    n = REAL[N]
    s_t = torch.zeros(B, N, C)
    s_t[:, :n] = torch.randn(B, n, C, generator=g)
    s = up(s_t, lp.act)
    m = torch.zeros(1, H, N, N)
    m[:, :, :n, :n] = torch.randn(1, H, n, n, generator=g) * 3.0 / D ** -0.5
    m[:, :, :, n:] = T._SDPA32_PAD_MASK
    mask = up(m, ttnn.float32)
    res = {"N": N, "tokens": n, "arch": T.arch_name()}
    try:
        xs = f64(shipped(s, mask))[:, :n]
        xq, q = qkvg(s, mask, keep=True)
        xq = f64(xq)[:, :n]
        qkv_ship = f64(lp.linear(s, W["qkv"], bq, dtype=lp.qkv))
        qq = f64(q)
        res["qkv_cols_equal"] = bool((qq[..., :3 * HP] == qkv_ship).all())
        ref = reference(f64(s), f64(mask), n)
        rn = float(ref.pow(2).mean().sqrt())
        for name, x in (("shipped", xs), ("qkvg", xq)):
            e = x - ref
            res[name] = {"rel_rms_f64": float(e.pow(2).mean().sqrt()) / rn, "max_f64": float(e.abs().max())}
        res["max_qkvg_vs_shipped"] = float((xq - xs).abs().max())
        res["equal"] = bool((xq == xs).all())
        for name, fn in (("shipped", lambda: shipped(s, mask)), ("qkvg", lambda: qkvg(s, mask)),
                         ("shipped2", lambda: shipped(s, mask)), ("qkvg2", lambda: qkvg(s, mask))):
            ms, clk = timed(fn)
            res.setdefault("ms", {})[name] = round(ms, 4)
            res.setdefault("aiclk", {})[name] = clk
    except Exception as ex:  # noqa: BLE001
        import traceback
        res["error"] = traceback.format_exc()[-1500:]
    print(json.dumps(res), flush=True)
    out_f.write(json.dumps(res) + "\n")
    out_f.flush()
