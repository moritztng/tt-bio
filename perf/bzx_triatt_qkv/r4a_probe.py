"""bzx-triatt-qkv R4a op probe: Boltz-2 triangle attention front half at 512 aa (c_z 128, 4 heads x 32, 4 bias ch).

base  = triatt_ln.ln_qkvgb_heads (LN + q|k|v|g|b, head-pitched, head-major bias) -> triatt_sdpa via _tri_att_sdpa_at
new   = triatt_ln.ln_xgb_heads   (LN + xn|g|b)                                  -> triatt_sdpa.sdpa_fused_qkv(x_rows)
fa_q  = new's SDPA with FUSE_X_ABL: each head-core reads 1/4 of x[b] (output wrong by design), the DRAM floor of
        multicasting x across the 4 head-cores. new_floor = lnv + fa_q is the best R4a can do with mcast.
fa_pl = Phase A as built (x = ttnn.layer_norm(z), plain [B, S, C]).

Checks: o of base and new against a float64 reference (64 sampled batch rows), g and b of new torch.equal to base,
identity pass-through exactness. Timing interleaved, synchronized, CALLS calls a rep, AICLK sampled during.
usage: TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 python perf/bzx_triatt_qkv/r4a_probe.py OUT.jsonl
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--reps", type=int, default=8)
ap.add_argument("--calls", type=int, default=16)
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
import clocksample
from tt_bio import tenstorrent as T, triatt_ln as TL, triatt_sdpa as TS, mm_generic as MG, boltz2


def emit(rec):
    line = json.dumps(rec, default=str)
    print(line, flush=True)
    with open(A.out, "a") as f:
        f.write(line + "\n")


dev = T.get_device()
T._LEVERS = frozenset(boltz2.BH_LEVERS_NORMAL)
N, C, H, BC, D = A.n, 128, 4, 4, 32
SC = D ** -0.5
grid = tuple(T.COMPUTE_GRID_MAIN)
torch.manual_seed(0)
z_h = torch.randn(N, N, C).bfloat16()
lnw_h = (1 + 0.1 * torch.randn(1, C)).bfloat16()
lnb_h = (0.1 * torch.randn(1, C)).bfloat16()
Wq, Wk, Wv, Wg = [(torch.randn(C, C) / C ** 0.5).bfloat16() for _ in range(4)]
Wb = (torch.randn(C, BC) * 1.0).bfloat16()
pad32 = lambda w: torch.cat([w, torch.zeros(C, 32 - w.shape[1], dtype=w.dtype)], 1)  # noqa: E731
put = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,  # noqa: E731
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)
z, lnw, lnb = put(z_h), put(lnw_h), put(lnb_h)
w_qkvgb = put(torch.cat([Wq, Wk, Wv, Wg, pad32(Wb)], 1))
w_xgb = put(torch.cat([torch.eye(C).bfloat16(), Wg, pad32(Wb)], 1))
w_qkv = put(torch.cat([Wq, Wk, Wv], 1))
ckc = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
cka = MG.ckc_args(ckc)
cores = grid[0] * grid[1]
emit({"ev": "start", "arch": str(dev.arch()), "grid": grid, "n": N, "ckc": [str(a) for a in cka],
      "commit": os.popen(f"git -C {Path(__file__).resolve().parents[2]} rev-parse --short HEAD").read().strip()})
kc = None


def base_ln():
    return TL.ln_qkvgb_heads(z, lnw, lnb, w_qkvgb, cka, H, D, BC, grid, pitch=True, bias_heads=True)


def base_sdpa(f):
    (q, k, v), g, b = f
    return T._tri_att_sdpa_at(q, k, v, b, SC, None, rows=N)


def lnv():
    return TL.ln_xgb_heads(z, lnw, lnb, w_xgb, cka, H, D, BC, grid, pitch=True, bias_heads=True)


def fa(xo, b, abl=False, plain=False):
    return TS.sdpa_fused_qkv(xo, w_qkv, b, SC, H, D, N, kc, force=True, x_rows=None if plain else N, abl=abl)


fb = base_ln()
assert fb is not None, TL.REJECTS
fn = lnv()
assert fn is not None, TL.REJECTS
kc = next((k for q, k in TS.fused_pairs(N, H, D, cores, fb[2].dtype) if q == N), None)
emit({"ev": "plan", "kc": kc, "q_pitch": [int(d) for d in fb[0][0].padded_shape], "x_shape": [int(d) for d in fn[0].padded_shape],
      "bias": [int(d) for d in fn[2].shape]})
o_b = base_sdpa(fb)
o_n = fa(fn[0], fn[2])
xpl = ttnn.layer_norm(z, weight=lnw, bias=lnb, epsilon=1e-5, memory_config=ttnn.DRAM_MEMORY_CONFIG)
o_p = fa(xpl, fn[2], plain=True)
ttnn.synchronize_device(dev)
emit({"ev": "served", "base_o": o_b is not None, "new_o": o_n is not None, "plain_o": o_p is not None,
      "fuse_rejects": dict(TS.FUSE_REJECTS), "ln_rejects": {str(k): v for k, v in TL.REJECTS.items()}})

# ---- checks ----
th = lambda t: ttnn.to_torch(t)  # noqa: E731
g_eq = bool(torch.equal(th(fb[1])[:, :, :N], th(fn[1])[:, :, :N]))   # rows N.. of a pitched head are never written
b_eq = bool(torch.equal(th(fb[2]), th(fn[2])))
xo_h = th(fn[0])[:, :, :N, :]                      # [B, H, S, 32]
xo_h = xo_h.permute(0, 2, 1, 3).reshape(N, N, C)   # channels back in order
zd = z_h.double()
mu = zd.mean(-1, keepdim=True)
xn = (zd - mu) / ((zd - mu).pow(2).mean(-1, keepdim=True) + 1e-5).sqrt() * lnw_h.double() + lnb_h.double()
rr = lambda a, ref: float((a.double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())  # noqa: E731
rec = {"ev": "check", "g_equal_base": g_eq, "b_equal_base": b_eq, "xn_rel_rms_f64": rr(xo_h, xn)}
# float64 attention on sampled batch rows
rows = list(range(0, N, 8))
bias = (xn @ Wb.double()).permute(2, 0, 1)          # [h, j, k]
ob, on, op = (th(o)[:, :, :N, :] if o is not None else None for o in (o_b, o_n, o_p))
errs = {"base": [], "new": [], "plain": [], "new_vs_base": []}
refn = []
for i in rows:
    xi = xn[i]
    q = (xi @ Wq.double()).reshape(N, H, D).permute(1, 0, 2)
    k = (xi @ Wk.double()).reshape(N, H, D).permute(1, 0, 2)
    v = (xi @ Wv.double()).reshape(N, H, D).permute(1, 0, 2)
    p = torch.softmax(SC * (q @ k.transpose(1, 2) + bias), -1)
    refn.append(p @ v)
ref = torch.stack(refn)                              # [rows, h, S, 32]
for name, o in (("base", ob), ("new", on), ("plain", op)):
    if o is not None:
        rec[f"o_{name}_rel_rms_f64"] = rr(o[rows], ref)
        rec[f"o_{name}_max_abs_f64"] = float((o[rows].double() - ref).abs().max())
if ob is not None and on is not None:
    rec["o_new_vs_base_rel_rms"] = rr(on, ob.double())
    rec["o_new_equal_base"] = bool(torch.equal(on, ob))
# identity pass-through at this ckc: xn (bf16) @ I == xn ?
xb = put(xo_h[:64].reshape(64 * N, C) if False else xo_h[:4].reshape(1, 4 * N, C))
eye = put(torch.eye(C).bfloat16())
xi = ttnn.matmul(xb, eye, compute_kernel_config=ckc)
rec["ident_exact_ttnn_matmul"] = bool(torch.equal(th(xi), th(xb)))
emit(rec)
for t in [o_b, o_n, o_p, xpl, xb, eye, xi]:
    if t is not None:
        ttnn.deallocate(t)
for t in (*fb[0], fb[1], fb[2], *fn):
    ttnn.deallocate(t)

# ---- timing ----
def free(*ts):
    for t in ts:
        if isinstance(t, (tuple, list)):
            free(*t)
        elif t is not None:
            ttnn.deallocate(t)

pre_b = base_ln()
pre_n = lnv()
xpl = ttnn.layer_norm(z, weight=lnw, bias=lnb, epsilon=1e-5, memory_config=ttnn.DRAM_MEMORY_CONFIG)
ARMS = {
    "base_ln": lambda: free(base_ln()),
    "base_sdpa": lambda: free(base_sdpa(pre_b)),
    "base_chain": lambda: (lambda f: free(base_sdpa(f), f))(base_ln()),
    "lnv": lambda: free(lnv()),
    "fa_hm": lambda: free(fa(pre_n[0], pre_n[2])),
    "fa_q": lambda: free(fa(pre_n[0], pre_n[2], abl=True)),
    "fa_plain": lambda: free(fa(xpl, pre_n[2], plain=True)),
    "new_chain": lambda: (lambda f: free(fa(f[0], f[2]), f))(lnv()),
    "floor_chain": lambda: (lambda f: free(fa(f[0], f[2], abl=True), f))(lnv()),
}
names = list(ARMS)
times = {n: [] for n in names}
from tt_bio.runtime import aiclk_reading
sync_clk = []


def clk_now():
    # synchronous sample while queued work runs: a sampler thread starves on a sub-second loop (ROOF R4m-price)
    try:
        r = clocksample._sysfs_reading() or clocksample._tt_smi_reading()
        return aiclk_reading(int(r[0][0]))
    except Exception:  # noqa: BLE001
        return None

with clocksample.during(period=0.1) as cs:
    for r in range(A.reps + 1):
        for n in (names if r % 2 == 0 else names[::-1]):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(A.calls):
                ARMS[n]()
            ttnn.synchronize_device(dev)
            if r:
                times[n].append(1e3 * (time.perf_counter() - t0) / A.calls)
                for _ in range(A.calls):   # untimed twin block: the clock read while it runs
                    ARMS[n]()
                sync_clk.append(clk_now())
                ttnn.synchronize_device(dev)
    clk = cs.summary()
res = {n: {"ms_med": round(statistics.median(v), 4), "ms_min": round(min(v), 4)} for n, v in times.items()}
med = {n: res[n]["ms_med"] for n in res}
sc_ = sorted(c for c in sync_clk if c is not None)
sclk = {"min": sc_[0], "median": sc_[len(sc_) // 2], "max": sc_[-1], "n": len(sc_)} if sc_ else None
emit({"ev": "timing", "arms": res, "aiclk": clk, "aiclk_sync": sclk, "calls": A.calls, "reps": A.reps,
      "save_new_ms": round(med["base_chain"] - med["new_chain"], 4),
      "save_floor_ms": round(med["base_chain"] - med["floor_chain"], 4),
      "fuse_rejects": dict(TS.FUSE_REJECTS)})
