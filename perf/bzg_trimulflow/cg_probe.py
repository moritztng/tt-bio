"""bzg-trimul-flow: does keeping TriMul's a, b on chip pay at Boltz-2's shape (512 tokens, c_z 128, hidden 128)?

The fully fused, k-streamed TriMul needs the whole contraction output resident while k streams (134 MB fp32,
67 MB bf16, against ~175 MB of L1 on the 12x10 grid), so the largest chunk that fits with today's ops is a
CHANNEL GROUP: LN(z) once into L1 (67 MB), then per group of 32 hidden channels a, b (16.7 MB each) are
projected, gated, moved channel-major and contracted without touching DRAM; only the group's contraction output
is written. Arms, one module call each (starting and ending variants, no padding so the mask is all ones):

  ship     : the shipped module, boltz2.BH_LEVERS_NORMAL (T1 in-edge kernel, bfp8 contraction output)
  cg_l1    : channel-group dataflow, normed z + a + b + moves in L1, contraction output to DRAM
  cg_dram  : the same program sequence with every intermediate in DRAM (isolates what L1 placement buys)

The cg arms skip the mask multiply (all ones here), so they are optimistic by that op. Accuracy: rel rms vs a
float64 reference for every arm. Timing: interleaved reps of CALLS synchronized calls, AICLK sampled
synchronously inside every timed block.
usage: TT_VISIBLE_DEVICES=<chip> python perf/bzg_trimulflow/cg_probe.py OUT.jsonl [--n 512]
"""
import argparse, json, statistics, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--cz", type=int, default=128)
ap.add_argument("--hidden", type=int, default=128)
ap.add_argument("--group", type=int, default=32)
ap.add_argument("--reps", type=int, default=8)
ap.add_argument("--calls", type=int, default=8)
ap.add_argument("--arms", default="ship,cg_l1,cg_dram")
ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
A = ap.parse_args()
ROOT = Path(A.repo)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
import clocksample
from tt_bio import tenstorrent as T, triatt_qkv as TQ, boltz2


def emit(rec):
    line = json.dumps(rec, default=str)
    print(line, flush=True)
    with open(A.out, "a") as f:
        f.write(line + "\n")


dev = T.get_device()
T._LEVERS = frozenset(boltz2.BH_LEVERS_NORMAL)
N, cz, h, G = A.n, A.cz, A.hidden, A.group
DR, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
g = torch.Generator().manual_seed(0)
r = lambda *s: torch.randn(*s, generator=g) / s[-1] ** 0.5  # noqa: E731
W0 = {"norm_in.weight": 1 + 0.1 * torch.randn(cz, generator=g), "norm_in.bias": 0.1 * torch.randn(cz, generator=g),
      "norm_out.weight": 1 + 0.1 * torch.randn(h, generator=g), "norm_out.bias": 0.1 * torch.randn(h, generator=g),
      "g_in.weight": r(2 * h, cz), "p_in.weight": r(2 * h, cz), "g_out.weight": r(cz, cz), "p_out.weight": r(cz, h)}
W0 = {k: v.bfloat16().float() for k, v in W0.items()}
z_host = torch.randn(1, N, N, cz, generator=torch.Generator().manual_seed(1)).bfloat16().float()
m_host = torch.ones(1, N, N)
CKC = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))


def put(t, mc=DR, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), layout=layout, device=dev, dtype=ttnn.bfloat16, memory_config=mc)


z_dev, m_dev = put(z_host), put(m_host)


def reference(ending):
    d = torch.float64
    z = z_host.to(d)
    Wd = {k: v.to(d) for k, v in W0.items()}
    ln = torch.nn.functional.layer_norm
    x = ln(z, (cz,), Wd["norm_in.weight"], Wd["norm_in.bias"], 1e-5)
    gp = torch.sigmoid(x @ Wd["g_in.weight"].T) * (x @ Wd["p_in.weight"].T)
    a, b = gp[..., :h], gp[..., h:]
    o = torch.einsum("bkic,bkjc->bijc" if ending else "bikc,bjkc->bijc", a, b)
    o = ln(o, (h,), Wd["norm_out.weight"], Wd["norm_out.bias"], 1e-5)
    return (o @ Wd["p_out.weight"].T) * torch.sigmoid(x @ Wd["g_out.weight"].T)


# ---- channel-group dataflow from plain ttnn ops ----
gam = lambda t, c: put(t.reshape(c // 32, 32), layout=ttnn.ROW_MAJOR_LAYOUT)  # noqa: E731
LN_IN = (gam(W0["norm_in.weight"], cz), gam(W0["norm_in.bias"], cz))
LN_OUT = (gam(W0["norm_out.weight"], h), gam(W0["norm_out.bias"], h))
# per group: (p_a, g_a, p_b, g_b) as [cz, G] weights (a = first half of g_in / p_in)
WG = [tuple(put(W0[w][off + s:off + s + G].T) for w, off in (("p_in.weight", 0), ("g_in.weight", 0),
                                                              ("p_in.weight", h), ("g_in.weight", h)))
      for s in range(0, h, G)]
W_POUT, W_GOUT = put(W0["p_out.weight"].T), put(W0["g_out.weight"].T)


def cg_call(ending, mc):
    lin = lambda x, w, act=None: ttnn.linear(x, w, memory_config=mc, compute_kernel_config=CKC, activation=act)  # noqa: E731
    xn = ttnn.layer_norm(z_dev, weight=LN_IN[0], bias=LN_IN[1], epsilon=1e-5, memory_config=mc, compute_kernel_config=CKC)
    outs = []
    for pa_w, ga_w, pb_w, gb_w in WG:
        side = []
        for pw, gw in ((pa_w, ga_w), (pb_w, gb_w)):
            p, gt = lin(xn, pw), lin(xn, gw, "sigmoid")
            x = ttnn.multiply(p, gt, memory_config=mc)
            ttnn.deallocate(p), ttnn.deallocate(gt)
            cm = ttnn.permute(x, (0, 3, 1, 2), memory_config=mc)  # [1, G, N, N], channel-major
            ttnn.deallocate(x)
            side.append(cm)
        o = ttnn.matmul(side[0], side[1], transpose_a=ending, transpose_b=not ending,
                        memory_config=DR, compute_kernel_config=CKC)
        ttnn.deallocate(side[0]), ttnn.deallocate(side[1])
        outs.append(o)
    o = ttnn.concat(outs, dim=1, memory_config=DR)
    for t in outs:
        ttnn.deallocate(t)
    ol = ttnn.permute(o, (0, 2, 3, 1), memory_config=DR)
    ttnn.deallocate(o)
    on = ttnn.layer_norm(ol, weight=LN_OUT[0], bias=LN_OUT[1], epsilon=1e-5, memory_config=DR, compute_kernel_config=CKC)
    ttnn.deallocate(ol)
    gate = ttnn.linear(xn, W_GOUT, memory_config=DR, compute_kernel_config=CKC, activation="sigmoid")
    ttnn.deallocate(xn)
    y = ttnn.linear(on, W_POUT, memory_config=DR, compute_kernel_config=CKC)
    ttnn.deallocate(on)
    out = ttnn.multiply(y, gate, memory_config=DR)
    ttnn.deallocate(y), ttnn.deallocate(gate)
    return out


MODS = {e: T.TriangleMultiplication(e, W0, CKC) for e in (False, True)}
ARMS = {"ship": lambda e: MODS[e](z_dev, m_dev), "cg_l1": lambda e: cg_call(e, L1),
        "cg_dram": lambda e: cg_call(e, DR)}
arms = [a for a in A.arms.split(",") if a in ARMS]
emit({"ev": "start", "n": N, "cz": cz, "hidden": h, "group": G, "arms": arms, "grid": str(dev.compute_with_storage_grid_size()),
      "free_l1": TQ._free_l1(dev), "levers": sorted(T._LEVERS)})

live = []
for e in (False, True):
    ref = reference(e)[0]
    for a in arms:
        try:
            y = ARMS[a](e)
            ttnn.synchronize_device(dev)
            yt = ttnn.to_torch(y).double().reshape(ref.shape)
            ttnn.deallocate(y)
            err = (yt - ref)
            emit({"ev": "check", "arm": a, "ending": e, "rel_rms": float(err.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()),
                  "max_abs": float(err.abs().max()), "finite": bool(torch.isfinite(yt).all())})
            live.append((a, e))
        except Exception as ex:  # noqa: BLE001
            emit({"ev": "refused", "arm": a, "ending": e, "err": f"{type(ex).__name__}: {ex}"[:600]})

times = {k: [] for k in live}
clk = []
for rep in range(A.reps + 1):
    for a, e in (live if rep % 2 == 0 else live[::-1]):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        for _ in range(A.calls):
            ttnn.deallocate(ARMS[a](e))
        mid = clocksample._sysfs_reading()
        ttnn.synchronize_device(dev)
        dt = time.perf_counter() - t0
        if mid:
            clk.append(mid[0][0])
        if rep:
            times[(a, e)].append(1e3 * dt / A.calls)
sc = sorted(clk)
emit({"ev": "timing", "ms_per_call": {f"{a}/{'end' if e else 'start'}": {"median": round(statistics.median(v), 4),
                                                                          "min": round(min(v), 4)} for (a, e), v in times.items()},
      "aiclk_sync": {"min": sc[0], "median": sc[len(sc) // 2], "max": sc[-1], "n": len(sc)} if sc else None,
      "calls": A.calls, "reps": A.reps})
