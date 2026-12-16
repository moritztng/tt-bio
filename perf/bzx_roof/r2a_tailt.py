"""bzx-trunk-roof R2a: the ending triangle attention's z^T tail at Boltz-2's shape (512, c_z 128, 4 heads) with the
built, ungraded tail levers that target its z^T shuffle: triatt_tail_t_pipe (ring depth 1 / 2), triatt_tail_wmc,
triatt_tail_pg. Base = boltz2.BH_LEVERS_NORMAL + trimul_t1 + ws_l1dest (the S1 stack).

Per arm: torch.equal against the base arm, rel rms / max abs against float64, then interleaved timing (CALLS calls
per rep, synchronized), AICLK sampled during every timed block. One JSON line per arm, then a summary.

usage: TT_VISIBLE_DEVICES=<chip> timeout 900 python perf/bzx_roof/r2a_tailt.py OUT.jsonl [--n 512]
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path

os.environ.setdefault("TT_BIO_TRIATT_TAIL_T", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this worktree's tt_bio
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # perf/ for clocksample
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--cz", type=int, default=128)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--reps", type=int, default=8)
ap.add_argument("--calls", type=int, default=16)
A = ap.parse_args()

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
BASE = frozenset(boltz2.BH_LEVERS_NORMAL | {"trimul_t1", "ws_l1dest"})
# (name, extra levers, TAIL_T_PIPE override: None follows the lever)
ARMS = [("base", set(), None), ("pipe1", {"triatt_tail_t_pipe"}, 1), ("pipe2", {"triatt_tail_t_pipe"}, 2),
        ("wmc", {"triatt_tail_wmc"}, None), ("pg", {"triatt_tail_pg"}, None),
        ("pipe2_wmc", {"triatt_tail_t_pipe", "triatt_tail_wmc"}, 2), ("rule", {"triatt_tail_t_pipe"}, None),
        ("pipe2_pg", {"triatt_tail_t_pipe", "triatt_tail_pg"}, 2)]

N, C, H = A.n, A.cz, A.heads
torch.manual_seed(0)
o_h = (torch.randn(N, H, N, 32) * 0.5).bfloat16()
g_h = torch.randn(N, H, N, 32).bfloat16()
w_h = (torch.randn(H * 32, C) / (H * 32) ** 0.5).bfloat16()
z_h = torch.randn(1, N, N, C).bfloat16()
put = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,  # noqa: E731
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)
ckc = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
od, gd, wd = put(o_h), put(g_h), put(w_h)
# float64: z^T[j, i] += ((o * sigmoid(g)) @ w)[i, j]   (o, g are [B=i, H, S=j, 32])
x = (o_h.double() * torch.sigmoid(g_h.double())).permute(0, 2, 1, 3).reshape(N, N, H * 32)
ref = z_h.double()[0] + (x @ w_h.double()).transpose(0, 1)
del x


def arm_on(extra, pipe):
    T._LEVERS = BASE | extra
    TQ.TAIL_T_PIPE = pipe


emit({"ev": "start", "arch": str(dev.arch()), "n": N, "cz": C, "heads": H,
      "R": TQ._tail_t_rows(od, wd, put(z_h), None), "free_l1": TQ._free_l1(dev)})
live, outs = [], {}
for name, extra, pipe in ARMS:
    arm_on(extra, pipe)
    z = put(z_h)
    s0 = list(TQ.GOP_STATS)
    try:
        r = TQ.gated_out_proj(od, gd, wd, ckc, resid_t=z)
        ttnn.synchronize_device(dev)
    except Exception as e:  # noqa: BLE001
        emit({"ev": "refused", "arm": name, "err": f"{type(e).__name__}: {e}"[:400]})
        continue
    served = [b - a for a, b in zip(s0, TQ.GOP_STATS)]
    if r is None:
        emit({"ev": "declined", "arm": name, "gop": served})
        continue
    got = ttnn.to_torch(z).reshape(N, N, C)
    d = got.double() - ref
    outs[name] = got
    emit({"ev": "check", "arm": name, "gop": served, "equal_base": bool(torch.equal(got, outs["base"])) if "base" in outs else None,
          "rel_rms_f64": float(d.pow(2).mean().sqrt() / (ref - z_h.double()[0]).pow(2).mean().sqrt()),
          "max_abs_f64": float(d.abs().max())})
    ttnn.deallocate(z)
    live.append((name, extra, pipe))

zt = {name: put(z_h) for name, _, _ in live}
times = {a[0]: [] for a in live}
clk = {}
with clocksample.during(period=0.1) as cs:
    for r in range(A.reps + 1):
        for name, extra, pipe in (live if r % 2 == 0 else live[::-1]):
            arm_on(extra, pipe)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(A.calls):
                TQ.gated_out_proj(od, gd, wd, ckc, resid_t=zt[name])
            ttnn.synchronize_device(dev)
            if r:   # rep 0 compiles and warms
                times[name].append(1e3 * (time.perf_counter() - t0) / A.calls)
    clk = cs.summary()
base = statistics.median(times["base"]) if "base" in times else None
res = {}
for name in times:
    m = statistics.median(times[name])
    res[name] = {"ms_med": round(m, 4), "ms_min": round(min(times[name]), 4),
                 "vs_base_ms": round(m - base, 4) if base else None}
emit({"ev": "timing", "arms": res, "aiclk": clk, "calls": A.calls, "reps": A.reps})
