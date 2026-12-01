"""The starting triangle attention's tail writing z^T beside z (lever triatt_tail_zt), against today's tail + the
ending block's pair_transpose.

Today: gated_out_proj(resid=z) writes z + u in place, then the ending block runs pair_transpose(z) (read P, write P).
With out_t the tail writes the same sums to z and, transposed, to a fresh z^T. z and z^T must come out torch.equal.
Times both, interleaved, AICLK sampled during each arm. OpenDDE v2's shape: c_z 512, 16 heads, head-pitched g.

    python zt_ab.py OUT [--n 1024] [--cz 512] [--heads 16]
"""
import argparse, json, os, statistics, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("TT_BIO_TRIATT_TAIL", "1")
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--n", type=int, default=1024)
ap.add_argument("--cz", type=int, default=512)
ap.add_argument("--heads", type=int, default=16)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--calls", type=int, default=8)
A = ap.parse_args()
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "bench.jsonl", "a")


def log(**kw):
    kw["t_unix"] = time.time()
    s = json.dumps(kw, default=str); LOG.write(s + "\n"); LOG.flush(); print(s[:400], flush=True)


import torch
import ttnn
import tt_bio.tenstorrent as T
from tt_bio import pair_transpose as PT, triatt_qkv as TQ

dev = T.get_device()
node = os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0]
CLKF = OUT / "aiclk.tsv"; CLKF.touch()
_SAMPLER = subprocess.Popen([sys.executable, "-c", f"""
import os, time
f = open({str(CLKF)!r}, "a"); parent = os.getppid()
while os.getppid() == parent:
    try: v = open("/sys/class/tenstorrent/tenstorrent!{node}/tt_aiclk").read().split()[0]
    except Exception: v = "-1"
    f.write(f"{{time.monotonic()}}\\t{{v}}\\n"); f.flush(); time.sleep(0.25)
"""])
log(ev="start", arch=str(dev.arch()), args=vars(A))


def aiclk(t0, t1):
    v = [int(m) for ts, m in (l.split("\t") for l in CLKF.read_text().splitlines())
         if t0 - 0.3 <= float(ts) <= t1 + 0.3 and int(m) > 0]
    return (min(v), statistics.median(v), max(v)) if v else None


N, C, H = A.n, A.cz, A.heads
torch.manual_seed(0)
o_h = (torch.randn(N, H, N, 32) * 0.5).bfloat16()
g_h = torch.randn(N, H, N, 32).bfloat16()
w_h = (torch.randn(H * 32, C) / (H * 32) ** 0.5).bfloat16()
z_h = torch.randn(1, N, N, C).bfloat16()
put = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=dt)
ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                             fp32_dest_acc_en=True, packer_l1_acc=True)
od, gd, wd = put(o_h), put(g_h), put(w_h)


def today(z):
    assert TQ.gated_out_proj(od, gd, wd, ckc, resid=z) is z
    t = PT.pair_transpose(ttnn.reshape(z, tuple(z.shape)[1:]), ttnn.DRAM_MEMORY_CONFIG)
    return t


def zt_arm(z):
    t = TQ.tail_zt_alloc(z)
    assert TQ.gated_out_proj(od, gd, wd, ckc, resid=z, out_t=t) is z, "zt tail declined"
    return t


with T.levers(["triatt_tail_zt"]):
    z0 = put(z_h)
    log(ev="plan", R=TQ._tail_zt_rows(od, wd, z0, None), free_l1=TQ._free_l1(dev))
    ttnn.deallocate(z0)
    z1, z2 = put(z_h), put(z_h)
    t1, t2 = today(z1), zt_arm(z2)
    a, b, ta, tb = (ttnn.to_torch(x) for x in (z1, z2, t1, t2))
    ref_t = a.reshape(N, N, C).permute(1, 0, 2)
    log(ev="equal", z=bool(torch.equal(a, b)), zt=bool(torch.equal(ta.reshape(N, N, C), tb.reshape(N, N, C))),
        zt_is_transpose=bool(torch.equal(tb.reshape(N, N, C), ref_t)),
        max_abs_zt=float((ta.float().reshape(-1) - tb.float().reshape(-1)).abs().max()))
    for x in (z1, z2, t1, t2):
        ttnn.deallocate(x)
    zr = put(z_h)

    def run(f):
        t = f(zr)
        ttnn.deallocate(t)

    arms = {"today": lambda: run(today), "zt": lambda: run(zt_arm)}
    times = {a: [] for a in arms}; clocks = {a: [] for a in arms}
    for r in range(A.reps + 1):
        for a, f in (arms.items() if r % 2 == 0 else reversed(list(arms.items()))):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter(); m0 = time.monotonic()
            for _ in range(A.calls):
                f()
            ttnn.synchronize_device(dev)
            if r:   # rep 0 compiles and warms
                times[a].append(1e3 * (time.perf_counter() - t0) / A.calls)
                clocks[a].append(aiclk(m0, time.monotonic()))
for a in arms:
    t = statistics.median(times[a])
    log(ev="arm", arm=a, ms_med=round(t, 4), ms_min=round(min(times[a]), 4), ms_max=round(max(times[a]), 4),
        aiclk=[c for c in clocks[a] if c])
log(ev="stats", gop=TQ.GOP_STATS, pt=PT.STATS)
log(ev="done")
_SAMPLER.terminate()
