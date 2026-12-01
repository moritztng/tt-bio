"""gated_out_proj (the tri-attention tail) with Wo multicast from core 0 (lever triatt_tail_wmc) against every core
reading it, at OpenDDE v2's c_z 512 / 16 heads. Both forms the trunk runs: z += tail (starting node) and the tail into
z^T (ending node, `resid_t`). Per N: torch.equal of z between the arms, then interleaved timing with the AICLK
sampled during each arm. TAIL_WMC_MAX_ROWS is lifted so every N runs the multicast.

    python tail_wmc.py OUT [--ns 256,512,1024]
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path

os.environ.setdefault("TT_BIO_TRIATT_TAIL", "1")
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--ns", default="256,512,1024")
ap.add_argument("--cz", type=int, default=512)
ap.add_argument("--heads", type=int, default=16)
ap.add_argument("--reps", type=int, default=7)
ap.add_argument("--calls", type=int, default=16)
A = ap.parse_args()
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "tail_wmc.jsonl", "a")


def log(**kw):
    s = json.dumps(kw, default=str); LOG.write(s + "\n"); LOG.flush(); print(s[:400], flush=True)


from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402
ensure_p300_mesh_descriptor()
import torch  # noqa: E402
import ttnn  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # perf/ for clocksample
import clocksample  # noqa: E402
import tt_bio.tenstorrent as T  # noqa: E402
from tt_bio import triatt_qkv as TQ  # noqa: E402

TQ.TAIL_WMC_MAX_ROWS = 1 << 40
dev = T.get_device()
put = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)  # noqa: E731
ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                             fp32_dest_acc_en=True, packer_l1_acc=True)
C, H = A.cz, A.heads
# Blackhole normal sizes the z^T form by the free L1 (triatt_tail_free): without it 512 channels decline there.
ARM = {0: ["triatt_tail_free"], 1: ["triatt_tail_free", "triatt_tail_wmc"]}
log(ev="start", arch=str(dev.arch()), args=vars(A))
for N in [int(n) for n in A.ns.split(",")]:
    torch.manual_seed(N)
    od = put((torch.randn(N, H, N, 32) * 0.5).bfloat16())
    gd = put(torch.randn(N, H, N, 32).bfloat16())
    wd = put((torch.randn(H * 32, C) / (H * 32) ** 0.5).bfloat16())
    z_h = torch.randn(1, N, N, C).bfloat16()
    with T.levers(ARM[0]):
        trans_ok = TQ._tail_t_rows(od, wd, put(z_h), None) > 0
    forms = {"plain": lambda z: TQ.gated_out_proj(od, gd, wd, ckc, resid=z)}
    if trans_ok:
        forms["trans"] = lambda z: TQ.gated_out_proj(od, gd, wd, ckc, resid_t=z)
    for form, f in forms.items():
        outs = {}
        for wmc in (0, 1):
            with T.levers(ARM[wmc]):
                z = put(z_h)
                assert f(z) is z, (form, wmc)
                outs[wmc] = ttnn.to_torch(z)
                ttnn.deallocate(z)
        eq = bool(torch.equal(outs[0], outs[1]))
        zt = put(z_h)
        times, clk = {0: [], 1: []}, {0: [], 1: []}
        for r in range(A.reps + 1):
            for wmc in (0, 1) if r % 2 else (1, 0):
                with T.levers(ARM[wmc]):
                    ttnn.synchronize_device(dev)
                    with clocksample.during(period=0.25) as c:
                        t0 = time.perf_counter()
                        for _ in range(A.calls):
                            f(zt)
                        ttnn.synchronize_device(dev)
                        dt = 1e3 * (time.perf_counter() - t0) / A.calls
                    if r:
                        times[wmc].append(dt); clk[wmc].append(c.summary())
        ttnn.deallocate(zt)
        log(ev="ab", n=N, form=form, gop=list(TQ.GOP_STATS), equal=eq, ms={w: round(statistics.median(times[w]), 4) for w in times},
            ms_all={w: [round(t, 4) for t in times[w]] for w in times}, aiclk=clk)
    for t in (od, gd, wd):
        ttnn.deallocate(t)
log(ev="done", gop=TQ.GOP_STATS)
