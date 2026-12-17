"""Stage attribution of the tri-att tail (gated_out_proj) at OpenDDE v2's 256 / 512 shapes, both forms: `start` (resid=z,
writer.cpp) and `end` (resid_t=z^T, writer_t.cpp, the TRANS form). Each arm = (site, TAIL_ABL mask, R) where R forces the
z^T unit's b rows (0 = the rule); an optional 4th field sets the z^T ring depth (triatt_tail_t_pipe: 0 off, 1, 2). Masks: 1 gate, 2 projection, 4 writes, 8 o/g reads, 16 residual add, 32 z reads,
64 z^T shuffle, 128 z^T adds. Output is wrong under a mask, so timing only, except `--check`: every R arm with mask 0
is compared torch.equal against the first end:0:0 arm (R=0, no pipe override) on a fresh z (rows move between cores, arithmetic per row unchanged).
Timing: --reps calls back to back, one synchronize, ms per call = total / reps (median of --rounds), AICLK sampled in-call.

    python tail_attr.py OUT [--n 256,512] [--arms end:0:0,end:64:0,...]
"""
import argparse, json, os, statistics, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("TT_BIO_TRIATT_TAIL", "1")
os.environ.setdefault("TT_BIO_TRIATT_TAIL_T", "1")
DEF = ("start:0:0,start:52:0,start:3:0,"
       "end:0:0,end:64:0,end:128:0,end:192:0,end:36:0,end:228:0,end:3:0,end:12:0,"
       "end:0:4,end:192:4,end:228:4,end:0:0")
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--n", default="256,512")
ap.add_argument("--cz", type=int, default=512)
ap.add_argument("--heads", type=int, default=16)
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--arms", default=DEF)
ap.add_argument("--levers", default="bh_normal", help="bh_normal[+lever..] = opendde.BH_NORMAL_LEVERS plus levers, else a comma list")
A = ap.parse_args()
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "tail.jsonl", "a")

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402
ensure_p300_mesh_descriptor()
import torch  # noqa: E402
import ttnn  # noqa: E402
import tt_bio.tenstorrent as T  # noqa: E402
from tt_bio import triatt_qkv as TQ  # noqa: E402

from tt_bio import opendde  # noqa: E402
head, *extra = A.levers.split("+")   # bh_normal[+lever...] or a comma list
LEV = (opendde.BH_NORMAL_LEVERS if head == "bh_normal" else frozenset(filter(None, head.split(",")))) | set(extra)
_LCTX = T.levers(LEV)   # keep the reference: a collected generator runs its finally and drops the set
_LCTX.__enter__()
print("levers", sorted(l for l in LEV if l.startswith("triatt")), "tail_free", T.lever("triatt_tail_free"), flush=True)

dev = T.get_device()
node = os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0]
CLKF = OUT / "aiclk.tsv"; CLKF.touch()
_SAMPLER = subprocess.Popen([sys.executable, "-c", f"""
import os, time
f = open({str(CLKF)!r}, "a"); parent = os.getppid()
while os.getppid() == parent:
    try: v = open("/sys/class/tenstorrent/tenstorrent!{node}/tt_aiclk").read().split()[0]
    except Exception: v = "-1"
    f.write(f"{{time.monotonic()}}\\t{{v}}\\n"); f.flush(); time.sleep(0.1)
"""])


def aiclk(t0, t1):
    v = [int(m) for ts, m in (l.split("\t") for l in CLKF.read_text().splitlines())
         if t0 - 0.15 <= float(ts) <= t1 + 0.15 and int(m) > 0]
    return (min(v), statistics.median(v), max(v)) if v else None


C, H = A.cz, A.heads
put = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)  # noqa: E731
ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                             fp32_dest_acc_en=True, packer_l1_acc=True)
for N in [int(v) for v in A.n.split(",")]:
    torch.manual_seed(0)
    o_h = (torch.randn(N, H, N, 32) * 0.5).bfloat16()
    z_h = torch.randn(1, N, N, C).bfloat16()
    od = put(o_h)
    gd = put(torch.randn(N, H, N + 32, 32).bfloat16())   # head pitch: one spare row tile per head, as triatt_ln serves it
    wd = put((torch.randn(H * 32, C) / (H * 32) ** 0.5).bfloat16())
    z = put(z_h)
    calls = {"start": lambda: TQ.gated_out_proj(od, gd, wd, ckc, resid=z),
             "end": lambda: TQ.gated_out_proj(od, gd, wd, ckc, resid_t=z)}
    TQ.TAIL_ABL, TQ.TAIL_T_R = 0, 0
    print(json.dumps(dict(n=N, rule_R=TQ._tail_t_rows(od, wd, z, None), free_l1=TQ._free_l1(dev))), flush=True)
    ref = None
    for arm in A.arms.split(","):
        site, m, r, *pp = arm.split(":"); m, r = int(m), int(r)
        TQ.TAIL_ABL, TQ.TAIL_T_R = m, r
        TQ.TAIL_T_PIPE = int(pp[0]) if pp else None   # z^T ring depth (lever triatt_tail_t_pipe); absent = the lever set
        reps = max(2, A.reps * 256 * 256 // (N * N))
        eq = None
        if m == 0 and site == "end":   # numerics: one call on a fresh z, R arm vs the rule
            zf = put(z_h)
            if TQ.gated_out_proj(od, gd, wd, ckc, resid_t=zf) is None:
                LOG.write(json.dumps(dict(n=N, site=site, abl=m, R=r, declined=True)) + "\n"); LOG.flush(); continue
            got = ttnn.to_torch(zf)
            ttnn.deallocate(zf)
            if r == 0 and ref is None:
                ref = got
            eq = bool(torch.equal(got, ref)) if ref is not None else None
        if calls[site]() is None:
            LOG.write(json.dumps(dict(n=N, site=site, abl=m, R=r, declined=True)) + "\n"); LOG.flush(); continue
        for _ in range(3):
            calls[site]()
        ttnn.synchronize_device(dev)
        per, t0 = [], time.monotonic()
        for _ in range(A.rounds):
            t = time.perf_counter()
            for _ in range(reps):
                calls[site]()
            ttnn.synchronize_device(dev)
            per.append((time.perf_counter() - t) / reps)
        row = dict(n=N, cz=C, site=site, abl=m, pipe=TQ._tail_t_pipe(od, wd, z, None), R=r or TQ._tail_t_rows(od, wd, z, None) if site == "end" else 0,
                   ms=round(1e3 * statistics.median(per), 4), ms_min=round(1e3 * min(per), 4),
                   aiclk=aiclk(t0, time.monotonic()), equal_vs_rule=eq)
        s = json.dumps(row); LOG.write(s + "\n"); LOG.flush(); print(s, flush=True)
    TQ.TAIL_ABL, TQ.TAIL_T_R, TQ.TAIL_T_PIPE = 0, 0, None
    for t in (od, gd, wd, z):
        ttnn.deallocate(t)
_SAMPLER.terminate()
