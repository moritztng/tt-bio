"""gated_out_proj (the tri-attention tail) with the KB1 projection taking KBW K tiles per DST pass (lever
triatt_tail_kbw) against one tile a pass, at OpenDDE-v2's c_z 512 / 16 heads, both forms the trunk runs (z += tail,
and the tail into z^T). Per N and KBW: error of each arm against a float64 reference on the same bf16 inputs
(rel_rms and max_err over the first 32 rows of b), torch.equal to KBW 1, then interleaved timing with the AICLK
sampled during each arm. Runs Blackhole normal's tail (triatt_tail_free + triatt_tail_wmc where it applies).

    python tail_kbw.py OUT [--ns 256,512,1024] [--kbws 2,4,16]
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path

os.environ.setdefault("TT_BIO_TRIATT_TAIL", "1")
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--ns", default="256,512,1024")
ap.add_argument("--kbws", default="2,4,16")
ap.add_argument("--cz", type=int, default=512)
ap.add_argument("--heads", type=int, default=16)
ap.add_argument("--reps", type=int, default=7)
ap.add_argument("--calls", type=int, default=16)
A = ap.parse_args()
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "tail_kbw.jsonl", "a")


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

dev = T.get_device()
put = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)  # noqa: E731
ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                             fp32_dest_acc_en=True, packer_l1_acc=True)
C, H, RB = A.cz, A.heads, 32
BASE = ["triatt_tail_free", "triatt_tail_wmc"]


def arm(kbw):
    TQ.TAIL_KBW = kbw
    return T.levers(BASE + (["triatt_tail_kbw"] if kbw > 1 else []))


def err(got, ref):
    d = got.double() - ref
    return {"rel_rms": float(d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()), "max_err": float(d.abs().max())}


log(ev="start", arch=str(dev.arch()), args=vars(A))
for N in [int(n) for n in A.ns.split(",")]:
    torch.manual_seed(N)
    o_h = (torch.randn(N, H, N, 32) * 0.5).bfloat16()
    g_h = torch.randn(N, H, N, 32).bfloat16()
    w_h = (torch.randn(H * 32, C) / (H * 32) ** 0.5).bfloat16()
    z_h = torch.randn(1, N, N, C).bfloat16()
    od, gd, wd = put(o_h), put(g_h), put(w_h)
    # float64 update for b < RB: u[b, s, :] = (o * sigmoid(g))[b, :, s, :] (heads concatenated) @ W
    x = (o_h[:RB].double() * torch.sigmoid(g_h[:RB].double())).permute(0, 2, 1, 3).reshape(RB, N, H * 32)
    u = x @ w_h.double()
    ref = {"plain": z_h[0, :RB].double() + u, "trans": z_h[0, :, :RB].double() + u.transpose(0, 1)}
    with arm(1):
        trans_ok = TQ._tail_t_rows(od, wd, put(z_h), None) > 0
    forms = {"plain": (lambda z: TQ.gated_out_proj(od, gd, wd, ckc, resid=z), lambda t: t[0, :RB])}
    if trans_ok:
        forms["trans"] = (lambda z: TQ.gated_out_proj(od, gd, wd, ckc, resid_t=z), lambda t: t[0, :, :RB])
    for form, (f, cut) in forms.items():
        kbws = [1] + [k for k in (int(v) for v in A.kbws.split(",")) if k > 1 and H % k == 0]   # Kt = H
        outs, errs = {}, {}
        for k in kbws:
            with arm(k):
                z = put(z_h)
                assert f(z) is z, (form, k)
                outs[k] = cut(ttnn.to_torch(z).reshape(1, N, N, C))
                ttnn.deallocate(z)
            errs[k] = err(outs[k], ref[form])
        for k in kbws[1:]:
            zt = put(z_h)
            times, clk = {1: [], k: []}, {1: [], k: []}
            for r in range(A.reps + 1):
                for a in (1, k) if r % 2 else (k, 1):
                    with arm(a):
                        ttnn.synchronize_device(dev)
                        with clocksample.during(period=0.25) as c:
                            t0 = time.perf_counter()
                            for _ in range(A.calls):
                                f(zt)
                            ttnn.synchronize_device(dev)
                            dt = 1e3 * (time.perf_counter() - t0) / A.calls
                        if r:
                            times[a].append(dt); clk[a].append(c.summary())
            ttnn.deallocate(zt)
            log(ev="ab", n=N, form=form, kbw=k, equal_kb1=bool(torch.equal(outs[1], outs[k])),
                err={"kb1": errs[1], "kbw": errs[k]},
                ms={a: round(statistics.median(times[a]), 4) for a in times},
                ms_all={a: [round(t, 4) for t in times[a]] for a in times},
                aiclk_min={a: min(min(v["min"] for v in s.values()) for s in clk[a]) for a in clk})
    for t in (od, gd, wd):
        ttnn.deallocate(t)
log(ev="done", gop=TQ.GOP_STATS)
