"""Module A/B of lever `triatt_tail_pg` on the tri-att tail (gated_out_proj) at OpenDDE-v2's shapes, three forms: `start`
(resid=z, writer.cpp), `startzt` (resid=z and the transposed copy, writer_zt.cpp, 512 tokens up) and `end` (resid_t=z^T,
writer_t.cpp). An arm is site:b|p|s:mask, b the base stack, p the base plus triatt_tail_pg, s the same with each row's
gate before its own strips (the base handshake order, bench only), mask a TAIL_ABL (1 gate,
2 projection, 4 writes, 8 o/g reads, 16 residual add, 32 z reads, 64 z^T shuffle, 128 z^T adds; 44 = no DM at start,
108 = no DM in the block forms).
Numerics (mask 0 only): one call on a fresh z, compared on --brows b rows against float64 of the bf16 inputs: rel_rms of
the sum and of the update alone (got - z against the float64 update), max abs error, mean signed error over mean |update|
(a truncating pack shows there), and torch.equal against the first base arm of the site.
Timing: --reps calls back to back, one synchronize, ms per call = total / reps (median of --rounds), AICLK sampled in-call.

    python tail_pg.py OUT [--n 256,512,1024] [--arms start:b:0,start:p:0,...]
"""
import argparse, json, os, statistics, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("TT_BIO_TRIATT_TAIL", "1")
os.environ.setdefault("TT_BIO_TRIATT_TAIL_T", "1")
DEF = ",".join(f"{s}:{a}" for s in ("start", "startzt", "end")
               for a in ("b:0", "p:0", "p:0", "b:0", "b:44", "p:44", "b:1", "p:1", "b:2", "p:2"))
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--n", default="256,512,1024")
ap.add_argument("--cz", type=int, default=512)
ap.add_argument("--heads", type=int, default=16)
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--brows", type=int, default=6)
ap.add_argument("--arms", default=DEF)
ap.add_argument("--levers", default="bh_normal", help="bh_normal[+lever..] = opendde.BH_NORMAL_LEVERS plus levers, else a comma list")
A = ap.parse_args()
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "tail_pg.jsonl", "a")

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402
ensure_p300_mesh_descriptor()
import torch  # noqa: E402
import ttnn  # noqa: E402
import tt_bio.tenstorrent as T  # noqa: E402
from tt_bio import triatt_qkv as TQ  # noqa: E402
from tt_bio import opendde  # noqa: E402

head, *extra = A.levers.split("+")
LEV = (opendde.BH_NORMAL_LEVERS if head == "bh_normal" else frozenset(filter(None, head.split(",")))) | set(extra)
LEVS = {"b": frozenset(LEV) - {"triatt_tail_pg"}, "p": frozenset(LEV) | {"triatt_tail_pg"}}
LEVS["s"] = LEVS["p"]   # pg with a row's gate before its own strips (TQ.TAIL_PG_SEQ, bench only)
print("levers", sorted(l for l in LEV if l.startswith("triatt")), flush=True)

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


def emit(row):
    s = json.dumps(row); LOG.write(s + "\n"); LOG.flush(); print(s, flush=True)


C, H = A.cz, A.heads
put = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)  # noqa: E731
ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                             fp32_dest_acc_en=True, packer_l1_acc=True)
for N in [int(v) for v in A.n.split(",")]:
    torch.manual_seed(0)
    o_h = (torch.randn(N, H, N, 32) * 0.5).bfloat16()
    g_h = torch.randn(N, H, N + 32, 32).bfloat16()   # head pitch: one spare row tile per head, as triatt_ln serves it
    w_h = (torch.randn(H * 32, C) / (H * 32) ** 0.5).bfloat16()
    z_h = torch.randn(1, N, N, C).bfloat16()
    bs = sorted({int(v) for v in torch.linspace(0, N - 1, A.brows).round().tolist()})
    x = o_h[bs].double() * torch.sigmoid(g_h[bs][:, :, :N].double())            # [nb, H, N, 32]
    upd = x.permute(0, 2, 1, 3).reshape(len(bs), N, H * 32) @ w_h.double()      # [nb, N, C], float64 of the bf16 inputs
    zs = {"start": z_h[0][bs].double(), "end": z_h[0][:, bs].double().transpose(0, 1)}   # z the update lands on
    zs["startzt"] = zs["start"]
    del x
    od, gd, wd, z = put(o_h), put(g_h), put(w_h), put(z_h)
    del o_h, g_h

    def call(site, zz, keep_zt=False):
        if site == "start":
            return TQ.gated_out_proj(od, gd, wd, ckc, resid=zz)
        if site == "end":
            return TQ.gated_out_proj(od, gd, wd, ckc, resid_t=zz)
        zt = TQ.tail_zt_alloc(zz)
        r = TQ.gated_out_proj(od, gd, wd, ckc, resid=zz, out_t=zt)
        if keep_zt:
            return (r, zt) if r is not None else (ttnn.deallocate(zt) or (None, None))
        ttnn.deallocate(zt)
        return r

    def read(site, zz):   # the bs rows of the sum, as [nb, N, C]
        got = ttnn.to_torch(zz).reshape(N, N, C)
        return (got[:, bs].transpose(0, 1) if site == "end" else got[bs]).contiguous()

    base = {}
    for arm in A.arms.split(","):
        site, lv, m = arm.split(":"); m = int(m)
        parts = lv.split("+")
        mode, flags = parts[0], set(parts[1:])
        with T.levers(LEVS[mode]):
            TQ.TAIL_ABL, TQ.TAIL_PG_SEQ = m, int(mode == "s")
            TQ.TAIL_NBANK = int("nb" in flags)
            TQ.TAIL_ZT_PIPE = int("zp" in flags)
            TQ.TAIL_T_PIPE_H = int("th" in flags)
            tag = dict(n=N, cz=C, site=site, arm=lv, abl=m)
            num = {}
            if m == 0:
                zf = put(z_h)
                if site == "startzt":
                    r, zt = call(site, zf, keep_zt=True)
                    if r is None:
                        emit(dict(tag, declined=True)); ttnn.deallocate(zf); continue
                    got = read(site, zf)
                    got_zt = read("end", zt)
                    ttnn.deallocate(zt); ttnn.deallocate(zf)
                else:
                    if call(site, zf) is None:
                        emit(dict(tag, declined=True)); ttnn.deallocate(zf); continue
                    got = read(site, zf)
                    ttnn.deallocate(zf)
                ref, g64 = zs[site] + upd, got.double()
                e, eu = g64 - ref, (g64 - zs[site]) - upd
                num = dict(rel_rms=float(e.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()),
                           rel_rms_upd=float(eu.pow(2).mean().sqrt() / upd.pow(2).mean().sqrt()),
                           max_err=float(e.abs().max()), bias=float(e.mean() / upd.abs().mean()),
                           finite=bool(torch.isfinite(g64).all()))
                if site == "startzt":
                    num["zt_equal_z"] = bool(torch.equal(got_zt, got))
                    num["zt_max_diff"] = float((got_zt.double() - g64).abs().max())
                if lv == "b" and site not in base:
                    base[site] = got
                num["equal_vs_base"] = bool(torch.equal(got, base[site])) if site in base else None
                num["max_vs_base"] = float((g64 - base[site].double()).abs().max()) if site in base else None
            if call(site, z) is None:
                emit(dict(tag, declined=True)); continue
            reps = max(2, A.reps * 256 * 256 // (N * N))
            for _ in range(3):
                call(site, z)
            ttnn.synchronize_device(dev)
            per, t0 = [], time.monotonic()
            for _ in range(A.rounds):
                t = time.perf_counter()
                for _ in range(reps):
                    call(site, z)
                ttnn.synchronize_device(dev)
                per.append((time.perf_counter() - t) / reps)
            blk = (TQ._tail_zt_rows(od, wd, z, None) if site == "startzt" else
                   TQ._tail_t_rows(od, wd, z, None) if site == "end" else 0)   # b rows a unit in the block forms
            emit(dict(tag, blk=blk, pg=bool(TQ._tail_pg(od, gd, wd, None)), ms=round(1e3 * statistics.median(per), 4),
                      ms_min=round(1e3 * min(per), 4), aiclk=aiclk(t0, time.monotonic()), **num))
    TQ.TAIL_ABL = TQ.TAIL_PG_SEQ = TQ.TAIL_NBANK = TQ.TAIL_ZT_PIPE = TQ.TAIL_T_PIPE_H = 0
    for t in (od, gd, wd, z):
        ttnn.deallocate(t)
_SAMPLER.terminate()
