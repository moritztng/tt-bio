"""OpenDDE v2 trimul module A/B at c_z 512: T1's weight multicast (trimul_tail.T1_MCAST key) and `trimul_t1_3g`.

One TriangleMultiplication (random weights, c_z = hidden = --c) called as the pairformer calls it (add_to_input,
pair mask), levers = opendde.BH_NORMAL_LEVERS (OpenDDE v2's Blackhole normal set, or --model boltz2's) minus trimul_t1_3g. Arms (--arms):
base, t1mc (T1_MCAST holds this key), 3g (+trimul_t1_3g: T1 may hold 3 GiB of outputs, which c_z 512 needs at 1024
tokens), 3g_mc (both), gx (+trimul_t1_gx: T1 one channel group at a time where whole T1 declines; must equal 3g
where both serve), h2 (+opendde.TRIMUL_HIFI2, the S0 canary set tmh2: T1 and the einsum at HiFi2), h2t (h2 + the
tail's p GEMM at HiFi2, opendde.TRIMUL_HIFI2T), big (3g + trimul_t1_big: T1 by channel group and T2 past the
row-block lines, the refiner's 1952 tokens at 1024 aa; run it as --arms 3g,big, 3g being production there). Per (N, variant): bit-exactness against base, rel_rms of each
arm's update against a float64 reference (N <= --ref-max; above it with --ref-big, on 64 evenly spaced rows after
the timed loop), served counters (t1mc == t1[0] when the
multicast engaged), T1 decline reasons, AICLK sampled during the timed loop, and the median ms of interleaved warm
synchronized calls. One JSON line per (N, variant).

usage: TT_VISIBLE_DEVICES=<chip> timeout 1800 python perf/opendde_v2/wcfuse/t1mc.py --ns 256,512,1024 --out x.jsonl
"""
import argparse, glob, json, os, statistics, sys, threading, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # perf/ for clocksample
ap = argparse.ArgumentParser()
ap.add_argument("--ns", default="256,512,1024")
ap.add_argument("--reps", type=int, default=9)
ap.add_argument("--c", type=int, default=512)
ap.add_argument("--variants", default="start,end")
ap.add_argument("--arms", default="t1mc")
ap.add_argument("--model", default="opendde", choices=["opendde", "boltz2"],
                help="whose Blackhole normal set is the base arm (boltz2: c_z 128, --c 128)")
ap.add_argument("--out")
ap.add_argument("--ref-max", type=int, default=512, help="no whole float64 reference above this N")
ap.add_argument("--ref-big", action="store_true", help="above --ref-max, the float64 reference on 64 rows (~20 GB host at 1952)")
ap.add_argument("--ref-threads", type=int, default=8)
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT, opendde, boltz2

dev = T.get_device()
BASE = frozenset(boltz2.BH_LEVERS_NORMAL if A.model == "boltz2" else opendde.BH_NORMAL_LEVERS) - {"trimul_t1_3g"}
T._LEVERS = BASE
kcfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
C = A.c
g = torch.Generator().manual_seed(0)
r = lambda *s: torch.randn(*s, generator=g) / s[-1] ** 0.5  # noqa: E731
sd = {"norm_in.weight": 1 + 0.1 * torch.randn(C, generator=g), "norm_in.bias": 0.1 * torch.randn(C, generator=g),
      "norm_out.weight": 1 + 0.1 * torch.randn(C, generator=g), "norm_out.bias": 0.1 * torch.randn(C, generator=g),
      "g_in.weight": r(2 * C, C), "p_in.weight": r(2 * C, C), "g_out.weight": r(C, C), "p_out.weight": r(C, C)}
sd = {k: v.to(torch.bfloat16).float() for k, v in sd.items()}
T1KEY = (C // 32, 2 * C // 32, C // 32)
T1MC0 = dict(TT.T1_MCAST)


KNOWN = {"t1mc": (BASE, True), "3g": (BASE | {"trimul_t1_3g"}, False), "3g_mc": (BASE | {"trimul_t1_3g"}, True),
         "gx": (BASE | {"trimul_t1_gx"}, False), "h2": (BASE | opendde.TRIMUL_HIFI2, False),
         "h2t": (BASE | opendde.TRIMUL_HIFI2T, False),
         "big": (BASE | {"trimul_t1_3g", "trimul_t1_big"}, False)}
ARMS = [("base", BASE, False)] + [(a, *KNOWN[a]) for a in A.arms.split(",") if a]


def aiclk():
    out = {}
    for f in sorted(glob.glob("/sys/class/tenstorrent/*/tt_aiclk")):
        try:
            out[f.split("/")[-2]] = int(open(f).read().split()[0])
        except (OSError, ValueError, IndexError):
            pass
    return out


class Sampler:
    """AICLK of every visible chip every 0.2 s while the timed loop runs."""
    def __enter__(self):
        self.s, self.stop = [], threading.Event()
        def loop():
            while not self.stop.wait(0.2):
                self.s.append(aiclk())
        self.t = threading.Thread(target=loop, daemon=True); self.t.start()
        return self

    def __exit__(self, *a):
        self.stop.set(); self.t.join()

    def summary(self):
        by = {}
        for d in self.s:
            for k, v in d.items():
                by.setdefault(k, []).append(v)
        return {k: {"min": min(v), "med": int(statistics.median(v)), "n": len(v)} for k, v in by.items()}


print(json.dumps({"model": A.model, "grid": tuple(T.COMPUTE_GRID_MAIN), "arch": str(dev.arch()), "fid": str(kcfg.math_fidelity),
                  "c": C, "arms": [a[0] for a in ARMS], "visible": os.environ.get("TT_VISIBLE_DEVICES"),
                  "aiclk": aiclk()}), flush=True)


def up(t):
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


def stats():
    return {"t2": list(TT.T2_STATS), "t2cm": list(TT.T2CM_STATS), "t1": list(TT.T1_STATS), "t1mc": list(TT.T1_MC_STATS),
            "big": list(T.TRIMUL_T1_BIG_STATS), "tail_rows": list(T.TRIMUL_TAIL_ROWS_STATS)}


def run(mod, arm, zt, m):
    T._LEVERS = arm[1]
    TT.T1_MCAST = {**T1MC0, T1KEY: 1} if arm[2] else {k: v for k, v in T1MC0.items() if k != T1KEY}
    TT.T1_MCAST_SMAX = {}   # an arm states the multicast itself, at every size
    return mod(zt, m, add_to_input=True)


def reference(z, mask, ending):
    """float64 update of the module (perf/spd_trimul/bench.py's convention: a = first half of g_in/p_in)."""
    d = torch.float64
    W = {k: v.to(d) for k, v in sd.items()}
    ln = torch.nn.functional.layer_norm
    x = ln(z.to(d), (C,), W["norm_in.weight"], W["norm_in.bias"], 1e-5)
    gp = torch.sigmoid(x @ W["g_in.weight"].T) * (x @ W["p_in.weight"].T)
    mk = mask.to(d)[..., None]
    a, b = gp[..., :C] * mk, gp[..., C:] * mk
    o = torch.einsum("bkic,bkjc->bijc", a, b) if ending else torch.einsum("bikc,bjkc->bijc", a, b)
    o = ln(o, (C,), W["norm_out.weight"], W["norm_out.bias"], 1e-5)
    return (o @ W["p_out.weight"].T) * torch.sigmoid(x @ W["g_out.weight"].T)


def rel_rms_big(z, ending, nv, outs, cc=64, rows=64):
    """`reference`'s rel_rms per arm on `rows` evenly spaced valid rows of the update (every row when rows >= nv),
    without the whole float64 intermediates (gp alone is 31 GB at 1952 tokens): a on those rows only, b a channel
    chunk at a time. Invalid tokens are masked out of a and b, so the valid block depends on nothing outside it."""
    d = torch.float64
    W = {k: v.to(d) for k, v in sd.items()}
    ln = torch.nn.functional.layer_norm
    sub = torch.unique(torch.linspace(0, nv - 1, min(rows, nv)).long())
    x = ln(z[0, :nv, :nv].to(d), (C,), W["norm_in.weight"], W["norm_in.bias"], 1e-5)
    xa = x[:, sub] if ending else x[sub]      # a[k, i] (ending) or a[i, k], i in sub
    gp = lambda t, q: torch.sigmoid(t @ W["g_in.weight"][q:q + cc].T) * (t @ W["p_in.weight"][q:q + cc].T)  # noqa: E731
    o = torch.empty(len(sub), nv, C, dtype=d)
    for c in range(0, C, cc):
        a, b = gp(xa, c), gp(x, C + c)
        o[..., c:c + cc] = torch.einsum("kic,kjc->ijc", a, b) if ending else torch.einsum("ikc,jkc->ijc", a, b)
    u = (ln(o, (C,), W["norm_out.weight"], W["norm_out.bias"], 1e-5) @ W["p_out.weight"].T) * torch.sigmoid(
        x[sub] @ W["g_out.weight"].T)
    ref = u.pow(2).sum()
    return ({k: float((((v[0, sub, :nv].double() - z[0, sub, :nv].double()) - u).pow(2).sum() / ref).sqrt())
             for k, v in outs.items()}, float((ref / u.numel()).sqrt()))


bad = 0
for n in [int(v) for v in A.ns.split(",") if v]:
    # z at 2^-6 scale (exact in bf16; the input LayerNorm makes the update scale-free), so the bf16 rounding of
    # z + update stays well under the update and rel_rms reads the module's own error
    z0 = (torch.randn(1, n, n, C, generator=g) * 2.0 ** -6).to(torch.bfloat16)
    nv = n - n // 16   # a padded bucket: the last n/16 tokens invalid, the pair mask their outer product
    v = (torch.arange(n) < nv).float()
    mh = (v[:, None] * v[None, :])[None]
    m = up(mh)
    for var in A.variants.split(","):
        rec = {"n": n, "variant": var}
        try:
            mod = T.TriangleMultiplication(var == "end", sd, kcfg, gated_move=True)
            outs, served = {}, {}
            for arm in ARMS:
                s0 = stats()
                outs[arm[0]] = ttnn.to_torch(run(mod, arm, up(z0), m)).float()
                s1 = stats()
                served[arm[0]] = {k: [b - a for a, b in zip(s0[k], s1[k])] for k in s0}
            rec["served"] = served
            ref = outs["base"]
            rec["finite"] = all(bool(torch.isfinite(o).all()) for o in outs.values())
            rec["bit_exact"] = {k: bool(torch.equal(o, ref)) for k, o in outs.items() if k != "base"}
            rec["max_abs_diff"] = {k: float((o - ref).abs().max()) for k, o in outs.items() if k != "base"}
            if n <= A.ref_max:   # the update each arm added to z, against float64 (bf16 z + update is the floor)
                u64 = reference(z0, mh, var == "end")
                u64 = u64[:, :nv, :nv]   # valid rows only, as perf/spd_trimul/bench.py reads it
                rec["rel_rms_f64"] = {k: float(((o.double() - z0.double())[:, :nv, :nv] - u64).pow(2).mean().sqrt()
                                                / u64.pow(2).mean().sqrt()) for k, o in outs.items()}
                rec["update_rms"] = float(u64.pow(2).mean().sqrt())
            if "3g" in outs and "big" in outs:   # GATED: T1 + T2 against the row blocks, the size of the move
                rec["big_vs_3g"] = {"equal": bool(torch.equal(outs["big"], outs["3g"])),
                                    "max_abs": float((outs["big"] - outs["3g"]).abs().max()),
                                    "rel_rms": float((outs["big"] - outs["3g"]).pow(2).mean().sqrt()
                                                     / (outs["3g"] - z0.float()).pow(2).mean().sqrt())}
            if "3g" in outs and "gx" in outs:   # same T1 tiles, grouped: gx must equal 3g where both serve
                rec["gx_vs_3g"] = {"equal": bool(torch.equal(outs["gx"], outs["3g"])),
                                   "max_abs": float((outs["gx"] - outs["3g"]).abs().max())}
            rec["rejects"] = {f"{k[0]}:{k[1]}": v for k, v in TT.REJECTS.items() if k[0][:2] in ("t1", "t2")}
            rec["t1_why"] = dict(TT.T1_WHY)
            # Above 1024 tokens every arm steps ONE pair (3.9 GB at 1952; one an arm would be the DRAM test, not the
            # trimul's): the LayerNorms keep the call's work independent of what the last arm added.
            one = n > 1024
            zs = dict.fromkeys((a[0] for a in ARMS), up(z0)) if one else {a[0]: run(mod, a, up(z0), m) for a in ARMS}
            if one:
                for a in ARMS:   # warm every arm's programs
                    zs = dict.fromkeys(zs, run(mod, a, zs[a[0]], m))
            ttnn.synchronize_device(dev)
            ts = {a[0]: [] for a in ARMS}
            # clocksample maps the visible chip itself; the sysfs glob in aiclk() lists every node by its own index,
            # and on qb2 that index is not the TT_VISIBLE_DEVICES number (a c3 run read node 2 at 800 MHz).
            import clocksample
            clk = clocksample.during(period=0.2).__enter__()
            with Sampler() as smp:
                for i in range(A.reps):
                    order = ARMS if i % 2 == 0 else ARMS[::-1]
                    for a in order:
                        t0 = time.perf_counter(); zn = run(mod, a, zs[a[0]], m); ttnn.synchronize_device(dev)
                        ts[a[0]].append((time.perf_counter() - t0) * 1e3)
                        zs = dict.fromkeys(zs, zn) if one else {**zs, a[0]: zn}
            for z in {id(z): z for z in zs.values()}.values():
                ttnn.deallocate(z)
            rec["ms"] = {k: round(statistics.median(v), 4) for k, v in ts.items()}
            rec["ms_min"] = {k: round(min(v), 4) for k, v in ts.items()}
            clk.__exit__(None, None, None)
            rec["aiclk"] = clk.summary()   # the visible chip
            rec["aiclk_in_loop"] = smp.summary()   # every sysfs node, by node index
            rec["served_timed"] = stats()
            if n > A.ref_max and A.ref_big:   # after the timed loop: the host work would sit on the chip's clock
                torch.set_num_threads(A.ref_threads)
                rec["rel_rms_f64"], rec["update_rms"] = rel_rms_big(z0, var == "end", nv, outs)
        except Exception as e:                                                # noqa: BLE001
            import traceback
            traceback.print_exc()
            rec["err"] = str(e).splitlines()[0][:300]
        exact = {k: v for k, v in rec.get("bit_exact", {"x": False}).items() if k not in ("h2", "h2t", "big")}   # GATED arms
        bad += "err" in rec or not all(exact.values()) or not rec.get("finite", False)
        line = json.dumps(rec)
        print(line, flush=True)
        if A.out:
            with open(A.out, "a") as f:
                f.write(line + "\n")
    ttnn.deallocate(m)
T._LEVERS = BASE
sys.exit(1 if bad else 0)
