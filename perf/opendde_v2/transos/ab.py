"""OpenDDE v2 pair transition module A/B: the shipped chunked path against `pair_swiglu_hsplit`, both graded against float64.

One pair Transition (random weights, c_z --c, hidden 4 c_z) called as the pairformer calls it (add_to_input), levers =
opendde.BH_NORMAL_LEVERS (OpenDDE v2's Blackhole normal set: bfp8 weights, HiFi2, packer silu). Arms:
  base    `Transition(x, add_to_input=True)`: LN, the hidden chunks, their bf16 sums and the residual add, as served;
  hsplit  `pair_swiglu_hsplit` on the same bfp8 chunks, the same fidelity and silu;
  hsplit_wmc  (--wmc-arm) the same under lever ws_hsplit_wmc (band layout, chunk multicast); `wmc_equal` is torch.equal
          of the whole output against hsplit.
Accuracy: on --rows sampled rows, x + fc3(silu(LN(x) w1) * (LN(x) w2)) in float64 from the bf16 weights; per arm
rel_rms and max_err of the output and of the update (out - x) against it, and max |hsplit - base|. Timing: interleaved
warm synchronized calls, each on a fresh copy of x (the copy is outside the timed region), AICLK sampled during the
loop. One JSON line per N.

usage: TT_VISIBLE_DEVICES=<chip> timeout 1500 python perf/opendde_v2/transos/ab.py --ns 256,512 --out x.jsonl
"""
import argparse, glob, json, os, statistics, sys, threading, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
ap = argparse.ArgumentParser()
ap.add_argument("--ns", default="256,512")
ap.add_argument("--reps", type=int, default=7)
ap.add_argument("--c", type=int, default=512)
ap.add_argument("--zscale", type=float, default=10.0, help="std of x, the residual stream")
ap.add_argument("--rows", type=int, default=4096)
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--hifi4-arm", action="store_true")
ap.add_argument("--wmc-arm", action="store_true")
ap.add_argument("--out")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, pair_swiglu_ws as W, opendde

dev = T.get_device()
T._LEVERS = frozenset(opendde.BH_NORMAL_LEVERS)
kcfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
C, H = A.c, 4 * A.c
g = torch.Generator().manual_seed(0)
sd = {"norm.weight": 1 + 0.1 * torch.randn(C, generator=g), "norm.bias": 0.1 * torch.randn(C, generator=g),
      "fc1.weight": torch.randn(H, C, generator=g) / C ** 0.5, "fc2.weight": torch.randn(H, C, generator=g) / C ** 0.5,
      "fc3.weight": torch.randn(C, H, generator=g) / H ** 0.5}
sd = {k: v.to(torch.bfloat16).float() for k, v in sd.items()}
mod = T.Transition(sd, kcfg)


def aiclk():
    out = {}
    for f in sorted(glob.glob("/sys/class/tenstorrent/*/tt_aiclk")):
        try:
            out[f.split("/")[-2]] = int(open(f).read().split()[0])
        except (OSError, ValueError, IndexError):
            pass
    return out


class Sampler:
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


def ref64(x):
    x = x.double()
    xn = torch.nn.functional.layer_norm(x, (C,), sd["norm.weight"].double(), sd["norm.bias"].double(), 1e-5)
    a, b = xn @ sd["fc1.weight"].double().t(), xn @ sd["fc2.weight"].double().t()
    return x + (torch.nn.functional.silu(a) * b) @ sd["fc3.weight"].double().t()


def grade(out, x, ref):
    out, x = out.double(), x.double()
    e, eu = out - ref, (out - x) - (ref - x)
    return {"rel_rms": float(e.norm() / ref.norm()), "max_err": float(e.abs().max()),
            "upd_rel_rms": float(eu.norm() / (ref - x).norm()), "upd_max_err": float(eu.abs().max())}


def up(t):
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


def arm_base(xd):
    return mod(xd, add_to_input=True)


def ensure_ws(xd):
    """Build mod._ws exactly as the served path does (one throwaway call on a small x)."""
    if getattr(mod, "_ws", None) is None:
        o = mod._weight_stationary(ttnn.clone(xd), None)
        assert getattr(mod, "_ws", None) is not None, "transition_ws declined: no _ws to compare against"
        o is not None and ttnn.deallocate(o)


def arm_hsplit(xd, fid=None):
    if fid is None:
        fid = ttnn.MathFidelity.HiFi2 if mod._ws[0][0].dtype == ttnn.bfloat8_b else kcfg.math_fidelity
    return W.pair_swiglu_hsplit(xd, mod._ws, (mod.norm_weight, mod.norm_bias, 1e-5), fid,
                                pack_silu=T.lever("ws_psilu"))


ARMS = {"base": arm_base, "hsplit": arm_hsplit}
if A.hifi4_arm:     # every role at HiFi4: isolates what the matmul fidelity costs the LayerNorm prologue
    ARMS["hsplit_hifi4"] = lambda xd: arm_hsplit(xd, ttnn.MathFidelity.HiFi4)
if A.wmc_arm:
    def arm_wmc(xd):
        with T.levers(sorted(T._LEVERS | {"ws_hsplit_wmc"})):
            return arm_hsplit(xd)
    ARMS["hsplit_wmc"] = arm_wmc
print(json.dumps({"arch": str(dev.arch()), "c": C, "levers_has": {k: T.lever(k) for k in
                  ("transition_ws", "transition_b8", "ws_b8_plain", "ws_resid", "ws_chain", "ws_psilu", "ws_l1acc")},
                  "visible": os.environ.get("TT_VISIBLE_DEVICES"), "aiclk": aiclk()}), flush=True)
fo = open(A.out, "a") if A.out else None
for n in [int(s) for s in A.ns.split(",")]:
    rec = {"n": n}
    xh = (A.zscale * torch.randn(1, n, n, C, generator=g)).to(torch.bfloat16)
    rows = torch.randperm(n * n, generator=g)[:A.rows]
    xr = xh.reshape(-1, C)[rows].float()
    ref = ref64(xr)
    ensure_ws(up(xh[:, :32, :32]))
    rec["eligible"] = W.hsplit_eligible(up(xh[:, :32, :32]), mod._ws, (mod.norm_weight, mod.norm_bias, 1e-5))
    if not rec["eligible"]:
        print(json.dumps(rec), flush=True)
        fo and fo.write(json.dumps(rec) + "\n")
        continue
    outs, full = {}, {}
    for name, fn in ARMS.items():
        xd = up(xh)
        o = fn(xd)
        f = ttnn.to_torch(o).reshape(-1, C)
        full[name] = f if name.startswith("hsplit") else None
        outs[name] = f[rows].float()
        ttnn.deallocate(o)
        rec[name] = grade(outs[name], xr, ref)
    rec["engaged_parts"] = len(mod._ws)
    rec["max_abs_hsplit_vs_base"] = float((outs["hsplit"] - outs["base"]).abs().max())
    if "hsplit_wmc" in full:
        rec["wmc_equal"] = bool(torch.equal(full["hsplit"], full["hsplit_wmc"]))
    full = None
    if not A.no_time:
        ms = {k: [] for k in ARMS}
        with Sampler() as s:
            for rep in range(A.reps + 1):
                for name, fn in (ARMS.items() if rep % 2 == 0 else reversed(list(ARMS.items()))):
                    xd = up(xh)
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter()
                    o = fn(xd)
                    ttnn.synchronize_device(dev)
                    if rep:
                        ms[name].append(1e3 * (time.perf_counter() - t0))
                    ttnn.deallocate(o)
        rec["ms"] = {k: round(statistics.median(v), 3) for k, v in ms.items()}
        rec["ms_all"] = {k: [round(t, 3) for t in v] for k, v in ms.items()}
        rec["aiclk"] = s.summary()
    print(json.dumps(rec), flush=True)
    if fo:
        fo.write(json.dumps(rec) + "\n"); fo.flush()
