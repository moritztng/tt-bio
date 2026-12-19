"""OpenDDE v2 pair transition (`pair_swiglu_hsplit`) on Blackhole: where the group's time goes, and the ws_hsplit_seed A/B.

One pair Transition (random weights, c_z --c, hidden 4 c_z, bfp8 chunks, HiFi2, packer silu) under
opendde.BH_NORMAL_LEVERS, called as `pair_swiglu_hsplit` the way `ws_swiglu` serves it. Arms:
  hsplit   today's kernel (the set's ws_hsplit_wmc included);
  seed     the same under ws_hsplit_seed (the later cores seed fc3's dest with the float32 partial, fc3 four tiles wide);
  with --attr, timing-only arms whose output is wrong by design: lofi / hifi4 (every matmul at that fidelity: does
  the FPU set the pace?), no_silu, no_gate, no_fc12, no_fc3, no_mm (fc12 + fc3) and skel (no matmul, silu or gate:
  what is left is the LayerNorm, the relay, the CB handshakes and the DRAM traffic), no_ln and skel_no_ln (the
  first core passes the raw row on unnormed: how much of the group pace is its LayerNorm);
  with --ln instead, the LayerNorm stage by stage: ln_blk4 (LN_BLK 4, graded, `equal` = torch.equal to hsplit),
  no_ln, ln_nogb (no * gamma + beta), ln_nostats (no mean / variance / rsqrt), ln_hifi2 (the LN's multiplies at HiFi2).
  with --lnfid, one LN stage at a time below HiFi4 (ln_prologue.hpp LN_RFID / LN_GFID / LN_CFID / LN_QFID), every arm
  graded and torch.equal'd to hsplit: a stage that stays equal is a bit-identical speedup; ring32 the mid / last c_0
  relay ring 3 rows deep instead of 2 (same ops, must be equal).
  with --mmred, the LN's two row means as matmuls against a whole 1/K tile (LN_MMRED; ln_mm at HiFi4, ln_mm_r2 at
  HiFi2, ln_mm_b4 with LN_BLK 4, mmred the ws_hsplit_mmred lever), graded vs float64 (a different summation order), beside ln_nostats (the floor).
Accuracy (hsplit, seed): x + fc3(silu(LN(x) w1) * (LN(x) w2)) in float64 from the bf16 weights on --rows sampled
rows, rel_rms / max_err of the output and of the update; seed_equal is torch.equal of the whole output to hsplit's.
Timing: interleaved warm synchronized calls, arm order reversed every rep, each on a fresh copy of x (outside the
timed region), AICLK of every node sampled every 0.2 s during the loop (read the leased chip's). `roof1350` = the
matmul flops over the busy cores' HiFi2 peak (2048 flop a cycle a core) at 1350 MHz. One JSON line per N.

`--chunks P` forces P equal hidden chunks instead of the shipped plan. P is the hsplit group size, so
it changes the relay hops a row tile takes while the x and z traffic stays put: the axis that tells a
per-row-tile relay cost apart from a bandwidth-bound one. `--wsarm` adds the production `ws_swiglu`
entry over the shipped chunking and over `--chunks`, which is the only pair that prices a decline:
`hsplit_eligible` refuses UNEQUAL chunks, and `hidden_chunks` returns the FEWEST chunks that fit, so a
width whose plan comes out ragged (Mol-1's c_z 448 in bfp8: 16, 16, 12, 12) never reaches hsplit at all.

The ws weight dtype is not an argument here: `Transition._weight_stationary` uploads bfp8 wherever
`transition_b8` is on, bf16 otherwise. Every record carries `chunk_tiles`, `ship_tiles` and `ws_dtype`,
so a run says which kernel configuration it measured instead of leaving it to be inferred.

usage: TT_VISIBLE_DEVICES=<chip> timeout 1500 python perf/opendde_v2/hsplit2/attr.py --ns 256,512,1024 --attr --out x.jsonl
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
ap.add_argument("--attr", action="store_true")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--ln", action="store_true", help="LayerNorm breakdown arms instead of --attr's")
ap.add_argument("--lnfid", action="store_true", help="per-stage LayerNorm fidelity arms, each graded for equality")
ap.add_argument("--mmred", action="store_true", help="LayerNorm row reductions as matmuls (LN_MMRED), graded vs f64")
ap.add_argument("--chunks", type=int, default=0,
                help="force this many EQUAL hidden chunks in the ws weights (0 = the shipped plan). The chunk "
                     "count IS the hsplit group size, so at a fixed n it changes the relay hops a row tile "
                     "takes and leaves the x and z traffic alone: the axis that separates a per-row-tile "
                     "relay cost from a bandwidth-bound one")
ap.add_argument("--wsarm", action="store_true",
                help="add the two production arms: ws_swiglu over the SHIPPED chunking (what the fold runs, "
                     "hsplit only where hidden_chunks happens to come out equal) and over --chunks")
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
        self.t = threading.Thread(target=loop, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.t.join()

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


def _prime(m):
    """`_ws` is lazy: one small call through the production entry builds it, and tells us whether the
    weight-stationary path takes this shape at all."""
    o = m._weight_stationary(up(torch.zeros(1, 32, 32, C, dtype=torch.bfloat16)), None)
    assert getattr(m, "_ws", None) is not None, "transition_ws declined"
    o is not None and ttnn.deallocate(o)
    return m


def build(chunks=0):
    """A Transition whose ws weights take `chunks` equal hidden chunks, or the shipped plan at 0.

    The ws weight dtype is NOT this harness's to pick: `Transition._weight_stationary` uploads bfp8
    wherever `transition_b8` is on and bf16 otherwise, so passing `dtype=` to the constructor only
    changes the stage dtype and makes the whole ws path decline. Chunk count is the honest axis.
    """
    if not chunks:
        return _prime(T.Transition(sd, kcfg))
    orig = W.hidden_chunks

    def forced(kt, nh, ct, dtype, _p=chunks):
        q, r = divmod(nh, _p)
        if r or q % W._SW:
            raise SystemExit(f"--chunks {_p}: {nh} hidden tiles do not split into {_p} equal "
                             f"multiples of {W._SW} tiles")
        return [q] * _p

    W.hidden_chunks = forced
    try:
        return _prime(T.Transition(sd, kcfg))
    finally:
        W.hidden_chunks = orig


mod = build(A.chunks)
mod_ship = build() if A.chunks else mod
CHUNK_TILES = [int(w3.shape[0]) // 32 for _, w3 in mod._ws]
SHIP_TILES = [int(w3.shape[0]) // 32 for _, w3 in mod_ship._ws]
WS_DTYPE = str(mod._ws[0][0].dtype)


HIFI2 = ttnn.MathFidelity.HiFi2


def arm(fid=HIFI2, defines=(), extra=(), rings=None):
    def run(xd):
        with T.levers(sorted(T._LEVERS | set(extra))):
            return W.pair_swiglu_hsplit(xd, mod._ws, (mod.norm_weight, mod.norm_bias, 1e-5), fid,
                                        pack_silu=T.lever("ws_psilu"), defines=defines, rings=rings)
    return run


NO = lambda *p: tuple(("WS_NO_" + s, "1") for s in p)  # noqa: E731
ARMS = {"hsplit": arm(), "seed": arm(extra=("ws_hsplit_seed",))}
GRADED = ("hsplit", "seed")


def ws_arm(m, hsplit=True):
    """The production call: `Transition.__call__(x, add_to_input=True)`, exactly what the fold runs.

    Not `ws_swiglu` directly. `ws_swiglu` returns None wherever the kernel does not take the shape
    (at c_z 448 the shipped chunking is ragged and the resid chunk count declines), and the fold then
    runs the row-blocked fallback inside `_transition_fit`. An arm that stops at the None prices
    nothing and crashes the harness on the deallocate; an arm that calls the module prices the real
    alternative, which is the whole point of a ship-vs-forced or an hsplit-vs-fallback pair.

    `hsplit=False` drops the `ws_hsplit` lever and leaves everything else alone: the direct price of
    the hsplit kernel against the path the same weights would otherwise take.
    """
    def run(xd):
        with T.levers(sorted(T._LEVERS if hsplit else T._LEVERS - {"ws_hsplit"})):
            return m(xd, add_to_input=True)
    return run


if A.wsarm:
    ARMS["ws_ship"] = ws_arm(mod_ship)
    ARMS["ws_nohs"] = ws_arm(mod_ship, hsplit=False)
    if A.chunks:
        ARMS["ws_forced"] = ws_arm(mod)
if A.attr:
    ARMS.update({"lofi": arm(ttnn.MathFidelity.LoFi), "hifi4": arm(ttnn.MathFidelity.HiFi4),
                 "no_silu": arm(defines=NO("SILU")), "no_gate": arm(defines=NO("GATE")),
                 "no_fc12": arm(defines=NO("FC12")), "no_fc3": arm(defines=NO("FC3")),
                 "no_mm": arm(defines=NO("FC12", "FC3")), "skel": arm(defines=NO("FC12", "FC3", "SILU", "GATE")),
                 "no_ln": arm(defines=NO("LN")), "skel_no_ln": arm(defines=NO("FC12", "FC3", "SILU", "GATE", "LN"))})
if A.ln:   # the first core's LayerNorm (ln_prologue.hpp) stage by stage; ln_blk4 is a lever (same ops, 4 tiles an acquire)
    ARMS.update({"ln_blk4": arm(defines=(("LN_BLK", "4"),)), "no_ln": arm(defines=NO("LN")),
                 "ln_nogb": arm(defines=(("LN_ABL", "1"),)), "ln_nostats": arm(defines=(("LN_ABL", "4"),)),
                 "ln_hifi2": arm(defines=(("LN_FIDELITY", "MathFidelity::HiFi2"),))})
    GRADED = ("hsplit", "seed", "ln_blk4")
if A.lnfid:   # ln_prologue.hpp LN_RFID / LN_QFID / LN_CFID / LN_GFID below the role's HiFi4: which stages stay torch.equal
    F = lambda k, f: (k, "MathFidelity::" + f)  # noqa: E731
    LNF = {"ln_r2": (F("LN_RFID", "HiFi2"),), "ln_r0": (F("LN_RFID", "LoFi"),), "ln_r3": (F("LN_RFID", "HiFi3"),),
           "ln_g3": (F("LN_GFID", "HiFi3"),), "ln_g2": (F("LN_GFID", "HiFi2"),), "ln_c3": (F("LN_CFID", "HiFi3"),),
           "ln_q3": (F("LN_QFID", "HiFi3"),), "ln_r2g3": (F("LN_RFID", "HiFi2"), F("LN_GFID", "HiFi3")),
           "ln_r2b4": (F("LN_RFID", "HiFi2"), ("LN_BLK", "4"))}
    ARMS.update({k: arm(defines=v) for k, v in LNF.items()})
    ARMS["ring32"] = arm(rings=(3, 2))   # c_0 ring 3 rows deep on mid / last (production 2, 2): same ops
    GRADED = ("hsplit", "seed") + tuple(LNF) + ("ring32",)
if A.mmred:   # ln_prologue.hpp LN_MMRED: the two row means as x @ (1/K tile), next to the stats-free floor
    MM = (("LN_MMRED", "1"),)
    ARMS.update({"ln_mm": arm(defines=MM), "ln_mm_r2": arm(defines=MM + (("LN_RFID", "MathFidelity::HiFi2"),)),
                 "ln_mm_b4": arm(defines=MM + (("LN_BLK", "4"),)), "ln_nostats": arm(defines=(("LN_ABL", "4"),)),
                 "mmred": arm(extra=("ws_hsplit_mmred",))})   # the lever as shipped (role defaults: LN_RFID HiFi2, LN_BLK 4)
    GRADED = GRADED + ("ln_mm", "ln_mm_r2", "ln_mm_b4", "mmred")
print(json.dumps({"arch": str(dev.arch()), "c": C, "arms": list(ARMS), "visible": os.environ.get("TT_VISIBLE_DEVICES"),
                  "grid": str(dev.compute_with_storage_grid_size()), "aiclk": aiclk(),
                  "levers_has": {k: T.lever(k) for k in ("ws_hsplit", "ws_hsplit_wmc", "ws_psilu", "transition_b8")},
                  "chunk_tiles": CHUNK_TILES, "ship_tiles": SHIP_TILES, "ws_dtype": WS_DTYPE}),
      flush=True)
fo = open(A.out, "a") if A.out else None
for n in [int(s) for s in A.ns.split(",")]:
    rec = {"n": n}
    xh = (A.zscale * torch.randn(1, n, n, C, generator=g)).to(torch.bfloat16)
    rows = torch.randperm(n * n, generator=g)[:A.rows]
    xr = xh.reshape(-1, C)[rows].float()
    ref = ref64(xr)
    rec["chunk_tiles"], rec["ship_tiles"], rec["ws_dtype"] = CHUNK_TILES, SHIP_TILES, WS_DTYPE
    rec["eligible"] = W.hsplit_eligible(up(xh[:, :32, :32]), mod._ws, (mod.norm_weight, mod.norm_bias, 1e-5))
    rec["ship_eligible"] = W.hsplit_eligible(up(xh[:, :32, :32]), mod_ship._ws,
                                             (mod_ship.norm_weight, mod_ship.norm_bias, 1e-5))
    if not rec["eligible"]:
        print(json.dumps(rec), flush=True)
        fo and fo.write(json.dumps(rec) + "\n")
        continue
    base, rec["equal"], rec["max_abs_vs_hsplit"], rec["frac_differ"] = None, {}, {}, {}
    for name in GRADED:   # one output on the host besides hsplit's (11 arms at 1024 would hold ~11 GB)
        o = ARMS[name](up(xh))
        y = ttnn.to_torch(o).reshape(-1, C)
        ttnn.deallocate(o)
        rec[name] = grade(y[rows].float(), xr, ref)
        if base is None:
            base = y
            continue
        rec["equal"][name] = bool(torch.equal(base, y))
        rec["max_abs_vs_hsplit"][name] = float((y.float() - base.float()).abs().max())
        rec["frac_differ"][name] = float((y != base).float().mean())
        y = None
    rec["seed_equal"] = rec["equal"]["seed"]
    base = None
    if not A.no_time:
        ms = {k: [] for k in ARMS}
        items = list(ARMS.items())
        with Sampler() as s:
            for rep in range(A.reps + 1):
                for name, fn in (items if rep % 2 == 0 else items[::-1]):
                    xd = up(xh)
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter()
                    o = fn(xd)
                    ttnn.synchronize_device(dev)
                    if rep:
                        ms[name].append(1e3 * (time.perf_counter() - t0))
                    if o is None:   # a production arm whose kernel declined the shape: price nothing, say so
                        raise SystemExit(f"arm {name} returned None at n={n}: it priced no work")
                    ttnn.deallocate(o)
        rec["ms"] = {k: round(statistics.median(v), 3) for k, v in ms.items()}
        rec["ms_all"] = {k: [round(t, 3) for t in v] for k, v in ms.items()}
        rec["aiclk"] = s.summary()
        gs = dev.compute_with_storage_grid_size()
        busy = (gs.x * gs.y) // len(mod._ws) * len(mod._ws)
        flops = 2 * 3 * C * H * n * n
        rec["roof1350"] = {k: round(flops / (busy * 1350e6 * 2048) / (v * 1e-3), 3) for k, v in rec["ms"].items()}
    print(json.dumps(rec), flush=True)
    if fo:
        fo.write(json.dumps(rec) + "\n")
        fo.flush()
