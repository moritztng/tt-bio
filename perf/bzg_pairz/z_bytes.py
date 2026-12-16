"""bzg-pair-bfp8 step 1: what does a bfloat8_b pair stream buy per z touch on a Galaxy BH chip?

The lever class is the trunk pair tensor z stored bfloat8_b between modules (RFD4's `pair_bfp8z`). z is 67.1 MB
bf16 at 512 tokens and a pair layer touches it ~16 times (state/bzg/TRUNKBYTES.md), 1.07 GB of the 3.96 GB a layer
moves. A bfp8 tile is 1088 B against bf16's 2048, so the class can delete at most 46.9 % of those bytes.

This probe prices ONE z touch with z stored bf16 vs bfloat8_b, everything else unchanged, so a null shows up in
bytes before any fold costs chip hours:

  copy : z -> z' (read + write, the bandwidth bound of the move)
  ln   : LayerNorm(z) -> bf16 DRAM (the read every module's prologue does; the output stays bf16 in both arms)
  add  : z + d -> z' (the residual write, d bf16 in DRAM in both arms)
  tln  : the starting tri-att block's fused LayerNorm + qkvg projection (triatt_ln.ln_qkvgb_heads), z read once.
         Its bfp8 arm is also checked against the bf16 kernel run on bfp8 z's own values (dequantised to bf16):
         the two must agree to fp32-sum order, which separates a wrong bfp8 path from the bfp8 rounding itself.
  start: the shipped starting tri-att tail, gated_out_proj(o, g, w, resid=z), z updated in place
  tail : the shipped ending tri-att tail, gated_out_proj(o, g, w, resid_t=z), the update added into z^T.
         A refusal is a build item, not a failure: it names a kernel that must learn a bfp8 z first.
The two tails are also graded against float64 (z + (o * sigmoid(g)) @ w, transposed for `tail`), beside the
floor a bfp8 store cannot beat (the float64 result itself rounded to bfp8), so a wrong arm cannot pass as an
imprecise one.

Interleaved timing (CALLS synchronized calls per rep, arms alternating), AICLK sampled synchronously inside every
timed block, and each arm's output compared against the bf16 arm for a relative error, so a wrong arm cannot read
as a fast one.

usage: TT_VISIBLE_DEVICES=<chip> python perf/bzg_pairz/z_bytes.py OUT.jsonl [--n 512]
"""
import argparse, json, statistics, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--cz", type=int, default=128)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--calls", type=int, default=64)
ap.add_argument("--kinds", default="copy,ln,tln,add,start,tail")
ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
A = ap.parse_args()
sys.path.insert(0, A.repo)
sys.path.insert(0, str(Path(A.repo) / "perf"))

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
import clocksample
from tt_bio import tenstorrent as T, triatt_qkv as TQ, triatt_ln as TL, mm_generic as MG, boltz2


def emit(rec):
    line = json.dumps(rec, default=str)
    print(line, flush=True)
    with open(A.out, "a") as f:
        f.write(line + "\n")


dev = T.get_device()
T._LEVERS = frozenset(boltz2.BH_LEVERS_NORMAL)
N, C, H = A.n, A.cz, 4
DR = ttnn.DRAM_MEMORY_CONFIG
B16, B8 = ttnn.bfloat16, ttnn.bfloat8_b
BYTES = {B16: 2048 / 1024, B8: 1088 / 1024}   # bytes per element, tile overhead included
torch.manual_seed(0)
z_h = torch.randn(1, N, N, C).bfloat16()
d_h = torch.randn(1, N, N, C).bfloat16()
o_h = (torch.randn(N, H, N, 32) * 0.5).bfloat16()
g_h = torch.randn(N, H, N, 32).bfloat16()
w_h = (torch.randn(H * 32, C) / (H * 32) ** 0.5).bfloat16()
lw_h, lb_h = (1 + 0.1 * torch.randn(C)).bfloat16(), (0.1 * torch.randn(C)).bfloat16()


def put(t, dtype=B16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t, layout=layout, device=dev, dtype=dtype, memory_config=DR)


ckc = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
od, gd, wd, dd = put(o_h), put(g_h), put(w_h), put(d_h)
lw = put(lw_h.reshape(C // 32, 32), layout=ttnn.ROW_MAJOR_LAYOUT)  # ttnn gamma: [C/32, 32] row-major
lb = put(lb_h.reshape(C // 32, 32), layout=ttnn.ROW_MAJOR_LAYOUT)
lwt, lbt = put(lw_h.reshape(1, C)), put(lb_h.reshape(1, C))   # triatt_ln takes [1, K] TILE vectors
wq_h = (torch.randn(C, 4 * H * 32 + 32) / C ** 0.5).bfloat16()   # [K, 4c + 32] qkvgb, bias channels H
wq = put(wq_h)


def op(kind, z, dt):
    """One z touch with the stream stored `dt`. Returns the tensor to free (None if z was updated in place)."""
    if kind == "copy":
        return ttnn.clone(z, dtype=dt, memory_config=DR)
    if kind == "ln":   # the output of a prologue norm is a per-module intermediate: bf16 in both arms
        return ttnn.layer_norm(z, weight=lw, bias=lb, epsilon=1e-5, memory_config=DR,
                               compute_kernel_config=ckc)
    if kind == "add":
        return ttnn.add(z, dd, dtype=dt, memory_config=DR)
    if kind.startswith("tln"):   # tln: the 4-D pair reshaped; tln3: a native [N, N, C] pair; tln3ns: and no LN_SHARE
        TL.LN_SHARE = kind != "tln3ns"
        r = TL.ln_qkvgb_heads(z if kind != "tln" else ttnn.reshape(z, [N, N, C]), lwt, lbt, wq, MG.ckc_args(ckc),
                              H, 32, H, tuple(T.COMPUTE_GRID_MAIN))
        TL.LN_SHARE = True
        if r is None:
            raise RuntimeError(f"tln declined the {z.dtype} pair: {dict(TL.REJECTS)}")
        (q, k, v), g, b = r
        return [q, k, v, g, b]
    if kind in ("start", "tail"):
        kw = {"resid": z} if kind == "start" else {"resid_t": z}
        if TQ.gated_out_proj(od, gd, wd, ckc, **kw) is None:
            raise RuntimeError(f"{kind} declined the {z.dtype} pair")
        return None
    raise ValueError(kind)


def z_bytes(kind, dt):
    """DRAM bytes this touch moves, in units of one z (N*N*C elements), priced at the stored dtype."""
    reads, writes = {"copy": (1, 1), "ln": (1, 0), "tln": (1, 0), "tln3": (1, 0), "tln3ns": (1, 0), "add": (1, 1), "start": (1, 1), "tail": (1, 1)}[kind]
    e = N * N * C
    out = e * BYTES[B16] if kind == "ln" else e * BYTES[dt] * writes   # tln's q/k/v/g/bias are not priced
    return e * BYTES[dt] * reads + out


KINDS = A.kinds.split(",")
TL.X8 = True   # the bench-only bfp8 admission this probe exists to check


def zput(kind, dt, src=None):
    """The pair for one call: [1, N, N, C], or native [N, N, C] for the tln3 kinds."""
    t = z_h if src is None else src
    return put(t[0] if kind.startswith("tln3") else t, dt)


def outs(z, r):
    """The arm's result as one host tensor: z itself when updated in place, else every output flattened."""
    if r is None:
        return ttnn.to_torch(z).float()
    return torch.cat([ttnn.to_torch(t).float().flatten() for t in (r if isinstance(r, list) else [r])])


def free(r):
    for t in (r if isinstance(r, list) else [r]) if r is not None else []:
        ttnn.deallocate(t)


def f64_ref(kind):
    """The tail's exact result from the bf16 inputs: z + u (start) or z + u^T (tail), u = (o * sigmoid(g)) @ w."""
    o, g, w, z = (t.double() for t in (o_h, g_h, w_h, z_h))
    u = (o * torch.sigmoid(g)).permute(0, 2, 1, 3).reshape(N, N, H * 32) @ w   # [B, S, C]
    return z[0] + (u if kind == "start" else u.transpose(0, 1))


def shrink(a, ref):
    """Signed bias toward zero, mean((a - ref) * sign(ref)) / rms(ref): < 0 means the result shrinks |z| (truncation)."""
    return round(float(((a.double() - ref) * ref.sign()).mean() / ref.pow(2).mean().sqrt()), 6)


def rel(a, ref):
    return round(float((a.double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()), 5)
ARMS = {"bf16": B16, "bfp8": B8}
emit({"ev": "start", "arch": str(dev.arch()), "n": N, "cz": C,
      "z_mb": {k: round(N * N * C * BYTES[d] / 1e6, 1) for k, d in ARMS.items()},
      "grid": str(dev.compute_with_storage_grid_size()), "levers": "BH_LEVERS_NORMAL"})

# correctness + admission: every kind in every arm, each arm's result read back against the bf16 arm
live = []
for kind in KINDS:
    got = {}
    for aname, dt in ARMS.items():
        try:
            z = zput(kind, dt)
            r = op(kind, z, dt)
            ttnn.synchronize_device(dev)
            got[aname] = outs(z, r)
            free(r)
            ttnn.deallocate(z)
        except Exception as e:  # noqa: BLE001
            emit({"ev": "refused", "kind": kind, "arm": aname, "err": f"{type(e).__name__}: {e}"[:500]})
    if len(got) == len(ARMS):
        live.append(kind)
        ref = got["bf16"]
        rec = {"ev": "check", "kind": kind, "rel_rms": {
            a: round(float((v - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()), 5) for a, v in got.items()}}
        if kind.startswith("tln"):   # the bf16 kernel on bfp8 z's own values: what the bfp8 arm must reproduce
            z8 = zput(kind, B16, ttnn.to_torch(ttnn.from_torch(z_h, dtype=B8, layout=ttnn.TILE_LAYOUT)).bfloat16())
            r = op(kind, z8, B16)
            same = outs(z8, r)
            free(r)
            ttnn.deallocate(z8)
            d = got["bfp8"] - same
            rec["bfp8_vs_bf16_kernel_on_bfp8_values"] = {
                "rel_rms": round(float(d.pow(2).mean().sqrt() / same.pow(2).mean().sqrt()), 7),
                "max_abs": float(d.abs().max()), "equal": bool(torch.equal(got["bfp8"], same))}
        if kind in ("start", "tail"):
            r64 = f64_ref(kind)
            rec["rel_rms_f64"] = {a: rel(v.reshape(r64.shape), r64) for a, v in got.items()}
            rec["shrink_f64"] = {a: shrink(v.reshape(r64.shape), r64) for a, v in got.items()}
            # the grade's emulation (tenstorrent._pz8, lever pair_b8emu) applied to the bf16 tail's result: how close
            # it lands to what the bfp8 tail itself writes is how faithfully the emulated grade stands for the lever
            base = T._LEVERS
            for how in ("pack", "typecast"):
                T.PAIR_B8EMU_OP = how
                ze = zput(kind, B16)
                op(kind, ze, B16)
                T._LEVERS = base | {"pair_b8emu"}
                T._pz8(ze)
                T._LEVERS = base
                e = ttnn.to_torch(ze).float()
                ttnn.deallocate(ze)
                k8 = got["bfp8"].reshape(e.shape)
                rec[f"emu_{how}"] = {"vs_bfp8_kernel": rel(e, k8.double()), "equal": bool(torch.equal(e, k8)),
                                     "frac_differ": round(float((e != k8).float().mean()), 5),
                                     "rel_rms_f64": rel(e.reshape(r64.shape), r64),
                                     "shrink_f64": shrink(e.reshape(r64.shape), r64)}
            rec["f64_floor"] = {a: rel(ttnn.to_torch(ttnn.from_torch(r64.float()[None], dtype=d,
                                                                      layout=ttnn.TILE_LAYOUT)).reshape(r64.shape), r64)
                                for a, d in ARMS.items()}
        emit(rec)
    else:
        emit({"ev": "build_item", "kind": kind, "why": "an arm refused: this kernel owes a bfp8 z path"})

times = {(k, a): [] for k in live for a in ARMS}
sync_clk = []
arms = list(times)
with clocksample.during(period=0.1) as cs:
    for r in range(A.reps + 1):
        for kind, aname in (arms if r % 2 == 0 else arms[::-1]):
            dt = ARMS[aname]
            z = zput(kind, dt)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(A.calls):
                free(op(kind, z, dt))
            mid = clocksample._sysfs_reading()  # synchronous sample while the queue still runs: the sampler
            ttnn.synchronize_device(dev)        # thread is GIL-starved on a sub-second loop
            dt_s = time.perf_counter() - t0
            if mid:
                sync_clk.append(mid[0][0])
            ttnn.deallocate(z)
            if r:  # rep 0 compiles and warms
                times[(kind, aname)].append(1e3 * dt_s / A.calls)
    clk = cs.summary()
res = {}
for kind in live:
    row = {}
    for aname in ARMS:
        ms = statistics.median(times[(kind, aname)])
        row[aname] = {"ms": round(ms, 4), "min_ms": round(min(times[(kind, aname)]), 4),
                      "gb_s": round(z_bytes(kind, ARMS[aname]) / 1e9 / (ms / 1e3), 1)}
    row["saved_ms"] = round(row["bf16"]["ms"] - row["bfp8"]["ms"], 4)
    res[kind] = row
sc = sorted(sync_clk)
emit({"ev": "timing", "kinds": res, "aiclk": clk, "calls": A.calls, "reps": A.reps,
      "aiclk_sync": {"min": sc[0], "median": sc[len(sc) // 2], "max": sc[-1], "n": len(sc)} if sc else None,
      "loadavg": open("/proc/loadavg").read().split()[0]})
