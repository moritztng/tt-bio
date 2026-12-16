"""bzg-trunk-bytes: what does keeping the Boltz-2 pair tensor z resident in L1 buy per z touch, on a Galaxy BH chip?

The lever class "pair-tensor residency across the recycles" deletes exactly one kind of DRAM traffic: each module's
read of z (its LayerNorm / residual) and its write of the new z. Every other trunk byte is a per-module intermediate
(a, b, q, k, v, g, o, the contraction output) that is born and dies inside one module, so residency across recycles
cannot touch it. This probe prices one z touch with z in DRAM vs z interleaved in L1, everything else in DRAM:

  copy  : z -> z' (pure read + write of 67 MB, the bandwidth bound of the move)
  ln    : LayerNorm(z) -> DRAM (the read every module's prologue does)
  add   : z + d -> z' (the residual write; d in DRAM)
  tail  : the shipped ending tri-att tail, gated_out_proj(o, g, w, resid_t=z) (a real custom kernel's z read+write)

Interleaved timing (CALLS synchronized calls per rep), AICLK sampled during the timed blocks, torch.equal L1 vs DRAM.
usage: TT_VISIBLE_DEVICES=<chip> python perf/bzg_trunk/z_resident.py OUT.jsonl [--n 512]
"""
import argparse, json, statistics, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--cz", type=int, default=128)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--calls", type=int, default=64)
ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
A = ap.parse_args()
sys.path.insert(0, A.repo)
sys.path.insert(0, str(Path(A.repo) / "perf"))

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
T._LEVERS = frozenset(boltz2.BH_LEVERS_NORMAL)
N, C, H = A.n, A.cz, 4
DR, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
torch.manual_seed(0)
z_h = torch.randn(1, N, N, C).bfloat16()
d_h = torch.randn(1, N, N, C).bfloat16()
o_h = (torch.randn(N, H, N, 32) * 0.5).bfloat16()
g_h = torch.randn(N, H, N, 32).bfloat16()
w_h = (torch.randn(H * 32, C) / (H * 32) ** 0.5).bfloat16()
lw_h, lb_h = (1 + 0.1 * torch.randn(C)).bfloat16(), (0.1 * torch.randn(C)).bfloat16()


def put(t, mc=DR, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t, layout=layout, device=dev, dtype=ttnn.bfloat16, memory_config=mc)


ckc = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
od, gd, wd, dd = put(o_h), put(g_h), put(w_h), put(d_h)
lw = put(lw_h.reshape(C // 32, 32), layout=ttnn.ROW_MAJOR_LAYOUT)  # ttnn gamma: [C/32, 32] row-major
lb = put(lb_h.reshape(C // 32, 32), layout=ttnn.ROW_MAJOR_LAYOUT)
free0 = TQ._free_l1(dev)


def op(kind, z, mc):
    """One z touch. Returns the tensor to free (None if z was updated in place)."""
    if kind == "copy":
        return ttnn.clone(z, memory_config=mc)
    if kind == "ln":
        return ttnn.layer_norm(z, weight=lw, bias=lb, epsilon=1e-5, memory_config=DR, compute_kernel_config=ckc)
    if kind == "add":
        return ttnn.add(z, dd, memory_config=mc)
    if kind == "tail":  # the shipped kernel takes a DRAM z only (`_dram_tile_bf16`); an L1 z declines (GOP_STATS)
        if TQ.gated_out_proj(od, gd, wd, ckc, resid_t=z) is None:
            raise RuntimeError("tail declined: z not a DRAM bf16 tile tensor")
        return None
    raise ValueError(kind)


KINDS = ["copy", "ln", "add", "tail"]
PLACES = {"dram": DR, "l1": L1}
emit({"ev": "start", "arch": str(dev.arch()), "n": N, "cz": C, "z_mb": N * N * C * 2 / 1e6,
      "free_l1_before_z": free0, "grid": str(dev.compute_with_storage_grid_size())})

# correctness + admission: each kind in each place, L1 result must equal DRAM result
live = []
for kind in KINDS:
    got = {}
    for pname, mc in PLACES.items():
        try:
            z = put(z_h, mc)
            if pname == "l1":
                emit({"ev": "l1_after_z", "free_l1": TQ._free_l1(dev)})
            r = op(kind, z, mc)
            ttnn.synchronize_device(dev)
            got[pname] = ttnn.to_torch(z if r is None else r)
            for t in (z, r):
                if t is not None:
                    ttnn.deallocate(t)
        except Exception as e:  # noqa: BLE001
            emit({"ev": "refused", "kind": kind, "place": pname, "err": f"{type(e).__name__}: {e}"[:500]})
    if len(got) == 2:
        live.append(kind)
        emit({"ev": "check", "kind": kind, "l1_equal_dram": bool(torch.equal(got["l1"], got["dram"]))})

times = {(k, p): [] for k in live for p in PLACES}
sync_clk = []
arms = list(times)
with clocksample.during(period=0.1) as cs:
    for r in range(A.reps + 1):
        for kind, pname in (arms if r % 2 == 0 else arms[::-1]):
            mc = PLACES[pname]
            z = put(z_h, mc)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(A.calls):
                x = op(kind, z, mc)
                if x is not None:
                    ttnn.deallocate(x)
            mid = clocksample._sysfs_reading()  # synchronous sample while the queue still runs: the sampler
            ttnn.synchronize_device(dev)        # thread is GIL-starved on a sub-second loop
            dt = time.perf_counter() - t0
            if mid:
                sync_clk.append(mid[0][0])
            ttnn.deallocate(z)
            if r:  # rep 0 compiles and warms
                times[(kind, pname)].append(1e3 * dt / A.calls)
    clk = cs.summary()
res = {}
for kind in live:
    d, l = statistics.median(times[(kind, "dram")]), statistics.median(times[(kind, "l1")])
    res[kind] = {"dram_ms": round(d, 4), "l1_ms": round(l, 4), "l1_minus_dram_ms": round(l - d, 4),
                 "dram_min": round(min(times[(kind, "dram")]), 4), "l1_min": round(min(times[(kind, "l1")]), 4)}
sc = sorted(sync_clk)
emit({"ev": "timing", "kinds": res, "aiclk": clk, "aiclk_sync": {"min": sc[0], "median": sc[len(sc) // 2], "max": sc[-1],
                                                                  "n": len(sc)} if sc else None, "calls": A.calls, "reps": A.reps})
