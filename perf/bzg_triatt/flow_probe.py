"""bzg-triatt-flow: op-level A/B of triangle attention's DRAM flow at Boltz-2's trunk shape
(S=512, c_z=128, 4 heads x 32) on a Blackhole Galaxy chip.

Chain today (S1 stack, starting block): ln_qkvgb_heads -> triatt_sdpa.sdpa -> gated_out_proj.
q, k, v, g and o each round-trip DRAM. Arms measured here:

  base      ln + sdpa + gated_out_proj (trunk ckc)                            = today
  tail      ln + sdpa_tail (default ckc HiFi2/approx)                         o never lands in DRAM
  tail_hf   ln + sdpa_tail at the trunk's HiFi4 + fp32-dest ckc               same fusion, trunk precision
  tail_hf3  ln + sdpa_tail at HiFi3 + fp32 dest                               middle point

Also times each stage alone, and grades every arm's z update against a float64 reference.
AICLK is sampled during every timed block (a cell below ~1300 MHz is an artifact).

usage: TT_VISIBLE_DEVICES=<chip> timeout 1800 python perf/bzg_triatt/flow_probe.py OUT.jsonl [--n 512]
"""
import argparse, json, math, os, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this worktree's tt_bio
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # perf/ for clocksample
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--cz", type=int, default=128)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--reps", type=int, default=6)
ap.add_argument("--calls", type=int, default=8)
A = ap.parse_args()

os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "ERROR")
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
import clocksample
from tt_bio import boltz2, mm_generic as MG, tenstorrent as T, triatt_ln as TL, triatt_qkv as TQ, triatt_sdpa as TS
from tt_bio import triatt_sdpa_tail as ST


def emit(rec):
    line = json.dumps(rec, default=str)
    print(line, flush=True)
    with open(A.out, "a") as f:
        f.write(line + "\n")


dev = T.get_device()
GRID = tuple(T.COMPUTE_GRID_MAIN)
N, C, H = A.n, A.cz, A.heads
DH, SCALE = 32, 1.0 / math.sqrt(32)
BASE = frozenset(boltz2.BH_LEVERS_NORMAL | {"trimul_t1", "ws_l1dest"})
T._LEVERS = BASE

torch.manual_seed(0)
put = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,  # noqa: E731
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)
q_h = (torch.randn(N, H, N, DH) * 0.5).bfloat16()
k_h = (torch.randn(N, H, N, DH) * 0.5).bfloat16()
v_h = (torch.randn(N, H, N, DH) * 0.5).bfloat16()
g_h = torch.randn(N, H, N, DH).bfloat16()
b_h = (torch.randn(1, H, N, N) * 0.5).bfloat16()
wo_h = (torch.randn(H * DH, C) / (H * DH) ** 0.5).bfloat16()
z_h = torch.randn(1, N, N, C).bfloat16()
# LN-stage inputs (the projection that feeds the chain): raw pair x, qkvgb weight, LN weights.
x_h = torch.randn(N, N, C).bfloat16()
w_h = (torch.randn(C, 4 * H * DH + 32) / C ** 0.5).bfloat16()
lnw_h, lnb_h = torch.ones(C).bfloat16(), torch.zeros(C).bfloat16()

qd, kd, vd, gd, bd, wod = put(q_h), put(k_h), put(v_h), put(g_h), put(b_h), put(wo_h)
xd, wd = put(x_h), put(w_h)
lnwd = ttnn.from_torch(lnw_h, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)
lnbd = ttnn.from_torch(lnb_h, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)

TRUNK_CKC = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
CKC_TAIL_DEFAULT = (ttnn.MathFidelity.HiFi2, True, False, False)
CKC_TAIL_HIFI4 = (ttnn.MathFidelity.HiFi4, False, True, False)
CKC_TAIL_HIFI3 = (ttnn.MathFidelity.HiFi3, False, True, False)

# float64 reference of one starting block's z update: z + ((softmax(qk^T*scale + bias) v) * sigmoid(g)) @ Wo
with torch.no_grad():
    qf, kf, vf = q_h.double(), k_h.double(), v_h.double()
    att = torch.einsum("bhqd,bhkd->bhqk", qf, kf) * SCALE + b_h.double()
    o_ref = torch.einsum("bhqk,bhkd->bhqd", att.softmax(-1), vf)
    upd = (o_ref * torch.sigmoid(g_h.double())).permute(0, 2, 1, 3).reshape(N, N, H * DH) @ wo_h.double()
    # Grade the UPDATE, not z + update: attention over 512 keys makes the update ~50x smaller than
    # z, so bf16 rounding of z alone swamps it (the r4m_check instrument fault in bzx/ROOF.md).
    # The accuracy pass therefore runs with a zero residual, so the arm's output IS the update.
    ref = upd
    del att, o_ref, qf, kf, vf
ref_rms = ref.pow(2).mean().sqrt()
with torch.no_grad():   # the same update under the inverse-scale convention (sdpa_tail takes scale**-1)
    att2 = torch.einsum("bhqd,bhkd->bhqk", q_h.double(), k_h.double()) / SCALE + b_h.double()
    o2 = torch.einsum("bhqk,bhkd->bhqd", att2.softmax(-1), v_h.double())
    ref_inv = (o2 * torch.sigmoid(g_h.double())).permute(0, 2, 1, 3).reshape(N, N, H * DH) @ wo_h.double()
    del att2, o2
ref_inv_rms = ref_inv.pow(2).mean().sqrt()
z0_h = torch.zeros_like(z_h)

Q_CHUNK = next((q for q, kc in TS.fused_pairs(N, H, DH, GRID[0] * GRID[1], ttnn.bfloat16) if kc == N), N)
emit({"ev": "start", "arch": str(dev.arch()), "grid": GRID, "n": N, "cz": C, "heads": H,
      "q_chunk": Q_CHUNK, "plan_chunks": ST.plan_chunks(N, N, len(ST.core_groups(GRID, H))),
      "commit": os.popen("git -C %s rev-parse --short HEAD" % Path(__file__).resolve().parents[2]).read().strip()})


def run_base(z):
    o = TS.sdpa(qd, kd, vd, bd, SCALE, Q_CHUNK, N, rows=None)
    assert o is not None, "stock sdpa declined"
    r = TQ.gated_out_proj(o, gd, wod, TRUNK_CKC, resid=z)
    assert r is not None, "gated_out_proj declined"
    ttnn.deallocate(o)


def run_tail(ckc):
    def fn(z):
        r = ST.sdpa_tail(qd, kd, vd, bd, gd, wod, z, z, SCALE, out_t=False, ckc=ckc)
        assert r is not None, "sdpa_tail declined"
    return fn


def run_ln(_z=None):
    r = TL.ln_qkvgb_heads(xd, lnwd, lnbd, wd, MG.ckc_args(TRUNK_CKC), H, DH, 16, GRID,
                          pitch=False, bias_heads=True)
    assert r is not None, "ln_qkvgb_heads declined"
    (q, k, v), g, b = r
    for t in (q, k, v, g, b):
        ttnn.deallocate(t)


def run_sdpa(_z=None):
    o = TS.sdpa(qd, kd, vd, bd, SCALE, Q_CHUNK, N, rows=None)
    assert o is not None
    ttnn.deallocate(o)


ARMS = [("base", run_base), ("tail", run_tail(CKC_TAIL_DEFAULT)),
        ("tail_hf4", run_tail(CKC_TAIL_HIFI4)), ("tail_hf3", run_tail(CKC_TAIL_HIFI3))]
STAGES = [("ln_only", run_ln), ("sdpa_only", run_sdpa)]

# Accuracy pass: one call per arm into a fresh z.
live, outs = [], {}
for name, fn in ARMS:
    z = put(z0_h)
    try:
        fn(z)
        ttnn.synchronize_device(dev)
    except Exception as e:  # noqa: BLE001
        emit({"ev": "refused", "arm": name, "err": f"{type(e).__name__}: {e}"[:400]})
        ttnn.deallocate(z)
        continue
    got = ttnn.to_torch(z).reshape(N, N, C)
    outs[name] = got
    d = got.double() - ref
    emit({"ev": "check", "arm": name,
          "rel_rms_f64": float(d.pow(2).mean().sqrt() / ref_rms),
          "max_abs_f64": float(d.abs().max()),
          "rel_rms_f64_invscale": float((got.double() - ref_inv).pow(2).mean().sqrt() / ref_inv_rms),
          "equal_base": bool(torch.equal(got, outs["base"])) if "base" in outs else None,
          "rel_rms_vs_base": (float((got.double() - outs["base"].double()).pow(2).mean().sqrt() / ref_rms)
                              if "base" in outs and name != "base" else None)})
    ttnn.deallocate(z)
    live.append((name, fn))

# Timing: interleaved reps, each arm's calls into its own persistent z, AICLK sampled during.
zs = {name: put(z_h) for name, _ in live + STAGES}
times = {name: [] for name, _ in live + STAGES}
order = live + STAGES
sync_clk = []   # sysfs read right after each timed block, while the chip is still hot
with clocksample.during(period=0.1) as cs:
    for r in range(A.reps + 1):
        for name, fn in (order if r % 2 == 0 else order[::-1]):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(A.calls):
                fn(zs[name])
            ttnn.synchronize_device(dev)
            dt = 1e3 * (time.perf_counter() - t0) / A.calls
            rd = clocksample._sysfs_reading() or []
            if rd and rd[0][0] is not None:
                sync_clk.append(int(rd[0][0]))
            if r:  # rep 0 compiles and warms
                times[name].append(dt)
    clk = cs.summary()
sync_clk.sort()
clk_sync = ({"min": sync_clk[0], "max": sync_clk[-1], "median": sync_clk[len(sync_clk) // 2],
             "n": len(sync_clk)} if sync_clk else {})

base_med = statistics.median(times["base"])
res = {}
for name in times:
    m = statistics.median(times[name])
    res[name] = {"ms_med": round(m, 4), "ms_min": round(min(times[name]), 4),
                 "vs_base_ms": round(m - base_med, 4)}
ln_med = statistics.median(times["ln_only"]) if times.get("ln_only") else None
emit({"ev": "timing", "arms": res, "aiclk": clk, "aiclk_sync": clk_sync, "calls": A.calls, "reps": A.reps,
      "chain_base_ms": round(base_med + (ln_med or 0), 4),
      "save_tail_ms": round(base_med - statistics.median(times["tail"]), 4) if "tail" in times else None,
      "save_tail_hf4_ms": round(base_med - statistics.median(times["tail_hf4"]), 4) if "tail_hf4" in times else None,
      "save_tail_hf3_ms": round(base_med - statistics.median(times["tail_hf3"]), 4) if "tail_hf3" in times else None,
      "gop_stats": list(TQ.GOP_STATS), "tail_stats": list(ST.STATS)})
