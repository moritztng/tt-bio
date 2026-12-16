"""bzg-cfc-flash: what the ending (column) triangle attention still pays for its transpose, on the shipped kernels.

ColabFold-CUDA's ending node reads the pair column-major and never materialises z^T. Boltz-2's Blackhole normal set
already does the same with two in-kernel moves and no transpose program:
  input   triatt_ln TR: `ln_qkvgb_heads(x, transposed=True)` norms x^T straight out of x
  output  the tail's resid_t: `gated_out_proj(o, g, Wo, resid_t=z)` writes z^T += u (triatt_tail_t_pipe ring)
So the transpose price is (ending kernel - starting kernel) for each, at the same operands. This probe times both
pairs interleaved, plus a materialised `_pair_transpose` pass and a plain clone for scale, and checks that each
ending kernel is the starting kernel on transposed data (torch.equal expected: pure index moves).

usage: TT_VISIBLE_DEVICES=<chip> timeout 1200 python perf/bzg_cfcflash/tr_probe.py OUT.jsonl [--n 512]
"""
import argparse, json, math, os, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this tree's tt_bio
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # perf/ for clocksample
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--cz", type=int, default=128)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--reps", type=int, default=8)
ap.add_argument("--calls", type=int, default=8)
A = ap.parse_args()

os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "ERROR")
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
import clocksample
from tt_bio import boltz2, mm_generic as MG, tenstorrent as T, triatt_ln as TL, triatt_qkv as TQ, triatt_sdpa as TS


def emit(rec):
    line = json.dumps(rec, default=str)
    print(line, flush=True)
    with open(A.out, "a") as f:
        f.write(line + "\n")


dev = T.get_device()
GRID = tuple(T.COMPUTE_GRID_MAIN)
N, C, H, DH = A.n, A.cz, A.heads, 32
SCALE = 1.0 / math.sqrt(DH)
T._LEVERS = frozenset(boltz2.BH_LEVERS_NORMAL)
TRUNK_CKC = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
CKA = MG.ckc_args(TRUNK_CKC)

torch.manual_seed(0)
put = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,  # noqa: E731
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)
x_h = torch.randn(N, N, C).bfloat16()
w_h = (torch.randn(C, 4 * H * DH + 32) / C ** 0.5).bfloat16()
wo_h = (torch.randn(H * DH, C) / (H * DH) ** 0.5).bfloat16()
z_h = torch.randn(N, N, C).bfloat16()
xd, xtd, wd, wod = put(x_h), put(x_h.transpose(0, 1).contiguous()), put(w_h), put(wo_h)
lnwd = ttnn.from_torch(torch.ones(C).bfloat16(), layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)
lnbd = ttnn.from_torch(torch.zeros(C).bfloat16(), layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)


def ln(x, transposed):
    r = TL.ln_qkvgb_heads(x, lnwd, lnbd, wd, CKA, H, DH, H, GRID, transposed=transposed, pitch=True,
                          bias_heads=True)
    assert r is not None, f"ln_qkvgb_heads declined (transposed={transposed}): {TL.__dict__.get('LAST_REJECT')}"
    return r


def free(r):
    (q, k, v), g, b = r
    for t in (q, k, v, g, b):
        ttnn.deallocate(t)


# One real chain to get the tail's operands in the shipped dtypes and layout (pitched, bfp8 where g1a puts it).
(q, k, v), gd, bd = ln(xd, False)
rows = N if q.shape[-2] != N else None
if q.dtype == ttnn.bfloat8_b and bd.dtype != ttnn.bfloat8_b:
    b8 = ttnn.typecast(bd, ttnn.bfloat8_b)
    ttnn.deallocate(bd)
    bd = b8
Q_CHUNK = next((qc for qc, kc in TS.fused_pairs(N, H, DH, GRID[0] * GRID[1], q.dtype) if kc == N), N)
od = TS.sdpa(q, k, v, bd, SCALE, Q_CHUNK, N, rows=rows)
assert od is not None, "sdpa declined"
emit({"ev": "start", "arch": str(dev.arch()), "grid": GRID, "n": N, "cz": C, "heads": H, "q_dtype": str(q.dtype),
      "g_dtype": str(gd.dtype), "q_shape": list(q.shape), "o_shape": list(od.shape), "rows": rows,
      "q_chunk": Q_CHUNK, "t_pipe": TQ._tail_t_pipe(od, wod, put(z_h).reshape((1, N, N, C)), None),
      "commit": os.popen("git -C %s rev-parse --short HEAD" % Path(__file__).resolve().parents[2]).read().strip()})


# ---- correctness: each ending kernel == its starting kernel on transposed data ----
def host(t):
    return ttnn.to_torch(t).float()


ra, rb = ln(xd, True), ln(xtd, False)
def cut(t):  # drop the head pitch's spare row tile (uninitialised), keep the N real rows
    h = host(t)
    return h[..., :N, :] if h.dim() == 4 and h.shape[-2] > N else h


ln_eq = [bool(torch.equal(cut(a), cut(b))) for a, b in zip([*ra[0], ra[1], ra[2]], [*rb[0], rb[1], rb[2]])]
free(ra), free(rb)
zr, zc = put(z_h.reshape(1, N, N, C)), put(z_h.transpose(0, 1).contiguous().reshape(1, N, N, C))
assert TQ.gated_out_proj(od, gd, wod, TRUNK_CKC, resid=zr) is not None, "row tail declined"
assert TQ.gated_out_proj(od, gd, wod, TRUNK_CKC, resid_t=zc) is not None, "column tail declined"
a_, b_ = host(zr).reshape(N, N, C), host(zc).reshape(N, N, C).transpose(0, 1)
u_ = a_.double() - z_h.double()
tail_eq = bool(torch.equal(a_, b_))
emit({"ev": "check", "ln_col_equals_ln_row_of_xT": ln_eq, "tail_col_equals_row_tail_transposed": tail_eq,
      "tail_max_abs": float((a_ - b_).abs().max()), "tail_frac_diff": float((a_ != b_).double().mean()),
      "tail_rel_rms_of_update": float((a_.double() - b_.double()).pow(2).mean().sqrt() / u_.pow(2).mean().sqrt()),
      "gop_stats": list(TQ.GOP_STATS)})

# ---- timing: interleaved, AICLK sampled during and right after every block ----
zr2, zc2 = put(z_h.reshape(1, N, N, C)), put(z_h.reshape(1, N, N, C))
def _abl(bits, row=False):
    TQ.TAIL_ABL = bits
    try:
        if row:
            TQ.gated_out_proj(od, gd, wod, TRUNK_CKC, resid=zr2)
        else:
            TQ.gated_out_proj(od, gd, wod, TRUNK_CKC, resid_t=zc2)
    finally:
        TQ.TAIL_ABL = 0


ARMS = [
    ("ln_row", lambda: free(ln(xd, False))),
    ("ln_col", lambda: free(ln(xd, True))),
    ("tail_row", lambda: TQ.gated_out_proj(od, gd, wod, TRUNK_CKC, resid=zr2)),
    ("tail_col", lambda: TQ.gated_out_proj(od, gd, wod, TRUNK_CKC, resid_t=zc2)),
    # attribution (output wrong by design): TAIL_ABL 64 skips the z^T shuffle, 128 the z^T adds
    ("tail_col_abl64", lambda: _abl(64)),
    ("tail_col_abl192", lambda: _abl(192)),
    ("tail_row_abl16", lambda: _abl(16, row=True)),
    ("pair_transpose", lambda: ttnn.deallocate(T._pair_transpose(xd, ttnn.DRAM_MEMORY_CONFIG))),
    ("clone", lambda: ttnn.deallocate(ttnn.clone(xd, memory_config=ttnn.DRAM_MEMORY_CONFIG))),
]
times = {n: [] for n, _ in ARMS}
sync_clk = []
with clocksample.during(period=0.1) as cs:
    for r in range(A.reps + 1):
        for name, fn in (ARMS if r % 2 == 0 else ARMS[::-1]):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(A.calls):
                fn()
            ttnn.synchronize_device(dev)
            dt = 1e3 * (time.perf_counter() - t0) / A.calls
            rd = clocksample._sysfs_reading() or []
            if rd and rd[0][0] is not None:
                sync_clk.append(int(rd[0][0]))
            if r:
                times[name].append(dt)
    clk = cs.summary()
sync_clk.sort()
med = {n: statistics.median(v) for n, v in times.items()}
res = {n: {"ms_med": round(med[n], 4), "ms_min": round(min(times[n]), 4), "ms_max": round(max(times[n]), 4)}
       for n in times}
d_ln, d_tail = med["ln_col"] - med["ln_row"], med["tail_col"] - med["tail_row"]
emit({"ev": "timing", "arms": res, "aiclk": clk,
      "aiclk_sync": {"min": sync_clk[0], "max": sync_clk[-1], "median": sync_clk[len(sync_clk) // 2],
                     "n": len(sync_clk)} if sync_clk else {},
      "pair_MB": round(N * N * C * 2 / 1e6, 1), "calls": A.calls, "reps": A.reps,
      "transpose_price_ms": {"ln": round(d_ln, 4), "tail": round(d_tail, 4), "both": round(d_ln + d_tail, 4)},
      # one ending block a layer call; 280 layer calls a fold at 512 (560 triatt_ln calls, half of them ending)
      "transpose_price_s_per_fold_280": round(280 * (d_ln + d_tail) / 1e3, 4),
      "materialised_pair_transpose_s_per_fold_2x280": round(2 * 280 * med["pair_transpose"] / 1e3, 4),
      "load": open("/proc/loadavg").read().split()[:3]})
