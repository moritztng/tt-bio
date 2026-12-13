"""dit_mmgate on Blackhole: the token DiT transition's hidden `silu(x @ a1) * (x @ a2)` as one gated minimal_matmul
(tt_bio/mm_gate, [a1 | a2] interleaved) against today's path under BH_NORMAL_LEVERS (DitLowp.linear a1 with silu and
a2, both bf16 out, then a bf16 multiply to lp.mid). OpenDDE v2's formats: bf16 operands, HiFi2, fp32 accumulation.

Rows per sample are the DiT's padded token axis: 512 (256-token cell), 1024 (512), 2048 (1024); M = 5 samples.
Every arm against float64 of the same device operands (rel_rms, max_err), then ms a call (median of --reps rounds of
--calls calls between two synchronizes), arms interleaved, AICLK sampled every 0.2 s during the timed rounds.

    TT_VISIBLE_DEVICES=N timeout 1200 python perf/opendde_v2/c256/gate_unit.py --out unit.jsonl [--rows 512,1024,2048]
"""
import argparse
import glob
import json
import statistics
import threading
import time

ap = argparse.ArgumentParser()
ap.add_argument("--rows", default="512,1024,2048")
ap.add_argument("--samples", type=int, default=5)
ap.add_argument("--blocks", default="8,2,12,1,4;4,2,12,1,4;8,2,8,1,4;8,2,6,1,2;8,4,12,1,4;8,1,12,1,4")
ap.add_argument("--reps", type=int, default=7)
ap.add_argument("--calls", type=int, default=10)
ap.add_argument("--out", required=True)
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch
import ttnn
from tt_bio import tenstorrent as T, opendde, mm_gate

dev = T.get_device()
T._LEVERS = frozenset(opendde.BH_NORMAL_LEVERS) | {"dit_mmgate"}
CKC = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                             fp32_dest_acc_en=True, packer_l1_acc=True)
LP = T.dit_lowp(ttnn.float32, CKC)
assert LP is not None and LP.k1, LP
C, H = 768, 1536
g = dev.compute_with_storage_grid_size()
GRID = (int(g.x), int(g.y))
gen = torch.Generator().manual_seed(0)


def aiclk():
    out = []
    for f in sorted(glob.glob("/sys/class/tenstorrent/*/tt_aiclk")):
        try:
            out.append(int(open(f).read().split()[0]))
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
        v = [max(x) for x in self.s if x]
        return {"median": statistics.median(v), "min": min(v), "n": len(v)} if v else None


def up(t, dt):
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)


def case(rows):
    M = A.samples
    # an2 is an adaLN output: unit-scale rows; weights at the checkpoint's scale (~1/sqrt(fan in))
    x = torch.randn(M, rows, C, generator=gen).bfloat16()
    w1 = (torch.randn(C, H, generator=gen) / C ** 0.5).bfloat16()
    w2 = (torch.randn(C, H, generator=gen) / C ** 0.5).bfloat16()
    xt, w1t, w2t = up(x, ttnn.bfloat16), up(w1, LP.w), up(w2, LP.w)
    x64, a64, b64 = (ttnn.to_torch(t).double() for t in (xt, w1t, w2t))
    ref = torch.nn.functional.silu(x64 @ a64) * (x64 @ b64)
    wcache = {}

    def w12(group):
        if group not in wcache:
            wcache[group] = up(mm_gate.interleave(ttnn.to_torch(w1t), ttnn.to_torch(w2t), group), LP.w)
        return wcache[group]

    def today():
        return ttnn.multiply(LP.linear(xt, w1t, dtype=ttnn.bfloat16, activation="silu"),
                             LP.linear(xt, w2t, dtype=ttnn.bfloat16), dtype=LP.mid)

    arms = [("today", today), ("auto", lambda: T.dit_mmgate(xt, H, w12, LP))]
    for b in A.blocks.split(";"):
        blk = tuple(int(v) for v in b.split(","))
        arms.append((f"gate{blk}", lambda blk=blk: mm_gate.gated(xt, w12(blk[2] // 2 * 32), blk, LP.ckc, GRID,
                                                                 out_dtype=LP.mid)))
    rec = {"rows": rows, "M": M, "auto_cfg": mm_gate.config(xt, 2 * H, C // 32, GRID, False), "arms": {}}
    live = []
    for lab, fn in arms:
        try:
            o = fn()
            if o is None:
                rec["arms"][lab] = {"err": "declined"}
                continue
            d = ttnn.to_torch(o).double() - ref
            ttnn.deallocate(o)
            rec["arms"][lab] = {"rel_rms": float(d.norm() / ref.norm()), "max_err": float(d.abs().max())}
            live.append((lab, fn))
        except Exception as exc:  # noqa: BLE001  a refused program is a data point
            rec["arms"][lab] = {"err": str(exc).splitlines()[0][:200]}

    def tn(fn):
        ttnn.synchronize_device(dev)
        t = time.perf_counter()
        for _ in range(A.calls):
            ttnn.deallocate(fn())
        ttnn.synchronize_device(dev)
        return (time.perf_counter() - t) / A.calls

    for _, fn in live:
        tn(fn)
    ts = {lab: [] for lab, _ in live}
    with Sampler() as s:
        for _ in range(A.reps):
            for lab, fn in live:
                ts[lab].append(tn(fn))
    for lab in ts:
        rec["arms"][lab]["ms"] = round(1e3 * statistics.median(ts[lab]), 4)
    rec["aiclk"] = s.summary()
    tod = rec["arms"].get("today", {})
    best = min(((v["ms"], k) for k, v in rec["arms"].items() if k != "today" and "ms" in v), default=None)
    rec["best"] = best
    if best and "ms" in tod:
        b = rec["arms"][best[1]]
        rec["verdict"] = {"save_ms": round(tod["ms"] - best[0], 4), "err_ratio": round(b["rel_rms"] / tod["rel_rms"], 4),
                          "max_ratio": round(b["max_err"] / tod["max_err"], 4)}
    for t in (xt, w1t, w2t, *wcache.values()):
        ttnn.deallocate(t)
    print(json.dumps({k: rec.get(k) for k in ("rows", "auto_cfg", "best", "aiclk", "verdict")}
                     | {"today": tod, "auto": rec["arms"].get("auto")}), flush=True)
    return rec


with open(A.out, "a") as f:
    for r in [int(v) for v in A.rows.split(",")]:
        f.write(json.dumps(case(r)) + "\n")
        f.flush()
print("mmgate stats", T.DIT_MMGATE_STATS, flush=True)
