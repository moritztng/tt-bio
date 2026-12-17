#!/usr/bin/env python3
"""`dit_gres` (one fused mm_gres program) against the pair it replaced, at the served B=8 shapes.

mm_gres is the largest gap-to-roof row of the B=8 diffusion step (48 calls, 6.25 ms/step device against a
3.07 ms HiFi4 roof). It was measured at B=1, where collapsing two programs into one is most of the win; at
B=8 the output projection's own matmul is 8x wider, so the fused kernel's block schedule has to beat ttnn's
2D-multicast program, not just save a launch. This times both arms interleaved at the two served shapes.

Arm A: mm_gres.matmul_gate_add -> resid + gate * (x @ w), one program.
Arm B: ttnn.linear(x, w, core_grid=CORE_GRID_MAIN) then the windowed addcmul, two programs.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

# (name, K): the token DiT's two gated residuals a layer, at B=8 S=512 (mt = 128, nt = 24).
SHAPES = (("attn_out", 1024), ("trans_out", 1536))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    import tt_bio.tenstorrent as T
    from tt_bio import boltz2 as B2, mm_gres as MR

    dev = T.get_device()
    B, N, D = a.batch, a.tokens, a.dim
    ckc = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True)

    out = dict(
        machine=socket.gethostname(), visible=os.environ.get("TT_VISIBLE_DEVICES"),
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        shape=dict(B=B, N=N, D=D), reps=a.reps, rounds=a.rounds,
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), shapes={},
    )
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flush = lambda: out_path.write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    torch.manual_seed(0)
    with T.lever_scope(B2.BH_LEVERS_NORMAL):
        for name, K in SHAPES:
            x_t = (torch.randn(B, N, K) * 0.3).to(torch.bfloat16)
            w_t = (torch.randn(K, D) * 0.05).to(torch.bfloat16)
            r_t = (torch.randn(B, N, D) * 0.5).to(torch.bfloat16)
            g_t = torch.rand(B, N, 2 * D).to(torch.bfloat16)        # post-sigmoid gate, two windows wide
            mk = lambda t, mc: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev,  # noqa: E731
                                               dtype=ttnn.bfloat16, memory_config=mc)
            x = mk(x_t, ttnn.L1_MEMORY_CONFIG)
            w = mk(w_t, ttnn.DRAM_MEMORY_CONFIG)
            resid = mk(r_t, ttnn.DRAM_MEMORY_CONFIG)
            gate_src = mk(g_t, ttnn.L1_MEMORY_CONFIG)
            gw = T._ColWin(gate_src, 0, D)

            def arm_fused():
                return T.dit_gres_mm(x, w, gw, resid, ckc, True)

            def arm_split():
                b_a = ttnn.linear(x, w, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN)
                o = T._win_addcmul(resid, b_a, gw)
                ttnn.deallocate(b_a)
                return o

            arms = {"fused": arm_fused, "split": arm_split}
            kept = {}
            ok = True
            for nm, fn in arms.items():
                o = fn()
                if o is None:
                    ok = False
                    out["shapes"][name] = dict(K=K, error=f"{nm} declined")
                    break
                ttnn.synchronize_device(dev)
                kept[nm] = ttnn.to_torch(o).to(torch.float32)
                ttnn.deallocate(o)
            if not ok:
                flush()
                continue

            legs = []
            with during(period=0.5) as clk:
                for r in range(a.rounds):
                    order = ("fused", "split", "split", "fused") if r % 2 == 0 else \
                            ("split", "fused", "fused", "split")
                    for nm in order:
                        ttnn.synchronize_device(dev)
                        t0 = time.perf_counter()
                        for _ in range(a.reps):
                            o = arms[nm]()
                            ttnn.deallocate(o)
                        ttnn.synchronize_device(dev)
                        legs.append((nm, 1e3 * (time.perf_counter() - t0) / a.reps))
            per = {nm: sorted(ms for n2, ms in legs if n2 == nm) for nm in arms}
            med = {nm: round(statistics.median(v), 4) for nm, v in per.items()}
            d = med["split"] - med["fused"]
            # float64 reference of the same inputs: resid + gate * (x @ w)
            ref = (r_t.to(torch.float64) + g_t[..., :D].to(torch.float64)
                   * (x_t.to(torch.float64) @ w_t.to(torch.float64)))
            err = {nm: dict(
                rel_l2=round(((kept[nm].to(torch.float64) - ref).norm() / ref.norm()).item(), 7),
                max_abs=round((kept[nm].to(torch.float64) - ref).abs().max().item(), 6)) for nm in arms}
            out["shapes"][name] = dict(
                K=K, ms_per_call=med, ms_min={nm: round(min(v), 4) for nm, v in per.items()},
                legs=[[nm, round(ms, 4)] for nm, ms in legs],
                split_minus_fused_ms=round(d, 4),
                ms_per_step_delta=round(24 * d, 4),       # 24 layers, one call of this shape each
                s_per_fold_delta=round(24 * d * 200 / B / 1e3, 4),
                vs_float64=err,
                arm_vs_arm_max_abs=round((kept["split"] - kept["fused"]).abs().max().item(), 6),
                clock_line=clk.line(), loadavg=round(os.getloadavg()[0], 2),
                gres_stats=list(T.DIT_GRES_STATS), mm_gres_stats=list(MR.STATS),
            )
            print(name, json.dumps(out["shapes"][name], default=str), flush=True)
            flush()
            for t in (x, w, resid, gate_src):
                ttnn.deallocate(t)

    tot = sum(v.get("s_per_fold_delta", 0.0) for v in out["shapes"].values())
    out["total_s_per_fold_split_minus_fused"] = round(tot, 4)
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    print("TOTAL split-minus-fused s/fold", tot, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
