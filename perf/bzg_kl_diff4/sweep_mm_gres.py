#!/usr/bin/env python3
"""Block-config sweep of the fused gated residual (`mm_gres`) at the served B=8 shapes.

`dit_gres_mm` runs one config, `(13, 4, 2, 1, 2)` on the 12x10 grid, for every shape with 100 <= mt <= 130.
At kt=32 (attention out-projection) that reads 72 % of the HiFi4 roof; at kt=48 (transition out-projection,
K=1536) only 52 %, where it now loses to stock ttnn. The grid pins per_core_M=13 and per_core_N=2 (10 x 12
cores over mt=128, nt=24), so the free knob is the K block and the subblock shape.

Every config is checked against the shipped one for value agreement before it is timed, and timed interleaved
with it so a drifting host or clock cannot create a winner.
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

BASE = (13, 4, 2, 1, 2)
SHAPES = (("attn_out", 1024), ("trans_out", 1536))


def configs(kt: int):
    """`(13, kb, 2, sh, sw)` for every K block that divides kt, both subblock shapes that fit an fp32 dest."""
    out = []
    for kb in (2, 3, 4, 6, 8, 12, 16):
        if kt % kb:
            continue
        for sh, sw in ((1, 2), (1, 1)):
            out.append((13, kb, 2, sh, sw))
    return out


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
        shape=dict(B=B, N=N, D=D), base_cfg=list(BASE), reps=a.reps, rounds=a.rounds,
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), shapes={},
    )
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flush = lambda: out_path.write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    torch.manual_seed(0)
    with T.lever_scope(B2.BH_LEVERS_NORMAL):
        for name, K in SHAPES:
            kt = K // 32
            x_t = (torch.randn(B, N, K) * 0.3).to(torch.bfloat16)
            w_t = (torch.randn(K, D) * 0.05).to(torch.bfloat16)
            r_t = (torch.randn(B, N, D) * 0.5).to(torch.bfloat16)
            g_t = torch.rand(B, N, 2 * D).to(torch.bfloat16)
            mk = lambda t, mc: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev,  # noqa: E731
                                               dtype=ttnn.bfloat16, memory_config=mc)
            x, w = mk(x_t, ttnn.L1_MEMORY_CONFIG), mk(w_t, ttnn.DRAM_MEMORY_CONFIG)
            resid, gate_src = mk(r_t, ttnn.DRAM_MEMORY_CONFIG), mk(g_t, ttnn.L1_MEMORY_CONFIG)
            gw = (gate_src, 0, D, None)
            ref64 = (r_t.to(torch.float64) + g_t[..., :D].to(torch.float64)
                     * (x_t.to(torch.float64) @ w_t.to(torch.float64)))

            def run(cfg):
                return MR.matmul_gate_add(x, w, None, gw, resid, cfg, T.COMPUTE_GRID_MAIN, ckc, transpose=False)

            def value(cfg):
                """(rel_l2 vs float64, max abs vs the shipped config) or the exception that refused it."""
                try:
                    o = run(cfg)
                except Exception as e:                       # a block this shape cannot place
                    return None, f"{type(e).__name__}: {str(e)[:120]}"
                if o is None:
                    return None, "declined"
                ttnn.synchronize_device(dev)
                t = ttnn.to_torch(o).to(torch.float32)
                ttnn.deallocate(o)
                return t, None

            base_t, err = value(BASE)
            if base_t is None:
                out["shapes"][name] = dict(K=K, error=f"base refused: {err}")
                flush()
                continue
            rows = []
            for cfg in configs(kt):
                t, err = value(cfg)
                rows.append(dict(cfg=list(cfg), refused=err,
                                 rel_l2_f64=None if t is None else round(
                                     ((t.to(torch.float64) - ref64).norm() / ref64.norm()).item(), 7),
                                 max_abs_vs_base=None if t is None else round(
                                     (t - base_t).abs().max().item(), 6)))
            ok = [r for r in rows if r["refused"] is None]

            # Time each surviving config interleaved with the shipped one.
            with during(period=0.5) as clk:
                for r in ok:
                    cfg = tuple(r["cfg"])
                    legs = []
                    pair = (("base", BASE), ("cand", cfg))
                    for rnd in range(a.rounds):
                        order = (pair[0], pair[1], pair[1], pair[0]) if rnd % 2 == 0 else \
                                (pair[1], pair[0], pair[0], pair[1])
                        for label, c in order:
                            ttnn.synchronize_device(dev)
                            t0 = time.perf_counter()
                            for _ in range(a.reps):
                                o = run(c)
                                ttnn.deallocate(o)
                            ttnn.synchronize_device(dev)
                            legs.append((label, 1e3 * (time.perf_counter() - t0) / a.reps))
                    per = {k: sorted(ms for n2, ms in legs if n2 == k) for k in ("base", "cand")}
                    r["ms_base"] = round(statistics.median(per["base"]), 4)
                    r["ms_cand"] = round(statistics.median(per["cand"]), 4)
                    r["delta_ms"] = round(r["ms_cand"] - r["ms_base"], 4)
                    r["s_per_fold"] = round(24 * r["delta_ms"] * 200 / B / 1e3, 4)
                    print(name, json.dumps(r), flush=True)
            best = min((r for r in ok if "delta_ms" in r), key=lambda r: r["delta_ms"], default=None)
            out["shapes"][name] = dict(K=K, kt=kt, rows=rows, best=best,
                                       clock_line=clk.line(), loadavg=round(os.getloadavg()[0], 2))
            flush()
            for t in (x, w, resid, gate_src):
                ttnn.deallocate(t)

    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    for name, v in out["shapes"].items():
        print("BEST", name, json.dumps(v.get("best")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
