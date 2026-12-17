#!/usr/bin/env python3
"""Token-DiT SDPA at the served B=8 512-token shape with the pair bias in bf16 vs bfp8.

The bias is the single largest DRAM stream in a B=8 diffusion step (24 calls x 67.1 MB = 1.61 GB,
3.70 ms of a 435 GB/s roof against 6.53 ms measured), and it is a rollout invariant staged once per
fold, so its storage format is free to choose. This prices the format change and measures what it
costs in attention output against a float64 reference of the same inputs.

Arms are interleaved (A B B A ...) and every arm is timed synced, with AICLK polled during the loop.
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--ref-heads", type=int, default=4, help="(sample, head) pairs checked in float64")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    import tt_bio.tenstorrent as T
    from tt_bio import boltz2 as B2

    dev = T.get_device()
    B, N, H, DH = a.batch, a.tokens, a.heads, a.head_dim
    scale = DH ** -0.5

    torch.manual_seed(0)
    # q, k, v as the fused projection writes them: one [B, 1, N, 3*H*DH] row block, bf16.
    qkv_t = (torch.randn(B, 1, N, 3 * H * DH) * 0.35).to(torch.bfloat16)
    # The pair bias after _stage_token_bias's sqrt(TOKEN_DIM / TOKEN_N_HEADS) scale: O(1) logits.
    bias_t = (torch.randn(B, H, N, N) * 1.8).to(torch.bfloat16)

    qkv = ttnn.from_torch(qkv_t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,
                          memory_config=ttnn.L1_MEMORY_CONFIG)
    masks = {
        "bf16": ttnn.from_torch(bias_t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG),
        "bfp8": ttnn.from_torch(bias_t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat8_b,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG),
    }

    out = dict(
        machine=socket.gethostname(), visible=os.environ.get("TT_VISIBLE_DEVICES"),
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        shape=dict(B=B, N=N, H=H, DH=DH),
        bias_mb=dict(bf16=round(B * H * N * N * 2 / 1e6, 1), bfp8=round(B * H * N * N * 1.0625 / 1e6, 1)),
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flush = lambda: out_path.write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    with T.lever_scope(B2.BH_LEVERS_NORMAL):
        def call(name):
            return T._sdpa32_fused(qkv, masks[name], scale, H, out_dtype=ttnn.bfloat16,
                                   memory_config=ttnn.L1_MEMORY_CONFIG)

        # Warm both arms (JIT + program cache) before any timing.
        kept = {}
        for name in ("bf16", "bfp8"):
            o = call(name)
            ttnn.synchronize_device(dev)
            kept[name] = ttnn.to_torch(o).to(torch.float32)
            ttnn.deallocate(o)

        legs = []
        with during(period=0.5) as clk:
            for r in range(a.rounds):
                order = ("bf16", "bfp8", "bfp8", "bf16") if r % 2 == 0 else ("bfp8", "bf16", "bf16", "bfp8")
                for name in order:
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter()
                    for _ in range(a.reps):
                        o = call(name)
                        ttnn.deallocate(o)
                    ttnn.synchronize_device(dev)
                    legs.append((name, 1e3 * (time.perf_counter() - t0) / a.reps))
        out["clock_line"] = clk.line()
        out["legs"] = [[n, round(ms, 4)] for n, ms in legs]
        per_arm = {n: sorted(ms for nm, ms in legs if nm == n) for n in ("bf16", "bfp8")}
        out["ms_per_call"] = {n: round(statistics.median(v), 4) for n, v in per_arm.items()}
        out["ms_per_call_min"] = {n: round(min(v), 4) for n, v in per_arm.items()}
        d = out["ms_per_call"]["bfp8"] - out["ms_per_call"]["bf16"]
        out["delta_ms_per_call"] = round(d, 4)
        out["delta_ms_per_step"] = round(24 * d, 4)        # 24 token-DiT layers a step
        out["delta_s_per_fold"] = round(24 * d * 200 / B / 1e3, 4)
        out["loadavg"] = round(os.getloadavg()[0], 2)
        flush()
        print("TIMING", json.dumps({k: out[k] for k in ("ms_per_call", "delta_ms_per_call",
                                                        "delta_s_per_fold", "clock_line")}), flush=True)

    # Accuracy of each arm against a float64 reference of the same inputs, on a few (sample, head) pairs.
    q64 = qkv_t.to(torch.float64)
    b64 = bias_t.to(torch.float64)
    errs = {"bf16": [], "bfp8": []}
    pairs = [(b, h) for b in range(min(2, B)) for h in range(0, H, max(1, H // max(1, a.ref_heads // 2)))]
    pairs = pairs[:a.ref_heads]
    for b, h in pairs:
        qh = q64[b, 0, :, h * DH:(h + 1) * DH]
        kh = q64[b, 0, :, H * DH + h * DH:H * DH + (h + 1) * DH]
        vh = q64[b, 0, :, 2 * H * DH + h * DH:2 * H * DH + (h + 1) * DH]
        s = (qh @ kh.T + b64[b, h]) * scale
        ref = (torch.softmax(s, dim=-1) @ vh)
        den = ref.abs().max().item()
        for name in ("bf16", "bfp8"):
            got = kept[name][b, 0, :, h * DH:(h + 1) * DH].to(torch.float64)
            errs[name].append(dict(b=b, h=h,
                                   max_abs=round((got - ref).abs().max().item(), 6),
                                   rel_l2=round(((got - ref).norm() / ref.norm()).item(), 6),
                                   rel_max=round((got - ref).abs().max().item() / den, 6)))
    out["ref_float64"] = errs
    out["ref_summary"] = {n: dict(max_abs=max(e["max_abs"] for e in v),
                                  rel_l2=max(e["rel_l2"] for e in v),
                                  rel_max=max(e["rel_max"] for e in v)) for n, v in errs.items()}
    out["arm_vs_arm"] = dict(
        max_abs=round((kept["bfp8"] - kept["bf16"]).abs().max().item(), 6),
        rel_l2=round(((kept["bfp8"] - kept["bf16"]).norm() / kept["bf16"].norm()).item(), 6),
    )
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    print("ACCURACY", json.dumps({"ref_summary": out["ref_summary"], "arm_vs_arm": out["arm_vs_arm"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
