#!/usr/bin/env python3
"""Where the Boltz-2 token-DiT SDPA spends its 0.246 ms at B=8, 512 tokens, attributed by knobs.

The .33 venv runs the pip ttnn wheel, which has the device profiler compiled out, so a zone breakdown is done
by subtraction instead: each arm changes ONE thing in the served `_sdpa32_fused` call and the time it moves is
the cost of that part of the compute loop.

  fid=HiFi2 / LoFi   the two matmuls take 2 / 1 fidelity passes instead of 4: t(HiFi4) - t(LoFi) = 3/4 of the
                     matmul FPU time, so the matmul zone is about 4/3 of that difference.
  expa               exp_approx_mode: the exp SFPU zone (and how much of it is the exact exp's polynomial).
  k512               one key chunk per q chunk: no online-softmax rescale between chunks.
  q128k512           the same with q chunks of 128 rows (smaller qk intermediate).
  approx             math_approx_mode (recip / reductions approximate).

Every arm is captured as one trace of `reps` calls; arms are replayed interleaved over `rounds` rounds with
AICLK polled during the replays. Every arm's output is compared with the served arm by torch.equal and with a
float64 reference of the same inputs (rel_l2 and max abs).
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

ARMS = {
    # name: (fidelity, math_approx, exp_approx, q_chunk or None (served), k_chunk or None (served),
    #        fp32 dest, extra defines)
    "base": ("HiFi4", False, False, None, None, True, {}),
    "hifi2": ("HiFi2", False, False, None, None, True, {}),
    "lofi": ("LoFi", False, False, None, None, True, {}),
    "expa": ("HiFi4", False, True, None, None, True, {}),
    "approx": ("HiFi4", True, False, None, None, True, {}),
    "k512": ("HiFi4", False, False, None, 512, True, {}),
    "q128k512": ("HiFi4", False, False, 128, 512, True, {}),
    "q128": ("HiFi4", False, False, 128, None, True, {}),
    # the bias never leaves DRAM: the reader pushes cb_mask_in without filling it (timing only, output is wrong)
    "nomask": ("HiFi4", False, False, None, None, True, {"ABLATE_MASK_READ": "1"}),
    "nomask_lofi": ("LoFi", False, False, None, None, True, {"ABLATE_MASK_READ": "1"}),
    "dst16": ("HiFi4", False, False, None, None, False, {}),
    # the reader's DRAM/NoC read barrier cadence: the wheel's get_barrier_read_threshold gives 2 tiles at ~110+ cores
    **{f"bar{t}": ("HiFi4", False, False, None, None, True, {"READER_BARRIER_T": str(t)}) for t in (4, 8, 16, 32, 64)},
    "bar16_lofi": ("LoFi", False, False, None, None, True, {"READER_BARRIER_T": "16"}),
    # mask key tiles read in a per-core rotated column order (sdpa_generic MASK_ROT), same CB slots
    "rot": ("HiFi4", False, False, None, None, True, {"MASK_ROT": "1"}),
    "rot_bar4": ("HiFi4", False, False, None, None, True, {"MASK_ROT": "1", "READER_BARRIER_T": "4"}),
    "rot_bar8": ("HiFi4", False, False, None, None, True, {"MASK_ROT": "1", "READER_BARRIER_T": "8"}),
    "rot_lofi": ("LoFi", False, False, None, None, True, {"MASK_ROT": "1"}),
    # the bias stored bfp8 (half the bytes); "_mask" is consumed here, not passed as a define
    "b8": ("HiFi4", False, False, None, None, True, {"_mask": "bfp8"}),
    "b8_nomask": ("HiFi4", False, False, None, None, True, {"_mask": "bfp8", "ABLATE_MASK_READ": "1"}),
    "b8_lofi": ("LoFi", False, False, None, None, True, {"_mask": "bfp8"}),
    # with the bias bfp8 the call is near the compute floor, so the box plan matters again: q128 doubles the
    # number of units (8 x 16 x 4 = 512 over 110 cores, 93 % wave efficiency vs 78 %) at the same bias bytes.
    "b8_hifi2": ("HiFi2", False, False, None, None, True, {"_mask": "bfp8"}),
    "b8_q128": ("HiFi4", False, False, 128, None, True, {"_mask": "bfp8"}),
    "b8_q128k512": ("HiFi4", False, False, 128, 512, True, {"_mask": "bfp8"}),
    "b8_q128_hifi2": ("HiFi2", False, False, 128, None, True, {"_mask": "bfp8"}),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--reps", type=int, default=24, help="calls captured in one trace")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--arms", default="base,lofi,nomask,nomask_lofi,dst16,q128")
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
    from tt_bio import sdpa_generic as SG

    dev = T.get_device()
    B, N, H, DH = a.batch, a.tokens, a.heads, a.head_dim
    scale = DH ** -0.5
    torch.manual_seed(0)
    qkv_t = (torch.randn(B, 1, N, 3 * H * DH) * 0.35).to(torch.bfloat16)
    bias_t = (torch.randn(B, H, N, N) * 1.8).to(torch.bfloat16)
    qkv = ttnn.from_torch(qkv_t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,
                          memory_config=ttnn.L1_MEMORY_CONFIG)
    mask = ttnn.from_torch(bias_t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)
    masks = {"bf16": mask, "bfp8": ttnn.from_torch(bias_t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat8_b,
                                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)}

    # float64 reference: softmax((q k^T + bias) * scale) v, the kernel's order (mask before the scale).
    x = qkv_t.double().reshape(B, N, 3, H, DH)
    q, k, v = (x[:, :, i].permute(0, 2, 1, 3) for i in range(3))
    s = (q @ k.transpose(-1, -2) + bias_t.double()) * scale
    ref = (torch.softmax(s, -1) @ v).permute(0, 2, 1, 3).reshape(B, 1, N, H * DH)

    names = [n for n in a.arms.split(",")]
    out = dict(
        machine=socket.gethostname(), visible=os.environ.get("TT_VISIBLE_DEVICES"),
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        shape=dict(B=B, N=N, H=H, DH=DH), arms={n: ARMS[n] for n in names},
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flush = lambda: out_path.write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    def call(name):
        fid, approx, expa, qc, kc, f32d, extra = ARMS[name]
        extra = dict(extra)
        m = masks[extra.pop("_mask", "bf16")]
        chunk, k_chunk, grid, boxes = T._sdpa32_chunks(dev, B, H, N)
        if qc or kc:
            chunk, k_chunk = qc or chunk, kc or k_chunk
            boxes = None
            if T.lever("dit_qbox"):
                bs = SG.box_split(B, H, N // chunk, grid[0] * grid[1])
                boxes = bs[1] if bs else None
        o = ttnn.allocate_tensor_on_device(ttnn.Shape([B, 1, N, H * DH]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                           ttnn.L1_MEMORY_CONFIG)
        ckc = (getattr(ttnn.MathFidelity, fid), approx, f32d, False)
        SG.sdpa(dev, qkv, qkv, qkv, m, o, chunk, k_chunk, grid, ckc, scale, qkv_fused=H, boxes=boxes,
                exp_approx_mode=expa, defines_extra=extra or None)
        return o

    kept, traces, info, failed = {}, {}, {}, {}
    with T.lever_scope(B2.BH_LEVERS_NORMAL):
        info["served_chunks"] = [str(c) for c in T._sdpa32_chunks(dev, B, H, N)[:3]]
        # the served program, as the fold calls it: the base arm must be bit-identical to it
        o = T._sdpa32_fused(qkv, mask, scale, H, out_dtype=ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
        served = ttnn.to_torch(o); ttnn.deallocate(o)
        for name in names:
            try:
                o = call(name); ttnn.synchronize_device(dev)
            except Exception as e:  # an L1 refusal or a plan the kernel declines is a result, not a crash
                failed[name] = f"{type(e).__name__}: {str(e)[:300]}"
                print("ARM-FAILED", name, failed[name], flush=True)
                continue
            kept[name] = ttnn.to_torch(o); ttnn.deallocate(o)
            o = call(name); ttnn.deallocate(o); ttnn.synchronize_device(dev)
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            for _ in range(a.reps):
                o = call(name); ttnn.deallocate(o)
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ttnn.synchronize_device(dev)
            traces[name] = tid
    names = [n for n in names if n in traces]
    out["info"], out["failed"] = info, failed
    out["base_equals_served"] = bool(torch.equal(kept["base"], served)) if "base" in kept else None

    def err(t):
        d = t.double() - ref
        return dict(rel_l2=round(float(d.norm() / ref.norm()), 6), max_abs=round(float(d.abs().max()), 6))
    out["err_vs_f64"] = {n: err(kept[n]) for n in names}
    out["bit_identical_to_base"] = {n: bool(torch.equal(kept[n], kept["base"])) for n in names}
    flush()
    print("PARITY", json.dumps(out["bit_identical_to_base"]), json.dumps(out["err_vs_f64"]), flush=True)

    legs = []
    with during(period=0.5) as clk:
        for r in range(a.rounds):
            for name in (names if r % 2 == 0 else names[::-1]):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, traces[name], cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                legs.append((name, 1e3 * (time.perf_counter() - t0) / a.reps))
    for tid in traces.values():
        ttnn.release_trace(dev, tid)
    out["clock_line"] = clk.line()
    out["legs"] = [[n, round(ms, 4)] for n, ms in legs]
    med = {n: statistics.median(ms for nm, ms in legs if nm == n) for n in names}
    out["ms_per_call"] = {n: round(v, 4) for n, v in med.items()}
    out["delta_ms_per_call_vs_base"] = {n: round(med[n] - med["base"], 4) for n in names}
    # 24 token layers x 200 steps a rollout, per fold at batch B
    out["delta_s_per_fold_vs_base"] = {n: round(24 * 200 * (med[n] - med["base"]) / B / 1e3, 4) for n in names}
    out["loadavg"] = round(os.getloadavg()[0], 2)
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    print("TIMING", json.dumps({k: out[k] for k in ("ms_per_call", "delta_s_per_fold_vs_base", "clock_line")}),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
