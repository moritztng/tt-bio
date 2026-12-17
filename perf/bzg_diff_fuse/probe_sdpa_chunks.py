#!/usr/bin/env python3
"""Token-DiT SDPA at the served B=8 512-token shape: (q chunk, k chunk) arms against the BH normal plan.

The served plan is q 256 / k 256 on dit_qbox boxes, so every q chunk runs two k chunks and pays the online-softmax
rescale between them (a correction exp, a multiply over the running output and sum). A 512-key chunk does the
whole row in one pass: one max, one exp pass, one sum, no rescale. kl-diff4/5 closed every other config lever;
this one changes the arithmetic order of the softmax (one pass instead of two), so it is graded by rel_l2 against a
float64 reference of the same bf16/bfp8 inputs, beside the base arm's own rel_l2.

Each arm is captured as one trace of `reps` calls and replayed interleaved (ABBA), AICLK polled DURING.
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
    ap.add_argument("--reps", type=int, default=32, help="calls captured in one trace")
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--arms", default="base,q256k512,q128k512,q128k256,q64k512")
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
    from tt_bio.sdpa_generic import box_split

    dev = T.get_device()
    B, N, H, DH = a.batch, a.tokens, a.heads, a.head_dim
    scale = DH ** -0.5
    torch.manual_seed(0)
    qkv_t = (torch.randn(B, 1, N, 3 * H * DH) * 0.35).to(torch.bfloat16)
    bias_t = (torch.randn(B, H, N, N) * 1.8).to(torch.bfloat16)
    qkv = ttnn.from_torch(qkv_t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,
                          memory_config=ttnn.L1_MEMORY_CONFIG)
    mask = ttnn.from_torch(bias_t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat8_b,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)

    # float64 reference on the operands the device actually reads (bias after its bfp8 rounding).
    bias_dev = ttnn.to_torch(mask).double()
    q, k, v = (qkv_t.double()[:, 0, :, i * H * DH:(i + 1) * H * DH].reshape(B, N, H, DH).transpose(1, 2)
               for i in range(3))
    ref = torch.softmax(q @ k.transpose(-1, -2) * scale + bias_dev, dim=-1) @ v
    ref = ref.transpose(1, 2).reshape(B, N, H * DH)

    cores = dev.compute_with_storage_grid_size().x * dev.compute_with_storage_grid_size().y
    orig_chunks = T._sdpa32_chunks

    def plan_for(name):
        with T.lever_scope(B2.BH_LEVERS_NORMAL):
            base = orig_chunks(dev, B, H, N)
        if name == "base":
            return base
        qc, kc = (int(x) for x in name[1:].split("k"))
        bs = box_split(B, H, N // qc, cores)
        return qc, kc, base[2], bs[1] if bs else None

    out = dict(
        machine=socket.gethostname(), visible=os.environ.get("TT_VISIBLE_DEVICES"),
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        shape=dict(B=B, N=N, H=H, DH=DH), started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flush = lambda: out_path.write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    def call():
        return T._sdpa32_fused(qkv, mask, scale, H, out_dtype=ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)

    names, plans, kept, traces, errors = [], {}, {}, {}, {}
    for name in a.arms.split(","):
        p = plan_for(name)
        plans[name] = dict(q_chunk=p[0], k_chunk=p[1], boxes=None if p[3] is None else len(p[3]),
                           busiest_rows=None if p[3] is None else p[0] * max(
                               (b1 - b0) * (h1 - h0) * (q1 - q0) for b0, b1, h0, h1, q0, q1 in p[3]))
        T._sdpa32_chunks = lambda *_a, _p=p: _p
        try:
            with T.lever_scope(B2.BH_LEVERS_NORMAL):
                o = call(); ttnn.synchronize_device(dev)
                kept[name] = ttnn.to_torch(o).reshape(B, N, H * DH); ttnn.deallocate(o)
                o = call(); ttnn.deallocate(o); ttnn.synchronize_device(dev)
                tid = ttnn.begin_trace_capture(dev, cq_id=0)
                for _ in range(a.reps):
                    o = call(); ttnn.deallocate(o)
                ttnn.end_trace_capture(dev, tid, cq_id=0)
                ttnn.synchronize_device(dev)
                traces[name] = tid
                names.append(name)
        except Exception as e:  # an arm whose CBs do not fit is a result, not a crash
            errors[name] = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            T._sdpa32_chunks = orig_chunks
        print("ARM", name, plans[name], errors.get(name, "ok"), flush=True)
    out["plans"], out["errors"] = plans, errors
    rl2 = lambda x: float(((x.double() - ref).norm() / ref.norm()))  # noqa: E731
    out["rel_l2_vs_f64"] = {n: round(rl2(kept[n]), 6) for n in names}
    out["max_abs_vs_f64"] = {n: round(float((kept[n].double() - ref).abs().max()), 5) for n in names}
    out["bit_identical_to_base"] = {n: bool(torch.equal(kept[n], kept["base"])) for n in names if "base" in kept}
    flush()
    print("PARITY", json.dumps(out["rel_l2_vs_f64"]), flush=True)

    legs = []
    with during(period=0.25) as clk:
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
    out["delta_s_per_fold_vs_base"] = {n: round(24 * 200 * (med[n] - med["base"]) / B / 1e3, 4) for n in names}
    out["loadavg"] = round(os.getloadavg()[0], 2)
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    print("TIMING", json.dumps({k: out[k] for k in ("ms_per_call", "delta_s_per_fold_vs_base", "clock_line")}),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
