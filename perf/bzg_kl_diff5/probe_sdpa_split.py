"""Where do the token DiT SDPA's 0.198 ms a call go: the two matmuls, or the softmax on top of them?

kl-diff5's census puts `sdpa_generic.sdpa:1442` at 0.1979 ms/call x 24 calls = 4.75 ms/step (0.119 s/fold) at 113 W
and 1337 MHz, so it is neither power- nor clock-limited, and its roof is ~0.09 ms (bias stream 35.65 MB = 0.082 ms at
435 GB/s, two matmuls 8.59 GFLOP = ~0.086 ms, overlapped). kl-diff4 closed every config lever on it and kl-sdpadiff
showed a cheaper bias format is SLOWER, so the limiter is per-tile work inside the compute kernel. This attributes the
0.11 ms of unexplained time without touching a kernel, by timing the pieces the fused call does, built from stock ttnn
at the served shapes:

  fused     the served `_sdpa32_fused` call (BH normal), [8,1,512,3072] qkv in L1 + [8,16,512,512] bias in DRAM
  qk        QK^T only: [8,16,512,64] @ [8,16,64,512] -> scores
  qk_bias   QK^T then one `ttnn.add` of the bias stream
  softmax   `ttnn.softmax` on a ready [8,16,512,512] scores tensor (the SFPU passes alone)
  pv        the second matmul only: [8,16,512,512] @ [8,16,512,64]
  stock     ttnn's own `transformer.scaled_dot_product_attention` with the same bias, for scale

The stock pieces are not a candidate implementation (they round between stages and stage scores through DRAM, which
the fused kernel does not), they are an attribution: if `qk + pv` is most of `fused`, the matmuls are the limiter and
the softmax is already hidden; if `softmax` alone is comparable to the gap, the SFPU passes are, and a lever would
have to cut passes rather than knobs. Arms are captured as traces and replayed interleaved, AICLK polled during.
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
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    import tt_bio.tenstorrent as T
    from tt_bio import boltz2 as B2

    dev = T.get_device()
    B, N, H, DH = a.batch, a.tokens, a.heads, a.head_dim
    scale = DH ** -0.5
    ckc = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True)
    torch.manual_seed(0)
    put = lambda t, mc, dt=ttnn.bfloat16: ttnn.from_torch(  # noqa: E731
        t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=dt, memory_config=mc)
    qkv = put((torch.randn(B, 1, N, 3 * H * DH) * 0.35).to(torch.bfloat16), ttnn.L1_MEMORY_CONFIG)
    bias_t = (torch.randn(B, H, N, N) * 1.8).to(torch.bfloat16)
    # The served bias is bfp8 (`dit_bias8`, PR #76) where the length is 16-aligned, which 512 is.
    bias8 = put(bias_t, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)
    q = put((torch.randn(B, H, N, DH) * 0.35).to(torch.bfloat16), ttnn.DRAM_MEMORY_CONFIG)
    k = put((torch.randn(B, H, DH, N) * 0.35).to(torch.bfloat16), ttnn.DRAM_MEMORY_CONFIG)
    v = put((torch.randn(B, H, N, DH) * 0.35).to(torch.bfloat16), ttnn.DRAM_MEMORY_CONFIG)
    kt = put((torch.randn(B, H, N, DH) * 0.35).to(torch.bfloat16), ttnn.DRAM_MEMORY_CONFIG)
    scores = put((torch.randn(B, H, N, N) * 1.2).to(torch.bfloat16), ttnn.DRAM_MEMORY_CONFIG)

    def fused():
        return T._sdpa32_fused(qkv, bias8, scale, H, out_dtype=ttnn.bfloat16,
                               memory_config=ttnn.L1_MEMORY_CONFIG)

    def qk():
        return ttnn.matmul(q, k, compute_kernel_config=ckc, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def qk_bias():
        s = ttnn.matmul(q, k, compute_kernel_config=ckc, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        o = ttnn.add(s, bias8, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(s)
        return o

    def soft():
        return ttnn.softmax(scores, dim=-1, compute_kernel_config=ckc, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def pv():
        return ttnn.matmul(scores, v, compute_kernel_config=ckc, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def stock():
        return ttnn.transformer.scaled_dot_product_attention(
            q, kt, v, attn_mask=bias8, is_causal=False, scale=scale, compute_kernel_config=ckc)

    arms = {"fused": fused, "qk": qk, "qk_bias": qk_bias, "softmax": soft, "pv": pv, "stock": stock}
    out = dict(machine=socket.gethostname(), visible=os.environ.get("TT_VISIBLE_DEVICES"),
               git=(ROOT / ".commit").read_text().strip() if (ROOT / ".commit").exists() else
               subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip(),
               shape=dict(B=B, N=N, H=H, DH=DH), reps=a.reps, rounds=a.rounds,
               roof=dict(bias_stream_ms=round(B * H * N * N * 1.0625 / 435.2e9 * 1e3, 4),
                         matmul_gflop=round(4 * B * H * N * N * DH / 1e9, 2)),
               started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flush = lambda: out_path.write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    traces, declined = {}, []
    with T.lever_scope(B2.BH_LEVERS_NORMAL):
        for name, fn in arms.items():
            try:
                o = fn()
                if o is None:
                    declined.append(name)
                    continue
                ttnn.deallocate(o)
                ttnn.synchronize_device(dev)
                tid = ttnn.begin_trace_capture(dev, cq_id=0)
                try:
                    for _ in range(a.reps):
                        ttnn.deallocate(fn())
                finally:
                    ttnn.end_trace_capture(dev, tid, cq_id=0)
                ttnn.synchronize_device(dev)
                traces[name] = tid
            except Exception as e:
                declined.append(f"{name}: {type(e).__name__}: {e}"[:200])
                flush()
        names = list(traces)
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
    med = {n: statistics.median(ms for nm, ms in legs if nm == n) for n in names}
    out.update(ms_per_call={n: round(v, 4) for n, v in med.items()}, declined=declined,
               legs=[[n, round(ms, 4)] for n, ms in legs], clock_line=clk.line(), aiclk=clk.summary(),
               loadavg=round(os.getloadavg()[0], 2),
               finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    flush()
    print("SPLIT", json.dumps({k: out[k] for k in ("ms_per_call", "declined", "clock_line")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
