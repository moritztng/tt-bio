#!/usr/bin/env python3
"""Price the one-core AdaLN at Boltz-2's served token shape before writing a bf16 variant of it.

kl-diff4 (KLDIFF4.md section 5) closed the multi-box `ln_split.adaln` and left one candidate: a fused
`shift + LN(x) * scale` that keeps each row tile on ONE core, so no cross-core reduction is paid. `fp32_ln.adaln`
already is that program (lever `adaln32`), but it takes an fp32 `x` and Boltz-2's token DiT runs bf16. This probe
times, at B=8 x 512 tokens (mt=128), D=768, every arm captured as one trace of `reps` calls, arms interleaved:

  pair_l1    the served pair: `ttnn.layer_norm` -> L1, then `addcmul_at` with the scale/shift windows (-> L1)
  pair_dram  the same pair to DRAM
  one32      `fp32_ln.adaln` on fp32 copies of x, scale, shift (made once, outside the trace), output bf16
  tc+one32   a bf16 -> fp32 typecast inside the trace, then `fp32_ln.adaln` (what wiring it today would cost)

If `one32` alone is not clearly below `pair_l1`, a bf16-input variant cannot win either (it only saves the read
of half the x bytes) and the lever is closed. Each arm's error is measured against a float64 reference.
"""
from __future__ import annotations

import argparse, json, os, socket, statistics, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=8 * 512)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--reps", type=int, default=24)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    import tt_bio.tenstorrent as T
    from tt_bio import boltz2 as B2
    from tt_bio import fp32_ln

    dev = T.get_device()
    M, D = a.rows, a.dim
    ckc = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True)
    out = dict(machine=socket.gethostname(), visible=os.environ.get("TT_VISIBLE_DEVICES"),
               git=(ROOT / ".commit").read_text().strip() if (ROOT / ".commit").exists() else
               subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip(),
               M=M, D=D, mt=M // 32, kt=D // 32, reps=a.reps, rounds=a.rounds,
               started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flush = lambda: out_path.write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    torch.manual_seed(0)
    x_t = (torch.randn(1, M, D) * 0.7).to(torch.bfloat16)
    sc_t = (0.5 + 0.2 * torch.randn(1, M, D)).to(torch.bfloat16)
    sh_t = (0.1 * torch.randn(1, M, D)).to(torch.bfloat16)
    put = lambda t, dt=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(  # noqa: E731
        t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=dt, memory_config=mc)
    x, sc, sh = put(x_t, mc=ttnn.L1_MEMORY_CONFIG), put(sc_t), put(sh_t)
    # fp32_ln reads fp32 x AND fp32 windows; Boltz-2's are bf16, so the fp32 arms read 2x the bytes of a bf16
    # variant on all three streams (an upper bound on what that variant would cost).
    x32 = put(x_t.float(), ttnn.float32)
    wsc, wsh = T._ColWin(put(sc_t.float(), ttnn.float32), 0, D, None), T._ColWin(put(sh_t.float(), ttnn.float32), 0, D, None)

    def pair(mc):
        def f():
            n = ttnn.layer_norm(x, epsilon=1e-5, compute_kernel_config=ckc, memory_config=mc)
            o = T._addcmul_at(sh, n, sc, D, z_off=0, memory_config=mc)
            ttnn.deallocate(n)
            return o
        return f

    def one32():
        return fp32_ln.adaln(x32, wsc, wsh, 1e-5, ttnn.bfloat16)

    def tc_one32():
        t = ttnn.typecast(x, ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        o = fp32_ln.adaln(t, wsc, wsh, 1e-5, ttnn.bfloat16)
        ttnn.deallocate(t)
        return o

    arms = {"pair_l1": pair(ttnn.L1_MEMORY_CONFIG), "pair_dram": pair(ttnn.DRAM_MEMORY_CONFIG),
            "one32": one32, "tc+one32": tc_one32}
    xf = x_t.to(torch.float64)
    mu = xf.mean(-1, keepdim=True)
    ref = (xf - mu) / torch.sqrt(((xf - mu) ** 2).mean(-1, keepdim=True) + 1e-5) * sc_t.double() + sh_t.double()
    res, err, declined, traces = {}, {}, [], {}
    with T.lever_scope(B2.BH_LEVERS_NORMAL), during(period=0.25) as clk:
        for nm, fn in arms.items():
            try:
                o = fn()
            except Exception as e:                      # an arm that cannot run is a result, not a crash
                declined.append(f"{nm}: {type(e).__name__}: {e}"[:200])
                continue
            if o is None:
                declined.append(nm)
                continue
            got = ttnn.to_torch(o).to(torch.float64).reshape(ref.shape)
            err[nm] = round(float((got - ref).pow(2).sum().sqrt() / ref.pow(2).sum().sqrt()), 6)
            ttnn.deallocate(o)
            ttnn.synchronize_device(dev)
            # Each output is 6.3 MB at mt=128: holding `reps` of them alive inside the capture clashes with the
            # next program's static CBs, so every call is freed as it is captured (the trace replays the same
            # allocate/free, which is what the fold does too).
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            try:
                for _ in range(a.reps):
                    ttnn.deallocate(fn())
            finally:
                ttnn.end_trace_capture(dev, tid, cq_id=0)
            ttnn.synchronize_device(dev)
            traces[nm] = (tid, [])
        for rnd in range(2 * a.rounds):
            for nm in (list(traces) if rnd % 2 == 0 else list(traces)[::-1]):
                tid, _ = traces[nm]
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                res.setdefault(nm, []).append(1e3 * (time.perf_counter() - t0) / a.reps)
    for nm, (tid, keep) in traces.items():
        ttnn.release_trace(dev, tid)
        for t in keep:
            ttnn.deallocate(t)
    out.update(ms={nm: round(statistics.median(v), 5) for nm, v in res.items()},
               ms_all={nm: [round(x, 5) for x in v] for nm, v in res.items()}, rel_l2=err, declined=declined,
               dram_roof_bf16_ms=round(4 * M * D * 2 / 435.2e9 * 1e3, 5), clock_line=clk.line(),
               aiclk=clk.summary(), loadavg=round(os.getloadavg()[0], 2),
               finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    flush()
    print(json.dumps({k: out[k] for k in ("ms", "rel_l2", "declined", "clock_line")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
