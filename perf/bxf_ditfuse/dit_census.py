#!/usr/bin/env python3
"""Census of OpenFold3's 24-block token DiT as the rollout runs it (bxf-ditfuse, method step 1).

Grabs one real DiT stack call out of a 512-token fold (the sampler run eagerly, OF3_DIFFUSION_TRACE=0,
so nothing is inside a capture when we grab it), then on those exact inputs:

  stack   the whole stack as a trace replay: device time of one step's DiT, host dispatch gone.
  calls   every ttnn / custom-kernel call the stack issues, by name, from one eager pass.
  ops     each call of block 0, replayed ALONE 24 times inside one trace (what that op costs when
          the 24 blocks' copies run back to back with nothing between them), times 1, i.e. per step.

SUM(ops) against `stack` says whether the stack is its ops (fuse to remove ops) or the ops are
cheaper alone than in place (the gap is stalls between programs). AICLK is sampled during the timed
replays. Usage, on a leased chip:

    TT_VISIBLE_DEVICES=11 TT_BIO_LEASE_CARDS=11 TT_BIO_LEASE_HOLDER=worker:bxf-ditfuse OF3_DIFFUSION_TRACE=0 \
      python3 perf/bxf_ditfuse/dit_census.py [--fast] --out out/census.json
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "perf", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

TTNN_OPS = ("linear", "matmul", "layer_norm", "addcmul", "multiply", "add", "reshape", "unsqueeze",
            "to_memory_config", "pad", "typecast", "sigmoid", "silu", "slice", "to_layout", "permute", "clone")


VIEW_OPS = ("reshape", "unsqueeze")


class Grabbed(Exception):
    pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--model", default="openfold3", choices=("openfold3", "mol1"),
                    help="mol1: Protenix's token DiT (`_token_dit_device`), stack only: eager, traced, call count")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--grab-call", type=int, default=3, help="which DiT stack call of the fold to grab")
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    assert a.model != "openfold3" or os.environ.get("OF3_DIFFUSION_TRACE") == "0", "run with OF3_DIFFUSION_TRACE=0"
    a.out.parent.mkdir(parents=True, exist_ok=True)

    from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor, _resolve_sampling_steps
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
    import ttnn
    import clocksample
    import tt_baseline as B
    import tt_bio.tenstorrent as T
    import tt_bio.openfold3_diffusion_transformer as D
    assert Path(T.__file__).resolve().is_relative_to(ROOT), T.__file__

    B.SAMPLING_STEPS = _resolve_sampling_steps(None, a.model)
    fx = ROOT / "perf" / "size512" / "fixtures"
    built = B.build_fold(a.model, ROOT / f".msa_xmodel_{a.model}_{a.size}",
                         fx / f"{a.target}_{a.size}.yaml", fx / f"{a.target}_{a.size}.a3m", fast=a.fast)
    one_fold, state = built[0], built[2]
    dev = None  # read off the grabbed tensor
    OUT: dict = {"mode": "fast" if a.fast else "normal", "size": a.size,
                 "levers": sorted(n for n in T._LEVERS_ACTIVE) if hasattr(T, "_LEVERS_ACTIVE") else None}

    clk_paths = clocksample._sysfs_paths()

    def clocked(fn, reps):
        """Median ms of `fn` + sync over >= `reps` runs, then the AICLK read DURING queued runs.

        A sampler thread reads nothing here: `synchronize_device` holds the GIL, so the thread never
        runs inside the window. The clock is read from this thread instead, between enqueueing four
        non-blocking runs and syncing on them, i.e. while the chip is executing them."""
        fn(); ttnn.synchronize_device(dev)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter(); fn(); ttnn.synchronize_device(dev)
            ts.append(time.perf_counter() - t0)
        mhz = []
        for _ in range(10):
            for _ in range(4):
                fn()
            r = clocksample._sysfs_reading(clk_paths)
            ttnn.synchronize_device(dev)
            if r and r[0][0] is not None:
                mhz.append(r[0][0])
        mhz.sort()
        return st.median(ts) * 1e3, ({"min": mhz[0], "median": mhz[len(mhz) // 2], "max": mhz[-1], "n": len(mhz)}
                                      if mhz else {})

    def traced(body, reps):
        """Capture `body` once, replay it; ms per replay (median) and AICLK during the replays."""
        body(); ttnn.synchronize_device(dev)          # compile outside the capture
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        body()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        try:
            return clocked(lambda: ttnn.execute_trace(dev, tid, cq_id=0, blocking=False), reps)
        finally:
            ttnn.release_trace(dev, tid)

    real_call = D.OF3DiffusionTransformer.__call__
    seen = [0]

    def grab(self, a_, s_, z_, tm_, tmc_, cache=None):
        nonlocal dev
        seen[0] += 1
        if seen[0] < a.grab_call:
            return real_call(self, a_, s_, z_, tm_, tmc_, cache=cache)
        dev = a_.device()
        OUT["a_shape"] = list(a_.shape)
        run = lambda: ttnn.deallocate(real_call(self, a_, s_, z_, tm_, tmc_, cache=cache))  # noqa: E731
        OUT["stack_eager_ms"], _ = clocked(run, 5)
        OUT["stack_traced_ms"], OUT["stack_aiclk"] = traced(run, a.reps)
        print(f"[stack] traced {OUT['stack_traced_ms']:.3f} ms eager {OUT['stack_eager_ms']:.3f} ms "
              f"aiclk {OUT['stack_aiclk']}", flush=True)

        # One eager pass with every call recorded; block 0's calls kept (deallocate held) for replay.
        rec, counts, blk = [], collections.Counter(), [None]
        saved = {}

        def wrap(mod, name, label):
            fn = getattr(mod, name)
            saved[(mod, name)] = fn

            def w(*ar, **kw):
                counts[(blk[0] is not None, label)] += 1
                out = fn(*ar, **kw)
                if blk[0] == 0:
                    rec.append((label, fn, ar, kw))
                return out
            setattr(mod, name, w)
        for n in TTNN_OPS:
            if hasattr(ttnn, n):
                wrap(ttnn, n, n)
        wrap(T, "_sdpa32_fused", "sdpa32_fused")
        wrap(D, "addcmul_at", "addcmul_at")
        real_dealloc, held = ttnn.deallocate, []
        real_blk = D._DiTBlock.__call__

        def blk_call(bself, *ar, **kw):
            blk[0] = bself.idx
            try:
                return real_blk(bself, *ar, **kw)
            finally:
                blk[0] = None
        D._DiTBlock.__call__ = blk_call
        # Block 0's frees are held, and so is any later free of a tensor block 0 read: its s-path
        # linears read the stack's shared LN(s) and conditioning, which the stack frees after block 23.
        # Holding every free instead runs the stack out of DRAM into a fallback that re-runs block 0.
        def hold(t, *r, **k):
            if blk[0] == 0 or any(t is x for _, _, ar, _ in rec for x in ar):
                held.append(t)
            else:
                real_dealloc(t, *r, **k)
        ttnn.deallocate = hold
        try:
            real_dealloc(real_call(self, a_, s_, z_, tm_, tmc_, cache=cache))
            ttnn.synchronize_device(dev)
        finally:
            ttnn.deallocate = real_dealloc
            D._DiTBlock.__call__ = real_blk
            for (mod, name), fn in saved.items():
                setattr(mod, name, fn)
        OUT["calls_in_blocks"] = sum(v for (inb, _), v in counts.items() if inb)
        OUT["calls_outside_blocks"] = sum(v for (inb, _), v in counts.items() if not inb)
        OUT["calls_by_name"] = {f"{'blk' if inb else 'stk'}:{k}": v for (inb, k), v in sorted(counts.items())}
        print(f"[calls] blocks {OUT['calls_in_blocks']} outside {OUT['calls_outside_blocks']} "
              f"{OUT['calls_by_name']}", flush=True)

        ops = []
        for i, (label, fn, ar, kw) in enumerate(rec):
            if label in VIEW_OPS:   # no program; captured in a trace it corrupts the next captures
                ops.append({"i": i, "op": label, "view": True})
                continue
            def body(fn=fn, ar=ar, kw=kw, label=label):
                for _ in range(24):
                    o = fn(*ar, **kw)
                    if o is not None and not isinstance(o, tuple):
                        real_dealloc(o)
            try:
                ms, clk = traced(body, a.reps)
            except Exception as e:  # noqa: BLE001 - a view op (reshape) or a refusal: record and go on
                ops.append({"i": i, "op": label, "error": str(e)[:160]})
                print(f"[op {i:2d}] {label:16s} ERROR {str(e)[:100]}", flush=True)
                continue
            shp = [list(t.shape) for t in ar if hasattr(t, "shape")]
            ops.append({"i": i, "op": label, "x24_ms": round(ms, 4), "shapes": shp, "aiclk": clk.get("median")})
            print(f"[op {i:2d}] {label:16s} x24 {ms:7.3f} ms {shp}", flush=True)
        OUT["ops"] = ops
        OUT["ops_sum_x24_ms"] = round(sum(o.get("x24_ms", 0.0) for o in ops), 3)
        print(f"[sum] block-0 ops x24 {OUT['ops_sum_x24_ms']} ms vs stack {OUT['stack_traced_ms']:.3f} ms", flush=True)
        for t in held:
            try:
                real_dealloc(t)
            except Exception:  # noqa: BLE001
                pass
        raise Grabbed

    if a.model == "mol1":
        # Protenix's token DiT: step 0 of the rollout runs eagerly (edm_device traces from step 1), so call 1 is grabbed
        # outside any capture. It reads its inputs without freeing them, so it re-runs in place.
        import tt_bio.protenix as P
        real_dit = P.DiffusionModule._token_dit_device

        def grab_mol1(self, a_t, s_t, biases, NT):
            nonlocal dev
            dev = a_t.device()
            OUT.update(model="mol1", a_shape=list(a_t.shape), NT=NT)
            run = lambda: ttnn.deallocate(real_dit(self, a_t, s_t, biases, NT))  # noqa: E731
            OUT["stack_eager_ms"], OUT["stack_eager_aiclk"] = clocked(run, 5)
            try:
                OUT["stack_traced_ms"], OUT["stack_aiclk"] = traced(run, a.reps)
            except Exception as e:  # noqa: BLE001 - a host upload inside the stack refuses capture
                OUT["stack_traced_error"] = str(e)[:200]
            counts = collections.Counter()
            saved = {}
            for n in TTNN_OPS:
                if hasattr(ttnn, n):
                    fn = saved[n] = getattr(ttnn, n)
                    setattr(ttnn, n, lambda *ar, _f=fn, _n=n, **kw: (counts.update([_n]), _f(*ar, **kw))[1])
            try:
                run(); ttnn.synchronize_device(dev)
            finally:
                for n, fn in saved.items():
                    setattr(ttnn, n, fn)
            OUT["calls_by_name"], OUT["calls_ttnn"] = dict(counts), sum(counts.values())
            print(f"[mol1] eager {OUT['stack_eager_ms']:.3f} ms {OUT['stack_eager_aiclk']} traced "
                  f"{OUT.get('stack_traced_ms', OUT.get('stack_traced_error'))} {OUT.get('stack_aiclk')} "
                  f"ttnn calls {OUT['calls_ttnn']} {OUT['calls_by_name']}", flush=True)
            raise Grabbed
        P.DiffusionModule._token_dit_device = grab_mol1
    else:
        D.OF3DiffusionTransformer.__call__ = grab
    try:
        one_fold()
    except Grabbed:
        pass
    a.out.write_text(json.dumps(OUT, indent=1))
    print(f"[done] {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
