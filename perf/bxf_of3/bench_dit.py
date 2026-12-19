#!/usr/bin/env python3
"""What one OpenFold3 DiT block's kernels cost in ISOLATION, against their own roofs (bxf-of3 pass 21).

The sub-op census says the diffusion rollout is 24 DiT blocks x ~12 `pair_mm.or_linear` a step, 200
steps, and that the rollout already replays a captured trace, so the 9.43 ms step (fast, 1350 MHz) is
device execution with host dispatch gone. This prices the step's own parts: each linear is timed alone
with the block's real weights, warm, synchronised, and reported in ms, GB/s (weights + activations) and
TFLOP/s beside a straight `clone` copy line measured on the same card.

Read it as: SUM(per-op isolated) x 24 blocks against a step measured in the SAME pass -- never a
constant pasted from an older one. The 9.43 ms this line used to name was pass 21's; on 12-19 the
traced sampler is 4.284 s / 200 = 21.4 ms a step. A sum near the step
means the ops are the step and the only lever is fewer/cheaper ops; a sum well under it means the gap
is per-op overhead inside the rollout, which a different program config or a wider batch can reach.

    TT_VISIBLE_DEVICES=22 TT_BIO_LEASE_CARDS=22 TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      python3 perf/bxf_of3/bench_dit.py --fast --out out/dit.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ELEM = {"BFLOAT16": 2.0, "FLOAT32": 4.0, "BFLOAT8_B": 1088.0 / 1024.0, "BFLOAT4_B": 576.0 / 1024.0,
        "UINT32": 4.0, "INT32": 4.0, "UINT16": 2.0, "UINT8": 1.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tree", type=Path, default=None)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--levers", default="")
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()

    tree = (a.tree or Path(__file__).resolve().parents[2]).resolve()
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(tree / "perf"))
    if a.levers:
        os.environ["TT_BIO_LEVERS"] = a.levers

    from tt_bio.main import (_detect_p300_devices, _find_ttnn_mesh_graph_descriptor,
                             _resolve_sampling_steps)
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    import ttnn
    import clocksample
    import tt_baseline as B
    import tt_bio.tenstorrent as T
    assert Path(T.__file__).resolve().is_relative_to(tree), f"tt_bio came from {T.__file__}"

    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "openfold3")
    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    msa_dir = tree / f".msa_xmodel_openfold3_{a.size}"
    built = B.build_fold("openfold3", msa_dir, tgt, a3m, fast=a.fast)
    one_fold, state = built[0], built[2]
    m = state.model
    dev = getattr(m, "device", None) or m.sampler.dm.dev

    # one warm fold so every weight is resident and the step's program cache is built
    t0 = time.perf_counter()
    with clocksample.during(period=0.5) as clk:
        fold_s, out = one_fold()
        ttnn.synchronize_device(dev)
    wall = time.perf_counter() - t0
    sm = clk.summary()
    clk_node = next(iter(sm.values())) if sm else {}
    print(f"[warm fold] wall={wall:.3f}s fold_s={fold_s:.3f}s aiclk={clk_node}", flush=True)

    dit = m.sampler.dm.dit
    blk = dit.blocks[0]

    def tbytes(t):
        n = 1
        for d in t.padded_shape:
            n *= int(d)
        return n * ELEM.get(str(t.dtype).split(".")[-1].upper(), 2.0)

    def timed(fn, reps=None):
        reps = reps or a.reps
        for _ in range(3):
            o = fn()
            if o is not None:
                ttnn.deallocate(o)
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        for _ in range(reps):
            o = fn()
            if o is not None:
                ttnn.deallocate(o)
        ttnn.synchronize_device(dev)
        return (time.perf_counter() - t0) * 1000.0 / reps

    S = a.size
    rows = []

    def act(c, dtype=ttnn.bfloat16):
        import torch
        return ttnn.from_torch(torch.zeros(1, S, c, dtype=torch.float32), dtype=dtype,
                               layout=ttnn.TILE_LAYOUT, device=dev)

    # the block's own weights, whatever dtype the shipped set gave them
    weights = []
    for name in ("qkv_w", "w_g", "w_o", "w_la", "w_lb", "w_lout"):
        w = getattr(blk, name, None)
        if w is None:
            continue
        wt = w() if callable(w) else w
        if not hasattr(wt, "padded_shape"):
            continue
        weights.append((name, wt))
    print("weights:", [(n, list(w.padded_shape), str(w.dtype).split(".")[-1]) for n, w in weights],
          flush=True)

    cache = {}
    for name, w in weights:
        c_in = int(w.padded_shape[-2])
        if c_in not in cache:
            cache[c_in] = act(c_in)
        x = cache[c_in]
        try:
            ms = timed(lambda: blk._lin_lp(x, w, ttnn.bfloat16))
        except Exception as exc:
            try:
                ms = timed(lambda: blk._lin(x, w))
            except Exception as exc2:
                rows.append({"op": name, "error": f"{type(exc2).__name__}: {exc2}"})
                continue
        c_out = int(w.padded_shape[-1])
        wb = tbytes(w)
        ab = tbytes(x) + S * c_out * 2.0
        fl = 2.0 * S * c_in * c_out
        rows.append({"op": name, "shape": f"[1,{S},{c_in}] x [{c_in},{c_out}]",
                     "wdtype": str(w.dtype).split(".")[-1], "ms": round(ms, 4),
                     "weight_mb": round(wb / 1e6, 2), "act_mb": round(ab / 1e6, 2),
                     "gb_s": round((wb + ab) / (ms / 1000.0) / 1e9, 1),
                     "tflop_s": round(fl / (ms / 1000.0) / 1e12, 2)})
        print(f"  {name:<8} {rows[-1]['shape']:<26} {ms:7.4f} ms  "
              f"{rows[-1]['gb_s']:7.1f} GB/s  {rows[-1]['tflop_s']:6.2f} TFLOP/s", flush=True)

    # roofs on the same card, same kind of work
    x768 = cache.get(768) or act(768)
    ms = timed(lambda: ttnn.clone(x768))
    rows.append({"op": "clone[1,S,768]", "ms": round(ms, 4),
                 "gb_s": round(2 * tbytes(x768) / (ms / 1000.0) / 1e9, 1)})
    print(f"  COPY LINE clone  {rows[-1]['ms']:7.4f} ms  {rows[-1]['gb_s']:7.1f} GB/s", flush=True)
    ms = timed(lambda: ttnn.layer_norm(x768))
    rows.append({"op": "layer_norm[1,S,768]", "ms": round(ms, 4),
                 "gb_s": round(2 * tbytes(x768) / (ms / 1000.0) / 1e9, 1)})
    print(f"  layer_norm       {rows[-1]['ms']:7.4f} ms  {rows[-1]['gb_s']:7.1f} GB/s", flush=True)

    lin_ms = sum(r["ms"] for r in rows if r.get("shape"))
    out_json = {
        "size": S, "fast": a.fast, "levers": a.levers, "tree": str(tree),
        "card": os.environ.get("TT_VISIBLE_DEVICES", "?"), "aiclk": clk_node,
        "warm_fold_s": round(fold_s, 3), "n_blocks": getattr(dit, "n_blocks", None),
        "per_block_linear_ms": round(lin_ms, 4),
        "per_step_linear_ms": round(lin_ms * (getattr(dit, "n_blocks", 24) or 24), 4),
        "rows": rows,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out_json, indent=1))
    print(f"\nper block linears {lin_ms:.4f} ms; x{out_json['n_blocks']} blocks = "
          f"{out_json['per_step_linear_ms']:.3f} ms a step, against the step measured by the "
          f"CALLER (roofall1219 12-19: sampler 4.284 s / 200 = 21.4 ms a step, fast, 512 tok, 1350 MHz)")
    print(f"WROTE {a.out}")


if __name__ == "__main__":
    main()
