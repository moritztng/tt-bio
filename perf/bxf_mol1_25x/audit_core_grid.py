#!/usr/bin/env python3
"""Audit explicit core_grid=CORE_GRID_MAIN linear/matmul calls in Mol-1 cfcb_512 --fast."""
import argparse
import json
import os
import statistics
import sys
import time
import traceback
from collections import Counter
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--target", default="cfcb")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()

    tree = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(tree / "perf"))

    from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    import torch
    import ttnn
    import tt_bio.tenstorrent as T
    import tt_baseline as B
    import clocksample

    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    _c = os.environ.get("TT_VISIBLE_DEVICES", "0").replace(",", "_")
    msa_dir = tree / f".msa_cg_mol1_{a.size}_c{_c}"
    one_fold, meta, state = B.build_fold(
        "mol1", msa_dir, tgt, a3m, fast=a.fast, instrument=False,
        recycling_steps=a.recycles, samples=1)[:3]
    dev = state.model.diffusion.dev

    # Warm once unhooked
    one_fold()
    ttnn.synchronize_device(dev)

    counts = Counter()
    callsite = {}

    orig_linear = ttnn.linear
    orig_matmul = ttnn.matmul

    def record(op_name, args, kw):
        cg = kw.get("core_grid", None)
        if cg is None or len(args) < 2:
            return
        x, w = args[0], args[1]
        if not hasattr(x, "shape") or not hasattr(w, "shape"):
            return
        bias = kw.get("bias", None)
        ckc = kw.get("compute_kernel_config", None)
        fid = str(getattr(ckc, "math_fidelity", None))
        fp32 = bool(getattr(ckc, "fp32_dest_acc_en", False))
        act = str(kw.get("activation", None))
        out_dt = str(kw.get("dtype", x.dtype))
        key = (
            op_name,
            tuple(int(d) for d in x.shape),
            tuple(int(d) for d in w.shape),
            str(x.dtype),
            str(w.dtype),
            out_dt,
            bias is not None,
            fid,
            fp32,
            act,
            str(cg),
            bool(kw.get("transpose_a", False)),
            bool(kw.get("transpose_b", False)),
        )
        counts[key] += 1
        if key not in callsite:
            st = traceback.extract_stack(limit=8)
            fr = [f"{Path(f.filename).name}:{f.lineno}:{f.name}" for f in st[:-2] if "tt_bio" in f.filename]
            callsite[key] = " <- ".join(fr[-3:])

    def wrap_linear(*args, **kw):
        record("linear", args, kw)
        return orig_linear(*args, **kw)

    def wrap_matmul(*args, **kw):
        record("matmul", args, kw)
        return orig_matmul(*args, **kw)

    ttnn.linear = wrap_linear
    ttnn.matmul = wrap_matmul
    try:
        one_fold()
        ttnn.synchronize_device(dev)
    finally:
        ttnn.linear = orig_linear
        ttnn.matmul = orig_matmul

    def parse_dt(s):
        if "bfloat8" in s:
            return ttnn.bfloat8_b
        if "float32" in s:
            return ttnn.float32
        return ttnn.bfloat16

    def parse_fid(s):
        if "LoFi" in s:
            return ttnn.MathFidelity.LoFi
        if "HiFi2" in s:
            return ttnn.MathFidelity.HiFi2
        return ttnn.MathFidelity.HiFi4

    rows = []
    with clocksample.during(period=0.5) as clk:
        for key, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            op_name, xs, ws, xdt_s, wdt_s, odt_s, has_b, fid_s, fp32, act_s, cg_s, ta, tb = key
            if act_s != "None":
                rows.append({"op": op_name, "x": xs, "w": ws, "n": n, "callsite": callsite[key], "skipped": f"act={act_s}"})
                continue
            try:
                xdt, wdt, odt = parse_dt(xdt_s), parse_dt(wdt_s), parse_dt(odt_s)
                ckc = ttnn.init_device_compute_kernel_config(
                    dev.arch(), math_fidelity=parse_fid(fid_s),
                    math_approx_mode=False, fp32_dest_acc_en=fp32, packer_l1_acc=fp32)
                torch.manual_seed(0)
                tx = torch.randn(*xs, dtype=torch.float32) * 0.1
                tw = torch.randn(*ws, dtype=torch.float32) * 0.1
                x_tt = ttnn.from_torch(tx, dtype=xdt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                w_tt = ttnn.from_torch(tw, dtype=wdt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                b_tt = None
                if has_b and op_name == "linear":
                    b_tt = ttnn.from_torch(torch.randn(ws[-1], dtype=torch.float32) * 0.05, dtype=odt,
                                          layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                fn = orig_linear if op_name == "linear" else orig_matmul
                kw_base = {"compute_kernel_config": ckc, "dtype": odt}
                if op_name == "linear" and b_tt is not None:
                    kw_base["bias"] = b_tt
                if op_name == "matmul":
                    kw_base["transpose_a"] = ta
                    kw_base["transpose_b"] = tb
                kw_cg = dict(kw_base, core_grid=T.CORE_GRID_MAIN)

                def bench(kw):
                    o = fn(x_tt, w_tt, **kw)
                    ttnn.synchronize_device(dev)
                    out_t = ttnn.to_torch(o).float()
                    ttnn.deallocate(o)
                    ts = []
                    for _ in range(a.reps):
                        ttnn.synchronize_device(dev)
                        t0 = time.perf_counter()
                        o = fn(x_tt, w_tt, **kw)
                        ttnn.synchronize_device(dev)
                        ts.append((time.perf_counter() - t0) * 1000.0)
                        ttnn.deallocate(o)
                    return statistics.median(ts), out_t

                t_cg, o_cg = bench(kw_cg)
                t_auto, o_auto = bench(kw_base)
                diff = float((o_cg - o_auto).abs().max().item())
                save_ms = (t_cg - t_auto) * n
                row = {
                    "op": op_name, "x": xs, "w": ws, "n": n,
                    "xdt": xdt_s, "wdt": wdt_s, "odt": odt_s, "fid": fid_s, "fp32": fp32, "bias": has_b,
                    "ms_cg": round(t_cg, 4), "ms_auto": round(t_auto, 4),
                    "ratio_cg_over_auto": round(t_cg / t_auto, 3) if t_auto else None,
                    "est_save_ms_per_fold": round(save_ms, 2),
                    "max_abs_diff": round(diff, 6),
                    "callsite": callsite[key],
                }
                rows.append(row)
                ttnn.deallocate(x_tt)
                ttnn.deallocate(w_tt)
                if b_tt is not None:
                    ttnn.deallocate(b_tt)
                print(f"{op_name:6s} n={n:4d} x={xs} w={ws} dt={xdt_s[-7:]}/{wdt_s[-7:]} "
                      f"cg={t_cg:.3f}ms auto={t_auto:.3f}ms ({row['ratio_cg_over_auto']}x) "
                      f"save={save_ms:+.1f}ms/f diff={diff:.2e} | {callsite[key]}", flush=True)
            except Exception as e:
                rows.append({"op": op_name, "x": xs, "w": ws, "n": n, "callsite": callsite[key], "error": repr(e)})
                print(f"ERR {op_name} x={xs} w={ws}: {e}", flush=True)

    rows.sort(key=lambda r: -r.get("est_save_ms_per_fold", -1e9))
    res = {"target": a.target, "size": a.size, "fast": a.fast, "aiclk": clk.summary(), "rows": rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print("\n=== TOP SAVINGS ===", flush=True)
    for r in rows[:15]:
        print(r, flush=True)


if __name__ == "__main__":
    main()
