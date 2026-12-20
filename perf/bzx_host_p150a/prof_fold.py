#!/usr/bin/env python3
"""Profile one warm Boltz-2 512 normal fold on origin/main (cProfile + optional call counters)."""
import argparse
import cProfile
import io
import json
import os
import pstats
import signal
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["cprofile", "pyspy_target", "counts"], default="cprofile")
    ap.add_argument("--wpair", action="store_true")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--pyspy-wait", type=float, default=0.0)
    a = ap.parse_args()

    tree = a.tree.resolve()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))

    import tt_bio.tenstorrent as T
    import tt_baseline as B
    sys.path.insert(0, str(tree / "perf"))
    import clocksample
    from tt_bio.main import (_resolve_sampling_steps, _resolve_recycling_steps,
                             _detect_p300_devices, _find_ttnn_mesh_graph_descriptor)

    assert Path(T.__file__).resolve().is_relative_to(tree), T.__file__
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    snap = list(sys.path)
    sys.path.insert(0, str(tree / "perf" / "other512"))
    from fold_ab_multi import patch_boltz2_cfg
    sys.path[:] = snap
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    patch_boltz2_cfg(diffusion_trace=True)

    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    msa_dir = tree / f".msa_xmodel_boltz2_{a.size}"
    one_fold, meta, state = B.build_fold(
        "boltz2", msa_dir, tgt, a3m, fast=False, instrument=False, trace=True, recycling_steps=None
    )[:3]

    if a.wpair:
        ab = T.parse_levers("trimul_t1_wpair")
        for o in [state.model, *vars(state.model).values()]:
            if isinstance(getattr(o, "_levers", None), frozenset):
                o._levers = o._levers | ab

    # Warmup
    for i in range(a.warmup):
        tc0, tp0 = time.thread_time(), time.process_time()
        with clocksample.during(period=0.5) as clk:
            fs, m = one_fold()
        mc, pc = time.thread_time() - tc0, time.process_time() - tp0
        cs = clk.summary().get(0) or {}
        print(f"[warm {i}] fold={fs:.3f}s main_cpu={mc:.3f}s proc_cpu={pc:.3f}s "
              f"host_frac={mc/fs:.3f} aiclk_med={cs.get('median')} min={cs.get('min')} "
              f"plddt={m.get('plddt')}", flush=True)

    if a.mode == "cprofile":
        # One clean uninstrumented fold first
        tc0, tp0 = time.thread_time(), time.process_time()
        with clocksample.during(period=0.5) as clk:
            fs, m = one_fold()
        mc, pc = time.thread_time() - tc0, time.process_time() - tp0
        cs = clk.summary().get(0) or {}
        clean = {"fold_s": round(fs, 4), "main_cpu_s": round(mc, 4), "proc_cpu_s": round(pc, 4),
                 "host_frac_main": round(mc / fs, 4), "aiclk": cs,
                 "grid": [int(T.COMPUTE_GRID_MAIN[0]), int(T.COMPUTE_GRID_MAIN[1])],
                 "loadavg": open("/proc/loadavg").read().split()[:3],
                 "plddt": m.get("plddt")}
        print(f"[clean] {json.dumps(clean)}", flush=True)

        # Now cProfile on one warm fold
        pr = cProfile.Profile()
        tc0, tp0 = time.thread_time(), time.process_time()
        with clocksample.during(period=0.5) as clk:
            pr.enable()
            fs_p, m_p = one_fold()
            pr.disable()
        mc_p, pc_p = time.thread_time() - tc0, time.process_time() - tp0
        cs_p = clk.summary().get(0) or {}
        prof_path = a.out_dir / "warm_fold.prof"
        pr.dump_stats(str(prof_path))

        s_tot = io.StringIO()
        pstats.Stats(pr, stream=s_tot).sort_stats("tottime").print_stats(60)
        s_cum = io.StringIO()
        pstats.Stats(pr, stream=s_cum).sort_stats("cumtime").print_stats(60)

        (a.out_dir / "cprofile_tottime.txt").write_text(s_tot.getvalue())
        (a.out_dir / "cprofile_cumtime.txt").write_text(s_cum.getvalue())

        meta_out = {
            "clean": clean,
            "profiled": {
                "fold_s": round(fs_p, 4), "main_cpu_s": round(mc_p, 4), "proc_cpu_s": round(pc_p, 4),
                "host_frac_main": round(mc_p / fs_p, 4), "aiclk": cs_p,
                "loadavg": open("/proc/loadavg").read().split()[:3],
            },
        }
        (a.out_dir / "cprofile_meta.json").write_text(json.dumps(meta_out, indent=2))
        print(f"[cprofile] {json.dumps(meta_out['profiled'])}", flush=True)
        print("=== TOP 35 TOTTIME ===")
        print("\n".join(s_tot.getvalue().splitlines()[:42]))
        print("=== TOP 35 CUMTIME ===")
        print("\n".join(s_cum.getvalue().splitlines()[:42]))

    elif a.mode == "pyspy_target":
        # Emit ready marker and run N folds while external py-spy samples this pid
        ready = a.out_dir / "pyspy.ready"
        ready.write_text(str(os.getpid()))
        print(f"READY pid={os.getpid()}", flush=True)
        time.sleep(a.pyspy_wait)
        t0 = time.perf_counter()
        folds = []
        for i in range(3):
            tc0 = time.thread_time()
            fs, _ = one_fold()
            mc = time.thread_time() - tc0
            folds.append({"i": i, "fold_s": round(fs, 4), "main_cpu_s": round(mc, 4)})
            print(f"[pyspy_fold {i}] fold={fs:.3f}s main_cpu={mc:.3f}s", flush=True)
        (a.out_dir / "pyspy_folds.json").write_text(json.dumps(folds, indent=2))

    elif a.mode == "counts":
        import ttnn
        # Count ttnn attribute calls / method calls inside one fold
        # Patch key module functions and methods on ttnn.Tensor / T
        counts = Counter()
        wall_t = defaultdict(float)
        cpu_t = defaultdict(float)
        orig_funcs = {}

        def wrap_fn(obj, name, key):
            fn = getattr(obj, name, None)
            if fn is None or not callable(fn):
                return
            orig_funcs[(obj, name)] = fn
            def w(*args, **kw):
                t0 = time.perf_counter()
                c0 = time.thread_time()
                try:
                    return fn(*args, **kw)
                finally:
                    counts[key] += 1
                    wall_t[key] += time.perf_counter() - t0
                    cpu_t[key] += time.thread_time() - c0
            setattr(obj, name, w)

        # Common hot ttnn functions
        for nm in ("to_torch", "from_torch", "synchronize_device", "generic_op",
                   "execute_trace", "begin_trace_capture", "end_trace_capture",
                   "allocate_tensor_on_device", "deallocate", "copy", "copy_device_to_host",
                   "copy_host_to_device", "to_memory_config", "to_dtype", "to_layout",
                   "typecast", "tilize_with_val_padding", "untilize_with_unpadding",
                   "matmul", "linear", "layer_norm", "add", "add_", "multiply", "multiply_",
                   "subtract", "reshape", "permute", "concat", "slice", "split", "transpose",
                   "pad", "sum", "mean", "exp", "sigmoid", "silu", "relu", "softmax",
                   "scale_mask_softmax", "sharded_to_interleaved", "interleaved_to_sharded",
                   "experimental", "clone", "repeat", "embedding", "get_device_tensors",
                   "get_memory_view", "buffer_address"):
            if hasattr(ttnn, nm) and nm != "experimental":
                wrap_fn(ttnn, nm, f"ttnn.{nm}")

        for nm in ("to_torch", "from_torch", "deallocate", "buffer_address", "memory_config",
                   "padded_shape", "shape", "dtype", "layout", "device"):
            attr = getattr(ttnn.Tensor, nm, None)
            if callable(attr) and nm not in ("device",):
                pass  # Tensor is nanobind C type, can fail setattr

        # Also wrap tt_bio metadata helpers
        for nm in ("device_generation", "arch_name", "is_wormhole", "lever",
                   "upload", "get_device", "trace_region_size"):
            if hasattr(T, nm):
                wrap_fn(T, nm, f"T.{nm}")

        # Wrap ttnn module-level hot functions by checking ttnn.operations or decorators
        tc0, tp0 = time.thread_time(), time.process_time()
        with clocksample.during(period=0.5) as clk:
            fs, m = one_fold()
        mc, pc = time.thread_time() - tc0, time.process_time() - tp0
        for (obj, name), fn in orig_funcs.items():
            setattr(obj, name, fn)

        rows = []
        for k, cnt in counts.most_common():
            rows.append({"op": k, "count": cnt, "wall_ms": round(wall_t[k] * 1000, 2),
                         "cpu_ms": round(cpu_t[k] * 1000, 2),
                         "cpu_us_per_call": round(cpu_t[k] * 1e6 / cnt, 1)})
        out = {"fold_s": round(fs, 4), "main_cpu_s": round(mc, 4), "proc_cpu_s": round(pc, 4),
               "aiclk": clk.summary().get(0) or {}, "rows": rows}
        (a.out_dir / "counts_normal.json").write_text(json.dumps(out, indent=2))
        print(f"[counts] fold={fs:.3f}s main_cpu={mc:.3f}s proc_cpu={pc:.3f}s", flush=True)
        for r in rows[:40]:
            print(f"  {r['op']:32s} n={r['count']:6d} wall={r['wall_ms']:8.2f}ms cpu={r['cpu_ms']:8.2f}ms ({r['cpu_us_per_call']:6.1f} us/call)")

if __name__ == "__main__":
    main()
