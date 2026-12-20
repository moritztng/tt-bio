#!/usr/bin/env python3
"""Per-op HOST + DEVICE wall census on served ragged targets (bxf-ragged).

Wraps ttnn ops BEFORE importing tt_bio so every call (reshape, to_layout, tilize, pad/slice,
permute, from_torch/to_torch, matmul, generic_op, trace, etc.) is timed with runtime call
parents recorded via sys._getframe (LAW 16:0xZ).

Runs:
  Pass 1 (first-sight, unsynced): each target for the first time in this process, measuring
    true fold wall + per-op host/blocking time (catches first-sight compiles and ragged
    data-movement program builds like OF3's 2.26 s reshape).
  Pass 2 (warm repeat, unsynced): same targets repeated warm, directly comparing first-sight
    vs warm-repeat per (op, caller, shape).
  Pass 3 (synced, optional --with-sync): target 0 repeated with synchronize_device around
    every non-traced op to isolate device+host cost without implicit drain skew.

Usage (on Galaxy .33):
  TT_VISIBLE_DEVICES=4 TT_BIO_LEASE_CARDS=4 TT_BIO_LEASE_HOLDER=worker:bxf-ragged \
    OMP_NUM_THREADS=16 ... python3 perf/bxf_ragged/op_census.py \
    --model mol1 --data /home/ttuser/bxf/spd-data --inputs 28VJ,9TY2 --out out.json
"""
import argparse
import base64
import json
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Lightweight ttnn op profiler installed BEFORE importing tt_bio
# ---------------------------------------------------------------------------

_SKIP_NAMES = {
    "open_device", "close_device", "open_mesh_device", "close_mesh_device",
    "get_arch_name", "get_num_devices", "get_device_ids", "set_default_device",
    "get_default_device", "enable_program_cache", "disable_and_clear_program_cache",
    "init_device_compute_kernel_config", "read_device_profiler", "DumpDeviceProfiler",
    "as_tensor", "manage_device", "register_python_operation", "attach_golden_function",
    "deallocate", "release_trace", "begin_trace_capture", "end_trace_capture",
    "synchronize_device",
}


def _shape_of(obj):
    s = getattr(obj, "shape", None)
    if s is None:
        return None
    try:
        return tuple(int(x) for x in s)
    except Exception:
        return None


def _is_ragged(shape):
    if not shape:
        return False
    # Check tile-relevant dims (any dim > 1 not divisible by 32).
    # For 1D or ND tensors, last two dims are tile axes, and reshape can touch any dim.
    return any(d > 1 and (d % 32) != 0 for d in shape)


def _is_tile_ragged(shape):
    if not shape:
        return False
    tail = shape[-2:] if len(shape) >= 2 else shape
    return any(d > 1 and (d % 32) != 0 for d in tail)


class OpCensus:
    def __init__(self, ttnn_mod):
        self.ttnn = ttnn_mod
        self.raw_sync = ttnn_mod.synchronize_device
        self.active = False
        self.sync_mode = False
        self.dev = None
        self.in_trace = 0
        self.pass_tag = ""
        self.target = ""
        self._frame_cache = {}
        self.stats = {}  # (pass_tag, target, op, caller, shapes_str) -> dict
        self.slow_calls = []  # individual calls >= 0.02s
        self._seen_global = set()  # (op, shapes_str) seen across entire process
        self._wrapped_count = 0

    def _get_caller(self):
        """Record call parent AT RUN TIME (LAW 16:0xZ): top 2 tt_bio frames."""
        f = sys._getframe(2)
        frames = []
        depth = 0
        while f is not None and depth < 25:
            code = f.f_code
            fn = code.co_filename
            if "tt_bio/" in fn and "op_census.py" not in fn:
                frames.append((code, f.f_lineno))
                if len(frames) == 2:
                    break
            f = f.f_back
            depth += 1
        key = tuple(frames)
        cached = self._frame_cache.get(key)
        if cached is not None:
            return cached
        parts = []
        for code, lineno in frames:
            fn = code.co_filename
            idx = fn.rfind("tt_bio/")
            short = fn[idx + 7:] if idx >= 0 else os.path.basename(fn)
            parts.append(f"{short}:{lineno}:{code.co_name}")
        res = " <- ".join(parts) if parts else "<external>"
        self._frame_cache[key] = res
        return res

    def _wrap_fn(self, full_name, orig):
        census = self

        def wrapped(*args, **kwargs):
            if not census.active:
                return orig(*args, **kwargs)
            do_sync = census.sync_mode and census.in_trace == 0 and census.dev is not None
            if do_sync:
                census.raw_sync(census.dev)
            t0 = time.perf_counter()
            out = orig(*args, **kwargs)
            if do_sync:
                census.raw_sync(census.dev)
            dt = time.perf_counter() - t0

            # Extract up to 2 input shapes + output shape
            in_shapes = []
            for a in args[:3]:
                sh = _shape_of(a)
                if sh is not None:
                    in_shapes.append(sh)
                    if len(in_shapes) == 2:
                        break
            if not in_shapes and kwargs:
                for k in ("input_tensor", "tensor", "input_tensor_a", "input"):
                    if k in kwargs:
                        sh = _shape_of(kwargs[k])
                        if sh is not None:
                            in_shapes.append(sh)
                            break
            out_sh = _shape_of(out)
            ragged = any(_is_ragged(s) for s in in_shapes) or _is_ragged(out_sh)
            tile_ragged = any(_is_tile_ragged(s) for s in in_shapes) or _is_tile_ragged(out_sh)

            caller = census._get_caller()
            sh_str = str(in_shapes) + (f"->{out_sh}" if out_sh is not None else "")
            gkey = (full_name, sh_str)
            first_global = gkey not in census._seen_global
            if first_global:
                census._seen_global.add(gkey)

            skey = (census.pass_tag, census.target, full_name, caller, sh_str)
            st = census.stats.get(skey)
            if st is None:
                census.stats[skey] = {
                    "count": 1,
                    "total_s": dt,
                    "first_s": dt,
                    "max_s": dt,
                    "min_s": dt,
                    "warm_sum_s": 0.0,
                    "warm_count": 0,
                    "ragged": ragged,
                    "tile_ragged": tile_ragged,
                    "first_global": first_global,
                }
            else:
                st["count"] += 1
                st["total_s"] += dt
                if dt > st["max_s"]:
                    st["max_s"] = dt
                if dt < st["min_s"]:
                    st["min_s"] = dt
                st["warm_sum_s"] += dt
                st["warm_count"] += 1

            if dt >= 0.020:
                census.slow_calls.append({
                    "pass": census.pass_tag,
                    "target": census.target,
                    "op": full_name,
                    "caller": caller,
                    "shapes": sh_str,
                    "dt_s": round(dt, 5),
                    "first_global": first_global,
                    "ragged": ragged,
                    "tile_ragged": tile_ragged,
                    "synced": do_sync,
                })
            return out

        wrapped.__name__ = getattr(orig, "__name__", full_name)
        wrapped.__wrapped__ = orig
        return wrapped

    def install(self):
        ttnn = self.ttnn
        # Wrap trace capture trackers first
        orig_begin = ttnn.begin_trace_capture
        orig_end = ttnn.end_trace_capture

        def wrapped_begin(*args, **kwargs):
            self.in_trace += 1
            return orig_begin(*args, **kwargs)

        def wrapped_end(*args, **kwargs):
            try:
                return orig_end(*args, **kwargs)
            finally:
                self.in_trace = max(0, self.in_trace - 1)

        ttnn.begin_trace_capture = wrapped_begin
        ttnn.end_trace_capture = wrapped_end

        # Wrap synchronize_device as an op when active (so explicit syncs show up!)
        orig_sync = self.raw_sync
        ttnn.synchronize_device = self._wrap_fn("synchronize_device", orig_sync)

        namespaces = [("", ttnn)]
        for sub in ("experimental", "transformer"):
            mod = getattr(ttnn, sub, None)
            if mod is not None:
                namespaces.append((sub + ".", mod))

        for prefix, mod in namespaces:
            for name in dir(mod):
                if name.startswith("_") or name in _SKIP_NAMES:
                    continue
                try:
                    obj = getattr(mod, name)
                except Exception:
                    continue
                if isinstance(obj, type) or not callable(obj):
                    continue
                # Skip modules and pure-enum/config helpers
                if type(obj).__name__ == "module":
                    continue
                try:
                    setattr(mod, name, self._wrap_fn(prefix + name, obj))
                    self._wrapped_count += 1
                except Exception:
                    pass
        return self._wrapped_count

    def summarize(self):
        # Group by pass_tag
        by_pass = defaultdict(list)
        for (ptag, tgt, op, caller, sh_str), st in self.stats.items():
            warm_avg = (st["warm_sum_s"] / st["warm_count"]) if st["warm_count"] > 0 else None
            ratio = (st["first_s"] / warm_avg) if (warm_avg and warm_avg > 1e-6) else None
            by_pass[ptag].append({
                "target": tgt,
                "op": op,
                "caller": caller,
                "shapes": sh_str,
                "count": st["count"],
                "total_s": round(st["total_s"], 5),
                "first_s": round(st["first_s"], 5),
                "warm_avg_s": round(warm_avg, 6) if warm_avg is not None else None,
                "first_over_warm": round(ratio, 2) if ratio is not None else None,
                "max_s": round(st["max_s"], 5),
                "ragged": st["ragged"],
                "tile_ragged": st["tile_ragged"],
                "first_global": st["first_global"],
            })

        # Cross-pass comparison: for same (target, op, caller, shapes), compare pass1 (first-sight) vs pass2 (warm)
        p1_map = {}
        p2_map = {}
        for row in by_pass.get("first", []):
            k = (row["target"], row["op"], row["caller"], row["shapes"])
            p1_map[k] = row
        for row in by_pass.get("warm", []):
            k = (row["target"], row["op"], row["caller"], row["shapes"])
            p2_map[k] = row

        flagged_spike = []
        for k, r1 in p1_map.items():
            r2 = p2_map.get(k)
            # Check within-fold spike (>10x warm repeat) OR cross-pass spike (first pass > 10x warm pass)
            warm_ref = r1["warm_avg_s"]
            if warm_ref is None and r2 is not None and r2["count"] > 0:
                warm_ref = r2["total_s"] / r2["count"]
            if warm_ref is not None and warm_ref > 1e-6:
                ratio = r1["first_s"] / warm_ref
                if ratio >= 10.0 and r1["first_s"] >= 0.030:
                    flagged_spike.append({
                        **r1,
                        "warm_ref_s": round(warm_ref, 6),
                        "spike_ratio": round(ratio, 1),
                        "excess_s": round(r1["first_s"] - warm_ref, 4),
                    })
        flagged_spike.sort(key=lambda x: -x["excess_s"])

        # Flagged ragged ops with total_s >= 0.03s in warm pass (and first pass)
        flagged_ragged_warm = [r for r in by_pass.get("warm", []) if r["ragged"] and r["total_s"] >= 0.030]
        flagged_ragged_warm.sort(key=lambda x: -x["total_s"])

        flagged_ragged_first = [r for r in by_pass.get("first", []) if r["ragged"] and r["total_s"] >= 0.030]
        flagged_ragged_first.sort(key=lambda x: -x["total_s"])

        flagged_ragged_sync = [r for r in by_pass.get("sync", []) if r["ragged"] and r["total_s"] >= 0.030]
        flagged_ragged_sync.sort(key=lambda x: -x["total_s"])

        top_first = sorted(by_pass.get("first", []), key=lambda x: -x["total_s"])[:30]
        top_warm = sorted(by_pass.get("warm", []), key=lambda x: -x["total_s"])[:30]
        top_sync = sorted(by_pass.get("sync", []), key=lambda x: -x["total_s"])[:30]

        # Also aggregate by (pass, op) to see which op types dominate host time
        by_op_type = {}
        for ptag, rows in by_pass.items():
            agg = defaultdict(lambda: {"count": 0, "total_s": 0.0, "ragged_s": 0.0})
            for r in rows:
                a = agg[r["op"]]
                a["count"] += r["count"]
                a["total_s"] += r["total_s"]
                if r["ragged"]:
                    a["ragged_s"] += r["total_s"]
            by_op_type[ptag] = sorted(
                [{"op": k, "count": v["count"], "total_s": round(v["total_s"], 4), "ragged_s": round(v["ragged_s"], 4)}
                 for k, v in agg.items()],
                key=lambda x: -x["total_s"],
            )[:25]

        # Per-target spike list (so target 1 cold compiles don't crowd out target 2!)
        flagged_spike_by_target = defaultdict(list)
        for r in flagged_spike:
            if len(flagged_spike_by_target[r["target"]]) < 80:
                flagged_spike_by_target[r["target"]].append(r)

        return {
            "flagged_spike_10x": flagged_spike[:40],
            "flagged_spike_10x_by_target": dict(flagged_spike_by_target),
            "flagged_ragged_first": flagged_ragged_first[:40],
            "flagged_ragged_warm": flagged_ragged_warm[:40],
            "flagged_ragged_sync": flagged_ragged_sync[:40],
            "top_first": top_first,
            "top_warm": top_warm,
            "top_sync": top_sync,
            "by_op_type": by_op_type,
            "slow_calls_top50": sorted(self.slow_calls, key=lambda x: -x["dt_s"])[:50],
        }


# ---------------------------------------------------------------------------
# Model runners
# ---------------------------------------------------------------------------

class _Stop(Exception):
    pass


def _run_cfg(model, first_input, data, fast, samples):
    import tt_bio.main as M
    got = {}

    def grab(*args, **kw):
        got["p"] = args[1] if isinstance(args[0], str) else args[0]
        raise _Stop

    M._dispatch_run = grab
    M._dispatch_to_controller = grab
    argv = [
        "predict", str(first_input), "--model", model,
        "--diffusion_samples", str(samples),
        "--accelerator", "tenstorrent", "--output_format", "cif",
        "--msa_dir", str(data / "msa"), "--msa_cache_only",
        "--out_dir", tempfile.mkdtemp(),
    ]
    if fast:
        argv.append("--fast")
    try:
        M.cli.main(argv, standalone_mode=False)
    except _Stop:
        pass
    return dict(got["p"]["config"])


def run_folding_model(a, census, ttnn):
    import clocksample
    import torch
    torch.set_grad_enabled(False)
    names = a.inputs.split(",")
    cfg = _run_cfg(a.model, a.data / "inputs" / f"{names[0]}.yaml", a.data, a.fast, a.samples)
    a.fast = a.fast or bool(cfg.get("fast"))
    import tt_bio.tenstorrent as T
    from tt_bio import esmfold2 as _E
    from tt_bio import worker as W
    assert Path(T.__file__).resolve().is_relative_to(TREE), f"tt_bio came from {T.__file__}"
    noop = lambda *x, **k: None
    _E.set_progress(noop)
    W._ensure_local_artifacts(cfg)
    state = W._WorkerState("tenstorrent")
    state.load_model(dict(cfg, fast=a.fast))
    state.bind_run("bxf-ragged-census", dict(cfg, fast=a.fast))
    state.pfn = noop
    dev = T.get_device()
    census.dev = dev

    work = Path(tempfile.mkdtemp(prefix="bxf-ragged-"))
    folds = []

    def do_one(pass_tag, target_name, sync_mode):
        job = {
            "id": f"{pass_tag}-{target_name}",
            "name": f"{target_name}.yaml",
            "input_b64": base64.b64encode((a.data / "inputs" / f"{target_name}.yaml").read_bytes()).decode(),
        }
        d = Path(tempfile.mkdtemp(prefix=job["id"], dir=work))
        (d / "out").mkdir()
        path = W.stage_input(job, d / job["name"])
        census.raw_sync(dev)
        census.pass_tag = pass_tag
        census.target = target_name
        census.sync_mode = sync_mode
        census.active = True
        t0 = time.perf_counter()
        fin = state.fold_one(path, dict(cfg, fast=a.fast, struct_dir=str(d / "out"), job_id=job["id"]))
        census.raw_sync(dev)
        t_dev = time.perf_counter()
        census.active = False
        res = fin()
        tf = time.perf_counter()
        met = res[0] if isinstance(res, tuple) else {}
        row = {
            "pass": pass_tag,
            "target": target_name,
            "synced": sync_mode,
            "fold_s": round(t_dev - t0, 4),
            "wall_s": round(tf - t0, 4),
            "plddt": met.get("complex_plddt", met.get("plddt")),
            "loadavg": round(os.getloadavg()[0], 2),
        }
        folds.append(row)
        print("[census]", json.dumps(row), flush=True)

    with clocksample.during(period=0.5) as clk:
        for n in names:
            do_one("first", n, False)
        for n in names:
            do_one("warm", n, False)
        if a.with_sync:
            do_one("sync", names[0], True)

    return folds, {str(k): v for k, v in clk.summary().items()}, sorted(getattr(state.model, "_levers", ()) or ())


def run_rfd4_model(a, census, ttnn):
    import clocksample
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import tt_bio.tenstorrent as T
    from tt_bio import rfd4
    from tt_bio.rfd4 import io as RIO
    from tt_bio.rfd4.engine import get_engine
    assert Path(T.__file__).resolve().is_relative_to(TREE), f"tt_bio came from {T.__file__}"
    engine = get_engine()
    dev = T.get_device()
    census.dev = dev

    work = Path(tempfile.mkdtemp(prefix="bxf-ragged-rfd4-"))
    # Build two specs: S336 (336 = 10*32 + 16) and S339 (339 = 10*32 + 19, ragged mod 16 and mod 32)
    s336 = TREE / a.spec
    s339_txt = s336.read_text().replace("pdl1_binder_336:", "pdl1_binder_339:").replace("221-221", "224-224")
    # Fix relative input path in s339 since it's in work/
    inp_abs = (s336.parent / "../../rfd4/cond/inputs/5o45_cropped.cif.zst").resolve()
    s339_txt = s339_txt.replace("../../rfd4/cond/inputs/5o45_cropped.cif.zst", str(inp_abs))
    s339 = work / "rfd4_S339.yaml"
    s339.write_text(s339_txt)
    specs = [("S336", s336), ("S339", s339)]

    folds = []

    def do_one(pass_tag, name, spec_path, sync_mode):
        census.raw_sync(dev)
        census.pass_tag = pass_tag
        census.target = name
        census.sync_mode = sync_mode
        census.active = True
        t0 = time.perf_counter()
        paths = rfd4.design(
            spec_path, work / f"{pass_tag}-{name}",
            num_designs=a.designs, first_index=0, total_designs=a.designs,
            seed=a.seed, engine=engine, keep_writers=True,
        )
        census.raw_sync(dev)
        tf = time.perf_counter()
        census.active = False
        row = {
            "pass": pass_tag,
            "target": name,
            "synced": sync_mode,
            "fold_s": round(tf - t0, 4),
            "wall_s": round(tf - t0, 4),
            "n_out": len(paths),
            "loadavg": round(os.getloadavg()[0], 2),
        }
        folds.append(row)
        print("[census]", json.dumps(row), flush=True)

    with clocksample.during(period=0.5) as clk:
        for name, sp in specs:
            do_one("first", name, sp, False)
        for name, sp in specs:
            do_one("warm", name, sp, False)
        if a.with_sync:
            do_one("sync", specs[0][0], specs[0][1], True)

    RIO.close_writers()
    return folds, {str(k): v for k, v in clk.summary().items()}, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["mol1", "opendde-v2", "esmfold2-fast", "rfd4"])
    ap.add_argument("--inputs", default="28VJ,9TY2", help="comma list of <data>/inputs/<name>.yaml")
    ap.add_argument("--data", type=Path, default=Path("/home/ttuser/bxf/spd-data"))
    ap.add_argument("--spec", default="perf/dsfix/fixtures/rfd4_S336.yaml")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--designs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--with-sync", action="store_true", help="also run a synced pass on target 0")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    sys.path.insert(0, str(TREE))
    sys.path.insert(0, str(TREE / "perf"))

    # Install OpCensus BEFORE importing tt_bio
    import ttnn
    census = OpCensus(ttnn)
    n_wrapped = census.install()
    print(f"[census] wrapped {n_wrapped} ttnn ops", flush=True)

    if a.model == "rfd4":
        folds, aiclk, levers = run_rfd4_model(a, census, ttnn)
    else:
        folds, aiclk, levers = run_folding_model(a, census, ttnn)

    summary = census.summarize()
    res = {
        "model": a.model,
        "fast": a.fast,
        "inputs": a.inputs if a.model != "rfd4" else ["S336", "S339"],
        "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "host": os.uname().nodename,
        "threads": os.environ.get("OMP_NUM_THREADS"),
        "levers": levers,
        "aiclk": aiclk,
        "folds": folds,
        **summary,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")

    # Print concise human-readable summary to stdout
    print("\n=== FOLD WALLS ===", flush=True)
    for f in folds:
        print(" ", f, flush=True)
    print("AICLK:", aiclk, flush=True)
    print("\n=== TOP 10X FIRST-SIGHT SPIKES (excess >= 0.03s) ===", flush=True)
    for r in summary["flagged_spike_10x"][:15]:
        print(f"  excess={r['excess_s']:7.4f}s  first={r['first_s']:7.4f}s  warm={r['warm_ref_s']:7.5f}s ({r['spike_ratio']:6.1f}x)  rag={int(r['ragged'])}  {r['target']} {r['op']} {r['shapes']}  @ {r['caller']}", flush=True)
    print("\n=== TOP RAGGED OPS (WARM PASS, >= 0.03s) ===", flush=True)
    for r in summary["flagged_ragged_warm"][:15]:
        print(f"  tot={r['total_s']:7.4f}s (n={r['count']:4d})  {r['target']} {r['op']} {r['shapes']}  @ {r['caller']}", flush=True)
    if a.with_sync:
        print("\n=== TOP RAGGED OPS (SYNCED PASS, >= 0.03s) ===", flush=True)
        for r in summary["flagged_ragged_sync"][:15]:
            print(f"  tot={r['total_s']:7.4f}s (n={r['count']:4d})  {r['target']} {r['op']} {r['shapes']}  @ {r['caller']}", flush=True)
    print("\n=== BY OP TYPE (FIRST PASS) ===", flush=True)
    for r in summary["by_op_type"].get("first", [])[:15]:
        print(f"  tot={r['total_s']:7.4f}s  rag={r['ragged_s']:7.4f}s  n={r['count']:5d}  {r['op']}", flush=True)
    print("\n=== BY OP TYPE (WARM PASS) ===", flush=True)
    for r in summary["by_op_type"].get("warm", [])[:15]:
        print(f"  tot={r['total_s']:7.4f}s  rag={r['ragged_s']:7.4f}s  n={r['count']:5d}  {r['op']}", flush=True)


if __name__ == "__main__":
    main()
