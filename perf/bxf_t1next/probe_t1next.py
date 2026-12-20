"""Live probe for BXF-T1NEXT on Galaxy .33:
  1. --mode wpair: live reach of trimul_t1_wpair (wp_g > 0) and T1 launch breakdown.
  2. --mode opm:   warm in-fold OuterProductMean synced wall time vs unperturbed warm fold wall time,
                   with per-call (S, I, c_z) shape census and in-fold AICLK sampling.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=("wpair", "opm"))
ap.add_argument("--model", required=True, choices=("mol1", "opendde-v2", "esmfold2-fast", "openfold3"))
ap.add_argument("--chip", required=True, type=int)
ap.add_argument("--input", default="9TH6_512")
ap.add_argument("--data", type=Path, default=Path("/home/ttuser/bxf/spd-data"))
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--fast", action="store_true")
ap.add_argument("--levers", default=None)
ap.add_argument("--samples", type=int, default=5)
ap.add_argument("--seed", type=int, default=101)
ap.add_argument("--share", type=int, default=16)
a = ap.parse_args()

if a.levers:
    os.environ["TT_BIO_LEVERS"] = a.levers

from tt_bio import runtime  # noqa: E402
os.environ.update(runtime.host_thread_cap_env(a.share, None))

a.out.mkdir(parents=True, exist_ok=True)
inp_yaml = a.data / "inputs" / f"{a.input}.yaml"
if not inp_yaml.exists():
    sys.exit(f"missing input {inp_yaml}")

from tt_bio import main as M  # noqa: E402
captured = {}


class _Stop(Exception):
    pass


def _grab(*args, **kw):
    captured["payload"] = args[1] if isinstance(args[0], str) else args[0]
    raise _Stop


M._dispatch_run = _grab
M._dispatch_to_controller = _grab
argv = [
    "predict", str(inp_yaml), "--model", a.model,
    "--diffusion_samples", str(a.samples),
    "--accelerator", "tenstorrent", "--output_format", "cif",
    "--msa_dir", str(a.data / "msa"), "--msa_cache_only",
    "--out_dir", str(a.out / "cli"),
]
if a.fast:
    argv.append("--fast")
try:
    M.cli.main(argv, standalone_mode=False)
except _Stop:
    pass
cfg = dict(captured["payload"]["config"])
cfg["seed"] = a.seed
cfg["out_dir"] = str(a.out / "fold")

from tt_bio import worker as W  # noqa: E402
from tt_bio.host_controller import worker_payload  # noqa: E402
winfo = worker_payload(runtime.build_local_workers("tenstorrent", [object()], [a.chip])[0])
W._apply_tt_environment(winfo)
W._bind_host_threads()
W._ensure_local_artifacts(cfg)

import ttnn  # noqa: E402
from tt_bio import tenstorrent as T  # noqa: E402
from tt_bio import trimul_tail as T1  # noqa: E402


def _opened_nodes():
    nodes = []
    for fd in glob.glob("/proc/self/fd/*"):
        try:
            tgt = os.readlink(fd)
        except OSError:
            continue
        if tgt.startswith("/dev/tenstorrent/"):
            nodes.append(int(tgt.rsplit("/", 1)[1]))
    return sorted(set(nodes))


class _ClkSampler:
    def __init__(self, nodes):
        self.nodes = nodes
        self.samples = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            ts = time.monotonic()
            for n in self.nodes:
                try:
                    v = int(Path(f"/sys/class/tenstorrent/tenstorrent!{n}/tt_aiclk").read_text().split()[0])
                    self.samples.append((ts, n, v))
                except Exception:
                    pass
            self._stop.wait(0.5)

    def start(self):
        self._t.start()

    def stop(self):
        self._stop.set()
        self._t.join(timeout=2.0)

    def window(self, t0, t1):
        vals = [v for ts, _, v in self.samples if t0 <= ts <= t1]
        if not vals:
            return {"n": 0}
        return {"median": statistics.median(vals), "min": min(vals), "max": max(vals), "n": len(vals)}


# Instrument T1 builds and live launches for wpair mode
_t1_kernel_meta = {}
_t1_launch_counts = collections.Counter()
_t1_build_counts = collections.Counter()

if a.mode == "wpair":
    _orig_build_t1 = T1._build_t1
    _orig_pd = ttnn.ProgramDescriptor

    def _wrap_build_t1(x, ln_w, ln_b, wpT, wgT, wgo, outs, grid, ckc, mask, eps, il, nb, b8, g, ln1, xn,
                       split, mcast, fg, pair, lay_g, row_stats, gm, opts=None, no_gb=0, xn8=False, b8b=False,
                       wstream=False, wpair=0):
        entry = _orig_build_t1(x, ln_w, ln_b, wpT, wgT, wgo, outs, grid, ckc, mask, eps, il, nb, b8, g, ln1, xn,
                               split, mcast, fg, pair, lay_g, row_stats, gm, opts=opts, no_gb=no_gb, xn8=xn8,
                               b8b=b8b, wstream=wstream, wpair=wpair)
        meta = (int(x.shape[-1]), int(wpT.shape[-2]) // 2, int(il), bool(b8), bool(split), bool(wstream), int(wpair))
        _t1_build_counts[str(meta)] += 1
        _t1_kernel_meta[id(entry["kernels"])] = str(meta)
        return entry

    def _wrap_pd(*args, **kw):
        k = kw.get("kernels") if "kernels" in kw else (args[0] if args else None)
        if k is not None:
            m = _t1_kernel_meta.get(id(k))
            if m is not None:
                _t1_launch_counts[m] += 1
        return _orig_pd(*args, **kw)

    T1._build_t1 = _wrap_build_t1
    ttnn.ProgramDescriptor = _wrap_pd

# Instrument OuterProductMean for opm mode (activated only on warm fold 1)
_opm_active = False
_in_opm = False
_opm_self = None
_opm_calls = []
_opm_sub_s = collections.defaultdict(float)
_opm_sub_n = collections.Counter()
_orig_opm_call = T.OuterProductMean.__call__


def _wrap_sub_op(orig_fn, bucket_fn):
    def _wrapped(*args, **kw):
        if not _in_opm:
            return orig_fn(*args, **kw)
        dev = T.get_device()
        bkt = bucket_fn(args, kw)
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        out = orig_fn(*args, **kw)
        ttnn.synchronize_device(dev)
        _opm_sub_s[bkt] += time.perf_counter() - t0
        _opm_sub_n[bkt] += 1
        return out
    return _wrapped


def _wrap_opm_call(self, x, msa_mask=None, n_msa=None, residual=None, residual_inplace=False):
    global _in_opm, _opm_self
    if not _opm_active:
        return _orig_opm_call(self, x, msa_mask=msa_mask, n_msa=n_msa, residual=residual,
                              residual_inplace=residual_inplace)
    dev = self.o_weight.device()
    c_z = int(self.o_weight.shape[-1])
    if isinstance(x, list):
        S = sum(int(c.shape[1]) for c in x)
        I = int(x[0].shape[2])
        chunked = len(x)
    else:
        S = int(x.shape[1])
        I = int(x.shape[2])
        chunked = 0
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    _opm_self = self
    _in_opm = True
    try:
        out = _orig_opm_call(self, x, msa_mask=msa_mask, n_msa=n_msa, residual=residual,
                             residual_inplace=residual_inplace)
    finally:
        _in_opm = False
        _opm_self = None
    ttnn.synchronize_device(dev)
    dt = time.perf_counter() - t0
    _opm_calls.append({"S": S, "I": I, "c_z": c_z, "chunked": chunked, "n_msa": n_msa, "s": dt})
    return out


if a.mode == "opm":
    T.OuterProductMean.__call__ = _wrap_opm_call
    ttnn.layer_norm = _wrap_sub_op(ttnn.layer_norm, lambda a, kw: "prologue_ln")
    ttnn.linear = _wrap_sub_op(
        ttnn.linear,
        lambda a, kw: ("prologue_ab" if (_opm_self is not None and len(a) >= 2
                                         and (a[1] is _opm_self.a_weight or a[1] is _opm_self.b_weight))
                       else "core_o_linear"),
    )
    ttnn.multiply_ = _wrap_sub_op(ttnn.multiply_, lambda a, kw: "prologue_mask_scale")
    ttnn.permute = _wrap_sub_op(ttnn.permute, lambda a, kw: "permute")
    ttnn.concat = _wrap_sub_op(ttnn.concat, lambda a, kw: "concat")
    ttnn.matmul = _wrap_sub_op(ttnn.matmul, lambda a, kw: "core_ab_matmul")
    ttnn.add = _wrap_sub_op(ttnn.add, lambda a, kw: "core_resid_add")
    ttnn.add_ = _wrap_sub_op(ttnn.add_, lambda a, kw: "core_resid_add")
    from tt_bio import opm_relayout as _opm_rl  # noqa: E402
    _opm_rl.opm_relayout = _wrap_sub_op(_opm_rl.opm_relayout, lambda a, kw: "core_relayout")
    T.small_mm = _wrap_sub_op(T.small_mm, lambda a, kw: "core_o_small_mm")

ws = W._WorkerState("tenstorrent")
ws.load_model(cfg)
model_obj = ws.model
nodes = _opened_nodes()
clk = _ClkSampler(nodes)
clk.start()

# Locate fold entry point to time model fold cleanly
FOLD_CALL = {"boltz2": "predict_step", "rf3": "predict", "esmfold2": "forward",
             "esmfold2-fast": "forward"}.get(a.model, "fold")
_fold_times = []
_orig_fold = getattr(model_obj, FOLD_CALL)


def _timed_fold(*args, **kw):
    dev = T.get_device()
    ttnn.synchronize_device(dev)
    t0_m = time.monotonic()
    t0 = time.perf_counter()
    res = _orig_fold(*args, **kw)
    ttnn.synchronize_device(dev)
    dt = time.perf_counter() - t0
    t1_m = time.monotonic()
    _fold_times.append((dt, t0_m, t1_m))
    return res


setattr(model_obj, FOLD_CALL, _timed_fold)


def _run_one(seed, tag):
    c = dict(cfg)
    c["seed"] = seed
    c["out_dir"] = str(a.out / f"fold_{tag}_s{seed}")
    ws.predict_one(inp_yaml, c)


result = {
    "mode": a.mode,
    "model": a.model,
    "fast": a.fast,
    "levers": a.levers,
    "input": a.input,
    "samples": a.samples,
    "chip": a.chip,
    "nodes": nodes,
}

if a.mode == "wpair":
    _run_one(a.seed, "cold")
    wp_launches = sum(v for k, v in _t1_launch_counts.items() if not k.endswith(", 0)"))
    tot_launches = sum(_t1_launch_counts.values())
    dt, t0_m, t1_m = _fold_times[-1]
    result.update({
        "fold_s": round(dt, 4),
        "aiclk": clk.window(t0_m, t1_m),
        "t1_stats": list(T1.T1_STATS),
        "t1_ws_stats": list(T1.T1_WS_STATS),
        "wp_launches": wp_launches,
        "tot_t1_launches": tot_launches,
        "t1_launch_breakdown": dict(_t1_launch_counts),
        "t1_build_breakdown": dict(_t1_build_counts),
    })
else:
    # Cold fold (compile)
    _run_one(a.seed, "cold")
    # Warm fold 1: synced per-OPM timing
    _opm_active = True
    _run_one(a.seed + 1, "warm_opm")
    _opm_active = False
    # Warm fold 2: unperturbed warm fold wall time
    _run_one(a.seed + 2, "warm_clean")

    opm_total_s = sum(c["s"] for c in _opm_calls)
    by_shape = collections.defaultdict(lambda: {"n": 0, "s": 0.0})
    for c in _opm_calls:
        key = f"S={c['S']},I={c['I']},c_z={c['c_z']},chunked={c['chunked']},n_msa={c['n_msa']}"
        by_shape[key]["n"] += 1
        by_shape[key]["s"] += c["s"]
    by_shape_out = {k: {"n": v["n"], "s": round(v["s"], 4), "ms_per_call": round(1000.0 * v["s"] / v["n"], 3)}
                    for k, v in by_shape.items()}

    w1_s, w1_t0, w1_t1 = _fold_times[1]
    w2_s, w2_t0, w2_t1 = _fold_times[2]
    result.update({
        "cold_s": round(_fold_times[0][0], 4),
        "warm_opm_fold_s": round(w1_s, 4),
        "warm_opm_aiclk": clk.window(w1_t0, w1_t1),
        "warm_clean_fold_s": round(w2_s, 4),
        "warm_clean_aiclk": clk.window(w2_t0, w2_t1),
        "opm_calls": len(_opm_calls),
        "opm_synced_s": round(opm_total_s, 4),
        "opm_pct_of_clean_fold": round(100.0 * opm_total_s / w2_s, 2) if w2_s > 0 else 0.0,
        "opm_by_shape": by_shape_out,
        "opm_sub_ops": {k: {"n": int(_opm_sub_n[k]), "s": round(v, 4),
                            "pct_of_opm": round(100.0 * v / opm_total_s, 1) if opm_total_s > 0 else 0.0}
                        for k, v in sorted(_opm_sub_s.items(), key=lambda kv: -kv[1])},
    })

clk.stop()
out_json = a.out / "result.json"
out_json.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
os._exit(0)
