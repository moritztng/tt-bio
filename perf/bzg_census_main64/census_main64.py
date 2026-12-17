#!/usr/bin/env python3
"""BZG B=8 op census on current main (>= PR #63 / #64): per-stage and per-op synced device census.

Same protocol as perf/bzg_census_main61/census_main61.py and perf/bzg_census_b8/census_b8.py:
  B=8 predict_many, eight circular shifts of cfcb_512's chain (512 tokens, 4128 atoms),
  single sequence, 3 recycles (4 passes), 200 diffusion steps, 1 sample, diffusion trace ON.

Arms, in one process after 1 cold + 1 warm batch:
  plain   --reps warm B=8 batches, wall per fold, AICLK sampled during folds, loadavg beside it.
  phases  1 B=8 batch with every stage + trunk/non-trunk sub-stage wrapped in device sync, AICLK sampled.
  ops     1 B=8 batch with every ttnn op outside trace capture wrapped in device sync, attributed
          to both enclosing top-stage and finest sub-stage.
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"
B2, TT = "tt_bio.boltz2", "tt_bio.tenstorrent"

STAGES = [
    f"{B2}:Boltz2.forward_many",
    f"{TT}:InputAtomEncoderDevice.__call__",
    f"{B2}:InputEmbedder.forward",
    f"{TT}:PairAssemblyDevice.__call__",
    f"{TT}:TrunkModule.forward",
    f"{TT}:TrunkRecycle.__call__",
    f"{TT}:MSAModule.forward",
    f"{TT}:MSALayer.__call__",
    f"{TT}:PairWeightedAveraging.__call__",
    f"{TT}:OuterProductMean.__call__",
    f"{TT}:PairformerModule.forward",
    f"{TT}:PairformerLayer.__call__",
    f"{TT}:TriangleMultiplication.__call__",
    f"{TT}:TriangleAttention.__call__",
    f"{TT}:Transition.__call__",
    f"{TT}:AttentionPairBias.__call__",
    f"{B2}:DistogramModule.forward",
    f"{B2}:DiffusionConditioning.forward",
    f"{TT}:PairConditioningDevice.__call__",
    f"{B2}:AtomDiffusion.sample",
    f"{B2}:ConfidenceModule.forward",
    f"{TT}:ConfidenceHeadsDevice.__call__",
    f"{TT}:ConfidenceHeadsDevice.contact_from_z",
]

TOP_STAGES = (
    "AtomDiffusion.sample",
    "ConfidenceModule.forward",
    "TrunkModule.forward",
    "InputEmbedder.forward",
    "DiffusionConditioning.forward",
    "DistogramModule.forward",
    "InputAtomEncoderDevice.__call__",
)

SUB_STAGES = (
    "TriangleMultiplication.__call__",
    "TriangleAttention.__call__",
    "Transition.__call__",
    "AttentionPairBias.__call__",
    "PairWeightedAveraging.__call__",
    "OuterProductMean.__call__",
    "MSALayer.__call__",
    "MSAModule.forward",
    "PairformerLayer.__call__",
    "PairformerModule.forward",
    "TrunkRecycle.__call__",
    "PairAssemblyDevice.__call__",
    "PairConditioningDevice.__call__",
    "ConfidenceHeadsDevice.__call__",
    "ConfidenceHeadsDevice.contact_from_z",
)


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no sequence in {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--arms", default="plain,phases,ops")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = set(a.arms.split(","))
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")

    work = Path(tempfile.mkdtemp(prefix="bzg-census-main64-"))
    seq = _sequence(FIXTURE)
    paths = []
    for i in range(a.batch):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text(
            "version: 1\nsequences:\n  - protein:\n      id: A\n"
            f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n"
        )
        paths.append(p)

    cfg = dict(
        model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
        diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
        use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
        msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
        msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
        write_pae=False, write_pde=False, write_embeddings=False, method=None,
    )
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-census-main64", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    def run():
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            return model.predict_many(batches)

    dev = T.get_device()
    _sync = ttnn.synchronize_device

    def sync():
        _sync(dev)

    out = dict(
        machine=socket.gethostname(),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        B=a.batch,
        git=subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True,
        ).stdout.strip(),
        levers=os.environ.get("TT_BIO_LEVERS"),
        omp=os.environ.get("OMP_NUM_THREADS"),
        tokens=int(batches[0]["token_pad_mask"].shape[-1]),
        atoms=int(batches[0]["atom_pad_mask"].shape[-1]),
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )

    def flush():
        out_path.write_text(json.dumps(out, indent=1) + "\n")

    t0 = time.perf_counter()
    run()
    out["cold_s"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter()
    preds = run()
    out["warm_s"] = round(time.perf_counter() - t0, 3)
    out["plddt"] = [round(float(p["complex_plddt"]), 6) for p in preds]
    print(f"warmup cold={out['cold_s']}s warm={out['warm_s']}s ({out['warm_s']/a.batch:.4f} s/fold)", flush=True)
    flush()

    if "plain" in arms:
        walls = []
        la0 = os.getloadavg()[0]
        with during(period=0.5) as clk:
            for _ in range(a.reps):
                t0 = time.perf_counter()
                run()
                walls.append(time.perf_counter() - t0)
        out["plain"] = dict(
            walls_s=[round(w, 3) for w in walls],
            s_per_fold=round(statistics.median(walls) / a.batch, 4),
            aiclk=clk.summary(),
            clock_line=clk.line(),
            loadavg=[round(la0, 2), round(os.getloadavg()[0], 2)],
        )
        print("plain", out["plain"]["s_per_fold"], out["plain"]["clock_line"], "load", out["plain"]["loadavg"], flush=True)
        flush()

    capturing = {"on": False}
    _cap = T.capture_trace

    def cap(*args, **kw):
        capturing["on"] = True
        try:
            return _cap(*args, **kw)
        finally:
            capturing["on"] = False

    T.capture_trace = cap
    stack: list[str] = []
    ph: dict = {}

    def wrap(key0, fn):
        def w(*args, **kw):
            if capturing["on"] or key0 in stack:
                return fn(*args, **kw)
            sync()
            t0, c0 = time.perf_counter(), time.thread_time()
            stack.append(key0)
            try:
                return fn(*args, **kw)
            finally:
                stack.pop()
                c1 = time.thread_time()
                sync()
                r = ph.setdefault(key0, {"s": 0.0, "cpu_s": 0.0, "n": 0})
                r["s"] += time.perf_counter() - t0
                r["cpu_s"] += c1 - c0
                r["n"] += 1

        w.__wrapped__ = fn
        return w

    sites = []
    for spec in STAGES:
        mod, path = spec.split(":")
        owner = importlib.import_module(mod)
        *cls, attr = path.split(".")
        try:
            for c in cls:
                owner = getattr(owner, c)
        except AttributeError:
            out.setdefault("missing", []).append(spec)
            continue
        if not hasattr(owner, attr):
            out.setdefault("missing", []).append(spec)
            continue
        sites.append((owner, attr, getattr(owner, attr), spec))

    def install():
        for owner, attr, fn, spec in sites:
            setattr(owner, attr, wrap(spec, fn))

    def uninstall():
        for owner, attr, fn, spec in sites:
            setattr(owner, attr, fn)

    if "phases" in arms:
        ph.clear()
        install()
        la0 = os.getloadavg()[0]
        with during(period=0.5) as clk:
            t0 = time.perf_counter()
            run()
            wall = time.perf_counter() - t0
        uninstall()
        out["phases"] = dict(
            wall_s=round(wall, 3),
            aiclk=clk.summary(),
            clock_line=clk.line(),
            loadavg=[round(la0, 2), round(os.getloadavg()[0], 2)],
            stages={
                k: {"s": round(v["s"], 4), "cpu_s": round(v["cpu_s"], 4), "n": v["n"]}
                for k, v in ph.items()
            },
        )
        print("phases", wall, clk.line(), flush=True)
        flush()

    if "ops" in arms:
        x = ttnn.from_torch(torch.zeros(32, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=dev)
        fl = []
        for _ in range(200):
            sync()
            t0 = time.perf_counter()
            y = ttnn.add(x, x)
            sync()
            fl.append(time.perf_counter() - t0)
            ttnn.deallocate(y)
        ttnn.deallocate(x)
        out["op_floor_ms"] = round(1e3 * statistics.median(fl), 4)

        ops: dict = {}
        ops_sub: dict = {}

        def stage_of():
            for s in reversed(stack):
                nm = s.split(":")[-1]
                if nm in TOP_STAGES:
                    return nm
            return "other"

        def sub_of():
            for s in reversed(stack):
                nm = s.split(":")[-1]
                if nm in SUB_STAGES:
                    return nm
            return "-"

        def msa_or_pf():
            for s in reversed(stack):
                nm = s.split(":")[-1]
                if nm in ("MSAModule.forward", "PairformerModule.forward"):
                    return nm
            return "-"

        opstack = []

        def owrap(name, fn):
            def w(*args, **kw):
                if capturing["on"] or opstack:
                    return fn(*args, **kw)
                f = inspect.currentframe().f_back
                while f is not None and "/tt_bio/" not in f.f_code.co_filename:
                    f = f.f_back
                site = f"{Path(f.f_code.co_filename).stem}.{f.f_code.co_name}:{f.f_lineno}" if f else "?"
                sync()
                t0 = time.perf_counter()
                opstack.append(1)
                try:
                    return fn(*args, **kw)
                finally:
                    opstack.pop()
                    sync()
                    dt = time.perf_counter() - t0
                    st = stage_of()
                    k = (st, f"{site} {name}")
                    r = ops.setdefault(k, [0.0, 0])
                    r[0] += dt
                    r[1] += 1
                    k2 = (st, msa_or_pf(), sub_of(), f"{site} {name}")
                    r2 = ops_sub.setdefault(k2, [0.0, 0])
                    r2[0] += dt
                    r2[1] += 1

            return w

        saved = []
        for mod in (ttnn, ttnn.experimental, ttnn.transformer):
            for name in dir(mod):
                fn = getattr(mod, name, None)
                if (
                    name.startswith("_")
                    or not callable(fn)
                    or isinstance(fn, type)
                    or name
                    in (
                        "synchronize_device",
                        "deallocate",
                        "to_torch",
                        "from_torch",
                        "get_device_tensors",
                        "begin_trace_capture",
                        "end_trace_capture",
                        "execute_trace",
                        "release_trace",
                    )
                ):
                    continue
                if not (
                    type(fn).__name__ in ("FastOperation", "Operation")
                    or str(getattr(fn, "__module__", "")).startswith("ttnn")
                ):
                    continue
                saved.append((mod, name, fn))
                try:
                    setattr(mod, name, owrap(name, fn))
                except Exception:
                    saved.pop()

        ph.clear()
        install()
        la0 = os.getloadavg()[0]
        with during(period=0.5) as clk:
            t0 = time.perf_counter()
            run()
            wall = time.perf_counter() - t0
        uninstall()
        for mod, name, fn in saved:
            setattr(mod, name, fn)

        rows = sorted(
            ({"stage": s, "op": o, "s": round(v[0], 5), "n": v[1]} for (s, o), v in ops.items()),
            key=lambda r: -r["s"],
        )
        rows_sub = sorted(
            (
                {"stage": s, "block": b, "sub": sub, "op": o, "s": round(v[0], 5), "n": v[1]}
                for (s, b, sub, o), v in ops_sub.items()
            ),
            key=lambda r: -r["s"],
        )
        out["ops"] = dict(
            wall_s=round(wall, 3),
            aiclk=clk.summary(),
            clock_line=clk.line(),
            loadavg=[round(la0, 2), round(os.getloadavg()[0], 2)],
            n_wrapped=len(saved),
            total_s=round(sum(r["s"] for r in rows), 3),
            by_stage={
                s: round(sum(r["s"] for r in rows if r["stage"] == s), 4)
                for s in sorted({r["stage"] for r in rows})
            },
            calls_by_stage={
                s: sum(r["n"] for r in rows if r["stage"] == s)
                for s in sorted({r["stage"] for r in rows})
            },
            rows=rows[:500],
            rows_sub=rows_sub[:500],
        )
        print("ops", wall, clk.line(), json.dumps(out["ops"]["by_stage"]), flush=True)
        flush()

    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
