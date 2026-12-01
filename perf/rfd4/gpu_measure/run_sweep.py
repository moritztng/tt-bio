#!/usr/bin/env python3
"""Measure NVIDIA's RFD4-Proteina `bioir` backend (and `oss_torch_compile` / MPS) on H100 and B200.

Card-free syntax check on pc; executes on a rented vast.ai GPU box.
Writes one JSON object per completed cell to `<out>/cells.jsonl` immediately on finish.

Modes:
  bioir    - Single-process BioIR sweep across sizes & batches (climbs until OOM or plateau).
  mps      - Multi-process concurrent BioIR workers (with NVIDIA MPS if available) using a file barrier.
  compile  - Native `oss_torch_compile` (reduce-overhead) control at specified (size, batch).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

# Schedules: (steps, recycle_depth) bands, 60 steps total.
# Upstream thinking_medium (medium/front_loaded): 180 trunk passes.
SCHEDULE_180: list[tuple[int, int]] = [(5, 6), (10, 5), (5, 4), (10, 3), (20, 2), (10, 1)]
# NVIDIA NIM 1.1.0 thinking_medium (mid-peaked): 185 trunk passes.
SCHEDULE_185: list[tuple[int, int]] = [
    (5, 1),
    (5, 2),
    (5, 3),
    (5, 5),
    (10, 6),
    (5, 5),
    (5, 3),
    (10, 2),
    (10, 1),
]
SCHEDULES: dict[str, list[tuple[int, int]]] = {
    "180": SCHEDULE_180,
    "185": SCHEDULE_185,
}

HF_CKPT = os.environ.get("RFD4_CKPT", "nvidia/RFD4-Proteina")
HF_REV = os.environ.get("RFD4_CKPT_REV", "a06e2509c7033b010fc43614e9fd840303588502")
PDL1_TARGET_RESIDUES = 115  # 5o45_cropped.cif.zst chain A residues 17-131


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def make_pdl1_spec(size: int, cif_path: Path, spec_dir: Path) -> Path:
    """Create a PD-L1 binder condition spec YAML with exact token count `size`."""
    binder_len = size - PDL1_TARGET_RESIDUES
    if binder_len <= 0:
        raise ValueError(f"size {size} must exceed PD-L1 target length {PDL1_TARGET_RESIDUES}")
    spec_dir.mkdir(parents=True, exist_ok=True)
    spec_path = spec_dir / f"pdl1-{size}.yaml"
    spec_path.write_text(
        f"""pdl1_binder_{size}:
  input: {cif_path.resolve()}
  contig: "{binder_len}-{binder_len}, /0, A17-131"
  conditions:
    C_CRDGRP:
      1:
        - select: "sel('A/*/*/[N,CA,C,O]') and not has_nan_coord()"
    C_SEQ:
      true:
        - select: "sel('A')"
    C_HOT:
      true:
        - select: "sel('A/*/56/[CG,OH]')"
        - select: "sel('A/*/115/[CG,SD]')"
        - select: "sel('A/*/123/[CD2,OH]')"
"""
    )
    return spec_path


def query_smi(gpu_index: str = "0") -> dict[str, Any]:
    fields = [
        "name",
        "driver_version",
        "clocks.sm",
        "clocks.mem",
        "power.draw",
        "power.limit",
        "temperature.gpu",
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
        "memory.total",
    ]
    out: dict[str, Any] = {}
    q = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            gpu_index,
            f"--query-gpu={','.join(fields)}",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
    )
    if q.returncode == 0 and q.stdout.strip():
        vals = q.stdout.strip().splitlines()[0].split(", ")
        for k, v in zip(fields, vals):
            s = v.strip()
            try:
                out[k] = float(s) if "." in s else int(s)
            except ValueError:
                out[k] = s
    # Co-tenant check: list all active compute PIDs on this GPU.
    qa = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            gpu_index,
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
    )
    apps = []
    if qa.returncode == 0:
        for line in qa.stdout.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                apps.append({"pid": parts[0], "name": parts[1], "mib": parts[2]})
    out["compute_apps"] = apps
    return out


def sample_smi_window(gpu_index: str, stop_flag: list[bool], samples: list[dict[str, Any]]) -> None:
    """Background 2 Hz nvidia-smi sampler during a timed cell."""
    while not stop_flag[0]:
        s = query_smi(gpu_index)
        s["ts"] = time.time()
        samples.append(s)
        time.sleep(0.5)


def summarize_smi(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        return {}
    sm = [s["clocks.sm"] for s in samples if isinstance(s.get("clocks.sm"), (int, float))]
    pw = [s["power.draw"] for s in samples if isinstance(s.get("power.draw"), (int, float))]
    ut = [s["utilization.gpu"] for s in samples if isinstance(s.get("utilization.gpu"), (int, float))]
    mu = [s["utilization.memory"] for s in samples if isinstance(s.get("utilization.memory"), (int, float))]
    tm = [s["temperature.gpu"] for s in samples if isinstance(s.get("temperature.gpu"), (int, float))]
    all_pids = sorted({a["pid"] for s in samples for a in s.get("compute_apps", [])})
    return {
        "n_samples": len(samples),
        "sm_mhz_med": round(statistics.median(sm), 1) if sm else None,
        "sm_mhz_min": min(sm) if sm else None,
        "sm_mhz_max": max(sm) if sm else None,
        "power_w_med": round(statistics.median(pw), 1) if pw else None,
        "power_w_max": max(pw) if pw else None,
        "power_limit_w": samples[-1].get("power.limit"),
        "util_gpu_med": round(statistics.median(ut), 1) if ut else None,
        "util_gpu_max": max(ut) if ut else None,
        "util_mem_med": round(statistics.median(mu), 1) if mu else None,
        "temp_c_max": max(tm) if tm else None,
        "compute_pids": all_pids,
    }


def collect_versions() -> dict[str, Any]:
    import importlib.metadata

    import torch

    def _ver(pkg: str) -> str | None:
        try:
            return importlib.metadata.version(pkg)
        except Exception:
            return None

    smi0 = query_smi(os.environ.get("GPU_INDEX", "0"))
    return {
        "gpu_name": smi0.get("name", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"),
        "driver_version": smi0.get("driver_version"),
        "vram_total_mib": smi0.get("memory.total"),
        "power_limit_w": smi0.get("power.limit"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "bionemo_ir": _ver("bionemo-ir"),
        "rfd4_proteina": _ver("rfd4-proteina"),
        "cuequivariance": _ver("cuequivariance"),
        "atomworks": _ver("atomworks"),
    }


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"t": utc_now(), **record}
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


def move_batch_to_device(batch: dict[str, Any], device: Any) -> dict[str, Any]:
    import torch

    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    # Preserve collated batch aliases if present
    mappings = getattr(batch, "_build_key_mappings", None)
    if callable(mappings):
        for alias in mappings():
            if alias not in out:
                try:
                    out[alias] = batch[alias]
                except Exception:
                    pass
    return out


def build_cfg(
    spec_path: Path,
    batch_size: int,
    backend: str,
    cuda_graph_max_tokens: int | None,
    out_dir: Path,
) -> Any:
    import rootutils
    from hydra import compose, initialize_config_dir

    import rfproteina

    out_dir.mkdir(parents=True, exist_ok=True)
    overrides = [
        f"inputs={spec_path}",
        f"out_dir={out_dir}",
        f"num_replicates={batch_size}",
        f"batch_size={batch_size}",
        "recycle_strategy=thinking_medium",
        "precision=bf16-mixed",
        "~metrics",
        "skip_existing=false",
        "seed=1234",
        f"inference_backend={backend}",
        "num_workers=0",
    ]
    if backend == "bioir":
        overrides.append("bioir.cuda_graph=true")
        if cuda_graph_max_tokens is not None:
            overrides.append(f"bioir.cuda_graph_max_tokens={cuda_graph_max_tokens}")
        else:
            overrides.append("bioir.cuda_graph_max_tokens=null")

    config_dir = rootutils.find_root(rfproteina.__file__, indicator=".project-root") / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        return compose(config_name="inference", overrides=overrides)


def build_batch(
    cfg: Any,
    batch_size: int,
    compile_lengths: list[int] | None = None,
) -> dict[str, Any]:
    from torch.utils.data import DataLoader

    from rfproteina.datapipes.collate import collate_batch
    from rfproteina.generate import get_dataset_from_cfg

    dataset = get_dataset_from_cfg(cfg, 0)
    fixed_dimensions = {"I": compile_lengths} if compile_lengths else None
    dl = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=partial(
            collate_batch,
            schema="rfproteina.datapipes.schema.proteina.ProteinaDataSample",
            fixed_dimensions=fixed_dimensions,
        ),
        num_workers=0,
    )
    return next(iter(dl))


def is_oom(exc: BaseException) -> bool:
    import torch

    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


def write_cifs(results: list[dict[str, Any]], out_dir: Path) -> int:
    from atomworks.io.utils.io_utils import to_cif_file

    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for idx, sample in enumerate(results):
        arr = sample.get("generated_atom_array")
        if arr is not None:
            to_cif_file(arr, str(out_dir / f"design_{idx}.cif"), include_entity_categories=False)
            n += 1
    return n


def set_bioir_schedule(adapter: Any, schedule_name: str) -> None:
    bands = SCHEDULES[schedule_name]
    updated = adapter.sampling.model_copy(update={"n_recycle_schedule": bands})
    adapter.sampling = updated
    adapter.model.config.sampling = updated
    adapter.model.sampler.config = updated


def time_bioir_cell(
    adapter: Any,
    batch_cuda: dict[str, Any],
    features: dict[str, Any],
    *,
    size: int,
    batch_size: int,
    schedule_name: str,
    warm_reps: int,
    measure_e2e: bool,
    e2e_reps: int,
    gpu_index: str,
    versions: dict[str, Any],
    cuda_graph_max_tokens: int | None,
) -> dict[str, Any]:
    import threading

    import torch

    set_bioir_schedule(adapter, schedule_name)
    device = batch_cuda["padding_mask"].device

    # Cold / graph-capture pass
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        _ = adapter.model(features)
    torch.cuda.synchronize(device)
    cold_s = time.perf_counter() - t0
    gstatus = adapter.model.graph_status()

    # Adaptive warm reps: keep slow batches (>12 s) at 3 reps so we stay frugal, fast batches at warm_reps (5).
    n_reps = 3 if cold_s > 12.0 else warm_reps

    torch.cuda.reset_peak_memory_stats(device)
    stop_flag = [False]
    smi_samples: list[dict[str, Any]] = []
    th = threading.Thread(target=sample_smi_window, args=(gpu_index, stop_flag, smi_samples), daemon=True)
    th.start()

    fwd_times: list[float] = []
    try:
        for _ in range(n_reps):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                _ = adapter.model(features)
            torch.cuda.synchronize(device)
            fwd_times.append(time.perf_counter() - t0)
    finally:
        stop_flag[0] = True
        th.join(timeout=2.0)

    peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
    peak_reserved_mib = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1)
    fwd_med = statistics.median(fwd_times)

    e2e_times: list[float] = []
    e2e_cifs = 0
    if measure_e2e:
        n_e2e = 2 if fwd_med > 45.0 else (3 if fwd_med > 12.0 else e2e_reps)
        with tempfile.TemporaryDirectory(prefix="rfn_cif_") as tmpd:
            tmp_path = Path(tmpd)
            # One warmup e2e pass so AtomArray/biotite caches are warm
            torch.cuda.synchronize(device)
            with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                res0 = adapter.predict_step(batch_cuda)
            write_cifs(res0, tmp_path / "warm")
            torch.cuda.synchronize(device)

            for r in range(n_e2e):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                    res = adapter.predict_step(batch_cuda)
                e2e_cifs = write_cifs(res, tmp_path / f"rep{r}")
                torch.cuda.synchronize(device)
                e2e_times.append(time.perf_counter() - t0)

    e2e_med = statistics.median(e2e_times) if e2e_times else None
    return {
        "mode": "bioir",
        "status": "OK",
        "size": size,
        "actual_tokens": int(batch_cuda["padding_mask"].shape[1]),
        "batch": batch_size,
        "schedule": schedule_name,
        "trunk_passes": sum(s * d for s, d in SCHEDULES[schedule_name]),
        "cuda_graph_max_tokens": cuda_graph_max_tokens,
        "graph_status": {k: gstatus.get(k) for k in ("capacity", "active", "captured", "verified", "fallback")},
        "cold_s": round(cold_s, 4),
        "fwd_times_s": [round(x, 4) for x in fwd_times],
        "fwd_med_s": round(fwd_med, 4),
        "fwd_s_per_design": round(fwd_med / batch_size, 5),
        "fwd_dps": round(batch_size / fwd_med, 5),
        "e2e_times_s": [round(x, 4) for x in e2e_times] if e2e_times else None,
        "e2e_med_s": round(e2e_med, 4) if e2e_med is not None else None,
        "e2e_s_per_design": round(e2e_med / batch_size, 5) if e2e_med is not None else None,
        "e2e_dps": round(batch_size / e2e_med, 5) if e2e_med is not None else None,
        "e2e_over_fwd": round(e2e_med / fwd_med, 4) if e2e_med is not None else None,
        "e2e_cifs_written": e2e_cifs if e2e_times else None,
        "peak_alloc_mib": peak_alloc_mib,
        "peak_reserved_mib": peak_reserved_mib,
        "smi": summarize_smi(smi_samples),
        "versions": versions,
    }


def run_bioir_sweep(args: argparse.Namespace) -> None:
    import torch

    import rfd4_proteina as rfd4
    from rfproteina.generate import load_ckpt_n_configure_inference
    from rfproteina.nn.bioir_full import _features, initialize_full_bioir

    torch.set_float32_matmul_precision("medium")
    device = torch.device("cuda:0")
    gpu_index = os.environ.get("GPU_INDEX", "0")
    versions = collect_versions()
    out_jsonl = args.out / "cells.jsonl"
    spec_dir = args.out / "specs"
    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    both_sched_batches = {int(x) for x in args.both_schedules_batches.split(",") if x.strip()}
    e2e_batches = {int(x) for x in args.e2e_batches.split(",") if x.strip()} if args.e2e_batches != "all" else None

    t0 = time.perf_counter()
    rev = None if Path(HF_CKPT).exists() else HF_REV
    native = rfd4.Proteina.from_pretrained(HF_CKPT, revision=rev)
    load_s = round(time.perf_counter() - t0, 3)
    append_jsonl(out_jsonl, {"mode": "meta", "event": "model_loaded", "load_s": load_s, "versions": versions})

    adapter = None
    for size in sizes:
        spec_path = make_pdl1_spec(size, args.cif, spec_dir)
        best_dps = 0.0
        best_batch = None
        plateau_hits = 0

        for b in batches:
            if args.max_batch and b > args.max_batch:
                break
            cfg = build_cfg(
                spec_path,
                batch_size=b,
                backend="bioir",
                cuda_graph_max_tokens=args.cuda_graph_max_tokens,
                out_dir=args.out / f"tmp_{size}_b{b}",
            )
            if adapter is None:
                native = load_ckpt_n_configure_inference(cfg, model=native)
                native.to(device)
                adapter = initialize_full_bioir(native, device)
            else:
                from rfproteina.generate import _adopt_train_path_length_search_cutoff

                _adopt_train_path_length_search_cutoff(cfg, native.cfg_exp)
                # Clear prior batch's CUDA graphs so VRAM is fully reclaimed before climbing,
                # then re-configure graphs (reset_graphs() zeroes capacity inside BioIR).
                adapter.model.reset_graphs()
                gc.collect()
                torch.cuda.empty_cache()
                adapter.options["cuda_graph_max_tokens"] = args.cuda_graph_max_tokens
                adapter.graph_capacity = 0
                adapter.configure_graphs()
            batch = build_batch(cfg, batch_size=b)

            try:
                batch_cuda = move_batch_to_device(batch, device)
                actual_tokens = int(batch_cuda["padding_mask"].shape[1])
                if actual_tokens != size:
                    raise RuntimeError(f"Expected {size} tokens, got {actual_tokens}")
                features = _features(batch_cuda)

                do_e2e = (e2e_batches is None) or (b in e2e_batches)
                rec180 = time_bioir_cell(
                    adapter,
                    batch_cuda,
                    features,
                    size=size,
                    batch_size=b,
                    schedule_name="180",
                    warm_reps=args.warm,
                    measure_e2e=do_e2e,
                    e2e_reps=args.e2e_warm,
                    gpu_index=gpu_index,
                    versions=versions,
                    cuda_graph_max_tokens=args.cuda_graph_max_tokens,
                )
                append_jsonl(out_jsonl, rec180)

                if b in both_sched_batches:
                    rec185 = time_bioir_cell(
                        adapter,
                        batch_cuda,
                        features,
                        size=size,
                        batch_size=b,
                        schedule_name="185",
                        warm_reps=args.warm,
                        measure_e2e=False,
                        e2e_reps=0,
                        gpu_index=gpu_index,
                        versions=versions,
                        cuda_graph_max_tokens=args.cuda_graph_max_tokens,
                    )
                    append_jsonl(out_jsonl, rec185)

                dps = rec180["fwd_dps"]
                if dps > best_dps * 1.01:
                    best_dps = dps
                    best_batch = b
                    plateau_hits = 0
                else:
                    if dps > best_dps:
                        best_dps = dps
                        best_batch = b
                    plateau_hits += 1

                del batch_cuda, features
                gc.collect()
                torch.cuda.empty_cache()

                if args.stop_on_plateau and b >= 8 and plateau_hits >= 2:
                    append_jsonl(
                        out_jsonl,
                        {
                            "mode": "meta",
                            "event": "plateau_stop",
                            "size": size,
                            "last_batch": b,
                            "best_batch": best_batch,
                            "best_dps": best_dps,
                        },
                    )
                    break

            except Exception as exc:
                oom = is_oom(exc)
                append_jsonl(
                    out_jsonl,
                    {
                        "mode": "bioir",
                        "status": "OOM" if oom else "ERROR",
                        "size": size,
                        "batch": b,
                        "cuda_graph_max_tokens": args.cuda_graph_max_tokens,
                        "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                    },
                )
                try:
                    if adapter is not None:
                        adapter.model.reset_graphs()
                except Exception:
                    pass
                gc.collect()
                torch.cuda.empty_cache()
                if oom:
                    break
                raise

        # Measure 185 schedule + e2e at the winning peak batch if not already measured
        if best_batch is not None and (
            best_batch not in both_sched_batches or (e2e_batches is not None and best_batch not in e2e_batches)
        ):
            try:
                adapter.model.reset_graphs()
                gc.collect()
                torch.cuda.empty_cache()
                adapter.options["cuda_graph_max_tokens"] = args.cuda_graph_max_tokens
                adapter.graph_capacity = 0
                adapter.configure_graphs()
                cfg_peak = build_cfg(
                    spec_path,
                    batch_size=best_batch,
                    backend="bioir",
                    cuda_graph_max_tokens=args.cuda_graph_max_tokens,
                    out_dir=args.out / f"tmp_{size}_peak_b{best_batch}",
                )
                from rfproteina.generate import _adopt_train_path_length_search_cutoff

                _adopt_train_path_length_search_cutoff(cfg_peak, native.cfg_exp)
                batch = build_batch(cfg_peak, batch_size=best_batch)
                batch_cuda = move_batch_to_device(batch, device)
                features = _features(batch_cuda)
                if e2e_batches is not None and best_batch not in e2e_batches:
                    rec_peak_e2e = time_bioir_cell(
                        adapter,
                        batch_cuda,
                        features,
                        size=size,
                        batch_size=best_batch,
                        schedule_name="180",
                        warm_reps=3,
                        measure_e2e=True,
                        e2e_reps=args.e2e_warm,
                        gpu_index=gpu_index,
                        versions=versions,
                        cuda_graph_max_tokens=args.cuda_graph_max_tokens,
                    )
                    rec_peak_e2e["tag"] = "peak_e2e"
                    append_jsonl(out_jsonl, rec_peak_e2e)
                if best_batch not in both_sched_batches:
                    rec_peak_185 = time_bioir_cell(
                        adapter,
                        batch_cuda,
                        features,
                        size=size,
                        batch_size=best_batch,
                        schedule_name="185",
                        warm_reps=3,
                        measure_e2e=False,
                        e2e_reps=0,
                        gpu_index=gpu_index,
                        versions=versions,
                        cuda_graph_max_tokens=args.cuda_graph_max_tokens,
                    )
                    rec_peak_185["tag"] = "peak_185"
                    append_jsonl(out_jsonl, rec_peak_185)
                del batch_cuda, features
                gc.collect()
                torch.cuda.empty_cache()
            except Exception as exc:
                append_jsonl(
                    out_jsonl,
                    {
                        "mode": "bioir",
                        "status": "ERROR",
                        "tag": "peak_followup",
                        "size": size,
                        "batch": best_batch,
                        "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                    },
                )


def run_compile_control(args: argparse.Namespace) -> None:
    import threading

    import torch

    import rfd4_proteina as rfd4
    from rfproteina.generate import load_ckpt_n_configure_inference, setup_run_compile

    torch.set_float32_matmul_precision("medium")
    device = torch.device("cuda:0")
    gpu_index = os.environ.get("GPU_INDEX", "0")
    versions = collect_versions()
    out_jsonl = args.out / "cells.jsonl"
    spec_dir = args.out / "specs"
    size = int(args.sizes.split(",")[0])
    b = int(args.batches.split(",")[0])
    spec_path = make_pdl1_spec(size, args.cif, spec_dir)

    rev = None if Path(HF_CKPT).exists() else HF_REV
    nn_overrides = {"torch_compile_mode": "reduce-overhead"}
    native = rfd4.Proteina.from_pretrained(HF_CKPT, revision=rev, nn_overrides=nn_overrides)
    cfg = build_cfg(
        spec_path,
        batch_size=b,
        backend="native",
        cuda_graph_max_tokens=None,
        out_dir=args.out / f"tmp_compile_{size}_b{b}",
    )
    native = load_ckpt_n_configure_inference(cfg, model=native)
    batch = build_batch(cfg, batch_size=b, compile_lengths=[size])
    setup_run_compile(inference=True)
    native.reserve_shape_cache([size])
    native.to(device)
    native.eval()

    try:
        batch_cuda = move_batch_to_device(batch, device)
        # Cold compile pass
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _ = native.predict_step(batch_cuda, 0)
        torch.cuda.synchronize(device)
        cold_s = time.perf_counter() - t0

        torch.cuda.reset_peak_memory_stats(device)
        stop_flag = [False]
        smi_samples: list[dict[str, Any]] = []
        th = threading.Thread(target=sample_smi_window, args=(gpu_index, stop_flag, smi_samples), daemon=True)
        th.start()

        n_reps = 3 if cold_s > 20.0 else args.warm
        fwd_times: list[float] = []
        e2e_times: list[float] = []
        try:
            with tempfile.TemporaryDirectory(prefix="rfn_cmp_") as tmpd:
                tmp_path = Path(tmpd)
                for r in range(n_reps):
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        res = native.predict_step(batch_cuda, 0)
                    torch.cuda.synchronize(device)
                    t_fwd = time.perf_counter() - t0
                    write_cifs(res, tmp_path / f"rep{r}")
                    t_e2e = time.perf_counter() - t0
                    fwd_times.append(t_fwd)
                    e2e_times.append(t_e2e)
        finally:
            stop_flag[0] = True
            th.join(timeout=2.0)

        fwd_med = statistics.median(fwd_times)
        e2e_med = statistics.median(e2e_times)
        append_jsonl(
            out_jsonl,
            {
                "mode": "oss_torch_compile",
                "status": "OK",
                "size": size,
                "batch": b,
                "schedule": "180",
                "trunk_passes": 180,
                "cold_s": round(cold_s, 4),
                "fwd_times_s": [round(x, 4) for x in fwd_times],
                "fwd_med_s": round(fwd_med, 4),
                "fwd_s_per_design": round(fwd_med / b, 5),
                "fwd_dps": round(b / fwd_med, 5),
                "e2e_med_s": round(e2e_med, 4),
                "e2e_s_per_design": round(e2e_med / b, 5),
                "e2e_dps": round(b / e2e_med, 5),
                "peak_alloc_mib": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1),
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024**2), 1),
                "smi": summarize_smi(smi_samples),
                "versions": versions,
            },
        )
    except Exception as exc:
        append_jsonl(
            out_jsonl,
            {
                "mode": "oss_torch_compile",
                "status": "OOM" if is_oom(exc) else "ERROR",
                "size": size,
                "batch": b,
                "error": f"{type(exc).__name__}: {str(exc)[:300]}",
            },
        )


def run_mps_worker(args: argparse.Namespace) -> None:
    """Single worker inside an MPS pack run; syncs via barrier dir."""
    import torch

    import rfd4_proteina as rfd4
    from rfproteina.generate import load_ckpt_n_configure_inference
    from rfproteina.nn.bioir_full import _features, initialize_full_bioir

    torch.set_float32_matmul_precision("medium")
    device = torch.device("cuda:0")
    barrier_dir = Path(args.barrier_dir)
    rank = args.rank
    size = int(args.sizes.split(",")[0])
    b = int(args.batches.split(",")[0])
    spec_path = make_pdl1_spec(size, args.cif, barrier_dir / f"specs_{rank}")

    result_path = barrier_dir / f"result_{rank}.json"
    try:
        rev = None if Path(HF_CKPT).exists() else HF_REV
        native = rfd4.Proteina.from_pretrained(HF_CKPT, revision=rev)
        cfg = build_cfg(
            spec_path,
            batch_size=b,
            backend="bioir",
            cuda_graph_max_tokens=args.cuda_graph_max_tokens,
            out_dir=barrier_dir / f"tmp_{rank}",
        )
        native = load_ckpt_n_configure_inference(cfg, model=native)
        batch = build_batch(cfg, batch_size=b)
        native.to(device)
        adapter = initialize_full_bioir(native, device)
        set_bioir_schedule(adapter, args.schedule)
        batch_cuda = move_batch_to_device(batch, device)
        features = _features(batch_cuda)

        # Warmup & CUDA graph capture
        torch.cuda.synchronize(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
            _ = adapter.model(features)
        torch.cuda.synchronize(device)
        gstatus = adapter.model.graph_status()

        (barrier_dir / f"ready_{rank}").write_text("ok")
        go_file = barrier_dir / "go"
        abort_file = barrier_dir / "abort"
        while not go_file.exists():
            if abort_file.exists():
                raise RuntimeError("aborted by parent")
            time.sleep(0.05)

        torch.cuda.reset_peak_memory_stats(device)
        times = []
        t_start = time.perf_counter()
        for _ in range(args.warm):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                _ = adapter.model(features)
            torch.cuda.synchronize(device)
            times.append(time.perf_counter() - t0)
        t_end = time.perf_counter()

        result_path.write_text(
            json.dumps(
                {
                    "rank": rank,
                    "status": "OK",
                    "t_start": t_start,
                    "t_end": t_end,
                    "wall_s": round(t_end - t_start, 4),
                    "times_s": [round(x, 4) for x in times],
                    "med_s": round(statistics.median(times), 4),
                    "designs": b * args.warm,
                    "peak_alloc_mib": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1),
                    "graph_status": {k: gstatus.get(k) for k in ("captured", "fallback")},
                }
            )
        )
    except Exception as exc:
        (barrier_dir / f"fail_{rank}").write_text(f"{type(exc).__name__}: {exc}")
        result_path.write_text(
            json.dumps(
                {
                    "rank": rank,
                    "status": "OOM" if is_oom(exc) else "ERROR",
                    "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                }
            )
        )
        sys.exit(1)


def run_mps_parent(args: argparse.Namespace) -> None:
    import threading

    gpu_index = os.environ.get("GPU_INDEX", "0")
    versions = collect_versions()
    out_jsonl = args.out / "cells.jsonl"
    size = int(args.sizes.split(",")[0])
    b = int(args.batches.split(",")[0])
    k = args.workers

    # Try starting NVIDIA MPS daemon
    env = os.environ.copy()
    mps_pipe = "/tmp/rfn-nvidia-mps"
    mps_log = "/tmp/rfn-nvidia-mps-log"
    os.makedirs(mps_pipe, exist_ok=True)
    os.makedirs(mps_log, exist_ok=True)
    env["CUDA_MPS_PIPE_DIRECTORY"] = mps_pipe
    env["CUDA_MPS_LOG_DIRECTORY"] = mps_log
    mps_active = False
    p_mps = subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, capture_output=True, text=True)
    if p_mps.returncode == 0:
        mps_active = True

    with tempfile.TemporaryDirectory(prefix=f"rfn_mps_{size}_b{b}_w{k}_") as bdir:
        barrier_dir = Path(bdir)
        procs = []
        for rank in range(k):
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--mode",
                "mps-worker",
                "--cif",
                str(args.cif),
                "--out",
                str(args.out),
                "--sizes",
                str(size),
                "--batches",
                str(b),
                "--warm",
                str(args.warm),
                "--schedule",
                args.schedule,
                "--barrier-dir",
                str(barrier_dir),
                "--rank",
                str(rank),
            ]
            if args.cuda_graph_max_tokens is not None:
                cmd += ["--cuda-graph-max-tokens", str(args.cuda_graph_max_tokens)]
            log_f = (args.out / f"mps_{size}_b{b}_w{k}_r{rank}.log").open("w")
            procs.append((subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT), log_f))

        # Wait for all workers to signal ready (or fail)
        deadline = time.time() + 600
        ready_ok = False
        while time.time() < deadline:
            if any((barrier_dir / f"fail_{r}").exists() for r in range(k)):
                (barrier_dir / "abort").write_text("1")
                break
            if all((barrier_dir / f"ready_{r}").exists() for r in range(k)):
                ready_ok = True
                break
            if any(p.poll() is not None for p, _ in procs):
                (barrier_dir / "abort").write_text("1")
                break
            time.sleep(0.2)

        smi_samples: list[dict[str, Any]] = []
        if ready_ok:
            stop_flag = [False]
            th = threading.Thread(target=sample_smi_window, args=(gpu_index, stop_flag, smi_samples), daemon=True)
            th.start()
            t_wall0 = time.perf_counter()
            (barrier_dir / "go").write_text("go")
            for p, log_f in procs:
                p.wait()
                log_f.close()
            t_wall = time.perf_counter() - t_wall0
            stop_flag[0] = True
            th.join(timeout=2.0)
        else:
            t_wall = 0.0
            for p, log_f in procs:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                log_f.close()

        worker_results = []
        for rank in range(k):
            rp = barrier_dir / f"result_{rank}.json"
            if rp.exists():
                worker_results.append(json.loads(rp.read_text()))
            else:
                worker_results.append({"rank": rank, "status": "MISSING"})

    if mps_active:
        subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=env, capture_output=True)

    ok_workers = [w for w in worker_results if w.get("status") == "OK"]
    if len(ok_workers) == k and t_wall > 0:
        total_designs = sum(w["designs"] for w in ok_workers)
        agg_dps = total_designs / t_wall
        # Also compute steady-state rate from sum of per-worker median rates
        sum_worker_dps = sum(b / w["med_s"] for w in ok_workers)
        rec = {
            "mode": "bioir_mps",
            "status": "OK",
            "mps_active": mps_active,
            "workers": k,
            "size": size,
            "batch": b,
            "effective_batch": k * b,
            "schedule": args.schedule,
            "trunk_passes": sum(s * d for s, d in SCHEDULES[args.schedule]),
            "cuda_graph_max_tokens": args.cuda_graph_max_tokens,
            "wall_s": round(t_wall, 4),
            "total_designs": total_designs,
            "agg_dps": round(agg_dps, 5),
            "agg_s_per_design": round(1.0 / agg_dps, 5),
            "sum_worker_dps": round(sum_worker_dps, 5),
            "worker_med_s": [w["med_s"] for w in ok_workers],
            "worker_peak_alloc_mib": [w["peak_alloc_mib"] for w in ok_workers],
            "smi": summarize_smi(smi_samples),
            "versions": versions,
        }
    else:
        statuses = [w.get("status") for w in worker_results]
        rec = {
            "mode": "bioir_mps",
            "status": "OOM" if "OOM" in statuses else "ERROR",
            "mps_active": mps_active,
            "workers": k,
            "size": size,
            "batch": b,
            "schedule": args.schedule,
            "workers_raw": worker_results,
        }
    append_jsonl(out_jsonl, rec)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="RFD4-Proteina BioIR GPU denominator measurement harness")
    ap.add_argument("--mode", required=True, choices=("bioir", "compile", "mps", "mps-worker"))
    ap.add_argument("--cif", required=True, type=Path, help="Path to 5o45_cropped.cif.zst")
    ap.add_argument("--out", required=True, type=Path, help="Output directory for cells.jsonl and logs")
    ap.add_argument("--sizes", default="352", help="Comma-separated token sizes (e.g. 128,256,352,512)")
    ap.add_argument("--batches", default="1,2,4,8,16,32,64", help="Comma-separated batch sizes")
    ap.add_argument("--max-batch", type=int, default=0, help="Optional hard cap on batch size (0=no cap)")
    ap.add_argument("--warm", type=int, default=5, help="Warm forward reps per cell")
    ap.add_argument("--e2e-warm", type=int, default=3, help="Warm e2e reps per cell")
    ap.add_argument(
        "--both-schedules-batches",
        default="1,2,4",
        help="Batches at which to measure both 180 and 185 schedules (peak batch is also measured)",
    )
    ap.add_argument(
        "--e2e-batches",
        default="4",
        help="Comma-separated batches for e2e timing, or 'all' (peak batch is also measured)",
    )
    ap.add_argument(
        "--cuda-graph-max-tokens",
        type=int,
        default=511,
        help="bioir.cuda_graph_max_tokens (511=upstream default, 512=enable graphs at 512)",
    )
    ap.add_argument("--stop-on-plateau", action="store_true", help="Stop climbing a size after 2 plateau doublings")
    ap.add_argument("--workers", type=int, default=2, help="Number of concurrent workers for --mode mps")
    ap.add_argument("--schedule", default="180", choices=("180", "185"), help="Schedule for --mode mps")
    ap.add_argument("--barrier-dir", default="", help="Internal barrier directory for --mode mps-worker")
    ap.add_argument("--rank", type=int, default=0, help="Internal worker rank for --mode mps-worker")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "bioir":
        run_bioir_sweep(args)
    elif args.mode == "compile":
        run_compile_control(args)
    elif args.mode == "mps":
        run_mps_parent(args)
    elif args.mode == "mps-worker":
        run_mps_worker(args)


if __name__ == "__main__":
    main()
