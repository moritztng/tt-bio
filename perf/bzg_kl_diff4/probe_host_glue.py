#!/usr/bin/env python3
"""Where do the 4.6 ms/step of serial host time between B=8 diffusion trace replays go? (bzg-kl-diff4)

The census (out/census_c7.json) read 0.9205 s a 200-step rollout outside `forward_traced`: the device idles
while the sampler does atom-sized host math that the next step depends on. This runs the served B=8 cfcb_512
fold (setup copied from perf/bzg_kl_diff3/diff3_census.py) cold, warm, then once timed (no profiler) and once
under cProfile restricted to `AtomDiffusion.sample`, and reports the host functions by own time with the
`forward_traced` subtree split out.

Original census docstring follows.

Fresh B=8 Boltz-2 diffusion per-op census on origin/wk/bzg-diff2-conf (PR #63) for bzg-kl-diff3.

Measures:
  1. Served traced B=8 rollout (`AtomDiffusion.sample`, per-step `forward_traced`, host-between-steps, AICLK).
  2. Untraced per-op synced timings across 4 steps (steps 3..6), with:
     - fine-grained regions (`atom_enc_wrap`, `atom_enc_dit`, `sampler_cond`, `sampler_s_to_a`,
       `token_dit_cond`, `token_dit_layer`, `atom_dec_wrap`, `atom_dec_dit`, `step_other`),
     - two-level tt_bio call site (kernel module + caller in tenstorrent.py),
     - exact DRAM bytes (padded tile shapes of DRAM inputs + DRAM outputs) and FLOPs,
     - Blackhole p150a roof (`435.2 GB/s` DRAM, `100.6 TFLOP/s` HiFi4 BF16) and gap-to-roof ranking.
"""
from __future__ import annotations

import argparse
import collections
import inspect
import json
import math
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
SKIP = {
    "synchronize_device", "deallocate", "to_torch", "from_torch", "get_device_tensors",
    "begin_trace_capture", "end_trace_capture", "execute_trace", "release_trace",
    "copy_host_to_device_tensor", "is_tensor_storage_on_device", "allocate_tensor_on_device",
}
DT_BYTES = {
    "BFLOAT16": 2.0, "FLOAT32": 4.0, "BFLOAT8_B": 1.0625, "BFLOAT4_B": 0.5625,
    "UINT32": 4.0, "INT32": 4.0, "UINT16": 2.0, "UINT8": 1.0,
}
BH_DRAM_GBPS = 435.2
BH_HIFI4_TFLOPS = 100.6


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no sequence in {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--op-steps", default="3,4,5,6")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    op_steps = {int(x) for x in a.op_steps.split(",")}
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    from tt_bio import boltz2 as B2, esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    dev = T.get_device(trace="diffusion")
    _sync = ttnn.synchronize_device

    def sync():
        _sync(dev)

    work = Path(tempfile.mkdtemp(prefix="bzg-diff3-census-"))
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
    state.bind_run("bzg-diff3-census", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]
    ad = next(m for m in model.modules() if isinstance(m, B2.AtomDiffusion))

    def run():
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            return model.predict_many(batches)

    out = dict(
        machine=socket.gethostname(),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        B=a.batch,
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        omp=os.environ.get("OMP_NUM_THREADS"),
        tokens=int(batches[0]["token_pad_mask"].shape[-1]),
        atoms=int(batches[0]["atom_pad_mask"].shape[-1]),
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    flush = lambda: out_path.write_text(json.dumps(out, indent=1) + "\n")

    # 1 cold + 1 warm
    t0 = time.perf_counter(); run(); out["cold_s"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter(); run(); out["warm_s"] = round(time.perf_counter() - t0, 3)
    flush()

    import cProfile
    import io
    import pstats
    _sample, _ft = B2.AtomDiffusion.sample, T.DiffusionModule.forward_traced
    rec = {"sample": [], "step": []}
    prof = {"on": False, "p": cProfile.Profile()}

    def sample_w(self, *args, **kw):
        sync(); t0 = time.perf_counter()
        if prof["on"]:
            prof["p"].enable()
        try:
            return _sample(self, *args, **kw)
        finally:
            if prof["on"]:
                prof["p"].disable()
            sync(); rec["sample"].append(time.perf_counter() - t0)

    def ft_w(self, *args, **kw):
        t0 = time.perf_counter()
        try:
            return _ft(self, *args, **kw)
        finally:
            rec["step"].append(time.perf_counter() - t0)

    B2.AtomDiffusion.sample = sample_w
    T.DiffusionModule.forward_traced = ft_w
    try:
        for leg in ("timed", "profiled"):
            rec["sample"].clear(); rec["step"].clear()
            prof["on"] = leg == "profiled"
            with during(period=0.5) as clk:
                t0 = time.perf_counter(); run(); wall = time.perf_counter() - t0
            out[leg] = dict(wall_s=round(wall, 3), sample_s=round(sum(rec["sample"]), 4),
                            step_ms_median=round(1e3 * statistics.median(rec["step"][1:]), 3),
                            host_between_steps_s=round(sum(rec["sample"]) - sum(rec["step"]), 4),
                            host_between_ms_per_step=round(1e3 * (sum(rec["sample"]) - sum(rec["step"])) / len(rec["step"]), 3),
                            clock_line=clk.line(), loadavg=round(os.getloadavg()[0], 2))
            print(leg.upper(), json.dumps(out[leg]), flush=True)
            flush()
    finally:
        B2.AtomDiffusion.sample = _sample
        T.DiffusionModule.forward_traced = _ft
    st = pstats.Stats(prof["p"])
    rows = []
    for (fn, ln, name), (cc, nc, tt, ct, callers) in st.stats.items():
        rows.append(dict(f=f"{Path(fn).name}:{ln}:{name}", calls=nc, tottime_ms=round(1e3 * tt, 2), cumtime_ms=round(1e3 * ct, 2)))
    out["prof_by_tottime"] = sorted(rows, key=lambda r: -r["tottime_ms"])[:60]
    out["prof_by_cumtime"] = sorted(rows, key=lambda r: -r["cumtime_ms"])[:80]
    s = io.StringIO()
    pstats.Stats(prof["p"], stream=s).sort_stats("cumulative").print_callees("sample_w|_sample|sample")
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    for r in out["prof_by_tottime"][:30]:
        print(json.dumps(r), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
