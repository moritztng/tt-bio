#!/usr/bin/env python3
"""Stage ablation of one trunk kernel ON THE FOLD'S OWN ARGUMENTS (CEILING.md rule: price by ablation, not roof).

At the Nth live call of the chosen kernel in a real B=1 cfcb_512 fold on the ship stack, re-run that exact call
under each skip mask with the board sampler on: ms/call, AICLK, W, mJ/call. A skipped stage makes the output
wrong by design; these arms say what the call waits on, so the ceiling of a fixed-fidelity rewrite is
base - max(compute-only, dataflow-only) and the ceiling of a stage rewrite is that stage's delta.

    TT_VISIBLE_DEVICES=<chip> python perf/bzg_trunk_kern/abl_trunk.py --kernel sdpa|t1|ptpb --out abl.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))
sys.path.insert(0, str(ROOT / "perf" / "bzg_power"))
FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"

# (module, function names to wrap, calls/fold from CENSUSSHIP, arms). Arms run in order, risky combos last;
# every row is flushed so a hang in a late combo keeps the early rows.
SDPA_DF = 2 | 8 | 16 | 64 | 128 | 256          # every dataflow stage the reader/writer can skip
KERNELS = {
    "sdpa": ("tt_bio.triatt_sdpa_tail", ("sdpa_tail",), 560, [
        ("base", {}),
        ("no_wo", {"TAIL_ABL": 1}), ("no_gate", {"TAIL_ABL": 4}), ("no_resid", {"TAIL_ABL": 32}),
        ("no_exp", {"TAIL_ABL": 512}), ("no_qk", {"TAIL_ABL": 1024}), ("no_pv", {"TAIL_ABL": 2048}),
        ("no_zio", {"TAIL_ABL": 8}), ("no_zt_pkts", {"TAIL_ABL": 64}), ("no_zt", {"TAIL_ABL": 64 | 128}),
        ("no_ag", {"TAIL_ABL": 2 | 16}), ("no_g_read", {"TAIL_ABL": 256}),
        ("no_mm", {"TAIL_ABL": 1024 | 2048}), ("no_mm_exp", {"TAIL_ABL": 512 | 1024 | 2048}),
        ("compute_only", {"TAIL_ABL": SDPA_DF}),
        ("compute_only_noexp", {"TAIL_ABL": SDPA_DF | 512}),
        ("dm_only", {"TAIL_ABL": 1 | 4 | 32 | 512 | 1024 | 2048}),
        ("no_max", {"TAIL_ABL": 4096}), ("no_sub", {"TAIL_ABL": 8192}), ("no_sumpack", {"TAIL_ABL": 16384}),
        ("no_qkt_pack", {"TAIL_ABL": 32768}),
        ("floor_no_max", {"TAIL_ABL": 512 | 1024 | 2048 | 4096}),
        ("floor_no_sub", {"TAIL_ABL": 512 | 1024 | 2048 | 8192}),
        ("floor_no_sumpack", {"TAIL_ABL": 512 | 1024 | 2048 | 16384}),
        ("floor_no_qkt_pack", {"TAIL_ABL": 512 | 1024 | 2048 | 32768}),
        ("floor_no_softmax_moves", {"TAIL_ABL": 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768}),
        ("floor_compute_only", {"TAIL_ABL": 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 | SDPA_DF}),
        ("base_again", {}),
    ]),
    "t1": ("tt_bio.trimul_tail", ("fused_in_ln", "fused_in_ln_pairs"), 560, [
        ("base", {}),
        ("base_dram", {"T1_L1_OUTPUT": ""}),
        ("no_ln", {"T1_ABL": 1}), ("no_gout", {"T1_ABL": 2}), ("no_ab_mm", {"T1_ABL": 4}),
        ("no_gate_mul", {"T1_ABL": 8}), ("no_sigmoid", {"T1_ABL": 512}), ("no_ln_stats", {"T1_ABL": 1024}),
        ("no_z_read", {"T1_ABL": 16}), ("no_gather", {"T1_ABL": 32}), ("no_write", {"T1_ABL": 64}),
        ("compute_only", {"T1_ABL": 16 | 32 | 64}),
        ("dm_only", {"T1_ABL": 1 | 2 | 4 | 8 | 512 | 1024}),
        ("mm_only", {"T1_ABL": 1 | 8 | 512 | 1024 | 16 | 32 | 64}),
        ("base_again", {}),
    ]),
    "ptpb": ("tt_bio.pair_trans_pb", ("pair_trans_pb",), 280, [
        ("base", {}),
        ("no_silu", {"ABL": 8}), ("no_ln", {"STAGE_MASK": 62}), ("no_fc1", {"STAGE_MASK": 61}),
        ("no_fc2", {"STAGE_MASK": 59}), ("no_gate_mul", {"STAGE_MASK": 55}), ("no_fc3", {"STAGE_MASK": 47}),
        ("no_pb", {"STAGE_MASK": 31}),
        ("no_dram", {"ABL": 6}), ("no_math", {"ABL": 1}),
        ("mm_only", {"ABL": 6 | 8, "STAGE_MASK": 62 & ~8}),
        ("base_again", {}),
    ]),
}


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if "sequence:" in line:
            return line.split("sequence:")[1].strip()
    raise SystemExit(f"no sequence in {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", required=True, choices=sorted(KERNELS))
    ap.add_argument("--burn-s", type=float, default=3.0)
    ap.add_argument("--call", type=int, default=3)
    ap.add_argument("--only", default="", help="comma list of arm names (default all)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import importlib
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from opburn import Sampler, summ
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.runtime import umd_index_to_dev_node
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    modname, fnames, calls_per_fold, arms = KERNELS[a.kernel]
    if a.only:
        keep = set(a.only.split(","))
        arms = [x for x in arms if x[0] in keep]
    M = importlib.import_module(modname)
    KNOBS = sorted({k for _, d in arms for k in d})
    chip = int(os.environ["TT_VISIBLE_DEVICES"])
    S = Sampler(umd_index_to_dev_node()[chip]).start()
    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")
    dev = T.get_device()

    out = dict(chip=chip, kernel=a.kernel, burn_s=a.burn_s, calls_per_fold=calls_per_fold, limits=dict(power1_max_W=S.pmax),
               started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), rows=[])
    out_path = Path(a.out)

    def flush():
        out_path.write_text(json.dumps(out, indent=1) + "\n")

    def drain(r):
        # fused_in_ln_pairs returns (g_out, generator of per-group (a, b)): run every group.
        if isinstance(r, tuple) and len(r) == 2 and hasattr(r[1], "__next__"):
            for _ in r[1]:
                pass
        return r

    orig = {f: getattr(M, f) for f in fnames}
    seen = {"n": 0, "done": False}

    def sweep(fn, args, kw):
        saved = {k: getattr(M, k) for k in KNOBS}
        for name, knobs in arms:
            for k in KNOBS:
                setattr(M, k, saved[k])
            for k, v in knobs.items():
                setattr(M, k, v)
            row = dict(setting=name, knobs={k: str(v) for k, v in knobs.items()}, fn=fn.__name__)
            try:
                r = drain(fn(*args, **kw))
                ttnn.synchronize_device(dev)
                if r is None:
                    row["declined"] = True
                else:
                    # Drop the warm call's outputs first: a live L1 output (T1's auto route) would make the next
                    # call's L1 allocation refuse and time the refusal path instead of the kernel.
                    r = None
                    time.sleep(0.5)
                    n, t0 = 0, time.perf_counter()
                    while time.perf_counter() - t0 < a.burn_s:
                        for _ in range(16):
                            drain(fn(*args, **kw))
                        n += 16
                        ttnn.synchronize_device(dev)
                    t1 = time.perf_counter()
                    ms = 1e3 * (t1 - t0) / n
                    s = summ(S.window(t0 + 0.5, t1), S.pmax)
                    row.update(calls=n, ms_per_call=round(ms, 4), **s)
                    if s.get("n"):
                        row["mJ_per_call"] = round(s["W_mean"] * ms, 2)
                    row["ms_per_fold"] = round(ms * calls_per_fold, 1)
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"[:300]
            print(json.dumps(row), flush=True)
            out["rows"].append(row)
            flush()
        for k in KNOBS:
            setattr(M, k, saved[k])

    def make(fn):
        def wrap(*args, **kw):
            seen["n"] += 1
            if seen["n"] == a.call and not seen["done"]:
                seen["done"] = True
                sweep(fn, args, kw)
            return fn(*args, **kw)
        wrap.__name__ = fn.__name__
        return wrap

    for f, fn in orig.items():
        setattr(M, f, make(fn))

    work = Path(tempfile.mkdtemp(prefix="bzg-ablt-"))
    p = work / "v0.yaml"
    p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                 f"      sequence: {_sequence(FIXTURE)}\n      msa: empty\n")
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
    state.bind_run("bzg-ablt", cfg)
    state.pfn = lambda *x, **k: None
    batch = to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device)
    torch.manual_seed(0)
    with state._maybe_ref_bf16():
        state.model.predict_many([batch])
    for f, fn in orig.items():
        setattr(M, f, fn)
    S.stop()
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out["swept"] = seen["done"]
    flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
