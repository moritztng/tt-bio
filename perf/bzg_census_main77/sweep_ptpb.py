#!/usr/bin/env python3
"""Sweep `pair_trans_pb` ON THE FOLD'S OWN ARGUMENTS, with the board sampler on.

`CENSUSMAIN77.md` ranks `pair_trans_pb` as the one big op no closed row owns: 236.9 ms/fold over
280 calls, 132.5 W sustained, and the lowest clock of any op on the chip (1143 MHz on chip 10,
1025 on chip 11). Its cross-chip burn pair scales one-for-one with AICLK, so it is clock-bound and
the lever class is **joules per call**, not schedule.

The main66 lesson applies: an isolated bench that picks its own memory configs is a different
kernel configuration. So this sweep reaches into the live call - at the Nth `pair_trans_pb` call of
a real B=1 fold it re-runs that exact call under each setting and reports ms/call, sustained W,
AICLK and mJ/call, with `s_per_fold_at_280` scaled to the census call count.

    TT_VISIBLE_DEVICES=<chip> python perf/bzg_census_main77/sweep_ptpb.py --out sweep.json
    ... --abl     stage-skip masks (timing only, the output is wrong by design)
    ... --fid     per-matmul fidelity arms (change values by design)

Caveat on bit-exactness: the live call writes its residual into `z`, so a setting's output depends
on how many times the op has already run on these tensors. `base_again` is the control - when it
does not reproduce `base`, read the `bit_exact_vs_base` column as advisory only and settle parity
with a separate single-call check.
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
CALLS_PER_FOLD = 280  # census m77_c10/c11, B=8 cfcb_512

#: Schedule knobs: how the work is paced, blocked, batched or multicast. A winner must be bit-exact.
SETTINGS: list[tuple[str, dict]] = [
    ("base", {}),
    ("cmp_batch_2", {"CMP_BATCH": 2}),
    ("cmp_batch_8", {"CMP_BATCH": 8}),
    ("j_chunk_8", {"J_CHUNK": 8}),
    ("j_chunk_32", {"J_CHUNK": 32}),
    ("rb_2", {"RB": 2}),
    ("rb_8", {"RB": 8}),
    ("wb_2", {"WB": 2}),
    ("wb_8", {"WB": 8}),
    ("r_pace_0", {"R_PACE": 0}),
    ("r_pace_2", {"R_PACE": 2}),
    ("r_pace_4", {"R_PACE": 4}),
    ("w_mcast_off", {"W_MCAST": False}),
    ("stagger_off", {"STAGGER": False}),
    ("u_stride_13", {"HM_U_STRIDE": 13}),
    ("u_stride_23", {"HM_U_STRIDE": 23}),
    ("b_mode_1", {"B_MODE": 1}),
    ("b_mode_2", {"B_MODE": 2}),
    ("fc3_sep_0", {"FC3_SEP": 0}),
    ("mm2x2_fc3", {"MM2X2_FC3": 1}),
    ("pb_fold_0", {"PB_FOLD": 0}),
    ("base_again", {}),
]

#: `ABL` is the kernel's bench-only skip mask: 1 compute, 2 the DRAM reads, 4 the DRAM writes.
#: Timing only - a skipped stage makes the output wrong by design. These say what the op waits on.
ABL_SETTINGS: list[tuple[str, dict]] = [
    ("base", {}),
    ("no_math", {"ABL": 1}),
    ("no_read", {"ABL": 2}),
    ("no_write", {"ABL": 4}),
    ("read_only", {"ABL": 5}),
    ("write_only", {"ABL": 3}),
    ("dram_only", {"ABL": 1}),
    ("no_dram", {"ABL": 6}),
    ("base_again", {}),
]

#: STAGE_MASK keeps the DRAM traffic and drops compute stages (1 LN, 2/4/8 the fc legs), so it
#: splits the compute half the ablation above removes wholesale. Timing only.
STAGE_SETTINGS: list[tuple[str, dict]] = [
    ("base", {}),
    ("no_ln", {"STAGE_MASK": 62}),
    ("ln_only", {"STAGE_MASK": 49}),
    ("no_fc1", {"STAGE_MASK": 61}),
    ("no_fc2", {"STAGE_MASK": 59}),
    ("no_fc3", {"STAGE_MASK": 55}),
    ("base_again", {}),
]

#: Fidelity arms. These change values by design and need a grade before they can ship; they price
#: how much of the 132 W is arithmetic. `kl-joules` lesson: grade a new fidelity arm against the
#: previously rejected arm too, and ipTM is what rejects trunk fidelity drops.
FID_SETTINGS: list[tuple[str, dict]] = [
    ("base", {}),
    ("gate_lofi", {"GATE_FID": "LoFi"}),
    ("gate_hifi3", {"GATE_FID": "HiFi3"}),
    ("fc1_hifi2", {"FC1_FID": "HiFi2"}),
    ("fc2_hifi2", {"FC2_FID": "HiFi2"}),
    ("fc3_hifi2", {"FC3_FID": "HiFi2"}),
    ("fc123_lofi", {"FC1_FID": "LoFi", "FC2_FID": "LoFi", "FC3_FID": "LoFi"}),
    ("pb_hifi2", {"PB_FID": "HiFi2"}),
    ("mean_lofi", {"MEAN_FID": "LoFi"}),
    ("ln_lofi", {"LN_FIDELITY": "LoFi", "LN_RFID": "LoFi"}),
    ("base_again", {}),
]


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if "sequence:" in line:
            return line.split("sequence:")[1].strip()
    raise SystemExit(f"no sequence in {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--burn-s", type=float, default=3.0)
    ap.add_argument("--call", type=int, default=3, help="which pair_trans_pb call to sweep on")
    ap.add_argument("--abl", action="store_true", help="stage-skip masks (timing only)")
    ap.add_argument("--stage", action="store_true", help="STAGE_MASK compute split (timing only)")
    ap.add_argument("--fid", action="store_true", help="per-matmul fidelity (changes values)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from opburn import Sampler, summ
    from tt_bio import esmfold2 as _E
    import tt_bio.pair_trans_pb as PTPB
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.runtime import umd_index_to_dev_node
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    chip = int(os.environ["TT_VISIBLE_DEVICES"])
    S = Sampler(umd_index_to_dev_node()[chip]).start()
    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")
    dev = T.get_device()

    settings = (ABL_SETTINGS if a.abl else STAGE_SETTINGS if a.stage
                else FID_SETTINGS if a.fid else SETTINGS)
    timing_only = bool(a.abl or a.stage)
    KNOBS = sorted({k for _, d in settings for k in d})

    out = dict(chip=chip, burn_s=a.burn_s, arms="abl" if a.abl else "stage" if a.stage else "fid" if a.fid else "sched",
               calls_per_fold=CALLS_PER_FOLD, limits=dict(power1_max_W=S.pmax),
               started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), rows=[])
    out_path = Path(a.out)

    def flush():
        out_path.write_text(json.dumps(out, indent=1) + "\n")

    call = PTPB.pair_trans_pb
    seen = {"n": 0, "done": False}

    def host_of(r):
        if r is None:
            return None
        outs = r if isinstance(r, (list, tuple)) else [r]
        return [ttnn.to_torch(o).clone() for o in outs]

    def rel_rms(h, base):
        vals = []
        for p_, q_ in zip(h, base):
            if p_.shape != q_.shape:
                vals.append(None)
                continue
            p64, q64 = p_.double(), q_.double()
            vals.append(round(float((p64 - q64).pow(2).mean().sqrt() / q64.pow(2).mean().sqrt()), 6))
        return vals

    def sweep(args, kw):
        saved = {k: getattr(PTPB, k) for k in KNOBS}
        base_host = None
        for name, knobs in settings:
            for k in KNOBS:
                setattr(PTPB, k, saved[k])
            for k, v in knobs.items():
                setattr(PTPB, k, v)
            row = dict(setting=name, knobs={k: str(v) for k, v in knobs.items()})
            try:
                r = call(*args, **kw)
                ttnn.synchronize_device(dev)
                if r is None:
                    row["declined"] = True
                else:
                    h = host_of(r)
                    if base_host is None:
                        base_host = h
                        row["bit_exact_vs_base"] = True
                    elif h is not None:
                        row["bit_exact_vs_base"] = all(
                            p.shape == q.shape and torch.equal(p, q) for p, q in zip(h, base_host))
                        if not row["bit_exact_vs_base"]:
                            row["rel_rms_vs_base"] = rel_rms(h, base_host)
                    time.sleep(0.5)
                    n, t0 = 0, time.perf_counter()
                    while time.perf_counter() - t0 < a.burn_s:
                        for _ in range(16):
                            call(*args, **kw)
                        n += 16
                        ttnn.synchronize_device(dev)
                    t1 = time.perf_counter()
                    ms = 1e3 * (t1 - t0) / n
                    s = summ(S.window(t0 + 0.5, t1), S.pmax)
                    row.update(calls=n, ms_per_call=round(ms, 4), **s)
                    if s.get("n"):
                        row["mJ_per_call"] = round(s["W_mean"] * ms, 2)
                        row["s_per_fold_at_280"] = round(ms * CALLS_PER_FOLD / 1e3, 4)
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"[:300]
            print(json.dumps(row), flush=True)
            out["rows"].append(row)
            flush()
        for k in KNOBS:
            setattr(PTPB, k, saved[k])

    def wrap(*args, **kw):
        seen["n"] += 1
        if seen["n"] == a.call and not seen["done"]:
            seen["done"] = True
            sweep(args, kw)
        return call(*args, **kw)

    PTPB.pair_trans_pb = wrap

    work = Path(tempfile.mkdtemp(prefix="bzg-ptpbsweep-"))
    seq = _sequence(FIXTURE)
    p = work / "v0.yaml"
    p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                 f"      sequence: {seq}\n      msa: empty\n")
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
    state.bind_run("bzg-ptpb-sweep", cfg)
    state.pfn = lambda *x, **k: None
    batch = to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device)
    torch.manual_seed(0)
    with state._maybe_ref_bf16():
        state.model.predict_many([batch])
    PTPB.pair_trans_pb = call
    S.stop()
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out["swept"] = seen["done"]
    flush()

    ok = [r for r in out["rows"] if r.get("ms_per_call")
          and (timing_only or a.fid or r.get("bit_exact_vs_base"))]
    if ok:
        best = min(ok, key=lambda r: r["ms_per_call"])
        cheap = min((r for r in ok if r.get("mJ_per_call")), key=lambda r: r["mJ_per_call"], default={})
        base = next((r for r in out["rows"] if r["setting"] == "base"), {})
        print(f"fastest{' (timing only)' if timing_only else ''}: {best['setting']} {best['ms_per_call']} ms/call "
              f"vs base {base.get('ms_per_call')}; cheapest: {cheap.get('setting')} {cheap.get('mJ_per_call')} "
              f"vs {base.get('mJ_per_call')} mJ/call", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
