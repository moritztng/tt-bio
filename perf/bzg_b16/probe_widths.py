#!/usr/bin/env python3
"""Width ceiling, diffusion step breakdown, latency, and RowDraws parity probe for Boltz-2 B=8..16.

Measures B=8 baseline against wider cross-fold batches (B=9, 10, 12, 16) on cfcb_512
(512 tokens, 4128 atoms, single sequence, 3 recycles / 4 passes, 200 steps, 1 sample,
diffusion trace ON, shipped Blackhole defaults).

For each width B:
  - Queries live _l1_fits gates (dit_cond_l1, dit_tl1, dit_act_l1 AdaLN/qkv/atom_kvw).
  - Runs 1 cold + --warm warm batches with AICLK sampled during every fold, recording
    wall_s, s/fold, first-fold latency (= batch wall), trunk+other time, diffusion sample_s,
    traced diffusion step_ms_median, and peak host RSS.
  - Optionally runs a separate RowDraws round (one seeded torch.Generator per batch row) so
    rows 0..min(8,B)-1 draw identical noise across widths and compare exact coordinate digests
    against B=8.
  - With --fix-transition, chunks 3D Transition([B, S, C]) into B<=8 slices when B>8 so the
    SingleConditioning swiglu_l1 L1 CB clash at B=12/16 does not block testing wider batches.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import resource
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no sequence in {path}")


def _make_row_draws_cls(torch, boltz2):
    class RowDraws:
        def __init__(self, seeds, device=None):
            self.gens = [torch.Generator(device=device or "cpu").manual_seed(int(s)) for s in seeds]

        def randn(self, shape, device=None, dtype=None):
            assert shape[0] == len(self.gens), f"row_draws={len(self.gens)} vs shape[0]={shape[0]}"
            return torch.cat(
                [torch.randn((1, *shape[1:]), generator=g, device=device, dtype=dtype) for g in self.gens]
            )

        def augmentation(self, s_trans=1.0, device=None, dtype=torch.float32):
            o = self.randn((len(self.gens), 4), device=device, dtype=dtype)
            o = o / boltz2._copysign(torch.sqrt((o * o).sum(1)), o[:, 0])[:, None]
            return boltz2.quaternion_to_matrix(o), self.randn((len(self.gens), 1, 3), device=device, dtype=dtype) * s_trans

    return RowDraws


def _install_row_draws_hook(torch, boltz2):
    """Monkeypatch AtomDiffusion.sample minimally to honor self.row_draws when set (None in timed runs)."""
    orig_randn = torch.randn
    orig_aug = boltz2.compute_random_augmentation

    orig_sample = boltz2.AtomDiffusion.sample

    def wrapped_sample(self, *args, **kwargs):
        draws = getattr(self, "row_draws", None)
        if draws is None:
            return orig_sample(self, *args, **kwargs)

        n_rows = len(draws.gens)

        def patched_randn(size, *a, **kw):
            if (
                not a
                and "generator" not in kw
                and isinstance(size, (tuple, list))
                and len(size) >= 2
                and int(size[0]) == n_rows
            ):
                return draws.randn(tuple(int(d) for d in size), device=kw.get("device"), dtype=kw.get("dtype"))
            return orig_randn(size, *a, **kw)

        def patched_aug(mult, s_trans=1.0, device=None, dtype=torch.float32):
            if int(mult) == n_rows:
                return draws.augmentation(s_trans=s_trans, device=device, dtype=dtype)
            return orig_aug(mult, s_trans=s_trans, device=device, dtype=dtype)

        torch.randn = patched_randn
        boltz2.compute_random_augmentation = patched_aug
        try:
            return orig_sample(self, *args, **kwargs)
        finally:
            torch.randn = orig_randn
            boltz2.compute_random_augmentation = orig_aug

    boltz2.AtomDiffusion.sample = wrapped_sample


def _install_transition_chunk_fix(T, ttnn, max_b: int = 8):
    """Chunk 3D Transition tensors [B, S, C] into slices of at most max_b rows along dim 0.

    On stock main, Transition._transition checks `x.shape[1] > batch_chunking_threshold` (1024),
    ignoring `x.shape[0]`. At B=12/16, S=512, SingleConditioning passes [B, 512, 768] straight
    to swiglu_l1 in L1, where x_norm + x_1 + x_2 clash with matmul static CBs. Chunking into
    B<=8 slices keeps L1 residency and is bit-exact for rows 0..7 against B=8.
    """
    orig_transition = T.Transition._transition

    def patched_transition(self, x, memory_config, add_to_input):
        if len(x.shape) == 3 and int(x.shape[0]) > max_b and not add_to_input:
            parts = []
            b_tot = int(x.shape[0])
            for b0 in range(0, b_tot, max_b):
                b1 = min(b0 + max_b, b_tot)
                sl = x[b0:b1, :, :]
                parts.append(orig_transition(self, sl, memory_config, False))
                ttnn.deallocate(sl)
            out = ttnn.concat(parts, dim=0)
            for p in parts:
                ttnn.deallocate(p)
            return out
        return orig_transition(self, x, memory_config, add_to_input)

    T.Transition._transition = patched_transition


def _l1_gate_report(T, B: int, S: int = 512, N_pad: int = 4224) -> dict:
    """Evaluate the exact _l1_fits predicates used by DiffusionTransformer and Atom DiT at width B."""
    pb = T._padded_bytes
    fits = T._l1_fits
    res_dit = T._DIT_L1_RESERVE
    res_pair = T._PAIR_L1_CONSUMER_RESERVE
    cb_budget = T._matmul_cb_budget()
    cores = T.COMPUTE_GRID_MAIN[0] * T.COMPUTE_GRID_MAIN[1]
    NW = N_pad // T.ATOM_WINDOW
    F = 2 * 48 + NW * 32  # L=48, W=32
    return {
        "cb_budget_bytes": int(cb_budget),
        "cores": int(cores),
        "dit_avail_bytes": int(max(cb_budget - res_dit, 0) * cores),
        "dit_cond_l1": bool(fits(pb((B, S, 1536), 2), 3.5, res_dit)),
        "dit_tl1": bool(fits(pb((B, S, 1536), 2), 3.0, res_dit)),
        "dit_act_l1_adaln": bool(fits(pb((B, S, 768), 2), 6.0, res_dit)),
        "dit_act_l1_qkv": bool(fits(pb((B, S, 3072), 2), 1.5, res_dit)),
        "dit_act_l1_atom_kvw": bool(fits(pb((B, F, 384), 2), 2.5, res_pair)),
        "dit_cond_l1_req_bytes": int(3.5 * pb((B, S, 1536), 2)),
        "dit_tl1_req_bytes": int(3.0 * pb((B, S, 1536), 2)),
        "dit_qkv_req_bytes": int(1.5 * pb((B, S, 3072), 2)),
        "atom_kvw_req_bytes": int(2.5 * pb((B, F, 384), 2)),
    }


def _coords_info(preds):
    import numpy as np
    cs = [p["coords"].detach().float().cpu().numpy() for p in preds]
    shas = [hashlib.sha1(x.tobytes()).hexdigest()[:12] for x in cs]
    plddts = [round(float(p["complex_plddt"].detach().float().cpu().item()), 6) for p in preds]
    return cs, shas, plddts


def _compare_prefix(cs, ref, k: int):
    import numpy as np
    diffs = []
    for i in range(k):
        d = np.abs(cs[i] - ref[i])
        rms = float(np.sqrt(((cs[i] - ref[i]) ** 2).sum(-1).mean()))
        diffs.append({
            "row": i,
            "equal": bool(np.array_equal(cs[i], ref[i])),
            "max_abs": round(float(d.max()), 6),
            "rms_A": round(rms, 6),
        })
    return {
        "n_rows": k,
        "all_equal": all(x["equal"] for x in diffs),
        "max_abs": max(x["max_abs"] for x in diffs),
        "max_rms_A": max(x["rms_A"] for x in diffs),
        "rows": diffs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--widths", default="8,9,10,12,16")
    ap.add_argument("--warm", type=int, default=2, help="timed warm rounds per width (after 1 cold)")
    ap.add_argument("--fix-transition", action="store_true", help="chunk 3D Transition along B<=8")
    ap.add_argument("--transition-chunk", type=int, default=8)
    ap.add_argument("--skip-rowdraws", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    widths = [int(x) for x in a.widths.split(",") if x.strip()]
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_grad_enabled(False)
    torch.set_num_threads(2)
    import ttnn
    import clocksample
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    import tt_bio.boltz2 as B2
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS = 3
    tt_baseline.SAMPLING_STEPS = 200
    tt_baseline.DIFFUSION_SAMPLES = 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    dev = T.get_device(trace="diffusion")
    arch = T.arch_name()

    if a.fix_transition:
        _install_transition_chunk_fix(T, ttnn, max_b=a.transition_chunk)
    _install_row_draws_hook(torch, B2)
    RowDraws = _make_row_draws_cls(torch, B2)

    git_sha = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()

    work = Path(tempfile.mkdtemp(prefix="bzg-b16-"))
    seq = _sequence(FIXTURE)
    nmax = max(widths)
    paths = []
    for i in range(nmax):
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
    state.bind_run("bzg-b16", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model

    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    # Hook AtomDiffusion.sample and DiffusionModule.forward_traced for exact synced diffusion/step timings
    step_rec: dict = {"sample_s": [], "step_ms": []}
    orig_sample = B2.AtomDiffusion.sample
    orig_ft = T.DiffusionModule.forward_traced

    def timed_sample(self, *args, **kw):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        out = orig_sample(self, *args, **kw)
        ttnn.synchronize_device(dev)
        step_rec["sample_s"].append(time.perf_counter() - t0)
        return out

    def timed_ft(self, *args, **kw):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        out = orig_ft(self, *args, **kw)
        ttnn.synchronize_device(dev)
        step_rec["step_ms"].append((time.perf_counter() - t0) * 1000.0)
        return out

    B2.AtomDiffusion.sample = timed_sample
    T.DiffusionModule.forward_traced = timed_ft

    rec: dict = {
        "host": socket.gethostname(),
        "chip": os.environ.get("TT_VISIBLE_DEVICES"),
        "git": git_sha,
        "arch": arch,
        "fix_transition": a.fix_transition,
        "transition_chunk": a.transition_chunk,
        "widths": widths,
        "warm_rounds": a.warm,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": {},
    }

    def dump():
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1) + "\n")
        os.replace(tmp, out_path)

    dump()

    ref_rowdraws_cs = None
    ref_rowdraws_shas = None
    ref_rowdraws_plddts = None

    for B in widths:
        print(f"\n=== Testing B={B} (fix_transition={a.fix_transition}) ===", flush=True)
        entry: dict = {
            "width": B,
            "l1_gates": _l1_gate_report(T, B),
            "status": "running",
            "cold": None,
            "warm": [],
            "rowdraws": None,
        }
        rec["results"][str(B)] = entry
        dump()

        sub = batches[:B]
        try:
            for r_idx in range(1 + a.warm):
                tag = "cold" if r_idx == 0 else f"warm{r_idx - 1}"
                step_rec["sample_s"].clear()
                step_rec["step_ms"].clear()
                model.structure_module.row_draws = None
                torch.manual_seed(0)
                with clocksample.during(period=0.5) as clk:
                    t0 = time.perf_counter()
                    with state._maybe_ref_bf16():
                        preds = model.predict_many(sub)
                    ttnn.synchronize_device(dev)
                    wall_s = time.perf_counter() - t0
                cs, shas, plddts = _coords_info(preds)
                s_clk = clk.summary()
                med_clk = min((v["median"] for v in s_clk.values()), default=None)
                min_clk = min((v["min"] for v in s_clk.values()), default=None)
                samp_s = step_rec["sample_s"][-1] if step_rec["sample_s"] else None
                st_ms = list(step_rec["step_ms"])
                steady_steps = st_ms[2:] if len(st_ms) > 4 else st_ms
                round_info = {
                    "tag": tag,
                    "wall_s": round(wall_s, 4),
                    "s_per_fold": round(wall_s / B, 4),
                    "first_fold_latency_s": round(wall_s, 4),
                    "sample_s": round(samp_s, 4) if samp_s is not None else None,
                    "sample_s_per_fold": round(samp_s / B, 4) if samp_s is not None else None,
                    "non_diff_s_per_fold": round((wall_s - samp_s) / B, 4) if samp_s is not None else None,
                    "n_traced_steps": len(st_ms),
                    "step_ms_median": round(statistics.median(steady_steps), 3) if steady_steps else None,
                    "step_ms_per_fold": round(statistics.median(steady_steps) / B, 3) if steady_steps else None,
                    "step_ms_min": round(min(steady_steps), 3) if steady_steps else None,
                    "step_ms_max": round(max(steady_steps), 3) if steady_steps else None,
                    "aiclk_median": med_clk,
                    "aiclk_min": min_clk,
                    "clock_artifact": med_clk is None or clocksample.is_clock_artifact(med_clk, arch),
                    "loadavg": [round(x, 2) for x in os.getloadavg()],
                    "maxrss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                    "shas": shas,
                    "plddts": plddts,
                }
                if r_idx == 0:
                    entry["cold"] = round_info
                else:
                    entry["warm"].append(round_info)
                print(
                    f"  [B={B} {tag}] s/fold={round_info['s_per_fold']:.4f}  wall={round_info['wall_s']:.2f}s  "
                    f"diff={round_info['sample_s_per_fold']}  non_diff={round_info['non_diff_s_per_fold']}  "
                    f"step_ms={round_info['step_ms_median']} ({round_info['step_ms_per_fold']}/fold)  "
                    f"aiclk={med_clk}(min {min_clk})  load={round_info['loadavg'][0]}  rss={round_info['maxrss_mb']}MB",
                    flush=True,
                )
                dump()

            if entry["warm"]:
                entry["warm_summary"] = {
                    "s_per_fold_median": round(statistics.median(x["s_per_fold"] for x in entry["warm"]), 4),
                    "s_per_fold_min": round(min(x["s_per_fold"] for x in entry["warm"]), 4),
                    "first_fold_latency_median_s": round(statistics.median(x["first_fold_latency_s"] for x in entry["warm"]), 3),
                    "sample_s_per_fold_median": round(statistics.median(x["sample_s_per_fold"] for x in entry["warm"] if x["sample_s_per_fold"] is not None), 4),
                    "non_diff_s_per_fold_median": round(statistics.median(x["non_diff_s_per_fold"] for x in entry["warm"] if x["non_diff_s_per_fold"] is not None), 4),
                    "step_ms_median": round(statistics.median(x["step_ms_median"] for x in entry["warm"] if x["step_ms_median"] is not None), 3),
                    "step_ms_per_fold_median": round(statistics.median(x["step_ms_per_fold"] for x in entry["warm"] if x["step_ms_per_fold"] is not None), 3),
                    "warm_self_identical": len({tuple(x["shas"]) for x in entry["warm"]}) == 1,
                }

            if not a.skip_rowdraws:
                model.structure_module.row_draws = RowDraws([100 + i for i in range(B)], device="cpu")
                torch.manual_seed(0)
                with state._maybe_ref_bf16():
                    preds_rd = model.predict_many(sub)
                model.structure_module.row_draws = None
                rd_cs, rd_shas, rd_plddts = _coords_info(preds_rd)
                rd_info: dict = {"shas": rd_shas, "plddts": rd_plddts}
                if B == 8 and ref_rowdraws_cs is None:
                    ref_rowdraws_cs = rd_cs
                    ref_rowdraws_shas = rd_shas
                    ref_rowdraws_plddts = rd_plddts
                    rd_info["is_ref"] = True
                elif ref_rowdraws_cs is not None:
                    k = min(len(ref_rowdraws_cs), B)
                    cmp_res = _compare_prefix(rd_cs, ref_rowdraws_cs, k)
                    cmp_res["plddt_max_abs"] = round(
                        max(abs(rd_plddts[i] - ref_rowdraws_plddts[i]) for i in range(k)), 6
                    )
                    rd_info["vs_B8"] = cmp_res
                    print(
                        f"  [B={B} RowDraws vs B=8] all_equal={cmp_res['all_equal']}  "
                        f"max_abs={cmp_res['max_abs']}  max_rms_A={cmp_res['max_rms_A']}  "
                        f"plddt_max_abs={cmp_res['plddt_max_abs']}",
                        flush=True,
                    )
                entry["rowdraws"] = rd_info

            entry["status"] = "ok"
        except Exception as exc:
            entry["status"] = "error"
            entry["error_type"] = type(exc).__name__
            entry["error"] = str(exc)
            entry["traceback"] = traceback.format_exc()
            print(f"  [B={B} ERROR] {type(exc).__name__}: {exc}", flush=True)
            for m in model.modules():
                if hasattr(m, "reset_static_cache"):
                    try:
                        m.reset_static_cache()
                    except Exception:
                        pass
            gc.collect()
        dump()

    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    dump()
    print("\nDONE", out_path, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
