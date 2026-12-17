#!/usr/bin/env python3
"""Bit-exact module A/B of triatt_ln -> triatt_sdpa_tail L1 handoff subsets on BOTH start and end TriAtt."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))
FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=16)
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    from tt_bio import boltz2, esmfold2 as _E, triatt_ln as TL, triatt_sdpa_tail as TST
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    dev = T.get_device(trace="diffusion")

    work = Path(tempfile.mkdtemp(prefix="bzg-trunk-tal1-"))
    cfg = dict(model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
               diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
               use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
               msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-trunk-tal1", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    model._levers = set(boltz2.BH_LEVERS_NORMAL)
    batch = to_batch(state.prepare(FIXTURE, method=None, progress=state.pfn)[0], state.torch_device)

    # Capture live (z, mask_start, mask_end) entering pairformer block 0
    pf = model.model.pairformer_module if hasattr(model, "model") else model.pairformer_module
    pf = getattr(pf, "_orig_mod", pf)
    pf = getattr(pf, "module", pf)
    blk0 = pf.blocks[0]
    cap = {}
    orig_start = blk0.triangle_attention_start.__call__
    orig_end = blk0.triangle_attention_end.__call__

    def cap_s(x, mask=None, **kw):
        if "s_x" not in cap:
            cap["s_x"] = ttnn.clone(x)
            cap["s_m"] = ttnn.clone(mask) if mask is not None else None
        return orig_start(x, mask, **kw)

    def cap_e(x, mask=None, **kw):
        if "e_x" not in cap:
            cap["e_x"] = ttnn.clone(x)
            cap["e_m"] = ttnn.clone(mask) if mask is not None else None
        return orig_end(x, mask, **kw)

    blk0.triangle_attention_start.__call__ = cap_s
    blk0.triangle_attention_end.__call__ = cap_e
    torch.manual_seed(0)
    with state._maybe_ref_bf16():
        model.predict_many([batch])
    blk0.triangle_attention_start.__call__ = orig_start
    blk0.triangle_attention_end.__call__ = orig_end

    subsets = ["", "b", "qb", "gb", "kb", "vb", "qgb", "kvb", "kgb", "vgb", "qkb", "qvb"]
    results = {}

    with T.lever_scope(model._levers):
        for kind, mod, x0, m0 in (
            ("start", blk0.triangle_attention_start, cap["s_x"], cap["s_m"]),
            ("end", blk0.triangle_attention_end, cap["e_x"], cap["e_m"]),
        ):
            def run_one(l1s):
                TL.L1_OUTS = l1s
                x = ttnn.clone(x0)
                tl0, tst0 = list(TL.STATS), list(TST.STATS)
                y = mod(x, m0, add_to_input=True)
                dtl = [a - b for a, b in zip(TL.STATS, tl0)]
                dtst = [a - b for a, b in zip(TST.STATS, tst0)]
                out_t = ttnn.to_torch(y).clone()
                ttnn.deallocate(y)
                return out_t, dtl, dtst

            # Reference: current production behavior (L1_OUTS = None -> "qgb" start, "" end)
            ref_t, ref_tl, ref_tst = run_one(None)
            valid = []
            meta = {}
            for s in subsets:
                try:
                    t, dtl, dtst = run_one(s)
                    eq = bool(torch.equal(t, ref_t))
                    max_abs = float((t.float() - ref_t.float()).abs().max().item()) if not eq else 0.0
                    meta[s] = dict(equal=eq, max_abs=max_abs, tl_stats=dtl, tst_stats=dtst, ok=True)
                    if dtst[0] == 1 and dtl[0] == 1:
                        valid.append(s)
                except Exception as exc:
                    meta[s] = dict(ok=False, err=str(exc))

            # Interleaved timing across all valid subsets + None (current prod)
            arms = [None] + valid
            # Warmup all arms on one persistent buffer per arm
            buf = ttnn.clone(x0)
            for arm in arms:
                TL.L1_OUTS = arm
                buf = mod(buf, m0, add_to_input=True)
            ttnn.synchronize_device(dev)

            times = {("prod" if arm is None else arm): [] for arm in arms}
            with during(period=0.2) as clk:
                for rep in range(a.reps):
                    seq = arms if rep % 2 == 0 else list(reversed(arms))
                    for arm in seq:
                        TL.L1_OUTS = arm
                        ttnn.synchronize_device(dev)
                        t0 = time.perf_counter()
                        for _ in range(a.calls):
                            buf = mod(buf, m0, add_to_input=True)
                        ttnn.synchronize_device(dev)
                        dt_ms = (time.perf_counter() - t0) * 1e3 / a.calls
                        times["prod" if arm is None else arm].append(round(dt_ms, 4))
            ttnn.deallocate(buf)
            TL.L1_OUTS = None

            meds = {k: round(statistics.median(v), 4) for k, v in times.items()}
            prod_ms = meds["prod"]
            summary = {
                k: dict(
                    med_ms=meds[k],
                    delta_ms=round(meds[k] - prod_ms, 4),
                    proj_s_280=round((meds[k] - prod_ms) * 0.280, 4),
                    equal=(True if k == "prod" else meta[k]["equal"]),
                    reps=times[k],
                )
                for k in sorted(meds, key=lambda x: meds[x])
            }
            results[kind] = dict(clock=clk.summary(), clock_line=clk.line(), meta=meta, summary=summary)
            print(f"=== {kind.upper()} ({clk.line()}) ===", flush=True)
            for k, v in summary.items():
                print(f"  {k:6s}: {v['med_ms']:.4f} ms  delta={v['delta_ms']:+.4f} ms  proj280={v['proj_s_280']:+.4f} s  eq={v['equal']}", flush=True)

    Path(a.out).write_text(json.dumps(dict(visible=os.environ.get("TT_VISIBLE_DEVICES"), results=results), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
