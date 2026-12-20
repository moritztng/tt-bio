#!/usr/bin/env python3
"""Decompose the 338 ms/fold UNACCOUNTED time in fold_many (B=4 cfcb_512)."""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "perf"))


def main():
    import ttnn
    import clocksample
    from concurrent.futures import Future
    from tt_bio import openfold3_fold as of3f
    from tt_bio import openfold3_sample_diffusion as of3sd
    from tt_bio import token_axis as ta
    from tt_bio.worker import (
        _WorkerState,
        _ensure_local_artifacts,
        openfold3_host_inputs,
        openfold3_device_fold_many,
    )

    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "/home/ttuser/bxf/artifacts/bxf-of3-25x/w2/unacc_split.json"
    )
    cfg = {
        "model": "openfold3",
        "fast": True,
        "recycling_steps": 3,
        "sampling_steps": 200,
        "diffusion_samples": 1,
        "write_pae": False,
        "seed": 101,
    }
    _ensure_local_artifacts(cfg)
    st = _WorkerState("tenstorrent")
    st.load_model(cfg)
    model = st.model
    dev = model.device
    host = openfold3_host_inputs(
        REPO / "perf/size512/fixtures/cfcb_512.yaml", cfg, model_name="openfold3"
    )
    B = 4
    hosts = [host] * B

    _ = openfold3_device_fold_many(model, hosts, sampling_steps=200, distogram=False)
    ttnn.synchronize_device(dev)

    acc = defaultdict(float)
    cnt = defaultdict(int)
    active = [False]
    # Track exact wall time between top-level stage transitions
    last_end = [0.0]
    last_tag = ["START"]
    gaps = defaultdict(float)
    gap_cnt = defaultdict(int)

    def _mark_enter(name):
        now = time.perf_counter()
        if last_end[0] > 0:
            key = f"{last_tag[0]}->{name}"
            gaps[key] += (now - last_end[0]) * 1000.0
            gap_cnt[key] += 1

    def _mark_exit(name):
        last_end[0] = time.perf_counter()
        last_tag[0] = name

    class _P:
        def __init__(self, target, name, sync=True, gap=True):
            object.__setattr__(self, "_t", target)
            object.__setattr__(self, "_n", name)
            object.__setattr__(self, "_s", sync)
            object.__setattr__(self, "_g", gap)
        def __getattr__(self, k):
            return getattr(object.__getattribute__(self, "_t"), k)
        def __call__(self, *a, **k):
            t = object.__getattribute__(self, "_t")
            n = object.__getattribute__(self, "_n")
            s = object.__getattribute__(self, "_s")
            g = object.__getattribute__(self, "_g")
            if not active[0]:
                return t(*a, **k)
            if s:
                ttnn.synchronize_device(dev)
            if g:
                _mark_enter(n)
            t0 = time.perf_counter()
            out = t(*a, **k)
            if s:
                ttnn.synchronize_device(dev)
            acc[n] += (time.perf_counter() - t0) * 1000.0
            cnt[n] += 1
            if g:
                _mark_exit(n)
            return out

    model.input_glue = _P(model.input_glue, "input_glue")
    model.trunk = _P(model.trunk, "trunk")
    model.sampler.dc.pair = _P(model.sampler.dc.pair, "dc_pair")
    model.sampler.dm._invariants = _P(model.sampler.dm._invariants, "dm_invariants")
    model.sampler.rollout_many = _P(model.sampler.rollout_many, "rollout_many")
    model._confidence = _P(model._confidence, "confidence")
    of3f.build_dm_device_aux = _P(of3f.build_dm_device_aux, "build_dm_device_aux")
    of3sd.pad_dim = _P(of3sd.pad_dim, "pad_dim", sync=True, gap=True)
    ta.token_pad_masks_tt = _P(ta.token_pad_masks_tt, "token_pad_masks_tt", sync=False, gap=False)
    of3f._disorder_score_fast = _P(of3f._disorder_score_fast, "disorder_score_fast", sync=False, gap=False)
    model.sampler.pack_rollout_many_steps = _P(
        model.sampler.pack_rollout_many_steps, "pack_rollout_many_steps", sync=False, gap=False
    )

    orig_ft = ttnn.from_torch
    orig_tt = ttnn.to_torch
    orig_de = ttnn.deallocate
    def w_ft(*a, **k):
        if not active[0]: return orig_ft(*a, **k)
        t0 = time.perf_counter(); r = orig_ft(*a, **k); acc["ttnn_from_torch"] += (time.perf_counter() - t0) * 1000.0; cnt["ttnn_from_torch"] += 1; return r
    def w_tt(*a, **k):
        if not active[0]: return orig_tt(*a, **k)
        t0 = time.perf_counter(); r = orig_tt(*a, **k); acc["ttnn_to_torch"] += (time.perf_counter() - t0) * 1000.0; cnt["ttnn_to_torch"] += 1; return r
    def w_de(*a, **k):
        if not active[0]: return orig_de(*a, **k)
        t0 = time.perf_counter(); r = orig_de(*a, **k); acc["ttnn_dealloc"] += (time.perf_counter() - t0) * 1000.0; cnt["ttnn_dealloc"] += 1; return r
    ttnn.from_torch = w_ft
    ttnn.to_torch = w_tt
    ttnn.deallocate = w_de

    orig_fres = Future.result
    def w_fres(self, *a, **k):
        if not active[0]: return orig_fres(self, *a, **k)
        t0 = time.perf_counter(); r = orig_fres(self, *a, **k); dt = (time.perf_counter() - t0) * 1000.0
        if dt > 0.2:
            acc["future_result_wait"] += dt; cnt["future_result_wait"] += 1
        return r
    Future.result = w_fres

    active[0] = True
    with clocksample.during(period=0.15) as clk:
        t0 = time.perf_counter()
        last_end[0] = t0
        last_tag[0] = "ENTRY"
        res = openfold3_device_fold_many(model, hosts, sampling_steps=200, distogram=False)
        ttnn.synchronize_device(dev)
        _mark_enter("EXIT")
        tot_ms = (time.perf_counter() - t0) * 1000.0
    active[0] = False

    top_keys = ("input_glue", "trunk", "dc_pair", "pad_dim", "build_dm_device_aux",
                "dm_invariants", "rollout_many", "confidence")
    top_sum = sum(acc[k] for k in top_keys)
    print(f"=== UNACC SPLIT B={B} TOTAL: {tot_ms:.1f} ms batch ({tot_ms/B:.1f} ms/fold) clk={clk.summary()} ===", flush=True)
    for k in sorted(top_keys, key=lambda x: -acc[x]):
        print(f"  {k:26s}: {acc[k]:8.1f} ms batch ({acc[k]/B:7.1f} ms/fold, n={cnt[k]})", flush=True)
    print("--- TRANSITION GAPS (exact wall-clock between stages) ---", flush=True)
    for k, v in sorted(gaps.items(), key=lambda kv: -kv[1]):
        if v >= 1.0:
            print(f"  {k:44s}: {v:8.1f} ms batch ({v/B:7.1f} ms/fold, n={gap_cnt[k]})", flush=True)
    print(f"  GAP_SUM                   : {sum(gaps.values()):8.1f} ms batch ({sum(gaps.values())/B:7.1f} ms/fold)", flush=True)
    print("--- inner / overlapping timers ---", flush=True)
    for k in ("pack_rollout_many_steps", "disorder_score_fast", "future_result_wait",
              "ttnn_from_torch", "ttnn_to_torch", "ttnn_dealloc"):
        print(f"  {k:26s}: {acc[k]:8.1f} ms batch ({acc[k]/B:7.1f} ms/fold, n={cnt[k]})", flush=True)
    out = {"tot_ms": tot_ms, "B": B, "acc": dict(acc), "cnt": dict(cnt), "gaps": dict(gaps), "gap_cnt": dict(gap_cnt), "clk": clk.summary()}
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[DONE] {out_path}", flush=True)


if __name__ == "__main__":
    main()
