#!/usr/bin/env python3
"""Synced stage + Pairformer + rollout_many + 1-step diffusion split for OF3 B=4 cfcb_512."""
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
    from tt_bio.worker import (
        _WorkerState,
        _ensure_local_artifacts,
        openfold3_host_inputs,
        openfold3_device_fold_many,
    )
    from tt_bio import openfold3_sample_diffusion as sd_mod

    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "/home/ttuser/bxf/artifacts/bxf-of3-25x/w0/stage_split.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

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

    # Warmup (unsynced, drains compile + program cache)
    _ = openfold3_device_fold_many(model, hosts, sampling_steps=200, distogram=False)
    ttnn.synchronize_device(dev)

    # First capture 3 bare unsynced wall times for reference
    bare_s = []
    with clocksample.during(period=0.1) as clk_bare:
        for _ in range(3):
            t0 = time.perf_counter()
            _ = openfold3_device_fold_many(model, hosts, sampling_steps=200, distogram=False)
            ttnn.synchronize_device(dev)
            bare_s.append((time.perf_counter() - t0) / B)
    bare_med = sorted(bare_s)[len(bare_s) // 2]
    print(f"=== BARE B={B} median={bare_med:.4f}s/f all={[round(x, 4) for x in bare_s]} clk={clk_bare.summary()} ===", flush=True)

    # Instrument top-level stages + Pairformer recycle 0 + rollout_many internals
    acc = defaultdict(float)
    cnt = defaultdict(int)
    active = [False]

    class _CallProxy:
        def __init__(self, target, name, on_call=None):
            object.__setattr__(self, "_target", target)
            object.__setattr__(self, "_name", name)
            object.__setattr__(self, "_on_call", on_call)
        def __getattr__(self, k):
            return getattr(object.__getattribute__(self, "_target"), k)
        def __call__(self, *a, **k):
            target = object.__getattribute__(self, "_target")
            name = object.__getattribute__(self, "_name")
            on_call = object.__getattribute__(self, "_on_call")
            if not active[0]:
                return target(*a, **k)
            if on_call is not None:
                on_call()
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            out = target(*a, **k)
            ttnn.synchronize_device(dev)
            acc[name] += (time.perf_counter() - t0) * 1000.0
            cnt[name] += 1
            return out

    def wrap(obj, attr, name, on_call=None):
        orig = getattr(obj, attr)
        setattr(obj, attr, _CallProxy(orig, name, on_call=on_call))
        return orig

    # Wrap Pairformer block sub-ops ONLY on the first pairformer invocation (recycle 0 of fold 0)
    pf_mod = model.trunk.pairformer
    pf_sub = defaultdict(float)
    pf_cnt = defaultdict(int)
    pf_call_idx = [0]
    pf_attrs = (
        "triangle_multiplication_start",
        "triangle_multiplication_end",
        "triangle_attention_start",
        "triangle_attention_end",
        "transition_z",
        "attention_pair_bias",
        "transition_s",
    )
    class _PfSubProxy:
        def __init__(self, target, attr_name):
            object.__setattr__(self, "_target", target)
            object.__setattr__(self, "_attr_name", attr_name)
        def __getattr__(self, k):
            return getattr(object.__getattribute__(self, "_target"), k)
        def __call__(self, *a, **k):
            target = object.__getattribute__(self, "_target")
            attr_name = object.__getattribute__(self, "_attr_name")
            if not active[0] or pf_call_idx[0] != 1:
                return target(*a, **k)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            out = target(*a, **k)
            ttnn.synchronize_device(dev)
            pf_sub[attr_name] += (time.perf_counter() - t0) * 1000.0
            pf_cnt[attr_name] += 1
            return out

    for b in pf_mod.blocks:
        for attr in pf_attrs:
            sub = getattr(b, attr, None)
            if sub is not None:
                setattr(b, attr, _PfSubProxy(sub, attr))

    # Wrap trunk sub-stages
    wrap(model.trunk, "msa_embedder", "trunk_msa_embed")
    wrap(model.trunk, "msa_module", "trunk_msa_mod")
    wrap(model.trunk, "template", "trunk_tmpl")

    orig_pf = pf_mod
    def _inc_pf():
        pf_call_idx[0] += 1
    model.trunk.pairformer = _CallProxy(orig_pf, "trunk_pairformer", on_call=_inc_pf)

    wrap(model.trunk.glue, "glue_z", "trunk_glue_z")
    wrap(model.trunk.glue, "glue_s", "trunk_glue_s")
    wrap(model.sampler.dc, "pair", "dc_pair")
    wrap(model.sampler.dm, "_invariants", "dm_invariants")
    wrap(model.sampler, "rollout_many", "rollout_many")
    wrap(model, "_confidence", "confidence")

    # Instrument rollout_many internals
    orig_h2d = ttnn.copy_host_to_device_tensor
    orig_exec = ttnn.execute_trace
    orig_beg = ttnn.begin_trace_capture
    orig_end = ttnn.end_trace_capture
    orig_rel = ttnn.release_trace
    rm_stats = defaultdict(float)
    rm_cnt = defaultdict(int)

    def w_h2d(*a, **k):
        if not active[0]:
            return orig_h2d(*a, **k)
        t0 = time.perf_counter()
        r = orig_h2d(*a, **k)
        rm_stats["h2d_ms"] += (time.perf_counter() - t0) * 1000.0
        rm_cnt["h2d_ms"] += 1
        return r

    def w_exec(*a, **k):
        if not active[0]:
            return orig_exec(*a, **k)
        t0 = time.perf_counter()
        r = orig_exec(*a, **k)
        rm_stats["exec_trace_ms"] += (time.perf_counter() - t0) * 1000.0
        rm_cnt["exec_trace_ms"] += 1
        return r

    def w_beg(*a, **k):
        if not active[0]:
            return orig_beg(*a, **k)
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        r = orig_beg(*a, **k)
        rm_stats["cap_beg_ms"] += (time.perf_counter() - t0) * 1000.0
        rm_cnt["cap_beg_ms"] += 1
        return r

    def w_end(*a, **k):
        if not active[0]:
            return orig_end(*a, **k)
        t0 = time.perf_counter()
        r = orig_end(*a, **k)
        ttnn.synchronize_device(dev)
        rm_stats["cap_end_ms"] += (time.perf_counter() - t0) * 1000.0
        rm_cnt["cap_end_ms"] += 1
        return r

    def w_rel(*a, **k):
        if not active[0]:
            return orig_rel(*a, **k)
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        r = orig_rel(*a, **k)
        ttnn.synchronize_device(dev)
        rm_stats["rel_ms"] += (time.perf_counter() - t0) * 1000.0
        rm_cnt["rel_ms"] += 1
        return r

    ttnn.copy_host_to_device_tensor = w_h2d
    ttnn.execute_trace = w_exec
    ttnn.begin_trace_capture = w_beg
    ttnn.end_trace_capture = w_end
    ttnn.release_trace = w_rel

    active[0] = True
    with clocksample.during(period=0.15) as clk:
        t_tot0 = time.perf_counter()
        _ = openfold3_device_fold_many(model, hosts, sampling_steps=200, distogram=False)
        ttnn.synchronize_device(dev)
        tot_ms = (time.perf_counter() - t_tot0) * 1000.0
    active[0] = False

    print(f"\n=== SYNCED B={B} TOTAL: {tot_ms:.1f} ms batch ({tot_ms/B:.1f} ms/fold, {tot_ms/B/1000:.4f} s/f) clk={clk.summary()} ===", flush=True)
    for k in sorted(acc, key=lambda x: -acc[x]):
        print(f"  {k:24s}: {acc[k]:8.1f} ms batch ({acc[k]/B:7.1f} ms/fold, {100*acc[k]/tot_ms:5.1f}%, n={cnt[k]})", flush=True)
    unacc = tot_ms - sum(acc.values())
    print(f"  UNACCOUNTED             : {unacc:8.1f} ms batch ({unacc/B:7.1f} ms/fold, {100*unacc/tot_ms:5.1f}%)", flush=True)

    print("\n=== PAIRFORMER 1 RECYCLE (48 blocks, x16 for B=4, x4 for 1 fold) ===", flush=True)
    pf_tot = sum(pf_sub.values())
    for k in sorted(pf_sub, key=lambda x: -pf_sub[x]):
        print(f"  {k:32s}: {pf_sub[k]:7.2f} ms/cyc ({pf_sub[k]*4:7.1f} ms/fold, {100*pf_sub[k]/max(pf_tot,1):5.1f}%, n={pf_cnt[k]})", flush=True)
    print(f"  PF_SUM                          : {pf_tot:7.2f} ms/cyc ({pf_tot*4:7.1f} ms/fold)", flush=True)

    print("\n=== ROLLOUT_MANY INTERNALS ===", flush=True)
    for k in sorted(rm_stats):
        v = rm_stats[k]
        print(f"  {k:24s}: {v:8.2f} ms batch ({v/B:7.2f} ms/fold, n={rm_cnt[k]})", flush=True)

    # Restore ttnn hooks and measure 1 untraced diffusion step breakdown (avg of steps 2..4)
    ttnn.copy_host_to_device_tensor = orig_h2d
    ttnn.execute_trace = orig_exec
    ttnn.begin_trace_capture = orig_beg
    ttnn.end_trace_capture = orig_end
    ttnn.release_trace = orig_rel

    # Also unwrap pairformer so trunk finishes quickly
    model.trunk.pairformer = orig_pf

    orig_trace = sd_mod.TRACE
    sd_mod.TRACE = False
    dsub = defaultdict(float)
    dcnt = defaultdict(int)
    dact = [False]

    class _DProxy:
        def __init__(self, target, name):
            object.__setattr__(self, "_target", target)
            object.__setattr__(self, "_name", name)
        def __getattr__(self, k):
            return getattr(object.__getattribute__(self, "_target"), k)
        def __call__(self, *a, **k):
            target = object.__getattribute__(self, "_target")
            name = object.__getattribute__(self, "_name")
            if not dact[0]:
                return target(*a, **k)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            out = target(*a, **k)
            ttnn.synchronize_device(dev)
            dsub[name] += (time.perf_counter() - t0) * 1000.0
            dcnt[name] += 1
            return out

    def dwrap(obj, attr, name):
        setattr(obj, attr, _DProxy(getattr(obj, attr), name))

    dwrap(model.sampler.dc, "single", "dc_single")
    dwrap(model.sampler.dm.npe, "ql_at_np", "npe_ql")
    dwrap(model.sampler.dm, "enc_at", "enc_at")
    dwrap(model.sampler.dm, "_si_glue", "si_glue")
    dwrap(model.sampler.dm, "dit", "token_dit_24blk")
    dwrap(model.sampler.dm, "dec", "dec_at")

    # Wrap total denoise_cross_fold too
    class _Stop(Exception):
        pass

    orig_dcf = model.sampler.dm.denoise_cross_fold
    _nc = [0]
    def dcf_3(*a, **k):
        _nc[0] += 1
        if _nc[0] == 2:
            dact[0] = True
        if _nc[0] > 4:
            dact[0] = False
            raise _Stop()
        t0 = time.perf_counter()
        if dact[0]:
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
        out = orig_dcf(*a, **k)
        if dact[0]:
            ttnn.synchronize_device(dev)
            dsub["dcf_total"] += (time.perf_counter() - t0) * 1000.0
            dcnt["dcf_total"] += 1
        return out

    model.sampler.dm.denoise_cross_fold = dcf_3
    try:
        openfold3_device_fold_many(model, hosts, sampling_steps=200, distogram=False)
    except _Stop:
        pass
    sd_mod.TRACE = orig_trace

    print(f"\n=== UNTRACED DIFFUSION 1-STEP SPLIT (avg of 3 steps, B={B}, x200/{B} = ms/fold) ===", flush=True)
    for k in sorted(dsub, key=lambda x: -dsub[x]):
        ms_s = dsub[k] / max(dcnt[k], 1)
        print(f"  {k:24s}: {ms_s:7.3f} ms/step ({ms_s*200/B:7.1f} ms/fold, n={dcnt[k]})", flush=True)
    sub_only = sum(dsub[k] / max(dcnt[k], 1) for k in dsub if k != "dcf_total")
    dcf_avg = dsub["dcf_total"] / max(dcnt["dcf_total"], 1)
    print(f"  other_in_dcf (a2t+misc) : {dcf_avg - sub_only:7.3f} ms/step ({(dcf_avg - sub_only)*200/B:7.1f} ms/fold)", flush=True)

    # Breakdown of 1 token_dit call (block 0 only x 24)
    dit_blk0 = model.sampler.dm.dit.blocks[0]
    bsub = defaultdict(float)
    bcnt = defaultdict(int)
    bact = [False]
    # Measure confidence head 4 blocks quickly too:
    out = {
        "B": B,
        "bare_s_per_fold": bare_med,
        "bare_all": bare_s,
        "bare_clk": clk_bare.summary(),
        "tot_ms_synced": tot_ms,
        "synced_clk": clk.summary(),
        "stages_ms": dict(acc),
        "stages_cnt": dict(cnt),
        "pf_1cyc_ms": dict(pf_sub),
        "pf_1cyc_cnt": dict(pf_cnt),
        "rm_ms": dict(rm_stats),
        "rm_cnt": dict(rm_cnt),
        "diff_3step_ms": dict(dsub),
        "diff_cnt": dict(dcnt),
    }
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[DONE] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
