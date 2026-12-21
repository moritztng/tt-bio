#!/usr/bin/env python3
"""Synced per-op device census of OF3 B=4 token_dit_24blk + PairBlock on cfcb_512."""
import json
import os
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
    from tt_bio import dit_mcast, addcmul_at
    from tt_bio import openfold3_diffusion_transformer as of3dt
    from tt_bio import openfold3_fold as of3f
    from tt_bio import tenstorrent as T
    from tt_bio.worker import (
        _WorkerState, _ensure_local_artifacts, openfold3_host_inputs, openfold3_device_fold_many
    )

    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/ttuser/bxf/artifacts/bxf-of3-25x/w6/op_prof.json")
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    cfg = {
        "model": "openfold3", "fast": True, "recycling_steps": 3,
        "sampling_steps": 200, "diffusion_samples": 1, "write_pae": False, "seed": 101,
    }
    _ensure_local_artifacts(cfg)
    st = _WorkerState("tenstorrent")
    st.load_model(cfg)
    model = st.model
    dev = model.device
    host = openfold3_host_inputs(REPO / "perf/size512/fixtures/cfcb_512.yaml", cfg, model_name="openfold3")
    hosts = [host] * B

    # Warmup once
    _ = openfold3_device_fold_many(model, hosts, sampling_steps=200, distogram=False)
    ttnn.synchronize_device(dev)

    # 1. Measure top-level fold_many synced stage split (matching unacc_split)
    acc = defaultdict(float)
    cnt = defaultdict(int)
    gaps = defaultdict(float)
    active = [False]
    last_end = [0.0]
    last_tag = ["ENTRY"]

    class _P:
        def __init__(self, target, name):
            object.__setattr__(self, "_t", target)
            object.__setattr__(self, "_n", name)
        def __getattr__(self, k):
            return getattr(object.__getattribute__(self, "_t"), k)
        def __call__(self, *a, **k):
            t = object.__getattribute__(self, "_t")
            n = object.__getattribute__(self, "_n")
            if not active[0]:
                return t(*a, **k)
            ttnn.synchronize_device(dev)
            now = time.perf_counter()
            if last_end[0] > 0:
                gaps[f"{last_tag[0]}->{n}"] += (now - last_end[0]) * 1000.0
            t0 = time.perf_counter()
            out = t(*a, **k)
            ttnn.synchronize_device(dev)
            acc[n] += (time.perf_counter() - t0) * 1000.0
            cnt[n] += 1
            last_end[0] = time.perf_counter()
            last_tag[0] = n
            return out

    pf_sub = defaultdict(float)
    pf_cnt = defaultdict(int)
    def _wrap_sub(obj, attr, label):
        orig = getattr(obj, attr, None)
        if orig is None:
            return
        class _SubP:
            def __getattr__(self, k):
                return getattr(orig, k)
            def __call__(self, *a, **k):
                if not active[0]:
                    return orig(*a, **k)
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                r = orig(*a, **k)
                ttnn.synchronize_device(dev)
                pf_sub[label] += (time.perf_counter() - t0) * 1000.0
                pf_cnt[label] += 1
                return r
        setattr(obj, attr, _SubP())

    saved_in = (model.input_glue, model.trunk, model.sampler.dc.pair, model.sampler.dm._invariants,
                model.sampler.rollout_many, model._confidence, of3f.build_dm_device_aux)
    model.input_glue = _P(model.input_glue, "input_glue")
    model.trunk = _P(model.trunk, "trunk")
    model.sampler.dc.pair = _P(model.sampler.dc.pair, "dc_pair")
    model.sampler.dm._invariants = _P(model.sampler.dm._invariants, "dm_invariants")
    model.sampler.rollout_many = _P(model.sampler.rollout_many, "rollout_many")
    model._confidence = _P(model._confidence, "confidence")
    of3f.build_dm_device_aux = _P(of3f.build_dm_device_aux, "build_dm_device_aux")

    active[0] = True
    with clocksample.during(period=0.15) as clk:
        t0 = time.perf_counter()
        last_end[0] = t0
        last_tag[0] = "ENTRY"
        _ = openfold3_device_fold_many(model, hosts, sampling_steps=200, distogram=False)
        ttnn.synchronize_device(dev)
        gaps[f"{last_tag[0]}->EXIT"] += (time.perf_counter() - last_end[0]) * 1000.0
        tot_ms = (time.perf_counter() - t0) * 1000.0
    active[0] = False

    (model.input_glue, model.trunk, model.sampler.dc.pair, model.sampler.dm._invariants,
     model.sampler.rollout_many, model._confidence, of3f.build_dm_device_aux) = saved_in

    # 2. Sub-op synced timing of ONE trunk pass (target 0)
    for b in model.trunk.pairformer.blocks:
        _wrap_sub(b, "triangle_multiplication_start", "trimul_start")
        _wrap_sub(b, "triangle_multiplication_end", "trimul_end")
        _wrap_sub(b, "triangle_attention_start", "triatt_start")
        _wrap_sub(b, "triangle_attention_end", "triatt_end")
        _wrap_sub(b, "transition_z", "transition_z")
        _wrap_sub(b, "attention_pair_bias", "apb")
        _wrap_sub(b, "transition_s", "transition_s")
    if hasattr(model.trunk, "msa_module"):
        _wrap_sub(model.trunk, "msa_module", "msa_module")
    if hasattr(model.trunk, "template_embedder"):
        _wrap_sub(model.trunk, "template_embedder", "template_embedder")

    active[0] = True
    _ = openfold3_device_fold_many(model, [host], sampling_steps=2, distogram=False)
    active[0] = False

    # 3. Direct synced micro-timing of ONE _DiTBlock._call_fused on real [B, 512, 768] tensors
    dit_dt = model.sampler.dm.dit
    dit_blk = dit_dt.blocks[0]
    a = ttnn.zeros((B, 512, 768), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    s = ttnn.zeros((1, 512, 384), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    z = ttnn.zeros((1, 512, 512, 128), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    mb = ttnn.zeros((1, 1, 1, 512), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    tmc = ttnn.ones((1, 512, 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    s16 = dit_dt.shared_s(s, fuse=True)
    cache = {}
    _ = dit_blk(a, s, z, mb, tmc, cache=cache, s16=s16, tok_ones=True, fuse=True)
    ttnn.synchronize_device(dev)

    t_blk = []
    for _ in range(10):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        ao = dit_blk(a, s, z, mb, tmc, cache=cache, s16=s16, tok_ones=True, fuse=True)
        ttnn.synchronize_device(dev)
        t_blk.append((time.perf_counter() - t0) * 1000.0)
        ttnn.deallocate(ao)

    dit_sub = defaultdict(float)
    def _time_fn(name, fn):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        r = fn()
        ttnn.synchronize_device(dev)
        dit_sub[name] += (time.perf_counter() - t0) * 1000.0
        return r

    hoist = s16[1:]
    s_hat = s16[0]
    l1 = dit_blk.l1(a)
    out_mc = l1.get("memory_config")
    lin_ckc = dit_blk._lin_ckc()
    bias = cache[(id(dit_blk), "pair_bias32")]
    sdpa_ckc = T._DIT_QKVF_CKC if (dit_blk._act_dtype == ttnn.bfloat16 and T.lever("dit_qkvf_h2")) else None
    use_sgate = (not dit_blk._wormhole and dit_blk._act_dtype == ttnn.bfloat16 and T.lever("dit_sdpa_gate"))
    sig_cons = bool(hoist) and len(hoist) > 3 and bool(hoist[3])
    REPS = 10
    for _ in range(REPS):
        a_ln = _time_fn("adaln_0", lambda: dit_blk._fuse_adaln(a, s_hat, 0, hoist))
        qg = _time_fn("qkvg_104", lambda: dit_mcast.qkvg_104(a_ln, dit_blk.qkv_w, dit_blk.qkv_b, dit_blk.w_g, lin_ckc, memory_config=out_mc))
        if qg is not None:
            qkv, g = qg
            ttnn.deallocate(a_ln)
        else:
            qkv = dit_blk._lin(a_ln, dit_blk.qkv_w, bias=dit_blk.qkv_b, **l1)
            g = dit_blk._lin(a_ln, dit_blk.w_g, **l1)
            ttnn.deallocate(a_ln)
        qkv4 = ttnn.unsqueeze(qkv, 1)
        g4 = ttnn.unsqueeze(g, 1) if use_sgate else None
        o = _time_fn("sdpa32_fused", lambda: T._sdpa32_fused(qkv4, bias, of3dt.HEAD_DIM ** -0.5, of3dt.N_HEADS, out_dtype=dit_blk._act_dtype, memory_config=out_mc, ckc=sdpa_ckc, gate=g4))
        ttnn.deallocate(qkv)
        o_r = ttnn.reshape(o, (B, 512, of3dt.N_HEADS * of3dt.PADDED_HEAD_DIM))
        if use_sgate:
            if g4.buffer_address() != g.buffer_address():
                ttnn.deallocate(g4)
            ttnn.deallocate(g)
            o2 = o_r
        else:
            o2 = _time_fn("qgate_mul", lambda: ttnn.multiply(o_r, g, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID]))
            ttnn.deallocate(g)
            ttnn.deallocate(o_r)
        og_win = (hoist[2], 0, of3dt.C_A, None)
        a2 = _time_fn("o_proj_gres", lambda: dit_mcast.matmul_gate_add_8x12v3(o2, dit_blk.w_o, og_win, a, lin_ckc, memory_config=out_mc, sig_gate=sig_cons, sig_bf16=sig_cons))
        ttnn.deallocate(o2)
        if a2 is None:
            dit_sub["o_proj_gres_none"] += 1
            a2 = ttnn.clone(a)
        a_t = _time_fn("adaln_1", lambda: dit_blk._fuse_adaln(a2, s_hat, 1, hoist))
        w2 = dit_blk._w_ab_fc12()
        lg_win = (hoist[2], of3dt.C_A, of3dt.C_A, None)
        a3 = _time_fn("fc12g_b2a", lambda: dit_mcast.fc12g_b2a_8x12(a_t, w2, dit_blk.w_lout, lg_win, a2, lin_ckc, memory_config=out_mc, exact_partials=not T.lever("dit_fc12g_f32"), mul_fpu=T.lever("dit_fc12g_fpu"), sig_gate=sig_cons, sig_bf16=sig_cons, two_prod=True))
        ttnn.deallocate(a_t)
        ttnn.deallocate(a2)
        if a3 is not None:
            ttnn.deallocate(a3)

    from tt_bio import ln_split as _lns
    for _ in range(REPS):
        an = _time_fn("_an_ln", lambda: ttnn.layer_norm(a, epsilon=1e-5, compute_kernel_config=dit_blk.compute_kernel_config, **l1))
        out_ac = _time_fn("_an_ac", lambda: addcmul_at.addcmul_at(hoist[1], an, hoist[0], of3dt.C_A, x_off=0, z_off=0, sig_z=sig_cons, **l1))
        ttnn.deallocate(an)
        ttnn.deallocate(out_ac)
        out_ad = _time_fn("_an_lns", lambda: _lns.adaln(a, (hoist[0], 0, of3dt.C_A, None), (hoist[1], 0, of3dt.C_A, None), epsilon=1e-5, sig_w=sig_cons, memory_config=out_mc, fast=True))
        if out_ad is not None:
            ttnn.deallocate(out_ad)

    dit_sub_avg = {k: round(v / REPS, 4) for k, v in dit_sub.items()}
    blk_ms = sorted(t_blk)[len(t_blk) // 2]
    res = {
        "levers": os.environ.get("TT_BIO_LEVERS", ""),
        "B": B,
        "tot_ms_batch": round(tot_ms, 2),
        "tot_ms_per_fold": round(tot_ms / B, 2),
        "clk": clk.summary(),
        "stages_ms_per_fold": {k: round(v / B, 2) for k, v in sorted(acc.items(), key=lambda x: -x[1])},
        "gaps_ms_per_fold": {k: round(v / B, 2) for k, v in sorted(gaps.items(), key=lambda x: -x[1]) if v / B >= 0.5},
        "trunk_sub_ms_per_fold": {k: round(v, 2) for k, v in sorted(pf_sub.items(), key=lambda x: -x[1])},
        "trunk_sub_cnt": dict(pf_cnt),
        "dit_blk_med_ms": round(blk_ms, 4),
        "dit_blk_24x200_ms_per_fold": round(blk_ms * 24 * 200 / B, 2),
        "dit_l1": bool(l1),
        "dit_sub_ms_per_call": dit_sub_avg,
        "dit_sub_24x200_ms_per_fold": {k: round(v * 24 * 200 / B, 2) for k, v in dit_sub_avg.items() if not k.startswith("_")},
    }
    print(json.dumps(res, indent=2), flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"[DONE] {out_path}", flush=True)


if __name__ == "__main__":
    main()
