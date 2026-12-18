"""Coarse synced census (diffusion trace INTACT) + separate sub-kernel census for ESMFold2 / ESMFold2-Fast."""
import argparse, json, os, statistics, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="esmfold2-fast", choices=("esmfold2", "esmfold2-fast"))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--levers", default="")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()

    tree = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(tree / "perf"))

    import tt_bio.tenstorrent as T
    import tt_baseline as B
    import clocksample
    from tt_bio.main import (_resolve_sampling_steps, _detect_p300_devices,
                             _find_ttnn_mesh_graph_descriptor)

    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    import ast as _ast
    from tt_bio import (esmfold2_runtime as _ER, esmfold2 as _E, trimul_tail as _TT,
                        pair_swiglu_ws as _WS, bmm_res as _BR, pair_inject as _PI)
    _SET_MODS = {"trimul_tail": _TT, "pair_swiglu_ws": _WS, "bmm_res": _BR,
                 "esmfold2": _E, "tenstorrent": T, "esmfold2_runtime": _ER, "pair_inject": _PI}
    for _kv in a.set:
        _k, _v = _kv.split("=", 1)
        _mn, _at = _k.split(".", 1) if "." in _k else ("trimul_tail", _k)
        _mod = _SET_MODS[_mn]
        assert hasattr(_mod, _at), f"{_mn} has no knob {_at}"
        setattr(_mod, _at, _ast.literal_eval(_v))
    if a.levers:
        cur = set(T.parse_levers(_ER.fold_levers(a.fast)))
        for tok in a.levers.replace("+", " +").replace("-", " -").split():
            (cur.add if tok[0] == "+" else cur.discard)(tok[1:])
        os.environ["TT_BIO_LEVERS"] = ",".join(sorted(cur))
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, a.model)
    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    msa_dir = tree / f".msa_census2_{a.model}_{a.size}"
    one_fold, meta, state = B.build_fold(a.model, msa_dir, tgt, a3m, fast=a.fast)[:3]

    mode_s = "fast" if a.fast else "normal"

    def run_bare(tag):
        with clocksample.during(period=0.5) as clk:
            fold_s, m = one_fold()
        cs = clk.summary().get(0) or {}
        rec = {
            "tag": tag,
            "fold_s": round(fold_s, 4),
            "plddt": m.get("plddt") or m.get("complex_plddt"),
            "ptm": m.get("ptm"),
            "aiclk": {k: cs.get(k) for k in ("median", "min", "max", "n")},
            "loadavg": open("/proc/loadavg").read().split()[:3],
        }
        print(f"[{a.model}-{mode_s}] {tag}: {fold_s:.4f}s aiclk={rec['aiclk']} load={rec['loadavg'][0]}", flush=True)
        return rec

    cold = run_bare("cold")
    warm = [run_bare(f"warm{i}") for i in range(a.warm)]
    med_s = statistics.median(r["fold_s"] for r in warm)
    med_clk = statistics.median(r["aiclk"]["median"] for r in warm if r["aiclk"].get("median"))
    print(f"=== BARE MEDIAN ({a.model} {mode_s}): {med_s:.4f}s @ AICLK {med_clk} MHz ===", flush=True)

    # Pass 1: COARSE synced breakdown (trace stays 100% intact - NO sync inside _denoise_step!)
    import ttnn
    import tt_bio.main as M
    import tt_bio.esmfold2_runtime as ER
    import tt_bio.esmfold2 as E
    import tt_bio.trimul_tail as TT_TAIL
    import tt_bio.bmm_res as BMM_RES

    dev = T.get_device()
    model = state.model

    stats = {}
    def rec_t(key, dt):
        cur = stats.get(key)
        if cur is None:
            stats[key] = [dt, 1]
        else:
            cur[0] += dt
            cur[1] += 1

    saved = []
    def wrap_fn(owner, attr, key, sync=True):
        orig = getattr(owner, attr)
        saved.append((owner, attr, orig))
        def wrapped(*args, **kw):
            if sync:
                ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            try:
                return orig(*args, **kw)
            finally:
                if sync:
                    ttnn.synchronize_device(dev)
                rec_t(key, time.perf_counter() - t0)
        setattr(owner, attr, wrapped)

    wrap_fn(M, "_read_bio_chains", "host.read_bio_chains", sync=False)
    wrap_fn(ER, "resolve_msa", "host.resolve_msa", sync=False)
    wrap_fn(ER, "fold_complex", "total.fold_complex", sync=True)
    wrap_fn(M, "_write_structure", "host.write_structure", sync=False)
    wrap_fn(ER._ESMCAdapter, "__call__", "stage.esmc_6b", sync=True)
    wrap_fn(model.inputs_embedder, "forward", "stage.inputs_embedder", sync=True)
    wrap_fn(model, "_pair_init", "stage.pair_init", sync=True)
    wrap_fn(model.language_model, "forward", "stage.lm_shim", sync=True)
    if getattr(model, "msa_encoder", None) is not None:
        wrap_fn(model.msa_encoder, "forward", "stage.msa_encoder", sync=True)
    wrap_fn(model, "_run_one_loop", "stage.run_one_loop", sync=True)
    wrap_fn(ER, "_lm_dropout", "loop.lm_dropout", sync=True)
    if getattr(model, "parcae_readout", None) is not None:
        wrap_fn(model.parcae_readout, "forward", "stage.parcae_readout", sync=True)
    if getattr(model, "distogram_head", None) is not None:
        wrap_fn(model.distogram_head, "forward", "stage.distogram_head", sync=True)

    ft_mod = model.folding_trunk.m.module
    lm_mod = model.lm_encoder.m.module if getattr(model, "lm_encoder", None) is not None else None
    coda_mod = model.parcae_coda.m.module if getattr(model, "parcae_coda", None) is not None else None
    orig_ft = E.FoldingTrunkModel.__call__
    saved.append((E.FoldingTrunkModel, "__call__", orig_ft))
    def coarse_ft(self, z, mask=None):
        tag = ("stage.folding_trunk" if self is ft_mod else
               "stage.lm_encoder" if self is lm_mod else
               "stage.parcae_coda" if self is coda_mod else
               f"stage.conf_trunk_{len(self.blocks)}")
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        out = orig_ft(self, z, mask)
        ttnn.synchronize_device(dev)
        rec_t(tag, time.perf_counter() - t0)
        return out
    E.FoldingTrunkModel.__call__ = coarse_ft

    sh = model.structure_head.m
    dmm = sh.module
    wrap_fn(sh, "prepare", "stage.struct_prepare", sync=True)
    wrap_fn(dmm.conditioning, "cond_pair", "prep.cond_pair", sync=True)
    wrap_fn(E, "swa_band", "prep.swa_band", sync=True)
    wrap_fn(sh, "draw", "stage.struct_draw_traced", sync=True)
    # Note: wrap sh._step WITHOUT sync (trace executes inside _step, and _step ends with _to_torch which syncs!)
    wrap_fn(sh, "_step", "diff.step_traced_incl_io", sync=False)
    wrap_fn(model.confidence_head, "forward", "stage.confidence_head", sync=True)
    wrap_fn(ER, "_conf_pair_dev", "conf.pair_dev", sync=True)

    E.DIFFUSION_TRACE_STATS[:] = [0, 0]
    with clocksample.during(period=0.5) as clk:
        coarse_s, _ = one_fold()
    cs_coarse = clk.summary().get(0) or {}
    coarse_stats = {k: {"s": round(v[0], 4), "n": v[1], "ms": round(1000 * v[0] / v[1], 3)}
                    for k, v in sorted(stats.items())}
    trace_stats = list(E.DIFFUSION_TRACE_STATS)
    print(f"\n=== COARSE TRACED BREAKDOWN ({a.model} {mode_s}, wall={coarse_s:.4f}s, bare={med_s:.4f}s, aiclk={cs_coarse.get('median')}, trace_stats={trace_stats}) ===", flush=True)
    for k, v in sorted(coarse_stats.items(), key=lambda kv: -kv[1]["s"]):
        print(f"  {k:28s}  {v['s']:7.4f} s  ({100*v['s']/coarse_s:5.1f}%)  n={v['n']:4d}  {v['ms']:7.3f} ms/call", flush=True)

    # Pass 2: Sub-kernel split (trace off so diff sub-blocks report synced time)
    os.environ["TT_BIO_ESMFOLD2_TRACE"] = "0"
    sh._trace = None if hasattr(sh, "_trace") else None
    # Pass 2: Trimul sub-kernel split (T1 vs bmm_res vs T2cm vs transition) on ONE fold
    stats.clear()
    wrap_fn(TT_TAIL, "fused_in_ln", "trimul.T1_fused_in_ln", sync=True)
    wrap_fn(BMM_RES, "matmul", "trimul.bmm_res", sync=True)
    wrap_fn(TT_TAIL, "fused_tail_ln_cm", "trimul.T2cm_tail", sync=True)
    wrap_fn(TT_TAIL, "fused_tail_ln", "trimul.T2_tail", sync=True)
    wrap_fn(ER, "_pair_inject_dev", "trunk.pair_inject", sync=True) if hasattr(ER, "_pair_inject_dev") else None
    wrap_fn(E.AtomEncoder, "__call__", "diff.atom_encoder", sync=True)
    wrap_fn(E.AtomDecoder, "__call__", "diff.atom_decoder", sync=True)
    wrap_fn(E.DiffusionTransformerModel, "__call__", "diff.token_dit", sync=True)
    wrap_fn(E.DiffusionConditioningModel, "cond_single", "diff.cond_single", sync=True)
    # Also wrap SwiGLUFFN.residual
    wrap_fn(E.TransitionLayer, "__call__", "trunk.transition_layer", sync=True)
    with clocksample.during(period=0.5) as clk:
        sub_s, _ = one_fold()
    cs_sub = clk.summary().get(0) or {}
    sub_stats = {k: {"s": round(v[0], 4), "n": v[1], "ms": round(1000 * v[0] / v[1], 3)}
                 for k, v in sorted(stats.items()) if k.startswith(("trimul.", "trunk.", "diff.", "stage.folding_trunk", "stage.lm_encoder", "stage.struct_draw"))}
    print(f"\n=== TRIMUL & TRUNK SUB-KERNEL SPLIT ({a.model} {mode_s}, wall={sub_s:.4f}s, aiclk={cs_sub.get('median')}) ===", flush=True)
    for k, v in sorted(sub_stats.items(), key=lambda kv: -kv[1]["s"]):
        print(f"  {k:28s}  {v['s']:7.4f} s  n={v['n']:4d}  {v['ms']:7.3f} ms/call", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "model": a.model, "fast": a.fast, "size": a.size, "target": a.target,
        "host": os.uname().nodename, "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "grid": [int(T.COMPUTE_GRID_MAIN[0]), int(T.COMPUTE_GRID_MAIN[1])],
        "levers": ER.fold_levers(a.fast),
        "cold": cold, "warm": warm,
        "bare_median_s": round(med_s, 4), "bare_median_aiclk": med_clk,
        "coarse_wall_s": round(coarse_s, 4), "coarse_aiclk": cs_coarse,
        "trace_stats": trace_stats,
        "coarse_stats": coarse_stats,
        "sub_wall_s": round(sub_s, 4), "sub_aiclk": cs_sub,
        "sub_stats": sub_stats,
    }
    a.out.write_text(json.dumps(out, indent=1))
    print(f"Wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
