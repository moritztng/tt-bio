"""Synced per-block census for ESMFold2 / ESMFold2-Fast on one Blackhole chip.

Runs 1 cold + --warm bare folds (AICLK sampled during EVERY fold, no hooks),
then --synced folds with ttnn.synchronize_device around every stage and sub-block.
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="esmfold2-fast", choices=("esmfold2", "esmfold2-fast"))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--warm", type=int, default=4)
    ap.add_argument("--synced", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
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

    B.SAMPLING_STEPS = _resolve_sampling_steps(None, a.model)

    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    msa_dir = tree / f".msa_census_{a.model}_{a.size}"
    one_fold, meta, state = B.build_fold(a.model, msa_dir, tgt, a3m, fast=a.fast)[:3]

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
        mode_s = "fast" if a.fast else "normal"
        print(f"[{a.model}-{mode_s}] {tag}: {fold_s:.4f}s "
              f"aiclk={rec['aiclk']} load={rec['loadavg'][0]}", flush=True)
        return rec

    cold = run_bare("cold")
    warm = [run_bare(f"warm{i}") for i in range(a.warm)]
    med_s = statistics.median(r["fold_s"] for r in warm)
    med_clk = statistics.median(r["aiclk"]["median"] for r in warm if r["aiclk"].get("median"))
    print(f"=== BARE MEDIAN: {med_s:.4f}s @ AICLK {med_clk} MHz ===", flush=True)

    # Now install synced hooks for breakdown
    import ttnn
    import tt_bio.main as M
    import tt_bio.esmfold2_runtime as ER
    import tt_bio.esmfold2 as E

    dev = T.get_device()
    model = state.model

    stats = {}  # key -> [total_s, count]
    def record(key, dt):
        cur = stats.get(key)
        if cur is None:
            stats[key] = [dt, 1]
        else:
            cur[0] += dt
            cur[1] += 1

    def wrap_fn(owner, attr, key, sync=True):
        orig = getattr(owner, attr)
        def wrapped(*args, **kw):
            if sync:
                ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            try:
                return orig(*args, **kw)
            finally:
                if sync:
                    ttnn.synchronize_device(dev)
                record(key, time.perf_counter() - t0)
        setattr(owner, attr, wrapped)

    # Top-level worker phases
    wrap_fn(M, "_read_bio_chains", "host.read_bio_chains", sync=False)
    wrap_fn(ER, "resolve_msa", "host.resolve_msa", sync=False)
    wrap_fn(ER, "fold_complex", "total.fold_complex", sync=True)
    wrap_fn(M, "_write_structure", "host.write_structure", sync=False)

    # Model stages
    wrap_fn(ER._ESMCAdapter, "__call__", "stage.esmc_6b", sync=True)
    wrap_fn(E.AttentionPairBias, "__call__", "diff.dit_apb", sync=True)
    wrap_fn(E.ConditionedTransitionBlock, "__call__", "diff.dit_trans", sync=True)
    wrap_fn(model, "forward", "total.model_forward", sync=True)
    wrap_fn(model.inputs_embedder, "forward", "stage.inputs_embedder", sync=True)
    wrap_fn(model, "_pair_init", "stage.pair_init", sync=True)
    wrap_fn(model.language_model, "forward", "stage.lm_shim", sync=True)
    if getattr(model, "msa_encoder", None) is not None:
        wrap_fn(model.msa_encoder, "forward", "stage.msa_encoder", sync=True)
    wrap_fn(model, "_run_one_loop", "stage.run_one_loop", sync=True)

    if getattr(model, "parcae_readout", None) is not None:
        wrap_fn(model.parcae_readout, "forward", "stage.parcae_readout", sync=True)
    if getattr(model, "distogram_head", None) is not None:
        wrap_fn(model.distogram_head, "forward", "stage.distogram_head", sync=True)

    # Sub-blocks inside folding_trunk PairUpdateBlock (monkey-patch instances on folding_trunk only)
    for blk in model.folding_trunk.m.module.blocks:
        # wrap callables via method override on block? Better: wrap tri_out/tri_in/transition on class?
        # Module uses __call__, so wrap PairUpdateBlock on folding_trunk via instance wrapper
        pass
    ft_blocks = model.folding_trunk.m.module.blocks
    def make_ft_call(blocks):
        def _ft_call(z, mask=None):
            for b in blocks:
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                z = b.tri_out(z, mask, add_to_input=True)
                ttnn.synchronize_device(dev)
                t1 = time.perf_counter()
                record("trunk.tri_out", t1 - t0)

                z = b.tri_in(z, mask, add_to_input=True)
                ttnn.synchronize_device(dev)
                t2 = time.perf_counter()
                record("trunk.tri_in", t2 - t1)

                out = b.transition.residual(z)
                if out is not z:
                    ttnn.deallocate(z)
                z = out
                ttnn.synchronize_device(dev)
                t3 = time.perf_counter()
                record("trunk.transition", t3 - t2)
            return z
        return _ft_call
    # Patch FoldingTrunkModel.__call__ for this instance by overriding on model.folding_trunk.m.module?
    # Note Python looks up __call__ on type, not instance! So wrap via _trunk_on_device check instead.
    orig_ft_cls_call = E.FoldingTrunkModel.__call__
    ft_mod = model.folding_trunk.m.module
    lm_mod = model.lm_encoder.m.module if getattr(model, "lm_encoder", None) is not None else None
    coda_mod = model.parcae_coda.m.module if getattr(model, "parcae_coda", None) is not None else None
    conf_ft_mod = getattr(getattr(getattr(model, "confidence_head", None), "trunk", None), "m", None)
    conf_ft_mod = getattr(conf_ft_mod, "module", None)

    ft_runner = make_ft_call(ft_blocks)
    def patched_trunk_call(self, z, mask=None):
        if self is ft_mod:
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            out = ft_runner(z, mask)
            ttnn.synchronize_device(dev)
            record("stage.folding_trunk", time.perf_counter() - t0)
            return out
        tag = ("stage.lm_encoder" if self is lm_mod else
               "stage.parcae_coda" if self is coda_mod else
               "stage.conf_trunk" if self is conf_ft_mod else
               f"stage.other_trunk_{len(self.blocks)}")
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        out = orig_ft_cls_call(self, z, mask)
        ttnn.synchronize_device(dev)
        record(tag, time.perf_counter() - t0)
        return out
    E.FoldingTrunkModel.__call__ = patched_trunk_call

    # Structure head & diffusion breakdown
    sh = model.structure_head.m
    dmm = sh.module
    wrap_fn(sh, "prepare", "stage.struct_prepare", sync=True)
    wrap_fn(sh, "draw", "stage.struct_draw", sync=True)
    wrap_fn(sh, "_step", "diff.step_total", sync=True)
    wrap_fn(dmm.conditioning, "cond_pair", "diff.cond_pair", sync=True)
    wrap_fn(dmm.conditioning, "cond_single", "diff.cond_single", sync=True)

    orig_denoise_step = E.DiffusionModuleModel._denoise_step
    def patched_denoise_step(self, s, z, atom_feats, r_input, cos, sin, band, scatter_m, gather_g, valid, key_mask=None):
        ck = self.compute_kernel_config
        lin = self._lin
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        a_tok, q_skip, c_skip = self.atom_encoder(atom_feats, cos, sin, band, scatter_m, r_input=r_input, valid=valid)
        ttnn.synchronize_device(dev)
        t1 = time.perf_counter()
        record("diff.atom_encoder", t1 - t0)

        s_step = ttnn.layer_norm(s, weight=self.s_step_norm_w, bias=self.s_step_norm_b, epsilon=1e-5, compute_kernel_config=ck)
        a_tok = ttnn.add(a_tok, lin(s_step, self.s_to_token_w))
        ttnn.synchronize_device(dev)
        t2 = time.perf_counter()
        record("diff.s_to_token", t2 - t1)

        a_tok = self.token_transformer(a_tok, s, z, key_mask)
        ttnn.synchronize_device(dev)
        t3 = time.perf_counter()
        record("diff.token_dit", t3 - t2)

        a_tok = ttnn.layer_norm(a_tok, weight=self.token_norm_w, bias=self.token_norm_b, epsilon=1e-5, compute_kernel_config=ck)
        out = self.atom_decoder(a_tok, q_skip, c_skip, cos, sin, band, gather_g, valid=valid)
        ttnn.synchronize_device(dev)
        t4 = time.perf_counter()
        record("diff.atom_decoder", t4 - t3)
        return out
    E.DiffusionModuleModel._denoise_step = patched_denoise_step

    # Confidence head
    wrap_fn(model.confidence_head, "forward", "stage.confidence_head", sync=True)
    wrap_fn(ER, "_conf_pair_dev", "conf.pair_dev", sync=True)

    synced_runs = []
    for i in range(a.synced):
        stats.clear()
        with clocksample.during(period=0.5) as clk:
            fold_s, m = one_fold()
        cs = clk.summary().get(0) or {}
        synced_runs.append({
            "fold_s": round(fold_s, 4),
            "aiclk": {k: cs.get(k) for k in ("median", "min", "max", "n")},
            "stats": {k: {"s": round(v[0], 4), "n": v[1], "ms_per_call": round(1000 * v[0] / v[1], 3)}
                      for k, v in sorted(stats.items())},
        })
        print(f"--- SYNCED RUN {i}: wall={fold_s:.4f}s aiclk={cs.get('median')} MHz ---", flush=True)

    # Print table from last synced run
    st = synced_runs[-1]["stats"]
    tot = synced_runs[-1]["fold_s"]
    mode_s = "fast" if a.fast else "normal"
    print(f"\n=== SYNCED BREAKDOWN ({a.model} {mode_s}, wall={tot:.4f}s, bare_med={med_s:.4f}s @ {med_clk} MHz) ===")
    for k, v in sorted(st.items(), key=lambda kv: -kv[1]["s"]):
        print(f"  {k:28s}  {v['s']:7.4f} s  ({100*v['s']/tot:5.1f}%)  n={v['n']:4d}  {v['ms_per_call']:7.3f} ms/call")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "model": a.model, "fast": a.fast, "size": a.size, "target": a.target,
        "host": os.uname().nodename, "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "grid": [int(T.COMPUTE_GRID_MAIN[0]), int(T.COMPUTE_GRID_MAIN[1])],
        "levers": ER.fold_levers(a.fast),
        "cold": cold, "warm": warm,
        "bare_median_s": round(med_s, 4), "bare_median_aiclk": med_clk,
        "synced_runs": synced_runs,
    }
    a.out.write_text(json.dumps(out, indent=1))
    print(f"Wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
