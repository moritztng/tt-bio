"""Where a SERVED OpenFold3 fold's 12.5 s goes, with no unattributed remainder by construction.

`fold_timeline.py` prices the PAGE fold (one pre-featurised fixture). The rate cell runs the serving
path -- `stage_input` -> `_openfold3_inputs` -> `openfold3_device_fold` -> `_openfold3_emit` -- and
pass 32 could name only 6.9 s of its 12.5 s. This brackets every top-level call that path makes, at
the same two levels `fold_timeline` uses (host_s = until the call returns, synced_s = until the card
is drained after it), so the stage times add up to the fold wall and the residual line is printed
rather than inferred.

  python3 perf/bxf_of3/served_timeline.py --tree $WT --data ~/spd-data \
      --inputs 28VJ_512,9DBP_512,9HL2_512 [--fast] [--msa-census] --out x.json

`--msa-census` also brackets the MSA module's insides in the bracketed pass: each block's
outer product mean, pair-weighted averaging, MSA transition and pair stack (`msa.b<i>.<part>`),
plus the depth-chunk helpers (`msa.depth_chunks`, `msa.update_chunks`), and records whether `m`
reached the module on the chip or the host (`msa_m_kind`). Nested names overlap their parents;
read the block parts as a share of `trunk.msa_module`, never as a sum with it.
"""
import argparse, base64, json, os, sys, tempfile, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--max-msa", type=int, default=None,
                    help="DIAGNOSTIC ONLY: cap the MSA rows the trunk sees. Fewer rows is less of the "
                         "model's own work and can never be a lever; it is here to prove how much of the "
                         "served trunk is MSA depth, which the 35-row page fixture does not carry.")
    ap.add_argument("--no-cache-clear", action="store_true",
                    help="Hold the ttnn program cache across targets instead of letting "
                         "`program_cache_for` clear it when the shape signature changes. A "
                         "MEASUREMENT of what that clear costs: ttnn 0.68.0's cache hash collides "
                         "with no equality check (tt-metal #45821), so a fold under this flag may "
                         "be wrong, which is why every fold prints its pLDDT.")
    ap.add_argument("--msa-census", action="store_true",
                    help="Bracket each MSA module block's parts in the bracketed pass.")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tree = a.tree.resolve()
    sys.path.insert(0, str(tree)); sys.path.insert(0, str(tree / "perf"))
    import clocksample
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    import tt_bio.tenstorrent as T
    import tt_bio.openfold3_trunk as TR
    import tt_bio.openfold3_msa_embedder as ME
    import tt_bio.worker as W
    from tt_bio import esmfold2 as _E
    from tt_bio import openfold3_host_prep as HP
    from tt_bio.main import _resolve_sampling_steps
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts, stage_input
    assert Path(T.__file__).resolve().is_relative_to(tree), f"tt_bio came from {T.__file__}"

    names = a.inputs.split(",")
    noop = lambda *x, **k: None
    _E.set_progress(noop)
    T.get_device()
    work = Path(tempfile.mkdtemp(prefix="of3-stl-"))
    cfg = dict(model="openfold3", fast=a.fast, output_format="cif", recycling_steps=None,
               sampling_steps=_resolve_sampling_steps(None, "openfold3"), diffusion_samples=a.samples,
               seed=101, trace=False, msa_dir=str(a.data / "msa"), msa_cache_only=True,
               struct_dir=str(work / "out"), use_msa_server=True, msa_db_path=None, use_envdb=False,
               msa_endpoint=None, single_sequence=False, msa_server_url="https://api.colabfold.com",
               msa_pairing_strategy="greedy", msa_server_username=None, msa_server_password=None,
               api_key_value=None, max_msa_seqs=8192, write_pae=False, write_pde=False,
               write_embeddings=False, method=None)
    if a.max_msa is not None:
        cfg["max_msa_seqs"] = a.max_msa
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("of3-stl", cfg)
    state.pfn = noop
    dev = state.model.device

    if a.no_cache_clear:
        T.program_cache_for = lambda *x, **k: None
    rec = {}
    shapes = {}

    def bracket(name, fn, sync=True):
        def w(*args, **kw):
            if sync:
                ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            prof = None
            if name == os.environ.get("STL_PROFILE_FIRST") and name not in rec:
                import cProfile
                prof = cProfile.Profile(); prof.enable()
                ops_t, saved_ops = [], {}
                for op in ("reshape", "permute", "matmul", "linear", "multiply_", "concat", "transpose",
                           "layer_norm", "softmax", "add_", "typecast", "to_layout"):
                    f0 = getattr(ttnn, op, None)
                    if f0 is None:
                        continue
                    saved_ops[op] = f0

                    def tw(*aa, _f=f0, _op=op, **kk):
                        ttnn.synchronize_device(dev); t1 = time.perf_counter()
                        rr = _f(*aa, **kk); th1 = time.perf_counter() - t1
                        ttnn.synchronize_device(dev)
                        shp = [tuple(x.shape) for x in aa[:2] if hasattr(x, "shape")]
                        ops_t.append((_op, round(th1, 4), round(time.perf_counter() - t1, 4), shp))
                        return rr
                    setattr(ttnn, op, tw)
            try:
                r = fn(*args, **kw)
            finally:
                if prof is not None:
                    for op, f0 in saved_ops.items():
                        setattr(ttnn, op, f0)
            th = time.perf_counter() - t0
            if prof is not None:
                import io, pstats
                prof.disable(); buf = io.StringIO()
                pstats.Stats(prof, stream=buf).sort_stats("tottime").print_stats(25)
                print(f"[stl-prof] {name} first call {th:.3f} s\n{buf.getvalue()}", flush=True)
                for row_ in sorted(ops_t, key=lambda x: -x[2])[:12]:
                    print(f"[stl-op] {name} {row_}", flush=True)
            if sync:
                ttnn.synchronize_device(dev)
            ts = time.perf_counter() - t0
            row = rec.setdefault(name, {"n": 0, "host_s": 0.0, "synced_s": 0.0})
            row["n"] += 1; row["host_s"] += th; row["synced_s"] += ts
            if a.msa_census and name.startswith(("msa.", "trunk.msa")):
                row.setdefault("calls", []).append(round(ts, 4))   # per recycle, in call order
            return r
        return w

    class _Timed:
        """Times a trunk sub-object's calls and forwards everything else to it.

        `trunk.template` is an object the trunk also reaches into (`template.features`), so
        replacing it with a bare function loses those attributes and the fold dies. This keeps
        the object and only wraps the call."""

        def __init__(self, name, obj):
            object.__setattr__(self, "_obj", obj)
            object.__setattr__(self, "_call", bracket(name, obj))

        def __call__(self, *a, **kw):
            return self._call(*a, **kw)

        def __getattr__(self, k):
            return getattr(object.__getattribute__(self, "_obj"), k)

    # module-level calls the serving path makes, resolved from globals at call time
    patched = []
    for mod, attr in ((W, "openfold3_host_inputs"), (W, "openfold3_device_fold"),
                      (W, "_openfold3_fold_kwargs"), (HP, "run_input_atom_encoder"),
                      (HP, "ref_atom_embed"), (HP, "ref_atom_embed_device"),
                      (T, "program_cache_for")):
        if getattr(mod, attr, None) is None:
            continue
        if attr == "program_cache_for" and a.no_cache_clear:
            continue          # bracketing it would re-arm the clear inside the measured pass
        patched.append((mod, attr, getattr(mod, attr)))
    patched.append((TR, "msa_embed", TR.msa_embed))
    if a.msa_census:
        patched += [(ME, "msa_depth_chunks", ME.msa_depth_chunks),
                    (ME, "msa_update_chunks", ME.msa_update_chunks)]
    m = state.model
    trunk_obj = getattr(m, "trunk", None)
    trunk_parts = [x for x in ("template", "msa_module", "pf_trace", "glue")
                   if getattr(trunk_obj, x, None) is not None] if trunk_obj is not None else []
    saved_part = {x: getattr(trunk_obj, x) for x in trunk_parts}
    blk_parts = []          # (block, attr, original) for --msa-census
    if a.msa_census and "msa_module" in saved_part:
        for i, blk in enumerate(saved_part["msa_module"].blocks):
            for x in ("opm", "pwa", "msa_transition", "pair_stack"):
                if getattr(blk, x, None) is not None:
                    blk_parts.append((i, blk, x, getattr(blk, x)))
    m_kind = []

    class _Kind(_Timed):
        """`trunk.msa_module`, timed, noting whether `m` arrived as a host tensor or on the chip."""

        def __call__(self, *a, **kw):
            m_kind.append(type(a[0]).__name__ if a else "?")
            return self._call(*a, **kw)
    stages = [s for s in ("input_glue", "trunk", "_gen_rollout", "sampler", "_confidence")
              if getattr(m, s, None) is not None]
    saved_stage = {s: getattr(m, s) for s in stages}
    saved_fold = m.fold
    saved_emit = getattr(state, "_openfold3_emit", None)   # gone from main by a2df28bb2

    def arm():
        for mod, attr, orig in patched:
            setattr(mod, attr, bracket(attr, orig))
        for s in stages:
            setattr(m, s, bracket(s, saved_stage[s]))
        m.fold = bracket("model.fold", saved_fold)
        if saved_emit is not None:
            state._openfold3_emit = bracket("_openfold3_emit", saved_emit)
        for x in trunk_parts:
            cls = _Kind if x == "msa_module" else _Timed
            setattr(trunk_obj, x, cls(f"trunk.{x}", saved_part[x]))
        for i, blk, x, orig in blk_parts:
            setattr(blk, x, _Timed(f"msa.b{i}.{x}", orig))

    def disarm():
        for mod, attr, orig in patched:
            setattr(mod, attr, orig)
        for s in stages:
            setattr(m, s, saved_stage[s])
        m.fold = saved_fold
        if saved_emit is not None:
            state._openfold3_emit = saved_emit
        for x in trunk_parts:
            setattr(trunk_obj, x, saved_part[x])
        for i, blk, x, orig in blk_parts:
            setattr(blk, x, orig)

    out = {"tree": str(tree), "no_cache_clear": bool(a.no_cache_clear), "fast": a.fast, "samples": a.samples, "inputs": names,
           "host": os.uname().nodename, "card": os.environ.get("TT_VISIBLE_DEVICES"),
           "levers": os.environ.get("TT_BIO_LEVERS", ""), "bucket": os.environ.get("OF3_ATOM_BUCKET", ""), "max_msa_seqs": cfg["max_msa_seqs"],
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "passes": []}

    def run_pass(tag, armed):
        folds = []
        with clocksample.during(period=1.0) as clk:
            for n in names:
                rec.clear(); m_kind.clear()
                job = {"id": f"{tag}-{n}", "name": f"{n}.yaml",
                       "input_b64": base64.b64encode((a.data / "inputs" / f"{n}.yaml").read_bytes()).decode()}
                d = Path(tempfile.mkdtemp(prefix=f"of3-stl-{job['id']}-", dir=work)); (d / "out").mkdir()
                t_s = time.perf_counter()
                path = stage_input(job, d / job["name"])
                stage_s = time.perf_counter() - t_s
                if armed:
                    arm()
                orig_hi = W.openfold3_host_inputs

                def _spy(*args, _n=n, _f=orig_hi, **kw):
                    h = _f(*args, **kw)
                    try:
                        shapes[_n] = {"n_token": int(h.aux["n_token"]), "n_atom": int(h.aux["n_atom"]),
                                      "msa_rows": int(h.msa_feat.shape[0]),
                                      "n_chain": len(getattr(h, "chains", []) or [])}
                    except Exception as e:                       # a shape read must never kill a lane
                        shapes[_n] = {"error": repr(e)}
                    return h
                W.openfold3_host_inputs = _spy
                t0 = time.perf_counter()
                try:
                    res = state.fold_one(path, dict(cfg, struct_dir=str(d / "out"),
                                                    job_id=job["id"]))()
                finally:
                    W.openfold3_host_inputs = orig_hi
                wall = time.perf_counter() - t0
                if armed:
                    disarm()
                st = {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                      for k, v in rec.items()}
                try:                      # a probe that prints no confidence cannot see a broken fold
                    met = res[0] if isinstance(res, tuple) else {}
                    conf = {k: met[k] for k in ("complex_plddt", "ptm", "iptm") if k in met}
                except Exception:
                    conf = {}
                row = {"job": n, "wall_s": round(wall, 3), "stage_input_s": round(stage_s, 3),
                       "shape": shapes.get(n, {}), "conf": conf, "stages": st}
                if m_kind:
                    row["msa_m_kind"] = sorted(set(m_kind))
                if armed:
                    top = ("openfold3_host_inputs", "openfold3_device_fold", "_openfold3_emit")
                    named = sum(st[k]["synced_s"] for k in top if k in st)
                    row["top_named_s"] = round(named, 3)
                    row["residual_s"] = round(wall - named, 3)
                    if "openfold3_device_fold" in st:
                        inner = ("_openfold3_fold_kwargs", "model.fold", "program_cache_for")
                        row["device_fold_residual_s"] = round(
                            st["openfold3_device_fold"]["synced_s"]
                            - sum(st[k]["synced_s"] for k in inner if k in st), 3)
                    if "model.fold" in st:
                        row["fold_glue_s"] = round(
                            st["model.fold"]["synced_s"]
                            - sum(st[s]["synced_s"] for s in stages if s in st), 3)
                folds.append(row)
                print(f"[stl] {tag} {n} wall {wall:.3f} s plddt {conf.get('complex_plddt')}" +
                      (f" residual {row['residual_s']:.3f}" if armed else ""), flush=True)
        cs = clk.summary().get(0) or {}
        out["passes"].append({"tag": tag, "armed": armed, "folds": folds,
                              "loadavg": os.getloadavg()[0],
                              "aiclk": {k: cs.get(k) for k in ("median", "min", "max", "n")}})
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1) + "\n")

    run_pass("p0", False)        # compiles + a plain warm wall to compare the bracketed pass against
    run_pass("p1", False)
    run_pass("p2", True)
    print("SERVED TIMELINE DONE", flush=True)


if __name__ == "__main__":
    main()
