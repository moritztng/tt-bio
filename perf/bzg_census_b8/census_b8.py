#!/usr/bin/env python3
"""BZG census at serving width: where a B=8 cross-fold batch of cfcb_512 goes, per stage and per trunk kernel.

B=8 is `predict_many`: each fold runs its own trunk and confidence, the 200 diffusion steps run once for all 8.
Eight distinct 512-token proteins (circular shifts of cfcb_512's chain, same atom count), single sequence,
3 recycles, 200 steps, 1 sample, diffusion trace on. Arms, in one process after a cold and a warm batch:

  plain    --reps warm B=8 batches, wall per fold, AICLK sampled during them, loadavg beside it.
  phases   one B=8 batch with every named stage wrapped in a device sync (census.py's wrappers), split per fold.
  ops      one B=8 batch with every ttnn entry point outside a trace capture wrapped in a device sync:
           synced wall per call keyed by the tt_bio caller and the op, attributed to the enclosing stage.
           A synced wall is device time plus one dispatch; the floor (a tiny synced op) is recorded beside it.
  abl      in a warm trunk, the 3rd call of each wrapped kernel entry is replayed --abl-reps times per mask on
           cloned inputs, synced: the real kernel, then with its DRAM stages skipped, then its compute stages
           skipped (bench-only ABL defines, outputs wrong by design and discarded).

    TT_VISIBLE_DEVICES=0 python3 perf/bzg_census_b8/census_b8.py --out out/b8_c0.json
"""
from __future__ import annotations

import argparse, importlib, inspect, json, os, socket, statistics, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"
B2, TT = "tt_bio.boltz2", "tt_bio.tenstorrent"
STAGES = [f"{B2}:Boltz2.forward_many", f"{TT}:InputAtomEncoderDevice.__call__", f"{B2}:InputEmbedder.forward",
          f"{TT}:TrunkModule.forward", f"{TT}:TrunkRecycle.__call__", f"{TT}:MSAModule.forward",
          f"{TT}:PairformerModule.forward", f"{TT}:PairformerLayer.__call__",
          f"{TT}:TriangleMultiplication.__call__", f"{TT}:TriangleAttention.__call__",
          f"{TT}:Transition.__call__", f"{TT}:AttentionPairBias.__call__",
          f"{B2}:DistogramModule.forward", f"{B2}:DiffusionConditioning.forward",
          f"{B2}:AtomDiffusion.sample", f"{B2}:ConfidenceModule.forward"]
# kernel entry -> (module, attr, ABL global, DRAM-stage mask, compute-stage mask, what the masks skip)
ABL = {
    "T1 in-edge (trimul_in_t1)": ("tt_bio.trimul_tail", ("fused_in_ln", "fused_in_ln_pairs"), "T1_ABL", 16 | 32 | 64,
                                  1 | 2 | 4 | 8, "DRAM: z reads, gather, writes; compute: LN, g_out mm, [a|b] mm, gate"),
    "TriAtt LN+qkvg (triatt_ln)": ("tt_bio.triatt_ln", ("ln_qkvgb_heads",), "ABL", 8 | 4, 1 | 2,
                                   "DRAM: x reads, writes; compute: layer_norm, projection"),
    "TriAtt SDPA+tail (triatt_sdpa_tail)": ("tt_bio.triatt_sdpa_tail", ("sdpa_tail",), "TAIL_ABL", 4 | 8 | 64, 1 | 32,
                                            "DRAM: g reads, z writes, z^T packets (q/k/v reads have no skip bit); "
                                            "compute: Wo matmul + residual"),
}


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no sequence in {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--abl-reps", type=int, default=10)
    ap.add_argument("--arms", default="plain,phases,ops,abl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = set(a.arms.split(","))
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg
    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")
    work = Path(tempfile.mkdtemp(prefix="bzg-census-b8-"))
    seq = _sequence(FIXTURE)
    paths = []
    for i in range(a.batch):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                     f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n")
        paths.append(p)
    cfg = dict(model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
               diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
               use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
               msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-census-b8", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    def run():
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            return model.predict_many(batches)

    dev = T.get_device()
    _sync = ttnn.synchronize_device

    def sync():
        _sync(dev)

    out = dict(machine=socket.gethostname(), visible=os.environ.get("TT_VISIBLE_DEVICES"), B=a.batch,
               git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                  capture_output=True, text=True).stdout.strip(),
               levers=os.environ.get("TT_BIO_LEVERS"), omp=os.environ.get("OMP_NUM_THREADS"),
               tokens=int(batches[0]["token_pad_mask"].shape[-1]), atoms=int(batches[0]["atom_pad_mask"].shape[-1]),
               started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    flush = lambda: out_path.write_text(json.dumps(out, indent=1) + "\n")

    t0 = time.perf_counter(); run(); out["cold_s"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter(); preds = run(); out["warm_s"] = round(time.perf_counter() - t0, 3)
    out["plddt"] = [round(float(p["complex_plddt"]), 6) for p in preds]
    flush()

    if "plain" in arms:
        walls = []
        la0 = os.getloadavg()[0]
        with during(period=0.5) as clk:
            for _ in range(a.reps):
                t0 = time.perf_counter(); run(); walls.append(time.perf_counter() - t0)
        out["plain"] = dict(walls_s=[round(w, 3) for w in walls], s_per_fold=round(statistics.median(walls) / a.batch, 4),
                            aiclk=clk.summary(), clock_line=clk.line(), loadavg=[la0, os.getloadavg()[0]])
        print("plain", json.dumps(out["plain"]["s_per_fold"]), out["plain"]["clock_line"], flush=True)
        flush()

    # ---- shared wrapping machinery
    capturing = {"on": False}
    _cap = T.capture_trace

    def cap(*args, **kw):                # a sync inside begin/end_trace_capture is a TT_FATAL
        capturing["on"] = True
        try:
            return _cap(*args, **kw)
        finally:
            capturing["on"] = False
    T.capture_trace = cap
    stack: list[str] = []
    ph: dict = {}

    def wrap(key0, fn):
        def w(*args, **kw):
            if capturing["on"] or key0 in stack:
                return fn(*args, **kw)
            sync()
            t0, c0 = time.perf_counter(), time.thread_time()
            stack.append(key0)
            try:
                return fn(*args, **kw)
            finally:
                stack.pop()
                c1 = time.thread_time()
                sync()
                r = ph.setdefault(key0, {"s": 0.0, "cpu_s": 0.0, "n": 0})
                r["s"] += time.perf_counter() - t0; r["cpu_s"] += c1 - c0; r["n"] += 1
        w.__wrapped__ = fn
        return w

    sites = []
    for spec in STAGES:
        mod, path = spec.split(":")
        owner = importlib.import_module(mod)
        *cls, attr = path.split(".")
        try:
            for c in cls:
                owner = getattr(owner, c)
        except AttributeError:
            out.setdefault("missing", []).append(spec); continue
        if not hasattr(owner, attr):
            out.setdefault("missing", []).append(spec); continue
        sites.append((owner, attr, getattr(owner, attr), spec))

    def install():
        for owner, attr, fn, spec in sites:
            setattr(owner, attr, wrap(spec, fn))

    def uninstall():
        for owner, attr, fn, spec in sites:
            setattr(owner, attr, fn)

    if "phases" in arms:
        ph.clear(); install()
        t0 = time.perf_counter(); run(); wall = time.perf_counter() - t0
        uninstall()
        out["phases"] = dict(wall_s=round(wall, 3), stages={k: {"s": round(v["s"], 4), "cpu_s": round(v["cpu_s"], 4),
                                                                 "n": v["n"]} for k, v in ph.items()})
        print("phases", json.dumps({k.split(":")[-1]: round(v["s"], 3) for k, v in ph.items()}), flush=True)
        flush()

    if "ops" in arms:
        # dispatch floor: a tiny synced op, many times
        x = ttnn.from_torch(torch.zeros(32, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=dev)
        fl = []
        for _ in range(200):
            sync(); t0 = time.perf_counter(); y = ttnn.add(x, x); sync(); fl.append(time.perf_counter() - t0)
            ttnn.deallocate(y)
        ttnn.deallocate(x)
        out["op_floor_ms"] = round(1e3 * statistics.median(fl), 4)
        ops: dict = {}
        stage_of = lambda: next((s.split(":")[-1] for s in reversed(stack)
                                 if s.split(":")[-1] in ("AtomDiffusion.sample", "ConfidenceModule.forward",
                                                         "TrunkModule.forward", "InputEmbedder.forward",
                                                         "DiffusionConditioning.forward", "DistogramModule.forward",
                                                         "InputAtomEncoderDevice.__call__")), "other")
        opstack = []

        def owrap(name, fn):
            def w(*args, **kw):
                if capturing["on"] or opstack:
                    return fn(*args, **kw)
                f = inspect.currentframe().f_back
                while f is not None and "/tt_bio/" not in f.f_code.co_filename:
                    f = f.f_back
                site = (f"{Path(f.f_code.co_filename).stem}.{f.f_code.co_name}:{f.f_lineno}" if f else "?")
                sync()
                t0 = time.perf_counter()
                opstack.append(1)
                try:
                    return fn(*args, **kw)
                finally:
                    opstack.pop()
                    sync()
                    k = (stage_of(), f"{site} {name}")
                    r = ops.setdefault(k, [0.0, 0])
                    r[0] += time.perf_counter() - t0; r[1] += 1
            return w
        saved = []
        for mod in (ttnn, ttnn.experimental, ttnn.transformer):
            for name in dir(mod):
                fn = getattr(mod, name, None)
                if name.startswith("_") or not callable(fn) or isinstance(fn, type) or name in (
                        "synchronize_device", "deallocate", "to_torch", "from_torch", "get_device_tensors",
                        "begin_trace_capture", "end_trace_capture", "execute_trace", "release_trace"):
                    continue
                if not (type(fn).__name__ in ("FastOperation", "Operation") or
                        str(getattr(fn, "__module__", "")).startswith("ttnn")):
                    continue
                saved.append((mod, name, fn))
                try:
                    setattr(mod, name, owrap(name, fn))
                except Exception:
                    saved.pop()
        ph.clear(); install()
        t0 = time.perf_counter(); run(); wall = time.perf_counter() - t0
        uninstall()
        for mod, name, fn in saved:
            setattr(mod, name, fn)
        rows = sorted(({"stage": s, "op": o, "s": round(v[0], 5), "n": v[1]} for (s, o), v in ops.items()),
                      key=lambda r: -r["s"])
        out["ops"] = dict(wall_s=round(wall, 3), n_wrapped=len(saved), total_s=round(sum(r["s"] for r in rows), 3),
                          by_stage={s: round(sum(r["s"] for r in rows if r["stage"] == s), 4)
                                    for s in sorted({r["stage"] for r in rows})},
                          calls_by_stage={s: sum(r["n"] for r in rows if r["stage"] == s)
                                          for s in sorted({r["stage"] for r in rows})},
                          rows=rows[:400])
        print("ops", json.dumps(out["ops"]["by_stage"]), flush=True)
        flush()

    if "abl" in arms:
        res = {}
        done = set()

        def clone(v):
            if isinstance(v, ttnn.Tensor) and v.is_allocated() and v.storage_type() == ttnn.StorageType.DEVICE:
                return ttnn.clone(v, memory_config=v.memory_config())
            if isinstance(v, (list, tuple)):
                return type(v)(clone(x) for x in v)
            return v

        def free(v):
            if isinstance(v, ttnn.Tensor):
                try:
                    ttnn.deallocate(v)
                except Exception:
                    pass
            elif isinstance(v, (list, tuple)):
                for x in v:
                    free(x)

        def consume(r):
            # fused_in_ln_pairs returns (g_out, generator of (a, b)); drain it so every launch runs
            if isinstance(r, tuple) and len(r) == 2 and inspect.isgenerator(r[1]):
                for g in r[1]:
                    free(g)
                free(r[0])
            else:
                free(r)

        def awrap(label, modname, attr, var, dram, comp, fn, cnt):
            mod = importlib.import_module(modname)

            def w(*args, **kw):
                if not any(x.endswith("PairformerModule.forward") for x in stack):
                    return fn(*args, **kw)
                cnt[0] += 1
                if cnt[0] != 3 or label in done:
                    return fn(*args, **kw)
                done.add(label)
                cell = {"entry": f"{modname}.{attr}"}
                for tag, mask in (("real", 0), ("no_dram", dram), ("no_compute", comp), ("no_both", dram | comp),
                                  ("real_again", 0)):
                    old = getattr(mod, var)
                    setattr(mod, var, mask)
                    try:
                        ts = []
                        for i in range(a.abl_reps + 1):
                            ca, ck = clone(list(args)), {k: clone(v) for k, v in kw.items()}
                            sync(); t0 = time.perf_counter()
                            r = fn(*ca, **ck)
                            if isinstance(r, tuple) and len(r) == 2 and inspect.isgenerator(r[1]):
                                for g in r[1]:
                                    free(g)
                                sync(); dt = time.perf_counter() - t0
                                free(r[0])
                            else:
                                sync(); dt = time.perf_counter() - t0
                                free(r)
                            free(ca); free(list(ck.values()))
                            if i:                       # the first rep of a new mask compiles
                                ts.append(dt)
                        cell[tag] = dict(mask=mask, ms=round(1e3 * statistics.median(ts), 4),
                                         ms_min=round(1e3 * min(ts), 4), served=r is not None)
                    except Exception as e:
                        cell[tag] = dict(mask=mask, error=f"{type(e).__name__}: {e}"[:300])
                    finally:
                        setattr(mod, var, old)
                res[label] = cell
                print("abl", label, json.dumps(cell), flush=True)
                return fn(*args, **kw)
            return w
        patched = []
        for label, (modname, attrs, var, dram, comp, what) in ABL.items():
            mod = importlib.import_module(modname)
            for attr in attrs:
                cnt = [0]                       # per entry: a shared count lands the replay on whichever entry is 3rd
                if hasattr(mod, attr):
                    fn = getattr(mod, attr)
                    patched.append((mod, attr, fn))
                    setattr(mod, attr, awrap(label, modname, attr, var, dram, comp, fn, cnt))
            res[label] = {"what": what, "dram_mask": dram, "compute_mask": comp}
        ph.clear(); install()
        with during(period=0.5) as clk:
            run()
        uninstall()
        for mod, attr, fn in patched:
            setattr(mod, attr, fn)
        for label, cell in res.items():
            r, d, c = cell.get("real", {}).get("ms"), cell.get("no_dram", {}).get("ms"), cell.get("no_compute", {}).get("ms")
            if r and d and c:
                cell["dram_share"] = round(1 - d / r, 4)
                cell["compute_share"] = round(1 - c / r, 4)
            nb = cell.get("no_both", {}).get("ms")
            if r and nb:
                cell["floor_share"] = round(nb / r, 4)   # what is left with both stage sets skipped: handshakes, sync
            cell.update({"what": ABL[label][5]})
        out["abl"] = dict(cells=res, aiclk=clk.summary(), clock_line=clk.line(), loadavg=os.getloadavg()[0])
        flush()

    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
