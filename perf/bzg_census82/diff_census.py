#!/usr/bin/env python3
"""BZG diffusion census at serving width: where the 200-step rollout of a B=8 cross-fold batch goes.

Same fold as perf/bzg_census_b8 (eight circular shifts of cfcb_512's chain, 512 tokens, single sequence, 3 recycles,
200 steps, 1 sample, `predict_many`, diffusion trace on). Arms, in one process after a cold and a warm batch:

  plain   --reps warm batches at --batch, wall per fold, AICLK sampled during them.
  steps   traced: AtomDiffusion.sample synced, every replayed step timed (upload + replay + readback), at --batch
          and at B=1, so the per-step device time and its widening ratio come from the served path.
  count   untraced, one step (--count-step), every ttnn call counted by region and op, at --batch and at B=1. The
          first call of each site records its tensor shapes: one wide matmul over the batch reads M = B x rows.
  ops     untraced at --batch, steps --op-steps only, every ttnn call synced: wall per call keyed by region, tt_bio
          site and op, with DRAM bytes (inputs + outputs whose buffer is DRAM) and matmul/SDPA FLOPs from shapes.
  ident   placement-lever identity: warm batches with --ident-lever off, on, off again in this process (each batch
          recaptures the diffusion trace), coords digest per fold, max abs deviation vs the first, and the first
          batch's coords saved beside --out (.npz) so two processes or two chips can be compared.
  burn    after ops: the --top sites by synced ms/step, each re-run back to back on its live args at its first
          call in step --burn-step for --burn-s seconds with a 20 Hz board sampler (perf/bzg_power/opburn.py):
          steady W, AICLK, ms/call, mJ/call and the throttle tax ms/step * (1 - AICLK/1350). The rollout that
          hosts the burns is discarded (in-place ops drift their own values).

    TT_VISIBLE_DEVICES=0 python3 perf/bzg_diff_census/diff_census.py --out out/dc_c0.json
"""
from __future__ import annotations

import argparse, collections, inspect, json, math, os, socket, statistics, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"
SKIP = {"synchronize_device", "deallocate", "to_torch", "from_torch", "get_device_tensors", "begin_trace_capture",
        "end_trace_capture", "execute_trace", "release_trace", "copy_host_to_device_tensor", "is_tensor_storage_on_device"}


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no sequence in {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--count-step", type=int, default=3)
    ap.add_argument("--op-steps", default="3,4,5,6")
    ap.add_argument("--arms", default="plain,steps,count,ops")
    ap.add_argument("--ident-lever", default="dit_tl1")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--burn-step", type=int, default=4)
    ap.add_argument("--burn-s", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = set(a.arms.split(","))
    op_steps = {int(x) for x in a.op_steps.split(",")}
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    import tt_bio.boltz2 as B2
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg
    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")
    work = Path(tempfile.mkdtemp(prefix="bzg-diff-census-"))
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
    state.bind_run("bzg-diff-census", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]
    ad = next(m for m in model.modules() if isinstance(m, B2.AtomDiffusion))

    def run(bs=None):
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            return model.predict_many(batches if bs is None else bs)

    dev = T.get_device()
    _sync = ttnn.synchronize_device

    def sync():
        _sync(dev)

    out = dict(machine=socket.gethostname(), visible=os.environ.get("TT_VISIBLE_DEVICES"), B=a.batch,
               git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                  capture_output=True, text=True).stdout.strip(),
               levers=os.environ.get("TT_BIO_LEVERS"), omp=os.environ.get("OMP_NUM_THREADS"),
               bh_levers_normal=sorted(getattr(B2, "BH_LEVERS_NORMAL", [])),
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
        print("plain", out["plain"]["s_per_fold"], out["plain"]["clock_line"], flush=True)
        flush()

    if "ident" in arms:
        import hashlib
        import numpy as np
        owners = [m for m in model.modules() if isinstance(getattr(m, "_levers", None), frozenset)] or [model]
        base = {id(m): m._levers for m in owners}

        def flip(on):
            for m in owners:
                m._levers = base[id(m)] | {a.ident_lever} if on else base[id(m)] - {a.ident_lever}

        def coords(ps):
            return [p["coords"].detach().float().cpu().numpy() for p in ps]

        seq_ = []
        for on in (False, False, True, True, False):
            flip(on); seq_.append((on, coords(run())))
        flip(False)
        ref = seq_[0][1]
        out["ident"] = dict(lever=a.ident_lever, owners=len(owners), base_has=[a.ident_lever in base[id(m)] for m in owners],
                            batches=[dict(on=on, sha=[hashlib.sha1(x.tobytes()).hexdigest()[:12] for x in cs],
                                          max_abs_A=round(max(float(np.abs(x - r).max()) for x, r in zip(cs, ref)), 5),
                                          rms_A=round(max(float(np.sqrt(((x - r) ** 2).sum(-1).mean())) for x, r in zip(cs, ref)), 5))
                                     for on, cs in seq_])
        np.savez(out_path.with_suffix(".npz"), *ref)
        print("ident", json.dumps(out["ident"]), flush=True)
        flush()

    # ---- steps: the served (traced) rollout, per step
    if "steps" in arms:
        res = {}
        _sample, _ft = B2.AtomDiffusion.sample, T.DiffusionModule.forward_traced
        rec = {"sample": [], "step": []}

        def sample(self, *args, **kw):
            sync(); t0 = time.perf_counter()
            try:
                return _sample(self, *args, **kw)
            finally:
                sync(); rec["sample"].append(time.perf_counter() - t0)

        def ft(self, *args, **kw):
            t0 = time.perf_counter()
            try:
                return _ft(self, *args, **kw)       # ends in a blocking readback
            finally:
                rec["step"].append(time.perf_counter() - t0)
        B2.AtomDiffusion.sample, T.DiffusionModule.forward_traced = sample, ft
        try:
            for width, bs in ((a.batch, None), (1, batches[:1])):
                run(bs)                         # recapture at this width
                rec["sample"].clear(); rec["step"].clear()
                with during(period=0.5) as clk:
                    t0 = time.perf_counter(); run(bs); wall = time.perf_counter() - t0
                st = rec["step"][1:]            # the first call of a rollout may recapture
                res[f"B{width}"] = dict(wall_s=round(wall, 3), sample_s=round(sum(rec["sample"]), 4),
                                        n_steps=len(rec["step"]),
                                        step_ms_median=round(1e3 * statistics.median(st), 3),
                                        step_ms_min=round(1e3 * min(st), 3),
                                        step_ms_sum=round(1e3 * sum(rec["step"]), 1),
                                        host_between_steps_s=round(sum(rec["sample"]) - sum(rec["step"]), 4),
                                        aiclk=clk.summary(), clock_line=clk.line(), loadavg=os.getloadavg()[0])
                print("steps", width, json.dumps(res[f"B{width}"]), flush=True)
        finally:
            B2.AtomDiffusion.sample, T.DiffusionModule.forward_traced = _sample, _ft
        run()                                   # back to the serving width's trace
        out["steps"] = res
        flush()

    # ---- untraced machinery: regions, a step counter, every public ttnn callable wrapped
    reg = {"region": "other", "step": 0, "on": False, "mode": None}
    regstack: list[str] = []

    def region(name, owner, meth):
        orig = getattr(owner, meth)

        def w(self, *args, **kw):
            regstack.append(name(self) if callable(name) else name)
            try:
                return orig(self, *args, **kw)
            finally:
                regstack.pop()
        setattr(owner, meth, w)
        return owner, meth, orig
    regions = [region(lambda s: "atom_dit_layer" if s.atom_level else "token_dit_layer",
                      T.DiffusionTransformerLayer, "__call__"),
               region("dit_cond_block", T.DiffusionTransformer, "__call__")]
    for nm in ("_conditioning", "_s_to_a"):
        if hasattr(T.Diffusion, nm):
            regions.append(region("sampler" + nm, T.Diffusion, nm))
    _step = T.Diffusion.__call__

    def step(self, *args, **kw):
        reg["step"] += 1
        regstack.append("step_other")
        try:
            return _step(self, *args, **kw)
        finally:
            regstack.pop()
    T.Diffusion.__call__ = step

    counts = collections.defaultdict(collections.Counter)
    shapes = {}
    ops = {}
    DT = {"BFLOAT16": 2, "FLOAT32": 4, "BFLOAT8_B": 1.0625, "BFLOAT4_B": 0.5625, "UINT32": 4, "INT32": 4,
          "UINT16": 2, "UINT8": 1}

    def tinfo(v):
        try:
            shp = tuple(int(x) for x in v.shape)
            dt = str(v.dtype).split(".")[-1]
            buf = str(v.memory_config().buffer_type).split(".")[-1]
            return shp, dt, buf
        except Exception:
            return None

    def tensors(x):
        if isinstance(x, ttnn.Tensor):
            yield x
        elif isinstance(x, (list, tuple)):
            for y in x:
                yield from tensors(y)

    def nbytes(info):
        shp, dt, buf = info
        return math.prod(shp) * DT.get(dt, 2) if buf == "DRAM" else 0

    def flops(name, ins):
        try:
            if name in ("matmul", "linear") and len(ins) >= 2:
                (sa, _, _), (sb, _, _) = ins[0], ins[1]
                return 2 * math.prod(sa[:-1]) * sa[-1] * sb[-1]
            if "scaled_dot_product_attention" in name and len(ins) >= 3:
                (sq, _, _), (sk, _, _) = ins[0], ins[1]
                return 4 * math.prod(sq[:-1]) * sk[-2] * sq[-1]
        except Exception:
            pass
        return 0

    def owrap(name, fn):
        def w(*args, **kw):
            if not reg["on"] or reg.get("inner"):
                return fn(*args, **kw)
            rg = regstack[-1] if regstack else "other"
            if reg["mode"] == "count":
                counts[rg][name] += 1
            f = inspect.currentframe().f_back
            while f is not None and "/tt_bio/" not in f.f_code.co_filename:
                f = f.f_back
            site = f"{Path(f.f_code.co_filename).stem}.{f.f_code.co_name}:{f.f_lineno}" if f else "?"
            key = f"{rg}|{site}|{name}"
            if reg["mode"] == "count":
                if key not in shapes:
                    ins = [i for i in (tinfo(t) for t in tensors(list(args) + list(kw.values()))) if i]
                    shapes[key] = ins
                return fn(*args, **kw)
            sync(); t0 = time.perf_counter()
            reg["inner"] = True
            try:
                r = fn(*args, **kw)
            finally:
                reg["inner"] = False
            sync(); dt = time.perf_counter() - t0
            row = ops.get(key)
            if row is None:
                ins = [i for i in (tinfo(t) for t in tensors(list(args) + list(kw.values()))) if i]
                outs = [i for i in (tinfo(t) for t in tensors(r)) if i]
                row = ops[key] = dict(region=rg, site=site, op=name, s=0.0, n=0,
                                      bytes=sum(nbytes(i) for i in ins + outs), flops=flops(name, ins),
                                      ins=[list(i) for i in ins], outs=[list(i) for i in outs])
            row["s"] += dt; row["n"] += 1
            return r
        return w

    saved = []

    def wrap_all():
        for mod, pre in ((ttnn, ""), (ttnn.experimental, "experimental."), (ttnn.transformer, "transformer.")):
            for name in dir(mod):
                fn = getattr(mod, name, None)
                if name.startswith("_") or not callable(fn) or isinstance(fn, type) or name in SKIP:
                    continue
                if not (type(fn).__name__ in ("FastOperation", "Operation") or
                        str(getattr(fn, "__module__", "")).startswith("ttnn")):
                    continue
                try:
                    setattr(mod, name, owrap(pre + name, fn))
                    saved.append((mod, name, fn))
                except Exception:
                    pass

    def unwrap_all():
        for mod, name, fn in saved:
            setattr(mod, name, fn)
        saved.clear()

    _step_on = T.Diffusion.__call__

    def gated(steps_on):
        def g(self, *args, **kw):
            n = reg["step"] + 1
            reg["on"] = n in steps_on
            try:
                return _step_on(self, *args, **kw)
            finally:
                reg["on"] = False
        return g

    def burn_arm(rank, burn_step, burn_s):
        from bzg_power.opburn import Sampler, summ
        from tt_bio.runtime import umd_index_to_dev_node
        S = Sampler(umd_index_to_dev_node()[int(os.environ["TT_VISIBLE_DEVICES"])]).start()
        want = {f"{r['region']}|{r['site']}|{r['op']}": r for r in rank}
        done, burns = set(), []

        def addrs(v, acc):
            if isinstance(v, ttnn.Tensor):
                try:
                    acc.add(v.buffer_address())
                except Exception:
                    pass
            elif isinstance(v, (list, tuple)):
                for x in v:
                    addrs(x, acc)
            elif isinstance(v, dict):
                for x in v.values():
                    addrs(x, acc)
            return acc

        def free_new(r, keep):
            if isinstance(r, ttnn.Tensor):
                try:
                    if r.is_allocated() and r.buffer_address() not in keep:
                        ttnn.deallocate(r)
                except Exception:
                    pass
            elif isinstance(r, (list, tuple)):
                for x in r:
                    free_new(x, keep)

        def burn(key, fn, args, kw):
            r0 = want[key]
            keep = addrs(list(args), set()) | addrs(kw, set())
            try:
                sync(); time.sleep(1.0)
                n, t0 = 0, time.perf_counter()
                while time.perf_counter() - t0 < burn_s:
                    for _ in range(16):
                        free_new(fn(*args, **kw), keep)
                    n += 16
                    sync()
                t1 = time.perf_counter()
                ms = 1e3 * (t1 - t0) / n
                sm = summ(S.window(t0 + 0.5, t1), S.pmax)
                cell = dict(key=key, calls=n, ms_per_call=round(ms, 4), ms_per_call_synced=r0["ms_per_call"],
                            ms_per_step_synced=r0["ms_per_step"], calls_per_step=r0["calls_per_step"], **sm)
                if sm.get("n"):
                    cell["mJ_per_call"] = round(sm["W_mean"] * ms, 2)
                    cell["throttle_ms_per_step"] = round(r0["ms_per_step"] * (1 - sm["aiclk_med"] / 1350), 3)
                print("burn", json.dumps(cell), flush=True)
            except Exception as e:
                cell = dict(key=key, error=f"{type(e).__name__}: {e}"[:300])
                print("burn-error", key, e, flush=True)
            burns.append(cell)
            out["burn"] = burns
            flush()

        reg.update(step=0, mode="burn")

        def bwrap(name, fn):

            def w(*args, **kw):
                if not reg["on"] or reg.get("inner"):
                    return fn(*args, **kw)
                rg = regstack[-1] if regstack else "other"
                f = inspect.currentframe().f_back
                while f is not None and "/tt_bio/" not in f.f_code.co_filename:
                    f = f.f_back
                site = f"{Path(f.f_code.co_filename).stem}.{f.f_code.co_name}:{f.f_lineno}" if f else "?"
                key = f"{rg}|{site}|{name}"
                if key in want and key not in done:
                    done.add(key)
                    reg["inner"] = True
                    try:
                        burn(key, fn, args, kw)
                    finally:
                        reg["inner"] = False
                return fn(*args, **kw)
            return w

        unwrap_all()
        for mod, pre in ((ttnn, ""), (ttnn.experimental, "experimental."), (ttnn.transformer, "transformer.")):
            for name in dir(mod):
                fn = getattr(mod, name, None)
                if name.startswith("_") or not callable(fn) or isinstance(fn, type) or name in SKIP:
                    continue
                if not (type(fn).__name__ in ("FastOperation", "Operation") or
                        str(getattr(fn, "__module__", "")).startswith("ttnn")):
                    continue
                try:
                    setattr(mod, name, bwrap(pre + name, fn))
                    saved.append((mod, name, fn))
                except Exception:
                    pass
        T.Diffusion.__call__ = gated({burn_step})
        try:
            run()
        except Exception as e:
            out["burn_fold_error"] = f"{type(e).__name__}: {e}"[:300]
        S.stop()
        out["burn_missed"] = [k for k in want if k not in done]
        flush()

    if "count" in arms or "ops" in arms:
        ad._diffusion_trace = False
        run()                                   # untraced warm at the serving width
        wrap_all()
        try:
            if "count" in arms:
                res = {}
                for width, bs in ((a.batch, None), (1, batches[:1])):
                    counts.clear(); shapes.clear()
                    reg.update(step=0, mode="count")
                    T.Diffusion.__call__ = gated({a.count_step})
                    run(bs)
                    tot = {r: sum(c.values()) for r, c in counts.items()}
                    res[f"B{width}"] = dict(calls_in_step=sum(tot.values()), by_region=tot,
                                            by_region_op={r: dict(c.most_common()) for r, c in counts.items()},
                                            shapes={k: v for k, v in shapes.items()
                                                    if k.split("|")[2] in ("linear", "matmul") or
                                                    "attention" in k.split("|")[2]})
                    print("count", width, sum(tot.values()), json.dumps(tot), flush=True)
                out["count"] = res
                flush()
            if "ops" in arms:
                x = ttnn.from_torch(torch.zeros(32, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=dev)
                fl = []
                for _ in range(200):
                    sync(); t0 = time.perf_counter(); y = ttnn.add(x, x); sync(); fl.append(time.perf_counter() - t0)
                    ttnn.deallocate(y)
                ttnn.deallocate(x)
                ops.clear()
                reg.update(step=0, mode="ops")
                T.Diffusion.__call__ = gated(op_steps)
                with during(period=0.5) as clk:
                    t0 = time.perf_counter(); run(); wall = time.perf_counter() - t0
                ns = len(op_steps)
                rows = sorted(ops.values(), key=lambda r: -r["s"])
                for r in rows:
                    r["ms_per_step"] = round(1e3 * r["s"] / ns, 4)
                    r["ms_per_call"] = round(1e3 * r["s"] / r["n"], 4)
                    r["calls_per_step"] = r["n"] / ns
                    r["s"] = round(r["s"], 5)
                out["ops"] = dict(op_floor_ms=round(1e3 * statistics.median(fl), 4), steps=sorted(op_steps),
                                  wall_s=round(wall, 3), synced_ms_per_step=round(1e3 * sum(r["s"] for r in rows) / ns, 2),
                                  by_region_ms_per_step={g: round(sum(r["ms_per_step"] for r in rows if r["region"] == g), 3)
                                                         for g in sorted({r["region"] for r in rows})},
                                  aiclk=clk.summary(), clock_line=clk.line(), loadavg=os.getloadavg()[0], rows=rows[:300])
                print("ops", out["ops"]["synced_ms_per_step"], json.dumps(out["ops"]["by_region_ms_per_step"]), flush=True)
                flush()
            if "burn" in arms and "ops" in arms:
                burn_arm(rows[: a.top], a.burn_step, a.burn_s)
        finally:
            unwrap_all()
            T.Diffusion.__call__ = _step
            for owner, meth, orig in regions:
                setattr(owner, meth, orig)
            ad._diffusion_trace = True

    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
