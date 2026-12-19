#!/usr/bin/env python3
"""Place the SERVED MSA module on the Blackhole roofline, op by op.

Ruling 1218r.4 and the 12-19T00:5x stage lane leave one term unexplained in a served OpenFold3
fold: with the program cache HELD, `trunk.msa_module` costs about 0.21 ms per MSA row over a
~0.5 s floor, which is 1.25 s at 3388 rows and 2.69 s at 10269 -- the largest device term of a
12.7 s fold. "It costs what its rows cost" is only an answer if the rows are running near a
ceiling, and nobody has measured that. This charges every ttnn op the module calls, with its
operand shapes, and prints achieved TFLOP/s and GB/s beside the p150a nominal peaks
(512 GB/s GDDR6, ~387 bf16 TFLOP/s = half of 774 FP8).

Served path, real alignments, not the 35-row page fixture. The cache is HELD by default
(`program_cache_for` disarmed) so a reading is compute, not recompile; pLDDT is printed per fold
because ttnn 0.68.0's cache hash collides (tt-metal #45821), so a held fold must prove itself.

  python3 perf/bxf_of3/msa_roofline.py --tree $WT --data ~/spd-data \
      --inputs 28VJ_512,9PCQ_512 [--fast] --out x.json
"""
import argparse, base64, json, os, sys, tempfile, time
from collections import defaultdict
from pathlib import Path

PEAK_TFLOPS_BF16 = 387.0          # p150a: 774 FP8 TFLOPS nominal, bf16 is half
PEAK_GB_S = 512.0                 # p150a GDDR6
TTNN_OPS = ("matmul", "linear", "layer_norm", "add", "add_", "mul", "mul_", "sigmoid", "permute",
            "transpose", "reshape", "to_memory_config", "sharded_to_interleaved",
            "interleaved_to_sharded", "concat", "slice", "pad", "repeat", "typecast", "clone",
            "copy", "softmax", "sum", "mean", "experimental")
# DO NOT add the trace calls to TTNN_OPS. Charging an op means syncing the device around it, and
# `sub_wrap` syncs in its `finally`, so wrapping `begin_trace_capture` synchronises while a capture
# region is OPEN. On .33 at 06:43Z that hung four chips at once:
#   TT_THROW: TIMEOUT: device timeout, potential hang detected, the device is unrecoverable
#   TT_FATAL: Terminate cannot be used with tracing
# and left the box unable to enumerate ("Read 0xffffffff over PCIe ID 8"). The sampler's replay
# therefore CANNOT be charged by this instrument at all; its cost is read as the family total
# minus the charged ops, which is what pass 52 does. An op-level split of a captured step needs
# the tt-metal device profiler, not a python wrapper.
TT_BIO_MODULES = ("tt_bio.pair_mm", "tt_bio.col_mix", "tt_bio.outer_residual", "tt_bio.pair_ln",
                  "tt_bio.back_ln", "tt_bio.pair_swiglu_ws", "tt_bio.bmm_res")
ELEM = {"BFLOAT16": 2.0, "FLOAT32": 4.0, "UINT32": 4.0, "INT32": 4.0, "UINT16": 2.0,
        "UINT8": 1.0, "BFLOAT8_B": 1088.0 / 1024.0, "BFLOAT4_B": 576.0 / 1024.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--clear-cache", action="store_true",
                    help="leave the shipped per-target program-cache clear armed; the default holds "
                         "it, because a compile charged to an op is not that op's roofline")
    ap.add_argument("--families", default="",
                    help="comma list of family labels to print; default every family that "
                         "charged an op, largest first")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tree = a.tree.resolve()
    sys.path.insert(0, str(tree)); sys.path.insert(0, str(tree / "perf"))
    import clocksample
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    import tt_bio.tenstorrent as T
    import tt_bio.worker as W
    from tt_bio import esmfold2 as _E
    from tt_bio.main import _resolve_sampling_steps
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts, stage_input
    assert Path(T.__file__).resolve().is_relative_to(tree), f"tt_bio came from {T.__file__}"

    names = a.inputs.split(",")
    noop = lambda *x, **k: None
    _E.set_progress(noop)
    T.get_device()
    work = Path(tempfile.mkdtemp(prefix="of3-msar-"))
    cfg = dict(model="openfold3", fast=a.fast, output_format="cif", recycling_steps=None,
               sampling_steps=_resolve_sampling_steps(None, "openfold3"), diffusion_samples=a.samples,
               seed=101, trace=False, msa_dir=str(a.data / "msa"), msa_cache_only=True,
               struct_dir=str(work / "out"), use_msa_server=True, msa_db_path=None, use_envdb=False,
               msa_endpoint=None, single_sequence=False, msa_server_url="https://api.colabfold.com",
               msa_pairing_strategy="greedy", msa_server_username=None, msa_server_password=None,
               api_key_value=None, max_msa_seqs=8192, write_pae=False, write_pde=False,
               write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("of3-msar", cfg)
    state.pfn = noop
    dev = state.model.device
    if not a.clear_cache:
        T.program_cache_for = lambda *x, **k: None

    cur, depth = [None], [0]
    sub, sub_host, sub_n = defaultdict(float), defaultdict(float), defaultdict(int)
    sub_bytes, sub_flops, sub_shapes = defaultdict(float), defaultdict(float), {}
    fam, fam_n = defaultdict(float), defaultdict(int)

    def tbytes(t):
        n = 1
        for d in t.padded_shape:
            n *= int(d)
        return n * ELEM.get(str(t.dtype).split(".")[-1].upper(), 2.0)

    def walk(o, out, d=0):
        if hasattr(o, "padded_shape") and hasattr(o, "dtype"):
            out.append(o)
        elif d < 2 and isinstance(o, (list, tuple)):
            for x in o:
                walk(x, out, d + 1)
        elif d < 2 and isinstance(o, dict):
            for x in o.values():
                walk(x, out, d + 1)

    def mm_flops(name, ins):
        """2*B*M*N*K for a matmul/linear from its two leading tensor operands, else 0.

        A wrong FLOP count is worse than none, so anything that is not a plain 2-operand
        contraction with matching inner dims reports 0 and is read on bytes alone."""
        if not any(k in name for k in ("matmul", "linear", "pair_mm", "bmm")) or len(ins) < 2:
            return 0.0
        x, y = list(ins[0].padded_shape), list(ins[1].padded_shape)
        if len(x) < 2 or len(y) < 2 or x[-1] != y[-2]:
            return 0.0
        bx, by = 1, 1
        for d in x[:-2]:
            bx *= int(d)
        for d in y[:-2]:
            by *= int(d)
        return 2.0 * max(bx, by) * int(x[-2]) * int(x[-1]) * int(y[-1])

    def sub_wrap(name, fn):
        def w(*args, **kw):
            if depth[0] or cur[0] is None:
                return fn(*args, **kw)
            depth[0] += 1
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            r = None
            try:
                r = fn(*args, **kw)
                return r
            finally:
                t1 = time.perf_counter()
                ttnn.synchronize_device(dev)
                k = f"{cur[0]}|{name}"
                try:
                    ins, outs = [], []
                    walk(args, ins); walk(kw, ins); walk(r, outs)
                    sub_bytes[k] += sum(tbytes(t) for t in ins + outs)
                    sub_flops[k] += mm_flops(name, ins)
                    if k not in sub_shapes:
                        sub_shapes[k] = {
                            "in": [f"{list(t.padded_shape)}:{str(t.dtype).split('.')[-1]}" for t in ins[:4]],
                            "out": [f"{list(t.padded_shape)}:{str(t.dtype).split('.')[-1]}" for t in outs[:2]]}
                except Exception as exc:
                    sub_shapes.setdefault(k, {"error": f"{type(exc).__name__}: {exc}"})
                sub[k] += time.perf_counter() - t0
                sub_host[k] += t1 - t0
                sub_n[k] += 1
                depth[0] -= 1
        return w

    class fam_wrap:
        def __init__(self, bucket, fn):
            object.__setattr__(self, "_b", bucket)
            object.__setattr__(self, "_fn", fn)

        def __getattr__(self, k):
            return getattr(object.__getattribute__(self, "_fn"), k)

        def __call__(self, *args, **kw):
            prev = cur[0]
            cur[0] = self._b
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            try:
                return self._fn(*args, **kw)
            finally:
                ttnn.synchronize_device(dev)
                fam[self._b] += time.perf_counter() - t0
                fam_n[self._b] += 1
                cur[0] = prev

    patched = []

    def patch(obj, attr, nm):
        fn = getattr(obj, attr, None)
        if fn is None or not callable(fn) or isinstance(fn, type):
            return
        setattr(obj, attr, sub_wrap(nm, fn))
        patched.append((obj, attr, fn))

    def arm():
        for modname in TT_BIO_MODULES:
            mod = sys.modules.get(modname)
            if mod is None:
                continue
            short = modname.split(".")[-1]
            for attr in dir(mod):
                if attr.startswith("_"):
                    continue
                fn = getattr(mod, attr)
                if callable(fn) and getattr(fn, "__module__", "") == modname and not isinstance(fn, type):
                    patch(mod, attr, f"{short}.{attr}")
        for op in TTNN_OPS:
            if op == "experimental":
                exp = getattr(ttnn, "experimental", None)
                if exp is not None:
                    for attr in ("typecast", "nlp_create_qkv_heads", "nlp_concat_heads"):
                        patch(exp, attr, f"ttnn.experimental.{attr}")
                continue
            patch(ttnn, op, f"ttnn.{op}")
        trunk = state.model.trunk
        for attr, label in (("msa_module", "trunk.msa_module"), ("msa_embedder", "trunk.msa_embedder"),
                            ("template", "trunk.template"), ("pf_trace", "trunk.pf_trace")):
            if getattr(trunk, attr, None) is not None:
                setattr(trunk, attr, fam_wrap(label, getattr(trunk, attr)))
                patched.append((trunk, attr, getattr(trunk, attr)._fn))
        # The sampler and the confidence head are the other two halves of the fold: on the page
        # cell the trunk is only ~45 % of device time, so an MSA-only report cannot name the
        # next lever there. Charging them costs nothing when they are absent.
        for attr, label in (("sampler", "model.sampler"), ("confidence_head", "model.confidence"),
                            ("input_glue", "model.input_glue")):
            fn = getattr(state.model, attr, None)
            if fn is not None and callable(fn):
                setattr(state.model, attr, fam_wrap(label, fn))
                patched.append((state.model, attr, fn))

    def disarm():
        for obj, attr, fn in reversed(patched):
            setattr(obj, attr, fn)
        patched.clear()

    out = {"tree": str(tree), "fast": a.fast, "cache_held": not a.clear_cache,
           "card": os.environ.get("TT_VISIBLE_DEVICES"), "levers": os.environ.get("TT_BIO_LEVERS", ""),
           "peak_tflops_bf16": PEAK_TFLOPS_BF16, "peak_gb_s": PEAK_GB_S,
           "host": os.uname().nodename, "passes": []}

    def run_pass(tag, armed):
        folds = []
        with clocksample.during(period=1.0) as clk:
            for n in names:
                sub.clear(); sub_host.clear(); sub_n.clear()
                sub_bytes.clear(); sub_flops.clear(); sub_shapes.clear()
                fam.clear(); fam_n.clear()
                job = {"id": f"{tag}-{n}", "name": f"{n}.yaml",
                       "input_b64": base64.b64encode((a.data / "inputs" / f"{n}.yaml").read_bytes()).decode()}
                d = Path(tempfile.mkdtemp(prefix=f"of3-msar-{job['id']}-", dir=work)); (d / "out").mkdir()
                path = stage_input(job, d / job["name"])
                rows_seen = {}
                orig_hi = W.openfold3_host_inputs

                def _spy(*args, _n=n, _f=orig_hi, **kw):
                    h = _f(*args, **kw)
                    try:
                        rows_seen[_n] = {"msa_rows": int(h.msa_feat.shape[0]),
                                         "n_token": int(h.aux["n_token"])}
                    except Exception as e:
                        rows_seen[_n] = {"error": repr(e)}
                    return h
                W.openfold3_host_inputs = _spy
                if armed:
                    arm()
                t0 = time.perf_counter()
                try:
                    res = state.fold_one(path, dict(cfg, struct_dir=str(d / "out"), job_id=job["id"]))()
                finally:
                    W.openfold3_host_inputs = orig_hi
                    if armed:
                        disarm()
                wall = time.perf_counter() - t0
                try:
                    met = res[0] if isinstance(res, tuple) else {}
                    conf = {k: met[k] for k in ("complex_plddt", "ptm", "iptm") if k in met}
                except Exception:
                    conf = {}
                row = {"job": n, "wall_s": round(wall, 3), "shape": rows_seen.get(n, {}), "conf": conf}
                if armed:
                    row["families"] = [{"family": k, "total_s": round(v, 3), "calls": fam_n[k]}
                                       for k, v in sorted(fam.items(), key=lambda kv: -kv[1])]
                    ops = []
                    for k in sorted(sub, key=lambda k: -sub[k]):
                        f, nm = k.split("|", 1)
                        s = sub[k]
                        ops.append({"family": f, "op": nm, "total_s": round(s, 4), "calls": sub_n[k],
                                    "ms_per_call": round(1000.0 * s / max(sub_n[k], 1), 3),
                                    "gb": round(sub_bytes[k] / 1e9, 3),
                                    "gb_s": round(sub_bytes[k] / s / 1e9, 1) if s else None,
                                    "tflop": round(sub_flops[k] / 1e12, 4),
                                    "tflops": round(sub_flops[k] / s / 1e12, 1) if s and sub_flops[k] else None,
                                    "pct_peak_mm": (round(100.0 * sub_flops[k] / s / 1e12 / PEAK_TFLOPS_BF16, 1)
                                                    if s and sub_flops[k] else None),
                                    "pct_peak_bw": round(100.0 * sub_bytes[k] / s / 1e9 / PEAK_GB_S, 1) if s else None,
                                    "shapes": sub_shapes.get(k)})
                    row["ops"] = ops
                    msa = [o for o in ops if o["family"] == "trunk.msa_module"]
                    row["msa_op_s"] = round(sum(o["total_s"] for o in msa), 3)
                    row["msa_tflop"] = round(sum(o["tflop"] for o in msa), 3)
                    row["msa_gb"] = round(sum(o["gb"] for o in msa), 2)
                folds.append(row)
                fs = next((f"{x['total_s']:.3f}" for x in row.get("families", [])
                           if x["family"] == "trunk.msa_module"), "-")
                print(f"[msar] {tag} {n} rows {rows_seen.get(n, {}).get('msa_rows')} wall {wall:.3f} s "
                      f"msa_module {fs} s plddt {conf.get('complex_plddt')}", flush=True)
        cs = clk.summary().get(0) or {}
        out["passes"].append({"tag": tag, "armed": armed, "folds": folds,
                              "loadavg": os.getloadavg()[0],
                              "aiclk": {k: cs.get(k) for k in ("median", "min", "max", "n")}})
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1) + "\n")

    # HARD GUARD. The charged pass synchronises the device around EVERY wrapped op, and the
    # diffusion sampler captures a trace: any op charged between begin_trace_capture and
    # end_trace_capture syncs inside an open capture region and hangs the chip with
    # "TT_FATAL: Terminate cannot be used with tracing". Removing the trace calls from TTNN_OPS
    # was not enough -- the ordinary ops inside the captured step do it too. Six chips died this
    # way at 07:33Z after one four-chip run happened to survive, so this is not a risk to take on
    # a shared box. The sampler's ops are chargeable only with the capture region gone.
    if os.environ.get("OF3_DIFFUSION_TRACE", "1") not in ("0", "false", "False"):
        sys.exit("REFUSED: the charged pass needs OF3_DIFFUSION_TRACE=0; charging an op inside an "
                 "open trace capture hangs the chip. Re-run with OF3_DIFFUSION_TRACE=0, or read "
                 "the sampler as its family total minus its charged ops.")

    run_pass("p0", False)      # compile + warm the cache
    run_pass("p1", False)      # bare warm wall, to size the instrumentation's own cost
    run_pass("p2", True)       # charged pass
    last = out["passes"][-1]["folds"]
    want = [w.strip() for w in a.families.split(",") if w.strip()]
    print("\n=== On the roofline (p150a nominal: "
          f"{PEAK_TFLOPS_BF16:.0f} bf16 TFLOP/s, {PEAK_GB_S:.0f} GB/s) ===")
    for f in last:
        print(f"\n-- {f['job']} rows={f['shape'].get('msa_rows')} wall={f['wall_s']:.3f}s "
              f"msa_ops={f.get('msa_op_s')}s {f.get('msa_tflop')} TFLOP {f.get('msa_gb')} GB")
        fams = want or [x["family"] for x in f.get("families", [])]
        for fname in fams:
            ops = [x for x in f.get("ops", []) if x["family"] == fname]
            if not ops:
                continue
            tot = sum(o["total_s"] for o in ops)
            gb = sum(o["gb"] for o in ops)
            tf = sum(o["tflop"] for o in ops)
            print(f"\n   [{fname}] ops {tot:.3f}s  {tf:.3f} TFLOP  {gb:.2f} GB")
            for o in ops[:14]:
                mm = f"{o['tflops']:6.1f} TF/s ({o['pct_peak_mm']:4.1f}% pk)" if o["tflops"] else " " * 24
                print(f"     {o['op']:<34} {o['total_s']:6.3f}s n={o['calls']:5d} "
                      f"{o['gb_s'] or 0:7.1f} GB/s ({o['pct_peak_bw'] or 0:4.1f}% pk) {mm}")
    print(f"\nWROTE {a.out}\nMSA ROOFLINE DONE", flush=True)


if __name__ == "__main__":
    main()
