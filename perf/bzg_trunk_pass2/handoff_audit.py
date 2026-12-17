#!/usr/bin/env python3
"""Audit every adjacent-op handoff across one Boltz-2 512 PairformerLayer + full-fold get_memory_view count."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))
FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"


def _tensor_info(t):
    import ttnn
    if not isinstance(t, ttnn.Tensor):
        return None
    try:
        mc = t.memory_config()
        bt = "L1" if mc.buffer_type == ttnn.BufferType.L1 else "DRAM"
        ml = str(mc.memory_layout).split(".")[-1]
    except Exception:
        bt, ml = "?", "?"
    try:
        dt = str(t.dtype).split(".")[-1]
        lay = str(t.layout).split(".")[-1]
        shp = [int(d) for d in t.shape]
        pshp = [int(d) for d in t.padded_shape]
    except Exception:
        dt, lay, shp, pshp = "?", "?", [], []
    bpe = 1.0625 if "bfloat8" in dt else (4 if "float32" in dt else 2)
    n = 1
    for d in pshp:
        n *= d
    return dict(id=id(t), addr=getattr(t, "buffer_address", lambda: 0)(),
                buf=bt, layout=lay, dtype=dt, shape=shp, mb=round(n * bpe / 1e6, 2), ml=ml)


def _walk_tensors(obj, out):
    import ttnn
    if isinstance(obj, ttnn.Tensor):
        out.append(_tensor_info(obj))
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            _walk_tensors(x, out)
    elif isinstance(obj, dict):
        for x in obj.values():
            _walk_tensors(x, out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import inspect
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from tt_bio import boltz2, esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    dev = T.get_device(trace="diffusion")

    work = Path(tempfile.mkdtemp(prefix="bzg-trunk-audit-"))
    cfg = dict(model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
               diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
               use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
               msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-trunk-audit", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    model._levers = set(boltz2.BH_LEVERS_NORMAL)
    batch = to_batch(state.prepare(FIXTURE, method=None, progress=state.pfn)[0], state.torch_device)

    # Warmup 1 fold
    torch.manual_seed(0)
    with state._maybe_ref_bf16():
        model.predict_many([batch])

    # Count get_memory_view calls across 1 full warm fold + record 1 PairformerLayer sequence
    gmv_counts: dict[str, int] = {}
    orig_gmv = ttnn.get_memory_view

    def wrapped_gmv(*args, **kw):
        f = inspect.currentframe().f_back
        site = f"{Path(f.f_code.co_filename).name}:{f.f_code.co_name}:{f.f_lineno}"
        bt = str(args[1]).split(".")[-1] if len(args) > 1 else "?"
        k = f"{site}({bt})"
        gmv_counts[k] = gmv_counts.get(k, 0) + 1
        return orig_gmv(*args, **kw)

    layer_ops = []
    recording = [False]
    orig_ops = {}
    watch_names = (
        "generic_op", "typecast", "permute", "transpose", "to_layout", "tilize", "untilize",
        "layer_norm", "linear", "matmul", "add_", "add", "multiply_", "multiply",
        "reshape", "unsqueeze", "squeeze", "slice", "concat", "copy", "clone",
    )

    def make_wrap(name, fn):
        def _w(*args, **kw):
            if not recording[0]:
                return fn(*args, **kw)
            f = inspect.currentframe().f_back
            site = f"{Path(f.f_code.co_filename).name}:{f.f_code.co_name}:{f.f_lineno}"
            ins = []
            _walk_tensors(args, ins)
            _walk_tensors(kw, ins)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            res = fn(*args, **kw)
            ttnn.synchronize_device(dev)
            dt_ms = (time.perf_counter() - t0) * 1e3
            outs = []
            _walk_tensors(res, outs)
            layer_ops.append(dict(op=name, site=site, ms=round(dt_ms, 4), ins=ins, outs=outs))
            return res
        return _w

    for nm in watch_names:
        if hasattr(ttnn, nm):
            orig_ops[nm] = getattr(ttnn, nm)
            setattr(ttnn, nm, make_wrap(nm, orig_ops[nm]))
    ttnn.get_memory_view = wrapped_gmv

    # Hook PairformerLayer.__call__ on the class (Python invokes type(obj).__call__, not instance.__call__)
    pf = model.model.pairformer_module if hasattr(model, "model") else model.pairformer_module
    pf = getattr(pf, "_orig_mod", pf)
    pf = getattr(pf, "module", pf)
    blk0 = pf.blocks[0]
    orig_cls_call = T.PairformerLayer.__call__
    done_layer = [False]

    def hook_blk0(self, *args, **kw):
        if self is blk0 and not done_layer[0]:
            done_layer[0] = True
            recording[0] = True
            try:
                return orig_cls_call(self, *args, **kw)
            finally:
                recording[0] = False
        return orig_cls_call(self, *args, **kw)

    T.PairformerLayer.__call__ = hook_blk0
    try:
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            model.predict_many([batch])
    finally:
        T.PairformerLayer.__call__ = orig_cls_call
        ttnn.get_memory_view = orig_gmv
        for nm, fn in orig_ops.items():
            setattr(ttnn, nm, fn)

    out = dict(
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        gmv_total=sum(gmv_counts.values()),
        gmv_by_site=dict(sorted(gmv_counts.items(), key=lambda kv: -kv[1])),
        layer0_n_ops=len(layer_ops),
        layer0_total_ms=round(sum(r["ms"] for r in layer_ops), 3),
        layer0_ops=layer_ops,
    )
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"gmv_total={out['gmv_total']} layer0_ops={out['layer0_n_ops']} layer0_ms={out['layer0_total_ms']}", flush=True)
    for k, v in list(out["gmv_by_site"].items())[:15]:
        print(f"  GMV {v:5d}  {k}", flush=True)
    for i, r in enumerate(layer_ops):
        in_s = ", ".join(f"{x['buf']}:{x['dtype']}:{x['layout'][:4]}:{x['shape']}({x['mb']}M)" for x in r["ins"])
        out_s = ", ".join(f"{x['buf']}:{x['dtype']}:{x['layout'][:4]}:{x['shape']}({x['mb']}M)" for x in r["outs"])
        print(f"{i:2d} {r['ms']:6.3f}ms {r['op']:12s} {r['site']:38s} | IN=[{in_s}] -> OUT=[{out_s}]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
