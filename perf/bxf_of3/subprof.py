#!/usr/bin/env python3
"""Where OpenFold3's DEVICE time goes, charged per kernel stage (bxf-of3 pass 20).

The stage bracket (glx33tl) put 4.62 s of a 5.23 s fast fold on the card: trunk 2.105 s, sampler
2.122 s, confidence 0.395 s. Forty-five lever arms across two screens found one mover family and it
failed the accuracy grade, so the next question is not "which lever" but "which kernel, and how far
is it from a ceiling". This splits the two big stages into the kernels they call.

Shape taken from bxf-mol1's perf/bxf_mol1/subprof.py: one warm fold with a synchronised timer around
every kernel entry point, charged to the family currently executing, outermost call only so stages do
not double count. Syncing every call inflates the fold, so the split is read as a SHARE of the
instrumented fold, and the bare warm fold is printed beside it.

OpenFold3 differs from Mol-1: the trunk is not just a Pairformer. Each of the 4 recycle cycles runs
glue_z, the template embedder, the 4-block MSA module, glue_s and only then the 48-block Pairformer,
which is why the trunk stage costs 2.105 s where the isolated Pairformer replay is 0.405 s x 4 =
1.620 s. All of those are charged here, plus the diffusion module's own blocks.

    TT_VISIBLE_DEVICES=22 TT_BIO_LEASE_CARDS=22 TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      python3 perf/bxf_of3/subprof.py --fast --out out/fast.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

TTNN_OPS = (
    "matmul", "linear", "layer_norm", "add", "add_", "mul", "mul_", "sigmoid", "permute",
    "transpose", "reshape", "to_memory_config", "sharded_to_interleaved", "interleaved_to_sharded",
    "concat", "slice", "pad", "repeat", "typecast", "clone", "copy", "softmax", "experimental",
)
TT_BIO_MODULES = (
    "tt_bio.trimul_tail", "tt_bio.trimul_fused", "tt_bio.bmm_res", "tt_bio.pair_ln",
    "tt_bio.triatt_ln", "tt_bio.triatt_sdpa_tail", "tt_bio.fused_sdpa",
    "tt_bio.pair_swiglu_ws", "tt_bio.pair_mm", "tt_bio.back_ln", "tt_bio.col_mix",
    "tt_bio.dit_pair_bias", "tt_bio.outer_residual", "tt_bio.dit_ew_f32", "tt_bio.conditioning",
)
ELEM = {"BFLOAT16": 2.0, "FLOAT32": 4.0, "UINT32": 4.0, "INT32": 4.0, "UINT16": 2.0,
        "UINT8": 1.0, "BFLOAT8_B": 1088.0 / 1024.0, "BFLOAT4_B": 576.0 / 1024.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tree", type=Path, default=None)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--levers", default="")
    ap.add_argument("--families", default="pf,dit",
                    help="comma list of family PREFIXES to split into sub-ops; others stay family-level")
    a = ap.parse_args()

    tree = (a.tree or Path(__file__).resolve().parents[2]).resolve()
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(tree / "perf"))
    if a.levers:
        os.environ["TT_BIO_LEVERS"] = a.levers

    from tt_bio.main import (_detect_p300_devices, _find_ttnn_mesh_graph_descriptor,
                             _resolve_sampling_steps)
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    import ttnn
    import clocksample
    import tt_baseline as B
    import tt_bio.tenstorrent as T
    assert Path(T.__file__).resolve().is_relative_to(tree), f"tt_bio came from {T.__file__}"

    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "openfold3")
    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    msa_dir = tree / f".msa_xmodel_openfold3_{a.size}"
    built = B.build_fold("openfold3", msa_dir, tgt, a3m, fast=a.fast)
    one_fold, state = built[0], built[2]
    m = state.model
    dev = getattr(m, "device", None) or m.diffusion.dev

    def run_timed(tag):
        with clocksample.during(period=0.5) as clk:
            t0 = time.perf_counter()
            fold_s, out = one_fold()
            ttnn.synchronize_device(dev)
            wall = time.perf_counter() - t0
        sm = clk.summary()
        node = next(iter(sm.values())) if sm else {}
        plddt = out.get("plddt", out.get("complex_plddt")) if isinstance(out, dict) else None
        print(f"[{tag}] wall={wall:.3f}s fold_s={fold_s:.3f}s plddt={plddt} aiclk={node} "
              f"load={open('/proc/loadavg').read().split()[:3]}", flush=True)
        return {"wall_s": round(wall, 3), "fold_s": round(fold_s, 3), "plddt": plddt, "aiclk": node}

    cold = run_timed("cold")
    bare = run_timed("bare_warm")

    charged = tuple(a.families.split(","))
    cur, depth = [None], [0]
    sub, sub_host, sub_n = defaultdict(float), defaultdict(float), defaultdict(int)
    sub_bytes, sub_shapes = {}, {}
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

    def sub_wrap(name, fn):
        def w(*args, **kw):
            if depth[0] or cur[0] is None or not cur[0].startswith(charged):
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
                if k not in sub_bytes:
                    ins, outs = [], []
                    walk(args, ins)
                    walk(kw, ins)
                    walk(r, outs)
                    try:
                        sub_bytes[k] = round(sum(tbytes(t) for t in ins + outs))
                        sub_shapes[k] = {
                            "in": [f"{list(t.padded_shape)}:{str(t.dtype).split('.')[-1]}" for t in ins[:8]],
                            "out": [f"{list(t.padded_shape)}:{str(t.dtype).split('.')[-1]}" for t in outs[:4]],
                        }
                    except Exception as exc:
                        sub_bytes[k] = 0
                        sub_shapes[k] = {"error": f"{type(exc).__name__}: {exc}"}
                sub[k] += time.perf_counter() - t0
                sub_host[k] += t1 - t0
                sub_n[k] += 1
                depth[0] -= 1
        return w

    class fam_wrap:
        def __init__(self, bucket, fn):
            self._b, self._fn = bucket, fn

        def __getattr__(self, k):
            return getattr(self._fn, k)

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

    def patch(obj, attr, name):
        fn = getattr(obj, attr, None)
        if fn is None or not callable(fn):
            return
        setattr(obj, attr, sub_wrap(name, fn))
        patched.append((obj, attr, fn))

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
            if exp is None:
                continue
            for attr in ("nlp_create_qkv_heads", "nlp_concat_heads", "typecast", "all_gather_matmul"):
                patch(exp, attr, f"ttnn.experimental.{attr}")
            continue
        patch(ttnn, op, f"ttnn.{op}")

    # --- families -------------------------------------------------------------------------
    trunk = m.trunk
    for pl in trunk.pairformer.blocks:
        pl.triangle_multiplication_start = fam_wrap("pf.trimul_out", pl.triangle_multiplication_start)
        pl.triangle_multiplication_end = fam_wrap("pf.trimul_in", pl.triangle_multiplication_end)
        if pl.triangle_attention_start is not None:
            pl.triangle_attention_start = fam_wrap("pf.triatt_start", pl.triangle_attention_start)
            pl.triangle_attention_end = fam_wrap("pf.triatt_end", pl.triangle_attention_end)
        pl.transition_z = fam_wrap("pf.trans_z", pl.transition_z)
    # the rest of the trunk cycle, which the Pairformer replay floor never saw
    for attr, label in (("template", "trunk.template"), ("msa_module", "trunk.msa_module"),
                        ("msa_embedder", "trunk.msa_embedder")):
        if getattr(trunk, attr, None) is not None:
            setattr(trunk, attr, fam_wrap(label, getattr(trunk, attr)))
    for attr in ("glue_z", "glue_s"):
        if getattr(trunk.glue, attr, None) is not None:
            setattr(trunk.glue, attr, fam_wrap(f"trunk.{attr}", getattr(trunk.glue, attr)))
    # the sampler: OF3SampleDiffusion holds the conditioning (dc) and the diffusion module (dm),
    # and dm holds the blocks. The rollout calls dm once per step per sample, so a family that never
    # fires means the rollout ran from its own trace capture, which is itself the answer.
    smp = getattr(m, "sampler", None)
    dm = getattr(smp, "dm", None)
    if smp is not None and getattr(smp, "dc", None) is not None:
        smp.dc = fam_wrap("dit.cond", smp.dc)
    if dm is not None:
        for attr, label in (("npe", "dit.npe"), ("enc_at", "dit.enc_at"), ("dit", "dit.blocks"),
                            ("dec", "dit.dec"), ("pair_update", "dit.pair_update")):
            if getattr(dm, attr, None) is not None:
                setattr(dm, attr, fam_wrap(label, getattr(dm, attr)))
        if smp is not None:
            smp.dm = fam_wrap("dit.step", dm)

    sub_run = run_timed("subop_warm")

    for obj, attr, fn in patched:
        setattr(obj, attr, fn)

    rows = []
    for k in sorted(sub, key=lambda k: -sub[k]):
        f, name = k.split("|", 1)
        rows.append({
            "family": f, "subop": name, "total_s": round(sub[k], 3),
            "host_s": round(sub_host[k], 3), "drain_s": round(sub[k] - sub_host[k], 3),
            "calls": sub_n[k], "ms_per_call": round(1000.0 * sub[k] / max(sub_n[k], 1), 3),
            "bytes_per_call": sub_bytes.get(k, 0),
            "gb_s": (round(sub_bytes[k] * sub_n[k] / sub[k] / 1e9, 1)
                     if sub_bytes.get(k) and sub[k] else None),
            "shapes": sub_shapes.get(k),
        })
    fams = [{"family": k, "total_s": round(v, 3), "calls": fam_n[k],
             "ms_per_call": round(1000.0 * v / max(fam_n[k], 1), 3)}
            for k, v in sorted(fam.items(), key=lambda kv: -kv[1])]

    out = {
        "size": a.size, "fast": a.fast, "card": os.environ.get("TT_VISIBLE_DEVICES", "?"),
        "levers": a.levers, "charged_prefixes": list(charged), "tree": str(tree),
        "cold": cold, "bare_warm": bare, "subop_warm": sub_run,
        "families": fams, "subops": rows,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))

    print(f"\n=== sub-op split (bare warm {bare['fold_s']:.3f}s, instrumented {sub_run['fold_s']:.3f}s) ===")
    for f in fams:
        print(f"  FAMILY {f['family']:<28} {f['total_s']:7.3f}s  n={f['calls']:5d}  {f['ms_per_call']:7.2f} ms/call")
    print()
    for r in rows[:40]:
        rate = f"{r['gb_s']:7.1f} GB/s" if r["gb_s"] else "       -     "
        print(f"  {r['family']:<16} {r['subop']:<32} {r['total_s']:7.3f}s n={r['calls']:5d} "
              f"{r['ms_per_call']:7.3f} ms {r['bytes_per_call'] / 1e6:8.1f} MB {rate}")
    print(f"\nWROTE {a.out}")


if __name__ == "__main__":
    main()
