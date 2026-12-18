#!/usr/bin/env python3
"""Does `dit_shoist` FIRE on OpenFold3's Blackhole DiT, or only pass its gate?

The rule this answers (bxf-orchestrator, 2026-12-18): a lever is a DECLINE until a counter or a
digest move proves it fired, so a null wall on an un-fired lever closes nothing.

Two counters, one fold:
  * `hoist_built`  -- OF3DiffusionTransformer's constructor gate (dit_fuse on block 0, bf16 act
                      dtype, lever armed). False means the stack never built the wide weights.
  * `wide_lin`     -- calls into `_wide_lin`, which ONLY the hoisted s-path takes. 3 a step, so a
                      200-step page fold should read 600 if the hoist is serving every step.

    TT_VISIBLE_DEVICES=<chip> TT_BIO_LEASE_CARDS=<chip> TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      TT_BIO_LEVERS=+dit_shoist python3 perf/bxf_of3/shoist_reach.py --tree $WT [--fast] --out r.json
"""
import argparse, json, os, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--model", default="openfold3")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    tree = a.tree.resolve()
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import tt_baseline as B
    import tt_bio.tenstorrent as T
    import tt_bio.openfold3_diffusion_transformer as DT
    from tt_bio.main import (_detect_p300_devices, _find_ttnn_mesh_graph_descriptor,
                             _resolve_sampling_steps)
    assert Path(T.__file__).resolve().is_relative_to(tree), f"tt_bio came from {T.__file__}"
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    n = {"wide_lin": 0, "built": []}
    cls = DT.OF3DiffusionTransformer
    init0, wide0 = cls.__init__, cls._wide_lin

    def init(self, *args, **kw):
        init0(self, *args, **kw)
        n["built"].append(getattr(self, "hoist", None) is not None)

    def wide(self, *args, **kw):
        n["wide_lin"] += 1
        return wide0(self, *args, **kw)

    cls.__init__, cls._wide_lin = init, wide

    B.SAMPLING_STEPS = _resolve_sampling_steps(None, a.model)
    fixdir = tree / "perf" / "size512" / "fixtures"
    one_fold = B.build_fold(a.model, tree / f".msa_xmodel_{a.model}_{a.size}",
                            fixdir / f"{a.target}_{a.size}.yaml",
                            fixdir / f"{a.target}_{a.size}.a3m", fast=a.fast)[0]
    t0 = time.perf_counter()
    fold_s, m = one_fold()
    wall = time.perf_counter() - t0
    rec = {"levers": os.environ.get("TT_BIO_LEVERS", ""), "fast": a.fast, "tree": str(tree),
           "card": os.environ.get("TT_VISIBLE_DEVICES"), "steps": B.SAMPLING_STEPS,
           "hoist_built": n["built"], "wide_lin_calls": n["wide_lin"],
           "wall_s": round(wall, 3), "fold_s": round(fold_s, 3),
           "plddt": m.get("plddt", m.get("complex_plddt"))}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=1) + "\n")
    print("REACH " + json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
