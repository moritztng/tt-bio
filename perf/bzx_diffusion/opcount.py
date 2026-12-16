"""Count ttnn program launches inside one Boltz-2 diffusion step, by region and op.

    python perf/bzx_diffusion/opcount.py --tree <wt> --steps 4 --out out/opcount.json

Why: BZX row D2 is "cut program count". The census prices a traced step at <= 1,840 programs at
>= 8 us each; nobody has counted the programs. This wraps every public ttnn callable with a counter
(host-side, so it counts LAUNCHES, which is what a trace replays) and keys each count to the region
that issued it: the token DiT layers, the atom DiT layers, the token DiT conditioning block, and
the sampler's own conditioning. Counting is enabled for ONE step so the numbers are per step.

The count is host-side and includes ops a trace would also replay; it does NOT time anything, so the
host overhead of the counter does not pollute a wall. Run untraced: a traced rollout issues its
programs once at capture, which is the same set.
"""
import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--recycles", type=int, default=None)
    ap.add_argument("--count-step", type=int, default=2, help="1-based step whose ops are counted")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--add-levers", default="", help="comma list folded on top of the Blackhole normal set")
    a = ap.parse_args()

    tree = a.tree.resolve()
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))

    if a.add_levers:
        from tt_bio.boltz2 import BH_LEVERS_NORMAL
        os.environ["TT_BIO_LEVERS"] = ",".join(sorted(BH_LEVERS_NORMAL | set(a.add_levers.split(","))))
    import tt_bio.tenstorrent as T
    import tt_baseline as B
    from tt_bio.main import (_resolve_sampling_steps, _resolve_recycling_steps,
                             _detect_p300_devices, _find_ttnn_mesh_graph_descriptor)
    assert Path(T.__file__).resolve().is_relative_to(tree)
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    B.SAMPLING_STEPS = a.steps
    snap = list(sys.path)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "other512"))
    from fold_ab_multi import patch_boltz2_cfg
    sys.path[:] = snap
    B.RECYCLING_STEPS = _resolve_recycling_steps(a.recycles, "boltz2")
    patch_boltz2_cfg(diffusion_trace=False)      # untraced: every step issues its own programs

    import ttnn

    state = {"on": False, "region": "other", "step": 0}
    counts = collections.defaultdict(collections.Counter)   # region -> op -> n

    # Wrap the public ttnn surface. Attribute lookup happens at call time inside tt_bio, so a
    # wrapper installed now is seen by every later call. Submodules (ttnn.experimental) are wrapped
    # one level down, which is where the fused kernels live.
    def wrap(mod, prefix):
        for name in dir(mod):
            if name.startswith("_"):
                continue
            fn = getattr(mod, name, None)
            if not callable(fn) or isinstance(fn, type):
                continue
            if getattr(fn, "_bzx_counted", False):
                continue

            def mk(fn=fn, key=prefix + name):
                def w(*args, **kw):
                    if state["on"]:
                        counts[state["region"]][key] += 1
                    return fn(*args, **kw)
                w._bzx_counted = True
                w.__name__ = getattr(fn, "__name__", key)
                return w
            try:
                setattr(mod, name, mk())
            except Exception:
                pass

    wrap(ttnn, "")
    for sub in ("experimental",):
        m = getattr(ttnn, sub, None)
        if m is not None:
            wrap(m, sub + ".")

    # Region stack: the innermost wrapped caller owns the op.
    def region(name, owner, meth):
        orig = getattr(owner, meth)

        def w(self, *args, **kw):
            prev = state["region"]
            state["region"] = name(self) if callable(name) else name
            try:
                return orig(self, *args, **kw)
            finally:
                state["region"] = prev
        setattr(owner, meth, w)

    region(lambda s: "atom_dit_layer" if s.atom_level else "token_dit_layer",
           T.DiffusionTransformerLayer, "__call__")
    region("dit_cond_block", T.DiffusionTransformer, "__call__")   # its layers re-key themselves
    region("sampler_conditioning", T.Diffusion, "_conditioning")
    region("s_to_a", T.Diffusion, "_s_to_a")

    step_call = T.Diffusion.__call__

    def counted_step(self, *args, **kw):
        state["step"] += 1
        on = state["step"] == a.count_step
        state["on"], state["region"] = on, "diffusion_step"
        try:
            return step_call(self, *args, **kw)
        finally:
            state["on"], state["region"] = False, "other"
    T.Diffusion.__call__ = counted_step

    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    msa_dir = tree / f".msa_xmodel_boltz2_{a.size}"
    one_fold, meta, _ = B.build_fold("boltz2", msa_dir, tgt, a3m, fast=False, trace=False,
                                     recycling_steps=a.recycles)[:3]
    t0 = time.perf_counter()
    fold_s, _ = one_fold()
    tot = {r: sum(c.values()) for r, c in counts.items()}
    res = {"tree": str(tree), "size": a.size, "target": a.target, "steps": a.steps,
           "recycling_steps": meta["recycling_steps"], "count_step": a.count_step,
           "fold_s": round(fold_s, 3), "wall_s": round(time.perf_counter() - t0, 3),
           "card": os.environ.get("TT_VISIBLE_DEVICES"),
           "programs_in_step": sum(tot.values()), "add_levers": a.add_levers,
           "levers": os.environ.get("TT_BIO_LEVERS", "(model default)"),
           "by_region": tot,
           "by_region_op": {r: dict(c.most_common()) for r, c in counts.items()}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("fold_s", "programs_in_step", "by_region")}, indent=1),
          flush=True)
    for r, c in counts.items():
        print(f"[{r}] {sum(c.values())}: " + ", ".join(f"{k}={v}" for k, v in c.most_common(12)),
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
