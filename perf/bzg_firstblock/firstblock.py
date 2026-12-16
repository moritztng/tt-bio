#!/usr/bin/env python3
"""Why the first B=8 block in a fresh process folds differently, and differently per chip.

One process, --blocks blocks of --width identical cfcb_512 targets through `Boltz2.predict_many`,
reseeded before each block exactly as the serving loop does. Every block records a digest per fold
per stage -- trunk single (s), trunk pair (z), distogram, diffusion coords, confidence pLDDT -- so
block-to-block and chip-to-chip differences land on one stage instead of on the CIF.

The inputs of the --width folds are byte-identical copies, so within a block the trunk stages must
agree across folds (the diffusion noise is drawn per slot, so coords and pLDDT need not).

    TT_VISIBLE_DEVICES=24 python3 perf/bzg_firstblock/firstblock.py --out out/fb_c24.json
"""
from __future__ import annotations

import argparse, hashlib, json, os, shutil, socket, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

FIXDIR = ROOT / "perf" / "size512" / "fixtures"


def _dig(t) -> str:
    """Content digest of a tensor, shape included (None -> 'none')."""
    import torch
    if t is None:
        return "none"
    t = t.detach().to(torch.float32).contiguous().cpu()
    h = hashlib.sha256(str(tuple(t.shape)).encode())
    h.update(t.numpy().tobytes())
    return h.hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=int, default=8, help="folds per block (1 = the serial path)")
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--target", default="cfcb")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--feats-only", action="store_true",
                    help="featurise the copies twice and report per-key digests; no fold")
    ap.add_argument("--prep", choices=("once", "per-block"), default="per-block",
                    help="per-block featurises every block's inputs fresh, on a prefetch thread "
                         "beside the previous block's fold, the way the serving loop does")
    ap.add_argument("--save-coords", action="store_true",
                    help="write each block's slot-0 coordinates beside --out, for an A/B in Angstrom")
    ap.add_argument("--legacy-rng", action="store_true",
                    help="A/B control: featurise off the global RNG, as before the fix")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_grad_enabled(False)
    import tt_baseline as B
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch, _resolve_sampling_steps, _resolve_recycling_steps
    from tt_bio.runtime import seed_everything
    from fold_ab_multi import patch_boltz2_cfg
    assert Path(T.__file__).resolve().is_relative_to(ROOT), f"tt_bio from {T.__file__}"

    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    patch_boltz2_cfg(diffusion_trace=None)      # shipped default, as the serving loop runs it

    work = Path(tempfile.mkdtemp(prefix="bzg-firstblock-"))
    tgt, a3m = FIXDIR / f"{a.target}_512.yaml", FIXDIR / f"{a.target}_512.a3m"
    paths = [work / f"t{i}.yaml" for i in range(a.width)]
    for p in paths:
        shutil.copy(tgt, p)

    t0 = time.time()
    _one, meta, state = B.build_fold("boltz2", work / "msa", tgt, a3m)[:3]
    cfg = dict(meta["job_cfg"], struct_dir=str(work / "out"), seed=a.seed)
    if a.legacy_rng:
        # The control arm: drop the seeded generator so the reference conformers draw off the
        # global RNG again, with everything else in this process identical.
        from tt_bio.data.featurizer import Boltz2Featurizer
        _process = Boltz2Featurizer.process
        Boltz2Featurizer.process = (
            lambda self, *args, **kw: _process(self, *args, **{**kw, "conformer_gen": None}))

    out = {"doc": "bzg-b8-firstblock stage digests per block",
           "host": socket.gethostname(), "visible": os.environ.get("TT_VISIBLE_DEVICES"),
           "pid": os.getpid(), "width": a.width, "blocks": a.blocks, "seed": a.seed,
           "target": a.target, "arch": meta["hardware"], "recycling_steps": meta["recycling_steps"],
           "sampling_steps": B.SAMPLING_STEPS, "samples": meta["diffusion_samples"],
           "git": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True).stdout.strip(),
           "prep": a.prep, "legacy_rng": a.legacy_rng,
           "load_s": round(time.time() - t0, 2), "started_utc": time.strftime("%FT%TZ", time.gmtime()),
           "blocks_out": []}

    def dump():
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=1))
        tmp.replace(out_path)

    dump()

    def featurise():
        return [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device)
                for p in paths]

    batches = featurise()
    def _feat_dig(b) -> str:
        h = hashlib.sha256()
        for k in sorted(b):
            v = b[k]
            if isinstance(v, torch.Tensor):
                h.update(k.encode())
                h.update(_dig(v).encode())
        return h.hexdigest()[:16]

    out["feats_digests"] = [_feat_dig(b) for b in batches]
    out["feats_equal_across_folds"] = len(set(out["feats_digests"])) == 1
    dump()

    if a.feats_only:
        # Which feature tensor moves between two byte-identical inputs, and whether the same
        # input featurised twice in one process gives the same tensors.
        def per_key(b):
            return {k: _dig(v) for k, v in b.items() if isinstance(v, torch.Tensor)}

        keys0 = [per_key(b) for b in batches]
        again = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device)
                 for p in paths]
        keys1 = [per_key(b) for b in again]
        names = sorted(keys0[0])
        out["feats_keys_differing_across_folds"] = [
            n for n in names if len({k[n] for k in keys0}) > 1]
        out["feats_keys_differing_on_refeaturise"] = [
            n for n in names if any(a_[n] != b_[n] for a_, b_ in zip(keys0, keys1))]
        out["feats_shapes"] = {n: list(batches[0][n].shape) for n in names}
        out["done"] = True
        dump()
        print(json.dumps({k: out[k] for k in ("feats_equal_across_folds",
                                              "feats_keys_differing_across_folds",
                                              "feats_keys_differing_on_refeaturise")}))
        return 0

    from concurrent.futures import ThreadPoolExecutor
    host = ThreadPoolExecutor(1, thread_name_prefix="bzg-prep")
    nxt = None
    for i in range(a.blocks):
        if nxt is not None:
            batches = nxt.result()
        # The next block's features are built beside this block's fold, as the serving loop
        # builds them: that thread and the sampler share the process, so anything either draws
        # from the global RNG lands in the other's result.
        nxt = host.submit(featurise) if a.prep == "per-block" and i + 1 < a.blocks else None
        seed_everything(a.seed)
        t = time.time()
        with torch.no_grad(), state._maybe_ref_bf16():
            preds = (state.model.predict_many(batches) if a.width > 1
                     else [state.model.predict_step(batches[0])])
        rec = {"block": i, "wall_s": round(time.time() - t, 3),
               "feats": _feat_dig(batches[0]),
               "s": [_dig(p["s"]) for p in preds],
               "z": [_dig(p["z"]) for p in preds],
               "coords": [_dig(p["coords"]) for p in preds],
               "plddt": [round(float(p["plddt"].mean()), 6) for p in preds],
               "plddt_dig": [_dig(p["plddt"]) for p in preds]}
        rec["trunk_equal_across_folds"] = len(set(rec["s"])) == 1 and len(set(rec["z"])) == 1
        if a.save_coords:
            import numpy as np
            np.save(out_path.with_name(f"{out_path.stem}_coords_b{i}.npy"),
                    preds[0]["coords"].detach().float().cpu().numpy())
        out["blocks_out"].append(rec)
        dump()

    b = out["blocks_out"]
    out["feats_stable_across_blocks"] = len({x["feats"] for x in b}) == 1
    out["trunk_stable_from_block"] = next(
        (k for k in range(len(b)) if all(x["s"] == b[-1]["s"] and x["z"] == b[-1]["z"] for x in b[k:])), None)
    out["coords_stable_from_block"] = next(
        (k for k in range(len(b)) if all(x["coords"] == b[-1]["coords"] for x in b[k:])), None)
    out["done"] = True
    dump()
    print(json.dumps({k: out[k] for k in ("feats_stable_across_blocks",
                                          "trunk_stable_from_block", "coords_stable_from_block")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
