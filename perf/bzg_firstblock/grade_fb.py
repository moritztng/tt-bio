#!/usr/bin/env python3
"""Grade the seeded-featurisation fix (wk/bzg-b8-firstblock) against main on the 11-complex set.

Three arms, all folding the same complexes at the same seeds, one process per chip:

    grade_fb.py --arm mainb1 --width 1 --seed-order pre  ...   # origin/main tree: what ships today
    grade_fb.py --arm fixb1  --width 1 --seed-order post ...   # fix tree, serial path
    grade_fb.py --arm fixb8  --width 8 --seed-order post ...   # fix tree, cross-fold batch

`--seed-order pre` is main's worker: `seed_everything(seed)` BEFORE featurisation, so the reference
conformers' roto-translation comes off the seeded global stream and the sampler draws behind it.
`post` is the fixed worker: featurisation draws from its own generator seeded with the fold seed
(`prepare_features(..., seed=)`) and the global RNG is seeded right before the fold.

The fix therefore MOVES the diffusion noise offset. A paired fold is not expected to reproduce main's
structure; it is expected to be as good a sample of the same sampler, which is what perf/spd/grade.py
decides against the ground truth and the base arm's own seed floor.

At `--width N` the N folds of a group go through `predict_many` in one batched rollout, their features
built one at a time the way the serving loop's prefetch builds them. Each record carries the md5 of the
CIFs it wrote, so two arms (or two chips) can be compared byte for byte without pulling the structures.
"""


from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))
sys.path.insert(0, str(ROOT / "perf" / "other512"))


def seed_list(spec: str) -> list[int]:
    if "-" in spec:
        lo, hi = spec.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in spec.split(",")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, help="arm name, free-form (grade.py --base/--test match it)")
    ap.add_argument("--width", type=int, default=1, help="folds per predict_many call (1 = serial predict_step)")
    ap.add_argument("--seed-order", choices=("pre", "post"), default="post",
                    help="pre: seed the global RNG before featurisation (main); post: after it (the fix)")
    ap.add_argument("--chip", type=int, required=True, help="UMD index, for the record (TT_VISIBLE_DEVICES selects)")
    ap.add_argument("--inputs", required=True, help="comma-separated names under <data>/inputs")
    ap.add_argument("--row-draws", action="store_true",
                    help="each batch row draws its sampler noise from a generator seeded with its own seed "
                         "(boltz2.RowDraws), so fold (complex, seed) sees the same noise at any width; without "
                         "it rows 1..N-1 of a batch are re-seeds of their serial fold")
    ap.add_argument("--seeds", default="101-108")
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recycles", type=int, default=None, help="default: the engine's own (3)")
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args()

    seeds = seed_list(a.seeds)
    B = a.width
    assert B == 1 or len(seeds) % B == 0, f"{len(seeds)} seeds do not deal into batches of {B}"
    a.out.mkdir(parents=True, exist_ok=True)
    jsonl = a.out / "bench.jsonl"

    inputs = []
    for name in a.inputs.split(","):
        y = a.data / "inputs" / f"{name}.yaml"
        if not y.exists():
            sys.exit(f"no input {y}")
        inputs.append((name, y))

    # The run config a user's `tt-bio predict` builds, taken from the CLI itself (perf/spd/bench.py does the
    # same) so both arms fold at the shipped defaults with this data dir's MSA cache.
    from tt_bio import main as M
    captured = {}

    class _Stop(Exception):
        pass

    def _grab(*args, **kw):
        captured["payload"] = args[1] if isinstance(args[0], str) else args[0]
        raise _Stop

    M._dispatch_run = _grab
    M._dispatch_to_controller = _grab
    argv = ["predict", str(inputs[0][1]), "--model", "boltz2", "--diffusion_samples", "1",
            *(["--recycling_steps", str(a.recycles)] if a.recycles is not None else []),
            *(["--sampling_steps", str(a.steps)] if a.steps is not None else []),
            "--accelerator", "tenstorrent", "--output_format", "cif",
            "--msa_dir", str(a.data / "msa"), "--msa_cache_only", "--out_dir", str(a.out / "cli")]
    try:
        M.cli.main(argv, standalone_mode=False)
    except _Stop:
        pass
    cfg0 = dict(captured["payload"]["config"])

    from tt_bio import worker as W
    from tt_bio.host_controller import worker_payload
    from tt_bio import runtime
    winfo = worker_payload(runtime.build_local_workers("tenstorrent", [object()], [a.chip])[0])
    W._apply_tt_environment(winfo)
    W._bind_host_threads()
    W._ensure_local_artifacts(cfg0)

    import torch
    from clocksample import during
    from tt_bio.main import to_batch, write_result
    from tt_bio import tenstorrent as T
    import tt_bio

    torch.set_grad_enabled(False)
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    lever = f"fbbatch{B}" if B > 1 else ""
    HEAD = dict(sha=sha, engine=str(Path(tt_bio.__file__).parent), arm=a.arm, fast=False,
                arm_env={"TT_BIO_LEVERS": lever} if lever else {},
                host=socket.gethostname(), ncpu=os.cpu_count(), chip=a.chip, samples=1,
                recycles=cfg0.get("recycling_steps"), model="boltz2", B=B, seed_order=a.seed_order, row_draws=a.row_draws,
                env={k: v for k, v in os.environ.items() if k.startswith(("TT_BIO_", "TT_METAL_", "TT_VISIBLE"))})

    def log(**rec):
        with jsonl.open("a") as f:
            f.write(json.dumps({**rec, "t": time.time()}) + "\n")

    t0 = time.monotonic()
    dev = T.get_device()
    try:
        arch = str(dev.arch()).split(".")[-1].lower()
    except Exception as e:
        arch = f"?{type(e).__name__}"
    log(ev="device_open", s=round(time.monotonic() - t0, 2), arch=arch, argv=sys.argv, **HEAD)

    state = W._WorkerState("tenstorrent")
    t0 = time.monotonic()
    state.load_model(dict(cfg0, fast=False))
    state.bind_run("bzg-batch-grade", dict(cfg0, fast=False))
    state.pfn = lambda *x, **k: None
    model = state.model
    log(ev="build", s=round(time.monotonic() - t0, 2), levers=sorted(getattr(model, "_levers", ())),
        arch=arch, **HEAD)

    def fold_group(name, y, group):
        """One call: the folds at `group`'s seeds, each with its own features and its own noise rows."""
        batches, structs = [], []
        for sd in group:
            if a.seed_order == "pre":
                runtime.seed_everything(sd)
                feats, input_struct = state.prepare(y, method=None, progress=state.pfn)
            else:
                feats, input_struct = state.prepare(y, method=None, progress=state.pfn, seed=sd)
            batches.append(to_batch(feats, state.torch_device))
            structs.append(input_struct)
        if a.seed_order == "post":
            runtime.seed_everything(group[0])
        if a.row_draws:
            from tt_bio.boltz2 import RowDraws
            model.structure_module.row_draws = RowDraws(group)
        try:
            with state._maybe_ref_bf16():
                preds = [model.predict_step(batches[0])] if len(group) == 1 else model.predict_many(batches)
        finally:
            model.structure_module.row_draws = None
        return batches, structs, preds

    def fold_wide(name, y, group, width):
        """`group` in sub-batches of `width`, halving the width on a failure (an L1 clash at this size)."""
        while True:
            gc.collect()
            batches, structs, preds, err = [], [], [], None
            t0 = time.monotonic()
            try:
                with during(period=0.5) as clk:
                    for g in [group[i:i + width] for i in range(0, len(group), width)]:
                        b, s, p = fold_group(name, y, g)
                        batches += b
                        structs += s
                        preds += p
            except Exception as e:
                import traceback
                err = "".join(traceback.format_tb(e.__traceback__)[-8:]) + f"{type(e).__name__}: {str(e)[:600]}"
            wall = time.monotonic() - t0
            if err is None or width == 1:
                return width, batches, structs, preds, err, wall, clk
            log(ev="narrow", input=name, seeds=group, frm=width, to=width // 2, err=err[-400:], arch=arch, **HEAD)
            width //= 2

    for name, y in inputs:
        done = a.out / f"done_{name}"
        if done.exists():
            continue
        groups = [[s] for s in seeds] if B == 1 else [seeds[i:i + B] for i in range(0, len(seeds), B)]
        ok = True
        for group in groups:
            la0 = os.getloadavg()[0]
            width, batches, structs, preds, err, wall, clk = fold_wide(name, y, group, len(group))
            clock = clk.summary()
            for i, sd in enumerate(group):
                pred = preds[i] if i < len(preds) else None
                sdir = a.out / f"struct_{name}_s{sd}"
                sdir.mkdir(exist_ok=True)
                metrics = {}
                if pred is not None and not pred.get("exception"):
                    metrics = write_result(pred, batches[i], structs[i], sdir, "cif", False, False, False, 8.0)[0] or {}
                have = pred is not None and pred.get("coords") is not None
                c = pred["coords"].detach().float().cpu() if have else None
                finite = bool(c is not None and torch.isfinite(c).all().item())
                log(ev="rep", input=name, seed=sd, kind="warm", arch=arch, b=width, row=i % max(width, 1),
                    group=group, wall_s=round(wall, 3), s_per_fold=round(wall / len(group), 3),
                    aiclk=clock, clock_line=clk.line(), loadavg=[round(la0, 2), round(os.getloadavg()[0], 2)],
                    finite=finite, err=err, struct_dir=str(sdir),
                    latches={lever: {"served": 1}} if lever and width > 1 else {},
                    cifmd5=sorted(hashlib.md5(x.read_bytes()).hexdigest()[:12] for x in sdir.rglob("*.cif")),
                    digest=hashlib.sha256(c.numpy().tobytes()).hexdigest()[:16] if c is not None else None,
                    metrics={k: metrics.get(k) for k in ("plddt", "ptm", "iptm", "confidence_score") if k in metrics},
                    samples_conf=[{"rank": 0, **{k: metrics[k] for k in
                                                 ("plddt", "ptm", "iptm", "complex_plddt", "confidence_score")
                                                 if k in metrics}}] if metrics else [],
                    **HEAD)
                if err is not None or not finite:
                    ok = False
            print(json.dumps(dict(input=name, seeds=group, b=width, wall_s=round(wall, 1),
                                  s_per_fold=round(wall / len(group), 2), clock=clk.line(), err=bool(err))), flush=True)
        if ok:
            done.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    log(ev="end", arch=arch, **HEAD)
    return 0


if __name__ == "__main__":
    sys.exit(main())
