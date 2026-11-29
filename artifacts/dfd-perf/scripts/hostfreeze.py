"""Card-free: do 7AFX_R9K and 6ZK5_IMH freeze samples on the host too? (D-dfd-orch-130)

glx_wls5 lost 1 pose on 7AFX_R9K and 2 on 6ZK5_IMH; qb2 wls5 lost none of 1,920. The
question is whether that is the known host-side runaway (`sampling.off_schedule`, a finite
1e9-1e18 score on one isolated call) or something the card does. This runs the same two
ligands against the same receptor on the host score network over many seeds and records,
per freeze, the step and the per-head max |score| that tripped it.

Note on "the same seed": WORKLOAD-S runs UNSEEDED (`workload_s5.py` builds DockOptions with
no seed, default None), so the glx_wls5 draws cannot be replayed. Seeds here are a sweep.
"""
import argparse, dataclasses, json, os, socket, time, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=20)
ap.add_argument("--unseeded", type=int, default=3)
ap.add_argument("--out", default="/home/ttuser/scratch/dfd/host/freeze1.json")
ap.add_argument("--only", help="one ligand name, for a second process beside a running sweep")
ap.add_argument("--seed0", type=int, default=0, help="first seed of the sweep")
ap.add_argument("--device", default="cpu", help="tt runs the same seeds on a card, tile form")
ap.add_argument("--dir", default="/home/ttuser/scratch/dfd/host/freeze1", help="pose output")
args = ap.parse_args()

import torch
from tt_bio.diffdock import run as dock_run, sampling
from tt_bio.diffdock.job import DockJob, DockOptions

REC = os.environ.get("DFD_FREEZE_REC", "/home/ttuser/scratch/dfd/pbset/posebusters_benchmark_set/5SAK_ZRY/5SAK_ZRY_protein.pdb")
LIG = {"7AFX_R9K": "Cc1cccc2c(-c3ccccc3Cl)c(C(=O)O)[nH]c12",
       "6ZK5_IMH": "OC[C@H]1N[C@@H](c2c[nH]c3c(O)ncnc23)[C@H](O)[C@@H]1O"}

EVENTS = []
STATE = {"step": -1, "tag": None}
_off = sampling.off_schedule
_guard = sampling.guard_scores


def off_schedule(scores, limits):
    out = _off(scores, limits)
    STATE["step"] += 1
    if bool(out.any()):
        heads = []
        for s, lim in zip(scores, limits):
            if s is None or not s.numel():
                heads.append(None)
                continue
            heads.append({"max_abs": float(s.abs().max()), "limit": float(lim),
                          "finite": bool(torch.isfinite(s).all())})
        EVENTS.append({"tag": STATE["tag"], "step": STATE["step"],
                       "samples": out.nonzero().flatten().tolist(), "heads": heads})
    return out


def guard_scores(score):
    rep, n_bad = _guard(score)
    if int(n_bad):
        EVENTS.append({"tag": STATE["tag"], "step": STATE["step"], "nonfinite_rows": int(n_bad)})
    return rep, n_bad


sampling.off_schedule = off_schedule
sampling.guard_scores = guard_scores

opts0 = DockOptions(device=args.device, **({"edge_tp": "tile"} if args.device == "tt" else {}))
model = dock_run.load_model(opts0)
OUT = Path(args.dir)
rows = []
runs = [(n, s) for n in LIG if args.only in (None, n)
        for s in list(range(args.seed0, args.seed0 + args.seeds)) + [None] * args.unseeded]
for name, seed in runs:
    STATE["step"] = -1
    STATE["tag"] = f"{name}/seed={seed}"
    job = DockJob(name=name, receptor_path=Path(REC), ligand=LIG[name])
    d = OUT / f"{name}_{seed}"
    t = time.time()
    try:
        res = dock_run.dock([job], dataclasses.replace(opts0, seed=seed), d, isolate=True,
                            model=model)
        nf = sum(int(c.get("failed_samples", 0)) for c in res["docked"] if isinstance(c, dict))
        row = {"name": name, "seed": seed, "docked": len(res["docked"]),
               "failed_complex": len(res["failed"]), "failed_samples": nf,
               "wall_s": round(time.time() - t, 1)}
    except Exception as e:                                   # a lost complex is a result too
        row = {"name": name, "seed": seed, "error": repr(e)[:300],
               "wall_s": round(time.time() - t, 1)}
    rows.append(row)
    print(json.dumps(row), flush=True)
    Path(args.out).write_text(json.dumps(
        {"host": socket.gethostname(), "device": args.device,
         "receptor": "5SAK_ZRY", "runs": rows, "events": EVENTS,
         "note": "WORKLOAD-S is unseeded; these seeds are a sweep, not a replay."}, indent=1))
print("done", flush=True)
