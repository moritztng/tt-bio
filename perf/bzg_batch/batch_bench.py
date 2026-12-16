#!/usr/bin/env python3
"""Boltz-2 cross-fold diffusion batching on one chip: folds/hour vs B, accuracy vs B=1, leak test.

B distinct 512-token proteins (circular shifts of the page fixture's sequence: same residue multiset,
so the same atom count, and a different protein each) fold single-sequence, one sample each. B=1 is
`predict_step` per fold; B>1 is `predict_many`, which runs every fold's trunk and confidence on its
own and their 200 diffusion steps as one batch.

Reported per B: wall per fold (median of --repeat rounds, warm), folds/hour, AICLK sampled during the
timed rounds. Accuracy: each batched fold's CA Kabsch RMSD against the same fold at B=1, with the
seed floor (that B=1 fold at seed+1) beside it, and the pLDDT delta. Leak: slot 0 of [f0, f0] against
slot 0 of [f0, f1] at the same seed must be torch.equal (rows of one batch do not read each other).

    TT_VISIBLE_DEVICES=4 python3 perf/bzg_batch/batch_bench.py --batch 1,2,4 --out out/b124_c4.json
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))
sys.path.insert(0, str(ROOT / "perf" / "other512"))
sys.path.insert(0, str(ROOT / "scripts" / "gpu_vs_tt"))

FIXTURE = ROOT / "perf" / "roof_msa_ladder" / "cdk2x2_512_d300.yaml"
SEED = 0


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no sequence in {path}")


def _variants(seq: str, n: int, work: Path) -> list[Path]:
    out = []
    for i in range(n):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                     f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n")
        out.append(p)
    return out


def _ca(pred, batch):
    import torch
    coords = pred["coords"][0].float()
    # CA rows: the token's representative atom (Boltz-2 `token_to_rep_atom`, one-hot [1, T, N]).
    rep = batch["token_to_rep_atom"][0].float()
    return rep @ coords


def _kabsch(a, b):
    from tt_bio.openfold3_fold import kabsch_rmsd
    return float(kabsch_rmsd(a, b))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", default="1,2,4", help="B values; B=1 is always run as the reference")
    ap.add_argument("--repeat", type=int, default=3, help="timed rounds per B")
    ap.add_argument("--recycles", type=int, default=3, help="their protocol: 4 passes = 3 recycles")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--fixture", default=str(FIXTURE))
    ap.add_argument("--trace", action="store_true", help="--diffusion_trace (the served default on Blackhole?)")
    ap.add_argument("--samples-arm", action="store_true",
                    help="also time ONE fold at S = each B diffusion samples (the shipped multiplicity path): the "
                         "ceiling of a batched rollout with one shared conditioning, no new code involved")
    ap.add_argument("--rowcheck", action="store_true",
                    help="row content vs row position: each fold as [fk, fk], plus a leak test on row 1 and a "
                         "3-draw seed floor. Answers whether a batch row > 0 computes the right structure")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    from clocksample import during
    from tt_bio import esmfold2 as _E
    from tt_bio.main import to_batch
    from tt_bio.tenstorrent import arch_name, get_device
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts

    # The Boltz-2 hyperparameters exactly as tt_bio.main builds them (the injector every 512 harness shares).
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg
    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = a.recycles, a.steps, 1
    patch_boltz2_cfg(diffusion_trace=True if a.trace else None)

    Bs = sorted({int(x) for x in a.batch.split(",")} | {1})
    nmax = max(Bs)
    _E.set_progress(lambda *x, **k: None)
    get_device(trace="diffusion" if a.trace else None)
    work = Path(tempfile.mkdtemp(prefix="bzg-batch-"))
    paths = _variants(_sequence(Path(a.fixture)), max(nmax, 2), work)
    cfg = dict(model="boltz2", fast=False, output_format="cif", recycling_steps=a.recycles,
               sampling_steps=a.steps, diffusion_samples=1, seed=SEED, trace=a.trace,
               msa_dir=str(work / "msa"), struct_dir=str(work / "out"), use_msa_server=False,
               msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
               msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-batch", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model

    batches = []
    for p in paths:
        feats, _struct = state.prepare(p, method=None, progress=state.pfn)
        batches.append(to_batch(feats, state.torch_device))
    n_tok = int(batches[0]["token_pad_mask"].shape[-1])
    n_atom = {int(b["atom_pad_mask"].shape[-1]) for b in batches}
    assert len(n_atom) == 1, f"variants differ in atom count: {n_atom}"

    def run(bs, seed=SEED):
        torch.manual_seed(seed)
        with state._maybe_ref_bf16():
            if len(bs) == 1:
                return [model.predict_step(bs[0])]
            return model.predict_many(bs)

    out = dict(machine=socket.gethostname(), visible=os.environ.get("TT_VISIBLE_DEVICES"), arch=arch_name(),
               git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                  capture_output=True, text=True).stdout.strip(),
               recycles=a.recycles, steps=a.steps, samples=1, trace=a.trace, tokens=n_tok,
               atoms=n_atom.pop(), date=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), cells=[])

    # B=1 reference per fold (also the warm-up), and the seed floor on fold 0.
    ref = [run([b])[0] for b in batches[:nmax]]
    floor = run([batches[0]], seed=SEED + 1)[0]
    out["seed_floor_ca_rmsd"] = _kabsch(_ca(floor, batches[0]), _ca(ref[0], batches[0]))

    for B in Bs:
        run(batches[:B])                                   # warm this width (compile, trace capture)
        la0 = os.getloadavg()[0]
        walls = []
        with during(period=0.5) as clk:
            for _ in range(a.repeat):
                t0 = time.perf_counter()
                preds = run(batches[:B])
                walls.append(time.perf_counter() - t0)
        med = statistics.median(walls)
        acc = [dict(fold=i,
                    ca_rmsd_vs_b1=_kabsch(_ca(p, batches[i]), _ca(ref[i], batches[i])),
                    plddt=float(p["complex_plddt"]), plddt_b1=float(ref[i]["complex_plddt"]))
               for i, p in enumerate(preds)]
        clock = clk.summary()
        cell = dict(B=B, walls_s=[round(w, 3) for w in walls], s_per_fold=round(med / B, 4),
                    folds_per_hour=round(3600 * B / med, 1), aiclk=clock, clock_line=clk.line(),
                    # A timed cell on .33 is void above single-digit load (state/bzg/PRECISION.md).
                    loadavg=[round(la0, 2), round(os.getloadavg()[0], 2)], accuracy=acc)
        out["cells"].append(cell)
        print(json.dumps({k: cell[k] for k in ("B", "s_per_fold", "folds_per_hour", "clock_line")}), flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=2) + "\n")

    if a.samples_arm:
        out["samples_arm"] = []
        for S in Bs:
            model.predict_args["diffusion_samples"] = S
            model.predict_args["max_parallel_samples"] = None
            run([batches[0]])
            walls = []
            with during(period=0.5) as clk:
                for _ in range(a.repeat):
                    t0 = time.perf_counter()
                    run([batches[0]])
                    walls.append(time.perf_counter() - t0)
            out["samples_arm"].append(dict(S=S, walls_s=[round(w, 3) for w in walls], clock_line=clk.line(),
                                           aiclk=clk.summary()))
            print(json.dumps(out["samples_arm"][-1]), flush=True)
            Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
        model.predict_args["diffusion_samples"] = 1

    # Leak test: same seed, same width, slot 0 identical whatever slot 1 holds.
    # The same run gives the batch noise floor: slots 0 and 1 hold the SAME protein and differ only in
    # which row of the batch's noise draw they got, which is exactly how a batched fold k > 0 differs
    # from its B=1 run (one randn([B, ...]) hands row 0 the draw a randn([1, ...]) would have made).
    pair = run([batches[0], batches[0]])
    same = pair[0]["coords"]
    other = run([batches[0], batches[1]])[0]["coords"]
    out["leak_slot0_equal"] = bool(torch.equal(same, other))
    out["leak_slot0_max_abs"] = float((same - other).abs().max())
    out["batch_noise_floor_ca_rmsd"] = _kabsch(_ca(pair[0], batches[0]), _ca(pair[1], batches[0]))
    out["leak_slot1_equal"] = None
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")

    if a.rowcheck:
        # Does a batch row compute the RIGHT protein, or only row 0? Row content vs row position, separated:
        # [fk, fk] gives slot 0 the same noise draw a B=1 run of fk makes, so slot-0-vs-B=1 isolates the
        # batched arithmetic from the noise. slot 1 holds the same protein with the next noise row, which is
        # exactly how fold k > 0 of a mixed batch differs from its B=1 run.
        out["rowcheck"] = []
        for k, b in enumerate(batches[:nmax]):
            p2 = run([b, b])
            ca0, ca1, car = _ca(p2[0], b), _ca(p2[1], b), _ca(ref[k], b)
            out["rowcheck"].append(dict(fold=k, slot0_vs_b1=_kabsch(ca0, car), slot1_vs_b1=_kabsch(ca1, car),
                                        slot0_vs_slot1=_kabsch(ca0, ca1),
                                        plddt=[float(p2[0]["complex_plddt"]), float(p2[1]["complex_plddt"])],
                                        plddt_b1=float(ref[k]["complex_plddt"])))
            print(json.dumps(out["rowcheck"][-1]), flush=True)
            Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
        # Leak test on row 1 (the existing one only proves row 0 ignores its neighbour).
        s1_same = run([batches[1], batches[1]])[1]["coords"]
        s1_other = run([batches[0], batches[1]])[1]["coords"]
        out["leak_slot1_equal"] = bool(torch.equal(s1_same, s1_other))
        out["leak_slot1_max_abs"] = float((s1_same - s1_other).abs().max())
        # Seed floor with more than one draw: fold 0 at seeds+1..+3, each against the B=1 reference.
        out["seed_floor_ca_rmsd_multi"] = [_kabsch(_ca(run([batches[0]], seed=SEED + s)[0], batches[0]),
                                                   _ca(ref[0], batches[0])) for s in (1, 2, 3)]
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("seed_floor_ca_rmsd", "seed_floor_ca_rmsd_multi", "leak_slot0_equal",
                                          "leak_slot0_max_abs", "leak_slot1_equal", "batch_noise_floor_ca_rmsd")
                      if k in out}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
