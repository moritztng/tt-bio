"""Fleet dispatch for PXDesign: shard a target's designs across a controller's workers.

The local path is :func:`run_design`, called both by ``tt-bio design --model pxdesign``
and by each worker for its own shard, so there is exactly one place that turns a target
YAML into binder CIFs.

Sharding is ONE JOB PER DESIGN, unlike RFD3's one-job-per-spec. RFD3 keeps a spec's
designs together because they share the featurize + TokenInitializer pass and batch
bit-identically; PXDesign has no such shared prefix worth protecting. Measured on the
serving pool at 592 tokens: 0.1186 s per diffusion step and 10.8 s of fixed
per-process cost (import, 556 MB checkpoint load, featurise, write). Four designs at
`n_step` 200 batched into one shard is ~105 s on one card; the same four fanned out one
per card is ~34 s. The batch axis is worth at most 1.25x (main.py's own --num_designs
help), against up to Nx from the fan-out, so the fan-out wins and each design gets its
own seed rather than a slice of one batched trajectory.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import torch


@torch.no_grad()
def run_design(inputs: Path, out_dir, cache, num_designs: int, n_step: int, seed: int,
               *, stem: str | None = None, first_index: int = 0,
               total_designs: int | None = None, verbose: bool = True) -> list[dict]:
    """Design ``num_designs`` binder backbones against the target in ``inputs``.

    Returns write_design_cifs' rows: one per design, carrying the CIF path, the binder
    residue/atom counts and ``fit_rmsd`` — the residual of fitting the model's own
    reconstruction of the target onto the real target, which is the end-to-end
    correctness signal (a broken conditioning path lands in the tens of angstroms).

    ``first_index``/``total_designs`` name this call's slice of a larger run, so the CIFs of a
    run split across cards are numbered as one run. Every design in a call comes out of ONE
    batched trajectory, which is why a card is given a slice rather than a design.
    """
    from tt_bio.main import ensure_p300_mesh_descriptor, ensure_pxdesign_weights
    from tt_bio.pxdesign.inputs import design_inputs_from_yaml
    from tt_bio.pxdesign.model import ProtenixDesign
    from tt_bio.pxdesign.write import write_design_cifs

    inputs = Path(inputs)
    feats = design_inputs_from_yaml(inputs)
    # The model's parameters are float32 and the featurizer builds integer bins and
    # masks; the harness converts once before the forward and so does this.
    feats = {k: (v.float() if torch.is_tensor(v) and v.dtype == torch.float64 else v)
             for k, v in feats.items()}

    ckpt = ensure_pxdesign_weights(Path(cache).expanduser())
    ensure_p300_mesh_descriptor()

    if verbose:
        n_token = int(feats["restype"].shape[0])
        print(f"Designing {num_designs} binder(s) against {inputs.name} "
              f"({n_token} tokens, {n_step} steps) → {out_dir}", flush=True)
    model = ProtenixDesign.load_from_checkpoint(str(ckpt))
    t0 = time.monotonic()
    coords = model.design(feats, n_step=n_step, n_sample=num_designs, seed=seed)
    runtime_s = round(time.monotonic() - t0, 2)
    rows = write_design_cifs(coords, feats, out_dir, stem=stem or inputs.stem,
                             first=first_index, total=total_designs)
    # The diffusion trajectory's own seconds, excluding import, checkpoint load and write.
    # Every design in one call shares one batched trajectory, so this is the call's time and
    # not a per-design split; num_designs says how many came out of it. Until this was here a
    # local run reported no timing at all -- runtime_s existed only on the fleet path, from the
    # worker's job record -- so anything measuring pxdesign against size had to scrape stdout.
    for r in rows:
        r["runtime_s"] = runtime_s
        r["n_token"] = int(feats["restype"].shape[0])
    _write_metrics(out_dir, rows)
    return rows


def _write_metrics(out_dir, rows: list[dict]) -> None:
    """Drop the per-design numbers beside the CIFs as `designs.json`.

    A binder backbone CIF carries no sequence, no B-factor and no confidence, so
    everything worth showing about a design lives in these rows — `fit_rmsd` above all.
    Without a file they exist only on stdout, which anything reading the output
    directory (the platform's results view, a user's script) cannot use.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prior = []
    path = out / "designs.json"
    if path.exists():                       # fleet shards land one at a time
        try:
            prior = [r for r in json.loads(path.read_text()) if isinstance(r, dict)]
        except Exception:
            prior = []
    keep = ("fit_rmsd", "binder_residues", "binder_atoms", "conditioned_tokens",
            "runtime_s", "n_token")
    fresh = [{"id": Path(str(r["cif"])).stem, **{k: r[k] for k in keep if k in r}}
             for r in rows]
    have = {r["id"] for r in fresh}
    merged = [r for r in prior if r.get("id") not in have] + fresh
    merged.sort(key=lambda r: str(r.get("id")))
    path.write_text(json.dumps(merged, indent=2))


def run_design_via_controller(
    inputs: Path,
    out_dir,
    *,
    controller_url: str,
    num_designs: int = 1,
    n_step: int = 400,
    seed: int = 42,
    run_id: str | None = None,
    owner: str | None = None,
    shards: int | None = None,
    chips: int | None = None,
    verbose: bool = True,
) -> list[dict]:
    """Fleet twin of :func:`run_design`: one shard per card, collected here.

    The target YAML and the structure it names are both shipped inline, so a worker
    needs no view of the submitter's filesystem. Each shard runs in-process on its
    worker's already-open chip (no cold device open).

    A shard is a SLICE of the run, not one design: ``n_sample`` is a batch axis, so a card
    makes its designs in one trajectory. One job per design measured 125 s across four cards
    against 45 s batched on one (32 designs, Tamarind box, 2026-11-25). ``shards`` is how many
    slices to cut, one per card; without it the run spreads over ``chips``, what the fleet's
    owner gave it, or the workers online now. A slice is seeded ``seed + first``, as the
    per-design shards were.
    """
    from tt_bio.host_controller import connect_controller, designs_per_job
    from tt_bio.main import _write_job_outputs
    from tt_bio.pxdesign.inputs import read_design_yaml

    inputs = Path(inputs)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Read the target through the engine's own parser, so a malformed YAML fails here
    # with the same message the local path gives rather than N times on N workers.
    spec = read_design_yaml(inputs)          # raises on a missing target.file
    src = Path(str(spec["structure"]))

    client, online = connect_controller(controller_url)

    config = {
        "kind": "design",
        "engine": "pxdesign",
        "n_step": int(n_step),
        "target": {"name": inputs.name, "content": inputs.read_text()},
        "structures": [{"name": src.name, "content": src.read_text()}],
    }
    n = int(num_designs)
    per_job = designs_per_job(n, int(shards or chips or online or 1))
    jobs = []
    for first in range(0, n, per_job):
        count = min(per_job, n - first)
        jobs.append({"id": f"pxdesign_{first}", "name": f"design_{first}",
                     "input_b64": base64.b64encode(
                         json.dumps({"stem": "design", "seed": int(seed) + first,
                                     "first": first, "count": count,
                                     "total": n}).encode()).decode()})
    run_payload = {"data": "pxdesign-design", "out_dir": str(out_dir),
                   "result_dir": str(out_dir), "jobs": jobs, "config": config,
                   "owner": owner}
    if run_id:
        run_payload["run_id"] = run_id
    run_id = client.create_run(run_payload)["run_id"]
    if verbose:
        print(f"Dispatched {len(jobs)} design shard(s) across {online} worker(s) "
              f"on the fleet at {controller_url}", flush=True)

    rows: list[dict] = []
    failures: dict[str, str] = {}
    after = 0
    announced = False
    last_beat = 0.0
    while True:
        snap = client.events(run_id, after)
        for ev in snap.get("events", []):
            after = max(after, int(ev.get("seq", after)))
            etype = ev.get("event")
            if etype == "start" and not announced:
                announced = True
                # Echo the stage word so log-tailing progress (the platform's stall
                # watchdog, and its progress bar) advances — same as the RFD3 client.
                print("stage: design", flush=True)
            elif etype == "progress":
                now = time.time()
                if verbose and now - last_beat >= 30:
                    last_beat = now
                    print(f"[design:{ev.get('name', '?')}] diffusing… "
                          f"{int(ev.get('elapsed_s') or 0)}s elapsed", flush=True)
            elif etype == "done":
                row = ev.get("row") or {}
                name = str(row.get("name") or row.get("id", ""))
                if row.get("status") == "ok":
                    _write_job_outputs(client, run_id, str(row.get("id")), out_dir)
                    for one in (row.get("names") or [name]):
                        p = out_dir / f"{one}.cif"
                        if p.exists():
                            rows.append({"cif": str(p), "fit_rmsd": row.get("fit_rmsd"),
                                         "binder_residues": row.get("binder_residues"),
                                         "binder_atoms": row.get("binder_atoms"),
                                         "conditioned_tokens": row.get("conditioned_tokens")})
                    if verbose:
                        print(f"[design:{name}] done ({row.get('runtime_s', '?')}s)", flush=True)
                else:
                    failures[name] = (row.get("error") or "failed").strip()
        st = snap.get("status")
        if st == "canceled":
            print("Run canceled — stopping.", flush=True)
            return []
        if st in ("ok", "failed"):
            break
        time.sleep(0.5)

    if failures:
        for name, err in failures.items():
            print(f"  ✗ {name}: {(err.splitlines() or ['failed'])[0]}", flush=True)
    if not rows and failures:
        raise RuntimeError(
            "Every design shard failed — no designs were produced. First error:\n"
            + next(iter(failures.values()), "unknown (see worker logs)"))
    _write_metrics(out_dir, rows)
    return rows
