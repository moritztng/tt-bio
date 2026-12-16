#!/usr/bin/env python3
"""Does a B=8 Boltz-2 fold depend on the process or the card that ran it?

One process folds --blocks blocks of --width DISTINCT 512-token targets through
`Boltz2.predict_many`, reseeded before each block and with the next block's features built on a
prefetch thread beside the current block's diffusion, which is the serving loop in miniature.
Every fold records the md5 of the CIF it wrote plus digests of the trunk single, the trunk pair,
the diffusion coordinates and pLDDT, so two processes (or two chips) are compared per stage
instead of only at the structure.

The targets are circular shifts of one sequence: a different protein each, the same residue
multiset, so one batch shape. Run the same command twice on one chip and once on each of two
more chips; `compare.py` then says whether block 2..N agree everywhere.

    TT_VISIBLE_DEVICES=16 python3 perf/bzg_b8det/b8det.py --tag p1_c16 --out out/p1_c16.json
"""
from __future__ import annotations

import argparse, hashlib, json, os, socket, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

FIXTURE = ROOT / "perf" / "roof_msa_ladder" / "cdk2x2_512_d300.yaml"


def _dig(t) -> str:
    import torch
    if t is None:
        return "none"
    t = t.detach().to(torch.float32).contiguous().cpu()
    h = hashlib.sha256(str(tuple(t.shape)).encode())
    h.update(t.numpy().tobytes())
    return h.hexdigest()[:16]


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no sequence in {path}")


def _variants(seq: str, n: int, work: Path) -> list[Path]:
    """n distinct proteins of one length: circular shifts, single sequence (no MSA)."""
    out = []
    for i in range(n):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                     f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n")
        out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--fixture", default=str(FIXTURE))
    ap.add_argument("--prep", choices=("once", "per-block"), default="per-block")
    ap.add_argument("--legacy-rng", action="store_true",
                    help="control arm: featurise off the global torch RNG, as main does before the "
                         "seeded-featurisation fix (wk/bzg-b8-firstblock)")
    ap.add_argument("--tag", required=True, help="name of this process, e.g. p1_c16")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_grad_enabled(False)
    from tt_bio import esmfold2 as _E
    from tt_bio.main import to_batch, write_result
    from tt_bio.runtime import seed_everything
    from tt_bio.tenstorrent import arch_name, get_device
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg
    import tt_bio.tenstorrent as T
    assert Path(T.__file__).resolve().is_relative_to(ROOT), f"tt_bio from {T.__file__}"

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = a.recycles, a.steps, 1
    patch_boltz2_cfg(diffusion_trace=None)      # shipped default, as the serving loop runs it
    _E.set_progress(lambda *x, **k: None)
    get_device()
    if a.legacy_rng:
        from tt_bio.data.featurizer import Boltz2Featurizer
        _process = Boltz2Featurizer.process
        Boltz2Featurizer.process = (
            lambda self, *args, **kw: _process(self, *args, **{**kw, "conformer_gen": None}))

    work = Path(tempfile.mkdtemp(prefix="bzg-b8det-"))
    paths = _variants(_sequence(Path(a.fixture)), a.width, work)
    cfg = dict(model="boltz2", fast=False, output_format="cif", recycling_steps=a.recycles,
               sampling_steps=a.steps, diffusion_samples=1, seed=a.seed, trace=False,
               msa_dir=str(work / "msa"), struct_dir=str(work / "out"), use_msa_server=False,
               msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
               msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    t0 = time.time()
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-b8det", cfg)
    state.pfn = lambda *x, **k: None

    out = {"doc": "bzg-b8-determinism: per-fold digests of every B=8 block in one process",
           "tag": a.tag, "host": socket.gethostname(), "visible": os.environ.get("TT_VISIBLE_DEVICES"),
           "pid": os.getpid(), "width": a.width, "blocks": a.blocks, "seed": a.seed,
           "recycles": a.recycles, "steps": a.steps, "prep": a.prep, "arch": arch_name(), "legacy_rng": a.legacy_rng,
           "git": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True).stdout.strip(),
           "load_s": round(time.time() - t0, 2),
           "started_utc": time.strftime("%FT%TZ", time.gmtime()), "blocks_out": []}

    def dump():
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=1))
        tmp.replace(out_path)

    dump()

    def featurise():
        built = [state.prepare(p, method=None, progress=state.pfn) for p in paths]
        return ([to_batch(f, state.torch_device) for f, _s in built], [s for _f, s in built])

    def feat_dig(b) -> str:
        h = hashlib.sha256()
        for k in sorted(b):
            if isinstance(b[k], torch.Tensor):
                h.update(k.encode())
                h.update(_dig(b[k]).encode())
        return h.hexdigest()[:16]

    from concurrent.futures import ThreadPoolExecutor
    host = ThreadPoolExecutor(1, thread_name_prefix="bzg-prep")
    batches, structs = featurise()
    nxt = None
    for i in range(a.blocks):
        if nxt is not None:
            batches, structs = nxt.result()
        # The next block's features are built beside this block's fold, the way the serving
        # loop's prefetch builds them: that thread and the sampler share the process.
        nxt = host.submit(featurise) if a.prep == "per-block" and i + 1 < a.blocks else None
        seed_everything(a.seed)
        t = time.time()
        with torch.no_grad(), state._maybe_ref_bf16():
            preds = (state.model.predict_many(batches) if a.width > 1
                     else [state.model.predict_step(batches[0])])
        wall = time.time() - t
        sdir = Path(cfg["struct_dir"]) / f"{a.tag}_b{i}"
        cifs, metrics = [], []
        for k, pred in enumerate(preds):
            d = sdir / f"v{k}"
            d.mkdir(parents=True, exist_ok=True)
            m = write_result(pred, batches[k], structs[k], d, "cif", False, False, False, 8.0)[0] or {}
            files = sorted(d.rglob("*.cif"))
            cifs.append(hashlib.md5(b"".join(x.read_bytes() for x in files)).hexdigest()[:12])
            metrics.append({x: round(float(m[x]), 6) for x in
                            ("plddt", "ptm", "iptm", "complex_plddt", "confidence_score") if x in m})
        rec = {"block": i, "wall_s": round(wall, 3), "s_per_fold": round(wall / a.width, 3),
               "feats": [feat_dig(b) for b in batches],
               "s": [_dig(p["s"]) for p in preds], "z": [_dig(p["z"]) for p in preds],
               "coords": [_dig(p["coords"]) for p in preds],
               "plddt": [round(float(p["plddt"].mean()), 6) for p in preds],
               "cif_md5": cifs, "metrics": metrics,
               "finite": [bool(torch.isfinite(p["coords"]).all()) for p in preds]}
        out["blocks_out"].append(rec)
        print(json.dumps({"block": i, "s_per_fold": rec["s_per_fold"], "cif_md5": cifs}), flush=True)
        dump()

    b = out["blocks_out"]
    for key in ("feats", "s", "z", "coords", "cif_md5"):
        out[f"{key}_stable_across_blocks"] = len({tuple(x[key]) for x in b}) == 1
    out["done"] = True
    dump()
    print(json.dumps({k: v for k, v in out.items() if k.endswith("_stable_across_blocks")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
