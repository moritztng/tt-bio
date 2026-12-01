"""Card-free: how many seconds of one OpenDDE / OpenDDE v2 prediction are host work outside the fold.

The fold is replaced by a stub that returns tensors of the fold's real shapes (5 samples, the input's atom and token
counts), so everything `predict_one` does before `model.fold` (parse, MSA resolve, featurise) and after it (rank,
CIF + upstream-layout confidence write-out) runs exactly as served. Those two spans are the work a pipelined
serving loop can hide behind the next prediction's device time; the fold's own host dispatch cannot be hidden.

    PYTHONPATH=. python perf/opendde_v2/pipeline/host_split.py --input <k256_5sak.json> --model opendde-v2 --out /tmp/hs
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "mol1" / "fair"))


def fake_fold(feats, n_sample, rec):
    import torch
    n_tok = int(feats["restype"].shape[0])
    n_atom = int(feats["atom_to_token_idx"].shape[0])
    g = torch.Generator().manual_seed(0)
    coords = torch.randn(n_sample, n_atom, 3, generator=g) * 10
    confs = [{"plddt": 0.9, "ptm": 0.8, "iptm": 0.7, "plddt_atom": torch.rand(n_atom, generator=g),
              "pae_logits": torch.randn(n_tok, n_tok, 64, generator=g),
              "pde_logits": torch.randn(n_tok, n_tok, 64, generator=g),
              "plddt_logits": torch.randn(n_atom, 50, generator=g),
              "contact_probs": torch.rand(n_tok, n_tok, generator=g)} for _ in range(n_sample)]
    rec.update(n_tokens=n_tok, n_atoms=n_atom)
    return coords, confs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--model", default="opendde-v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--conformer-table", help="upstream's ccd_table.npz (opendde-v2 reads it beside the checkpoint)")
    ap.add_argument("--msa-dir", help="a frozen MSA cache (as the census passes it); default: an empty one")
    a = ap.parse_args()
    from run import run_config, seeded
    from tt_bio import worker as W

    out = Path(a.out)
    (out / "msa-none").mkdir(parents=True, exist_ok=True)
    ckpt = out / "unused.pt"  # the CLI checks a checkpoint path exists; the stub fold never loads it
    ckpt.touch()
    if a.conformer_table and not (out / "ccd_table.npz").exists():
        (out / "ccd_table.npz").symlink_to(Path(a.conformer_table).resolve())
    cfg, jobs = run_config(a.model, Path(a.input).resolve(), out,
                           ["--recycling_steps", "10", "--sampling_steps", "200", "--diffusion_samples", "5",
                            "--msa_cache_only", "--msa_dir", a.msa_dir or str(out / "msa-none"), "--checkpoint", str(ckpt)])
    W._ensure_local_artifacts(cfg)  # as run.py: the worker resolves template/CCD paths into the config
    state = W._WorkerState("cpu")
    state.model_id = cfg["model"]
    marks = {}

    class Model:
        def fold(self, feats, n_sample, **kw):
            marks["fold_in"] = time.perf_counter()
            r = fake_fold(feats, n_sample, marks)
            marks["fold_out"] = time.perf_counter()
            return r

    state.model = Model()
    for i in range(a.rounds):
        sdir = out / f"r{i}"
        sdir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        state.predict_one(seeded(jobs[0], 101 + i), dict(cfg, seed=101 + i, struct_dir=str(sdir)))
        t1 = time.perf_counter()
        print(json.dumps({"round": i, "input": Path(a.input).name, "model": cfg["model"],
                          "n_tokens": marks["n_tokens"], "n_atoms": marks["n_atoms"],
                          "prep_s": round(marks["fold_in"] - t0, 3), "emit_s": round(t1 - marks["fold_out"], 3),
                          "host_s": round(t1 - t0 - (marks["fold_out"] - marks["fold_in"]), 3)}), flush=True)


if __name__ == "__main__":
    main()
