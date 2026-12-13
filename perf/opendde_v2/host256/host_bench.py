"""Host side of one prediction with the device fold stubbed out, per stage, for two model ids on one input.

Everything `_WorkerState.predict_one` does on the host before and after `model.fold` runs for real (input read,
featurize, the opendde-v2 feature rewrite, ranking, CIF writing, the upstream output layout); the fold returns
coordinates and confidence logits of the right shapes, and the confidence post-process runs on them as the engine
does. So the difference between two models here is host work only one of them pays, with no card and no device time.

usage: python host_bench.py OUT INPUT_JSON --models opendde opendde-v2 --reps 3 [--checkpoint CKPT]
       (cwd = the input's directory, so its precomputed_msa_dir resolves; TT_BIO_OPENDDE_V2_CONFORMERS set for v2)
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "perf/mol1/fair")]

import torch  # noqa: E402

T = defaultdict(float)


def timed(mod, name, key=None):
    fn = getattr(mod, name)

    def wrap(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            T[key or name] += time.perf_counter() - t0
    setattr(mod, name, wrap)


class StubFold:
    """`model.fold`'s return value for these features: n_sample coordinate sets and confidence dicts built by the
    engine's own `ConfidenceHead._postprocess` from random logits (keep_logits as the worker asks)."""

    def __init__(self, c_bins=64, plddt_bins=50):
        from tt_bio.protenix import ConfidenceHead
        self.head = object.__new__(ConfidenceHead)
        self.c_bins, self.p_bins = c_bins, plddt_bins

    def fold(self, feats, *, n_sample=1, seed=None, return_logits=False, **_kw):
        g = torch.Generator().manual_seed(0 if seed is None else seed)
        n_tok, n_atom = int(feats["restype"].shape[0]), int(feats["atom_to_token_idx"].shape[0])
        coords = torch.randn(n_sample, n_atom, 3, generator=g) * 10
        t0 = time.perf_counter()
        confs = []
        for _ in range(n_sample):
            pae = torch.randn(n_tok, n_tok, self.c_bins, generator=g)
            pde = torch.randn(n_tok, n_tok, self.c_bins, generator=g)
            pl = torch.randn(n_atom, self.p_bins, generator=g)
            confs.append(self.head._postprocess(pae, pde, pl, feats, return_logits))
        if return_logits:
            from tt_bio.protenix_output import contact_probs
            d = torch.randn(n_tok, n_tok, self.c_bins, generator=g)
            contact = contact_probs(d + d.transpose(0, 1))
            for c in confs:
                c["contact_probs"] = contact
        T["confidence_postprocess"] += time.perf_counter() - t0
        return coords, (confs[0] if n_sample == 1 else confs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("input")
    ap.add_argument("--models", nargs="+", default=["opendde", "opendde-v2"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--checkpoint")
    a = ap.parse_args()

    import run as fair
    from tt_bio import worker as W
    from tt_bio import protenix_data as PD
    from tt_bio import protenix_output as PO
    from tt_bio.opendde_v2 import io as KIO

    timed(PD, "build_complex_features")
    timed(KIO, "opendde_v2_features")
    timed(W, "_write_upstream_layout")
    timed(W, "_conformer_table")
    timed(PO, "summarize", "upstream.summarize")
    timed(PO, "write", "upstream.write")
    timed(W._WorkerState, "_protenix_emit")
    import tt_bio.main as M
    timed(M, "_write_protenix_structure")

    out = Path(a.out).resolve()
    rows = []
    for model in a.models:
        mo = out / model
        extra = ["--msa_cache_only", "--msa_dir", str(mo / "msa"), "--diffusion_samples", str(a.samples)]
        if model == "opendde-v2":
            extra += ["--checkpoint", a.checkpoint]
        (mo / "msa").mkdir(parents=True, exist_ok=True)
        cfg, jobs = fair.run_config(model, Path(a.input).resolve(), mo, extra)
        if model == "opendde-v2":
            cfg["opendde_ckpt"] = a.checkpoint
        W._ensure_local_artifacts(cfg)
        state = W._WorkerState("tenstorrent")
        state.model = StubFold()
        for r in range(a.reps):
            T.clear()
            sdir = mo / f"r{r}"
            sdir.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            state.predict_one(fair.seeded(jobs[0], 101 + r), dict(cfg, seed=101 + r, struct_dir=str(sdir)))
            wall = time.perf_counter() - t0
            row = {"model": model, "rep": r, "host_wall_s": round(wall, 3),
                   **{k: round(v, 3) for k, v in sorted(T.items())}}
            rows.append(row)
            print(json.dumps(row), flush=True)
    (out / "host_bench.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
