"""Card-free profile of what a served fold does on the host before the chip gets its first op: the worker's input
preparation and the engine's own pre-trunk feature work. The model is a stub that stops at `fold`, so no device opens.

    python prep_profile.py OUT --model opendde-v2 --input JOB.json --checkpoint CKPT [--reps 5]     (cwd = the input's directory)
Prints seconds for each rep (the first pays caches a warm worker already holds) and the top functions of the last,
and saves the last rep's feature tensors to OUT/feats.pt so two trees can be compared.
"""
import argparse
import cProfile
import json
import os
import pstats
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "perf"), str(ROOT / "perf/mol1/fair")]


class Stop(Exception):
    pass


class Stub:
    def fold(self, feats, **kw):
        from tt_bio.opendde_data import build_structural_token_features
        from tt_bio.protenix_data import place_ref_conformers
        t0 = time.perf_counter()
        build_structural_token_features(place_ref_conformers(feats, kw.get("seed")))   # OpenDDE.fold's first lines
        self.engine_s = time.perf_counter() - t0
        self.feats = feats
        raise Stop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    os.environ["TT_VISIBLE_DEVICES"] = ""
    import run as fair
    from tt_bio import main as M
    from tt_bio import worker as W
    M.detect_tenstorrent_devices = lambda *_a, **_k: [0]   # the config only; run_config stops before any dispatch
    out = Path(a.out).resolve()
    (out / "msa-none").mkdir(parents=True, exist_ok=True)
    cfg, jobs = fair.run_config(a.model, Path(a.input).resolve(), out,
                                ["--recycling_steps", "10", "--sampling_steps", "200", "--diffusion_samples", "5",
                                 "--msa_cache_only", "--msa_dir", str(out / "msa-none"),
                                 "--checkpoint", str(Path(a.checkpoint).resolve())])
    W._ensure_local_artifacts(cfg)
    state = W._WorkerState("tenstorrent")
    state.model = Stub()
    state.bind_run("prep", cfg)
    prof = None
    for i in range(a.reps):
        prof = cProfile.Profile() if i == a.reps - 1 else None
        t0 = time.perf_counter()
        try:
            if prof:
                prof.enable()
            state.fold_one(fair.seeded(jobs[0], 101 + i), dict(cfg, seed=101 + i, struct_dir=str(out)))
        except Stop:
            pass
        finally:
            if prof:
                prof.disable()
        dt = time.perf_counter() - t0
        print(json.dumps({"rep": i, "prep_s": round(dt, 3), "engine_pre_trunk_s": round(state.model.engine_s, 3),
                          "load": round(os.getloadavg()[0], 1), "profiled": bool(prof)}), flush=True)
    import torch
    torch.save({k: v for k, v in state.model.feats.items() if torch.is_tensor(v)}, out / "feats.pt")   # last rep's
    pstats.Stats(prof).sort_stats("cumulative").print_stats(45)


if __name__ == "__main__":
    main()
