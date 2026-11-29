"""A design must not depend on the batch it rode in: design k run in two different batches at one width.

Batch A is designs first..first+W-1, batch B is designs first+W-1..first+2W-2, so design first+W-1 is the last row of
A and row 0 of B with W-1 different batch mates. Per-design rng (`sampler.DesignRng`) gives it the same noise in both.
Its digest (`DesignOutput.digests`) must be the same, and the largest coordinate difference is reported either way.

    TT_VISIBLE_DEVICES=<chip> python perf/rfd4/bhbatch/mates.py --spec <yaml> --weights <bundle> --width 4 --out <json>
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tt_bio.main import ensure_p300_mesh_descriptor

ensure_p300_mesh_descriptor()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from tt_bio import rfd4
    from tt_bio.rfd4 import engine as E

    out = Path(a.out)
    engine = E.DesignEngine(a.weights, recipe="thinking_medium")
    engine.max_parallel_samples = a.width
    ex = rfd4.prepare_examples(a.spec, out.parent / (out.stem + "-inputs"))[0]
    features, _ = rfd4.featurize(ex.cif, seed=a.seed)
    w = a.width
    run = lambda first: engine.design(features, num_designs=w, nsteps=engine.spec.nsteps, seed=a.seed,  # noqa: E731
                                      first=first, rng="per_design")
    oa, ob, oa2 = run(0), run(w - 1), run(0)
    same = oa.digests()[w - 1] == ob.digests()[0]
    row = {"width": w, "width_achieved": engine.chunk_width, "design": w - 1,
           "same_digest_across_batches": same,
           "max_abs_nm": float((oa.coords_nm[w - 1] - ob.coords_nm[0]).abs().max()),
           "rerun_same_batch_identical": oa.digests() == oa2.digests(),
           "levers": os.environ.get("TT_BIO_LEVERS")}
    out.write_text(json.dumps(row, indent=1))
    print(json.dumps(row), flush=True)
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
