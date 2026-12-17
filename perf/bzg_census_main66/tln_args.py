#!/usr/bin/env python3
"""What shape does the fold actually call `triatt_ln` with?

The isolated bench (`perf/spd_m_protenix/tl_attr.py --n 512 --c 128 --heads 1`) times the production
config at 1.200 ms/call at 1350 MHz; the in-fold burn of the same site reads 0.4997 ms/call at
1175 MHz, which is below that bench's own DRAM floor. One of the two is not the fold's call. This
prints every distinct `(x, w, outputs)` signature the trunk hands `triatt_ln._launch`, with a call
count, from one real fold.

    TT_VISIBLE_DEVICES=<chip> python perf/bzg_census_main66/tln_args.py --out args.json [--batch 1]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if "sequence:" in line:
            return line.split("sequence:")[1].strip()
    raise SystemExit(f"no sequence in {path}")


def sig(t):
    try:
        import ttnn
        if not isinstance(t, ttnn.Tensor):
            return None
        return (f"{list(t.padded_shape)} {t.dtype} {t.layout} "
                f"{t.memory_config().buffer_type}").replace("DataType.", "").replace("Layout.", "")
    except Exception as exc:
        return f"?{type(exc).__name__}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    import tt_bio.triatt_ln as TL
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")

    seen: dict[str, int] = {}
    _launch = TL._launch

    def wrap(x, w, ln_w, ln_b, outs, grid, ckc, eps, H, MT, tag, plan, cols=None, hm=0):
        key = json.dumps(dict(x=sig(x), w=sig(w), outs=[sig(o) for o in outs], grid=list(grid), H=H, MT=MT,
                              tag=tag, plan=list(plan), cols=list(cols or ()), hm=hm,
                              ckc=[str(c) for c in ckc]))
        seen[key] = seen.get(key, 0) + 1
        return _launch(x, w, ln_w, ln_b, outs, grid, ckc, eps, H, MT, tag, plan, cols=cols, hm=hm)

    TL._launch = wrap

    work = Path(tempfile.mkdtemp(prefix="bzg-tlnargs-"))
    seq = _sequence(FIXTURE)
    paths = []
    for i in range(a.batch):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                     f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n")
        paths.append(p)
    cfg = dict(
        model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
        diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
        use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
        msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
        msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
        write_pae=False, write_pde=False, write_embeddings=False, method=None,
    )
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-tln-args", cfg)
    state.pfn = lambda *x, **k: None
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]
    torch.manual_seed(0)
    with state._maybe_ref_bf16():
        state.model.predict_many(batches)
    TL._launch = _launch

    rows = sorted(({"calls_per_fold": n / a.batch, **json.loads(k)} for k, n in seen.items()),
                  key=lambda r: -r["calls_per_fold"])
    out = dict(chip=os.environ.get("TT_VISIBLE_DEVICES"), B=a.batch, distinct=len(rows),
               total_calls_per_fold=sum(r["calls_per_fold"] for r in rows), rows=rows)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    for r in rows:
        print(json.dumps(r), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
