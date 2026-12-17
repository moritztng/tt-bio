#!/usr/bin/env python3
"""Multi-size + ragged + multi-chain parity & 0-OOM smoke for bzg-kl-conf on Blackhole.

Verifies `need_z=False, need_pdistogram=False` (default fast path) vs `need_z=True, need_pdistogram=True`
across S={256, 300, 384, 512, 768, 1024} (incl. ragged S=300 for seq_pad > 0) and a 2-chain complex
(96+96 aa, diffusion_samples=2). Checks bit-exact coords/plddt/ptm/iptm/pae/pde, finite outputs, and 0 OOM.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    import tt_bio.tenstorrent as T
    from tt_bio import esmfold2 as _E
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    from tt_bio.runtime import seed_everything
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 0, 5, 1
    patch_boltz2_cfg(diffusion_trace=False)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")

    fixture = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"
    seq512 = next(
        l.split(":", 1)[1].strip()
        for l in fixture.read_text().splitlines()
        if l.strip().startswith("sequence:")
    )
    seq1024 = seq512 + seq512
    work = Path(tempfile.mkdtemp(prefix="bzg-kl-conf-smoke-"))

    cfg = dict(
        model="boltz2", fast=False, output_format="cif", recycling_steps=0, sampling_steps=5,
        diffusion_samples=1, seed=0, trace=False, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
        use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
        msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
        msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
        write_pae=False, write_pde=False, write_embeddings=False, method=None,
    )
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-kl-conf-smoke", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model

    cases = [
        ("s256", [seq1024[:256]], 1),
        ("s300_ragged", [seq1024[:300]], 1),
        ("s384", [seq1024[:384]], 1),
        ("s512", [seq1024[:512]], 1),
        ("s552_ragged", [seq1024[:552]], 1),
        ("s678_ragged", [seq1024[:678]], 1),
        ("s768", [seq1024[:768]], 1),
        ("s1024", [seq1024[:1024]], 1),
        ("mc_96x2_samp2", [seq1024[:96], seq1024[96:192]], 2),
    ]

    results = []
    for name, chains, samples in cases:
        t0 = time.perf_counter()
        yaml_lines = ["version: 1", "sequences:"]
        for ci, s in enumerate(chains):
            cid = chr(ord("A") + ci)
            yaml_lines.extend([
                "  - protein:",
                f"      id: {cid}",
                f"      sequence: {s}",
                "      msa: empty",
            ])
        p = work / f"{name}.yaml"
        p.write_text("\n".join(yaml_lines) + "\n")
        feats = to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device)

        model.predict_args["diffusion_samples"] = samples
        model.predict_args["run_confidence_sequentially"] = samples > 1
        model.predict_args["need_z"] = False
        model.predict_args.pop("keys_dict_out", None)
        seed_everything(0)
        o_fast = model.predict_step(feats)
        ttnn.synchronize_device(T.get_device())

        model.predict_args["need_z"] = True
        model.predict_args["keys_dict_out"] = ["pdistogram"]
        seed_everything(0)
        o_ref = model.predict_step(feats)
        ttnn.synchronize_device(T.get_device())

        row = dict(
            case=name,
            tokens=sum(len(s) for s in chains),
            chains=len(chains),
            samples=samples,
            s=round(time.perf_counter() - t0, 2),
            coords_equal=bool(torch.equal(o_fast["coords"], o_ref["coords"])),
            coords_maxdiff=float((o_fast["coords"] - o_ref["coords"]).abs().max().item()),
            plddt_equal=bool(torch.equal(o_fast["plddt"], o_ref["plddt"])),
            ptm_equal=bool(torch.equal(o_fast["ptm"], o_ref["ptm"])),
            iptm_equal=bool(torch.equal(o_fast["iptm"], o_ref["iptm"])),
            pae_equal=bool(torch.equal(o_fast["pae"], o_ref["pae"])),
            pde_equal=bool(torch.equal(o_fast["pde"], o_ref["pde"])),
            complex_pde_diff=float((o_fast["complex_pde"] - o_ref["complex_pde"]).abs().max().item()),
            fast_z_is_none=o_fast["z"] is None,
            finite=bool(torch.isfinite(o_fast["coords"]).all() and torch.isfinite(o_fast["plddt"]).all()),
        )
        print("SMOKE:", json.dumps(row), flush=True)
        assert row["coords_equal"] and row["plddt_equal"] and row["ptm_equal"] and row["iptm_equal"], row
        assert row["pae_equal"] and row["pde_equal"] and row["fast_z_is_none"] and row["finite"], row
        results.append(row)

    out = dict(
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        all_pass=True,
        cases=results,
    )
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print("ALL_SMOKE_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
