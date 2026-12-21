#!/usr/bin/env python3
"""Verify Wormhole 12 GiB DRAM safety (B=1 up to 1536 tokens) and fold_many B=4 parity/speed."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch


def _make_synth_feats(template_feats, n_tok: int):
    """Clone real template feats and tile/crop token axis to `n_tok` for DRAM headroom checks."""
    out = {}
    old_nt = int(template_feats["atom_to_token_idx"].max()) + 1
    if n_tok == old_nt:
        return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in template_feats.items()}
    # Build synthetic residue indices repeating the real template's per-token structure
    a2t = template_feats["atom_to_token_idx"]
    counts = torch.bincount(a2t.long(), minlength=old_nt)
    rep = (n_tok + old_nt - 1) // old_nt
    new_counts = counts.repeat(rep)[:n_tok]
    tok_src = torch.arange(old_nt).repeat(rep)[:n_tok]
    atom_src = torch.cat([torch.where(a2t.long() == t)[0] for t in tok_src.tolist()], dim=0)
    new_a2t = torch.repeat_interleave(torch.arange(n_tok, dtype=a2t.dtype), new_counts)
    new_na = int(new_a2t.shape[0])
    old_na = int(a2t.shape[0])
    for k, v in template_feats.items():
        if not torch.is_tensor(v):
            out[k] = v
        elif k == "atom_to_token_idx":
            out[k] = new_a2t.to(v.dtype)
        elif k == "token_bonds":
            if v.ndim >= 2 and v.shape[0] == old_nt and v.shape[1] == old_nt:
                out[k] = v[tok_src][:, tok_src].contiguous()
            else:
                out[k] = v.clone()
        elif k in ("msa", "has_deletion", "deletion_value", "msa_mask", "extra_msa",
                   "extra_has_deletion", "extra_deletion_value", "extra_msa_mask"):
            if v.ndim >= 2 and v.shape[1] == old_nt:
                out[k] = v[:, tok_src].contiguous()
            else:
                out[k] = v.clone()
        elif k.startswith("template_") and v.ndim >= 3 and v.shape[1] == old_nt:
            t = v[:, tok_src]
            if t.shape[2] == old_nt:
                t = t[:, :, tok_src]
            out[k] = t.contiguous()
        elif k in ("ref_element", "ref_atom_name_chars", "ref_pos", "ref_charge",
                   "ref_mask", "ref_space_uid", "atom_pad_mask", "atom_resolved_mask",
                   "atom_to_token_idx", "ref_atom_to_token"):
            out[k] = v[atom_src].contiguous() if v.shape[0] == old_na else v.clone()
        elif v.ndim >= 2 and v.shape[0] == old_nt and v.shape[1] == old_nt:
            out[k] = v[tok_src][:, tok_src].contiguous()
        elif v.ndim >= 1 and v.shape[0] == old_nt:
            out[k] = v[tok_src].contiguous()
        elif v.ndim >= 2 and v.shape[0] == 1 and v.shape[1] == old_nt:
            t = v[:, tok_src]
            if v.ndim >= 3 and v.shape[2] == old_nt:
                t = t[:, :, tok_src]
            out[k] = t.contiguous()
        elif v.ndim >= 1 and v.shape[0] == old_na:
            out[k] = v[atom_src].contiguous()
        elif v.ndim >= 2 and v.shape[1] == old_na:
            out[k] = v[:, atom_src].contiguous()
        elif v.ndim >= 2 and v.shape[1] == old_nt and k not in ("msa_paired",):
            t = v[:, tok_src]
            if v.ndim >= 3 and v.shape[2] == old_nt:
                t = t[:, :, tok_src]
            out[k] = t.contiguous()
        else:
            out[k] = v.clone()
    return out


def _kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    """Rigid-body aligned RMSD (Angstrom) in fp64."""
    p = np.asarray(a, dtype=np.float64)
    q = np.asarray(b, dtype=np.float64)
    p = p - p.mean(axis=0, keepdims=True)
    q = q - q.mean(axis=0, keepdims=True)
    h = p.T @ q
    u, _s, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    aligned = p @ r.T
    return float(np.sqrt(np.mean(np.sum((aligned - q) ** 2, axis=-1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--chip", required=True, type=int)
    ap.add_argument("--model", required=True, choices=("mol1", "opendde-v2"))
    ap.add_argument("--input", default="9TH6_512")
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--levers", default=None)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--cycles", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4, help="fold_many batch size at base input")
    ap.add_argument("--sizes", default="256,512,768,1024,1280,1536", help="comma-separated DRAM token ladder (empty=skip)")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--skip-batch", action="store_true")
    a = ap.parse_args()

    tree = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(tree))
    os.environ["TT_VISIBLE_DEVICES"] = str(a.chip)
    if a.levers:
        os.environ["TT_BIO_LEVERS"] = a.levers

    import ttnn
    from tt_bio import main as M, worker as W, tenstorrent as T

    yaml_path = a.data / "inputs" / f"{a.input}.yaml"
    msa_dir = a.data / "msa"
    captured = {}

    class _Stop(Exception):
        pass

    def _grab(*args, **kw):
        captured["payload"] = args[1] if isinstance(args[0], str) else args[0]
        raise _Stop()

    M._dispatch_run = _grab
    M._dispatch_to_controller = _grab
    argv = [
        "predict", str(yaml_path), "--model", a.model,
        "--diffusion_samples", "1",
        "--accelerator", "tenstorrent", "--output_format", "cif",
        "--msa_dir", str(msa_dir), "--msa_cache_only",
        "--out_dir", str(a.out / "cli"),
    ]
    if a.fast:
        argv.append("--fast")
    try:
        M.cli.main(argv, standalone_mode=False)
    except _Stop:
        pass
    job_cfg = dict(captured["payload"]["config"])
    W._ensure_local_artifacts(job_cfg)
    job_cfg["seed"] = a.seed
    job_cfg["write_coords"] = False
    job_cfg["fast"] = a.fast
    state = W._WorkerState("tenstorrent")
    W.protenix_open(job_cfg)
    state.load_model(job_cfg)
    state.bind_run("dram_batch", job_cfg)
    model = state.model
    dev = model.dev

    def dram_mb():
        mv = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
        used = (int(mv.total_bytes_per_bank) - int(mv.total_bytes_free_per_bank)) * int(mv.num_banks)
        total = int(mv.total_bytes_per_bank) * int(mv.num_banks)
        return round(used / (1 << 20), 1), round(total / (1 << 20), 1)

    if a.model == "opendde-v2":
        from tt_bio.main import _read_bio_bonds, _read_bio_chains
        from tt_bio.opendde_v2.io import opendde_v2_features
        from tt_bio.protenix_data import build_complex_features
        from tt_bio.worker import _build_chain_specs, _paired_a3ms, _left_to_search, _protein
        chains = _read_bio_chains(yaml_path)
        bonds = _read_bio_bonds(yaml_path, chains)
        left = _left_to_search(yaml_path, chains)
        chain_specs = _build_chain_specs(chains, msa_dir, job_cfg, protein_only=False)
        paired_a3ms = _paired_a3ms(yaml_path, chains, msa_dir, job_cfg) if _protein(left) else None
        feats = build_complex_features(
            chain_specs,
            mol_dir=job_cfg.get("mol_dir"),
            chain_ids=[cid for cid, _s, _sp, _mt, _mods in chains],
            bonds=bonds,
            paired_a3ms=paired_a3ms,
            modifications=[mods for *_x, mods in chains],
            template_all_gap=True,
        )
        opendde_v2_features(feats)
    else:
        feats, _chains, _specs = state._protenix_inputs(yaml_path, job_cfg)

    report = {
        "model": a.model,
        "input": a.input,
        "fast": a.fast,
        "levers": a.levers,
        "dram_before_mb": dram_mb(),
        "batch": None,
        "sizes": [],
    }
    a.out.mkdir(parents=True, exist_ok=True)
    out_json = a.out / "report.json"

    def save():
        out_json.write_text(json.dumps(report, indent=2) + "\n")

    if not a.skip_batch and a.batch > 1:
        B = a.batch
        seeds = [a.seed + i for i in range(B)]
        # B=1 reference (member 0)
        t0 = time.perf_counter()
        c_b1, cf_b1 = model.fold(feats, n_step=a.steps, n_cycles=a.cycles, seed=seeds[0],
                                 n_sample=1, return_confidence=True)
        ttnn.synchronize_device(dev)
        b1_cold_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        c_b1, cf_b1 = model.fold(feats, n_step=a.steps, n_cycles=a.cycles, seed=seeds[0],
                                 n_sample=1, return_confidence=True)
        ttnn.synchronize_device(dev)
        b1_warm_s = time.perf_counter() - t0

        # fold_many B
        feats_b = [feats] * B
        t0 = time.perf_counter()
        cs_b, cfs_cb = model.fold_many(feats_b, n_step=a.steps, n_cycles=a.cycles, seed=seeds,
                                       return_confidence=True, confidence_later=True)
        cfs_b = cfs_cb()
        ttnn.synchronize_device(dev)
        bm_cold_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        cs_b, cfs_cb = model.fold_many(feats_b, n_step=a.steps, n_cycles=a.cycles, seed=seeds,
                                       return_confidence=True, confidence_later=True)
        cfs_b = cfs_cb()
        ttnn.synchronize_device(dev)
        bm_warm_s = time.perf_counter() - t0

        ref_c = c_b1[0].float().cpu().numpy()
        b0_c = cs_b[0][0].float().cpu().numpy()
        max_abs = float(np.max(np.abs(ref_c - b0_c)))
        rms = float(np.sqrt(np.mean((ref_c - b0_c) ** 2)))
        kabsch = _kabsch_rmsd(ref_c, b0_c)
        finite = all(bool(torch.isfinite(x).all()) for x in cs_b)
        report["batch"] = {
            "B": B,
            "b1_cold_s": round(b1_cold_s, 3),
            "b1_warm_s": round(b1_warm_s, 3),
            "bm_cold_s": round(bm_cold_s, 3),
            "bm_warm_s": round(bm_warm_s, 3),
            "per_fold_b1_s": round(b1_warm_s, 3),
            "per_fold_bm_s": round(bm_warm_s / B, 3),
            "speedup": round((b1_warm_s * B) / bm_warm_s, 3) if bm_warm_s > 0 else None,
            "b0_max_abs_A": round(max_abs, 5),
            "b0_rms_A": round(rms, 5),
            "b0_kabsch_A": round(kabsch, 5),
            "finite": finite,
            "plddt_b1": float(cf_b1["plddt"]) if isinstance(cf_b1, dict) else float(cf_b1[0]["plddt"]),
            "plddt_b0": float(cfs_b[0]["plddt"]),
            "dram_after_mb": dram_mb(),
        }
        save()
        print("BATCH:", json.dumps(report["batch"]), flush=True)

    sizes = [int(x) for x in a.sizes.split(",") if x.strip()]
    for sz in sizes:
        entry = {"tokens": sz, "ok": False, "err": None}
        try:
            f_sz = _make_synth_feats(feats, sz)
            t0 = time.perf_counter()
            c_sz, cf_sz = model.fold(f_sz, n_step=min(a.steps, 20), n_cycles=min(a.cycles, 2),
                                     seed=a.seed, n_sample=1, return_confidence=True)
            ttnn.synchronize_device(dev)
            dt = time.perf_counter() - t0
            entry.update({
                "ok": bool(torch.isfinite(c_sz).all()),
                "wall_s": round(dt, 3),
                "dram_after_mb": dram_mb(),
                "plddt": float(cf_sz["plddt"]) if isinstance(cf_sz, dict) else float(cf_sz[0]["plddt"]),
            })
        except Exception as exc:
            entry["err"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            entry["dram_after_mb"] = dram_mb()
        report["sizes"].append(entry)
        save()
        print(f"SIZE {sz}:", json.dumps(entry), flush=True)


if __name__ == "__main__":
    main()
