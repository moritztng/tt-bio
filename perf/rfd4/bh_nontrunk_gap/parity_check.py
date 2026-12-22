"""Parity and micro-benchmark for Phase 2 fixes (`cond_b1` dedup + `ae_fast_decoder`).

Checks on real released RFD4 weights:
1. CPU `FlowNetwork._conditioning` at `b=1` (dedup) vs `b=B` (legacy) on `512 b4`, `256 b32`, `128 b128`:
   max abs diff, stride(0), and wall ms/call.
2. Device `RFD4AutoEncoder` decoder with `fast_decoder=False` vs `fast_decoder=True` on identical
   random latent batches (`512 b4`, `256 b32`, `128 b128`): coords RMSD (A), max abs diff, residue
   argmax agreement, finiteness, and warm decode ms/batch + ms/design.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tt_bio.main import ensure_p300_mesh_descriptor

ensure_p300_mesh_descriptor()


def check_cond_b1(glue, inp_dir: Path, out_dir: Path) -> list[dict]:
    from tt_bio import rfd4
    from tt_bio.rfd4 import engine as E, network as N

    results = []
    for spec, b in [("pdl1-512.yaml", 4), ("pdl1-256.yaml", 32), ("pdl1-128.yaml", 128)]:
        ex = rfd4.prepare_examples(str(inp_dir / spec), str(out_dir / f"inputs_{b}"))[0]
        feats, _ = rfd4.featurize(ex.cif, seed=1000)
        batch = E.preprocess(feats)
        n_tok = int(batch["padding_mask"].shape[1])

        class _T:
            builds_pair = True

        net = N.FlowNetwork(glue, _T(), batch, condition_on_recycle_remaining=True)
        net._like = torch.zeros((1, 0, 3), dtype=torch.float32)

        t_dict = {"bb_ca": 0.37, "local_latents": 0.61}
        # Warm once
        net._conditioned.clear()
        conds_new, mod_new = net._conditioning(t_dict, depth=3, n_designs=b)
        # Time b1 dedup (10 calls)
        t0 = time.perf_counter()
        for _ in range(10):
            net._conditioned.clear()
            conds_new, mod_new = net._conditioning(t_dict, depth=3, n_designs=b)
        ms_b1 = 1e3 * (time.perf_counter() - t0) / 10

        # Legacy b=B computation directly
        t0 = time.perf_counter()
        b_full = net._step_batch(t_dict, b)
        b_full["x_t"] = {"bb_ca": torch.zeros((b, 0, 3), dtype=torch.float32)}
        with torch.no_grad():
            c0 = glue.conditioning(b_full, None)
            conds_old = [c0, glue.conditioning(b_full, 1), glue.conditioning(b_full, 0)]
            mod_old = glue.pair_split.modulation(b_full)
        ms_old = 1e3 * (time.perf_counter() - t0)

        max_c = max(float((a - o).abs().max()) for a, o in zip(conds_new, conds_old))
        max_g = float((mod_new[0] - mod_old[0]).abs().max())
        max_b = float((mod_new[1] - mod_old[1]).abs().max())
        rec = {
            "shape": f"{n_tok}_b{b}",
            "ms_b1": round(ms_b1, 3),
            "ms_legacy": round(ms_old, 3),
            "speedup": round(ms_old / max(ms_b1, 1e-6), 2),
            "max_cond_diff": max_c,
            "max_gamma_diff": max_g,
            "max_beta_diff": max_b,
            "stride0_cond": int(conds_new[0].stride(0)),
            "stride0_gamma": int(mod_new[0].stride(0)),
            "ok": max_c <= 1e-4 and max_g <= 1e-4 and max_b <= 1e-4,
        }
        results.append(rec)
        print("COND_B1", json.dumps(rec), flush=True)
    return results


def _make_ae_batch(b: int, n: int, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "padding_mask": torch.ones((b, n), dtype=torch.bool),
        "is_in_context_conditioning": torch.zeros((b, n), dtype=torch.bool),
        "supports_local_latent": torch.ones((b, n), dtype=torch.bool),
        "token_type": torch.zeros((b, n), dtype=torch.long),
        "coors_nm": torch.randn((b, n, 37, 3), generator=g) * 0.5,
        "atom_mask": torch.ones((b, n, 37), dtype=torch.bool),
        "x_t": {
            "bb_ca": torch.randn((b, n, 3), generator=g) * 0.5,
            "local_latents": torch.randn((b, n, 32), generator=g) * 0.5,
        },
        "bb_ca_nm": torch.randn((b, n, 3), generator=g) * 0.5,
        "local_latents": torch.randn((b, n, 32), generator=g) * 0.5,
        "condition_sequence_1_residue": torch.full((b, n), 146, dtype=torch.long),
    }


def check_ae_decoder(ae_sd: dict, tab: dict) -> list[dict]:
    from tt_bio.rfd4 import ae_fold as AF
    from tt_bio.rfd4.autoencoder import RFD4AutoEncoder

    # Fix mask_token index from tables.
    mask_tok = int(tab["mask_token"])
    ae_ref = RFD4AutoEncoder(ae_sd, parts=("decoder",), fast_decoder=False)
    ae_fast = RFD4AutoEncoder(ae_sd, parts=("decoder",), fast_decoder=True)

    results = []
    for n, b in [(512, 4), (256, 32), (128, 128)]:
        batch = _make_ae_batch(b, n, seed=123)
        batch["condition_sequence_1_residue"].fill_(mask_tok)
        attend, emit = AF.ae_masks(batch)
        feats = AF.decoder_features(batch, ae_ref.folded["decoder"]["emb"], mask_tok)

        # Warm both (compile)
        _ = ae_ref.dev["decoder"](feats, attend)
        _ = ae_fast.dev["decoder"](feats, attend)

        t0 = time.perf_counter()
        out_ref = ae_ref.dev["decoder"](feats, attend)
        s_ref = time.perf_counter() - t0

        t0 = time.perf_counter()
        out_fast = ae_fast.dev["decoder"](feats, attend)
        s_fast = time.perf_counter() - t0

        finite = bool(torch.isfinite(out_fast).all())
        diff = (out_fast - out_ref).abs()
        max_abs = float(diff.max())
        # Decode heads slices: logits (0..147), coords (147..258), presence (258..295)
        l0, l1 = AF.HEAD_SLICES["logits"]
        c0, c1 = AF.HEAD_SLICES["coords"]
        agree = float((out_ref[..., l0:l1].argmax(-1) == out_fast[..., l0:l1].argmax(-1)).float().mean())
        dc = (out_fast[..., c0:c1] - out_ref[..., c0:c1]).reshape(b, n, 37, 3) * 10.0  # nm -> A
        coord_rmsd_a = float(dc.pow(2).sum(-1).mean().sqrt())
        x = out_ref.reshape(-1).double()
        y = out_fast.reshape(-1).double()
        pcc = float(((x - x.mean()) * (y - y.mean())).sum() / (
            (x - x.mean()).norm() * (y - y.mean()).norm() + 1e-12
        ))
        rec = {
            "shape": f"{n}_b{b}",
            "ref_s": round(s_ref, 4),
            "fast_s": round(s_fast, 4),
            "speedup": round(s_ref / max(s_fast, 1e-6), 3),
            "ref_ms_per_design": round(1e3 * s_ref / b, 2),
            "fast_ms_per_design": round(1e3 * s_fast / b, 2),
            "save_ms_per_design": round(1e3 * (s_ref - s_fast) / b, 2),
            "finite": finite,
            "pcc": round(pcc, 7),
            "max_abs": round(max_abs, 5),
            "coord_rmsd_a": round(coord_rmsd_a, 5),
            "logit_argmax_agree": round(agree, 6),
            "ok": finite and pcc >= 0.999 and coord_rmsd_a < 0.05 and agree >= 0.99,
        }
        results.append(rec)
        print("AE_DEC", json.dumps(rec), flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from tt_bio.rfd4 import ae_fold as AF, network as N

    state, cfg = N.load_checkpoint(a.weights)
    glue = N.FlowGlue(state, cfg)
    cond_res = check_cond_b1(glue, Path(a.inp), out)
    ae_res = check_ae_decoder(N._sub(state, "autoencoder."), AF.tables())

    summary = {"cond_b1": cond_res, "ae_decoder": ae_res, "all_ok": all(r["ok"] for r in cond_res + ae_res)}
    (out / "parity.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("PARITY_ALL_OK", summary["all_ok"], flush=True)
    if not summary["all_ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
