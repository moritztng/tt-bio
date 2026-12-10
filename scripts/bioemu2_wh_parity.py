#!/usr/bin/env python3
"""BioEmu-2 WH/BH device parity + phase-breakdown benchmark against CPU fp32 reference."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from tt_bio.bioemu2.data import featurize_chains, write_cif
from tt_bio.bioemu2.model import BioEmu2Device
from tt_bio.bioemu2.reference import BioMoaReference
from tt_bio.bioemu2.sampler import sample_edm, weighted_rigid_align
from tt_bio.bioemu2.weights import load_checkpoint


CHIGNOLIN = "GYDPETGTWG"  # 10 aa -> padded 32 tokens, 77 atoms -> padded 96
UBIQUITIN = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"  # 76 aa -> padded 96 tokens


def _kabsch_rmsd(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> float:
    aligned = weighted_rigid_align(a, b, atom_mask=mask)
    m = mask.bool()
    diff = (aligned - b)[m]
    return float(torch.sqrt((diff * diff).sum(dim=-1).mean()).item())


def _diff_stats(name: str, a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    af = a.float().cpu()
    bf = b.float().cpu()
    d = (af - bf).abs()
    cos = float(
        torch.nn.functional.cosine_similarity(af.reshape(-1), bf.reshape(-1), dim=0).item()
    )
    rel = float(d.max().item() / max(bf.abs().max().item(), 1e-8))
    return {
        "name": name,
        "max_abs": float(d.max().item()),
        "mean_abs": float(d.mean().item()),
        "rel_max": rel,
        "cosine": cos,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default=CHIGNOLIN, help="Protein sequence (default: Chignolin 10 aa)")
    ap.add_argument("--name", default="chignolin")
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--steps", type=int, default=20, help="EDM steps for parity rollout")
    ap.add_argument("--bench-steps", type=int, default=200, help="EDM steps for timed WH rollout")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-cpu-ref", action="store_true")
    ap.add_argument("--host-gather", action="store_true", help="Disable on-device gather for paired A/B")
    ap.add_argument("--no-trace", action="store_true", help="Disable ttnn trace capture for paired A/B")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    sf = featurize_chains([{"type": "protein", "id": "A", "sequence": args.seq}])
    feats = sf.feats
    t_real = sf.num_tokens
    a_real = sf.num_atoms

    print(
        f"[bioemu2_wh_parity] {args.name}: T={t_real} (padded {sf.padded_tokens}), "
        f"A={a_real} (padded {sf.padded_atoms}), recycles={args.recycles}",
        flush=True,
    )

    t0 = time.perf_counter()
    sd, cfg = load_checkpoint()
    t_load_ckpt = time.perf_counter() - t0
    print(f"[bioemu2_wh_parity] loaded checkpoint in {t_load_ckpt:.2f}s", flush=True)

    report: dict = {
        "name": args.name,
        "n_tokens": t_real,
        "n_tokens_padded": sf.padded_tokens,
        "n_atoms": a_real,
        "n_atoms_padded": sf.padded_atoms,
        "recycles": args.recycles,
        "steps_parity": args.steps,
        "bench_steps": args.bench_steps,
        "samples": args.samples,
        "t_load_ckpt_s": round(t_load_ckpt, 3),
    }

    # --- 1. Device model load + warm parity run ---
    t0 = time.perf_counter()
    dev_model = BioEmu2Device(
        sd,
        cfg=cfg,
        on_device_gather=not args.host_gather,
        use_trace=not args.no_trace,
    )
    t_dev_init = time.perf_counter() - t0
    report["on_device_gather"] = not args.host_gather
    report["use_trace"] = bool(dev_model.use_trace)
    report["t_dev_init_s"] = round(t_dev_init, 3)
    print(f"[bioemu2_wh_parity] BioEmu2Device initialized in {t_dev_init:.2f}s", flush=True)

    # Trunk + static context (cold)
    t0 = time.perf_counter()
    dev_ctx = dev_model.compute_trunk_and_context(feats, num_steps_recycle=args.recycles)
    t_trunk_cold = time.perf_counter() - t0
    dev_model.release_context(dev_ctx)
    print(f"[bioemu2_wh_parity] trunk+ctx (cold): {t_trunk_cold:.3f}s", flush=True)

    # Trunk + static context (warm)
    t0 = time.perf_counter()
    dev_ctx = dev_model.compute_trunk_and_context(feats, num_steps_recycle=args.recycles)
    t_trunk_warm = time.perf_counter() - t0
    print(f"[bioemu2_wh_parity] trunk+ctx (warm): {t_trunk_warm:.3f}s", flush=True)

    # Single denoiser step (cold + warm)
    gen = torch.Generator().manual_seed(args.seed)
    x_test = torch.randn((1, sf.padded_atoms, 3), dtype=torch.float32, generator=gen) * 10.0
    sigma_test = torch.tensor([10.0], dtype=torch.float32)

    t0 = time.perf_counter()
    dev_step = dev_model.denoise(dev_ctx, x_test, sigma_test)
    t_step_cold = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(5):
        dev_step = dev_model.denoise(dev_ctx, x_test, sigma_test)
    t_step_warm = (time.perf_counter() - t0) / 5.0
    print(
        f"[bioemu2_wh_parity] denoise step: cold={t_step_cold:.3f}s, warm={t_step_warm:.3f}s "
        f"(200 steps est={t_step_warm * 200:.2f}s)",
        flush=True,
    )

    # Multi-step parity rollout (shared RNG)
    t0 = time.perf_counter()
    dev_coords = sample_edm(
        denoise_fn=lambda x, s: dev_model.denoise(dev_ctx, x, s),
        atom_mask=feats["atom_pad_mask"],
        multiplicity=args.samples,
        num_steps=args.steps,
        step_scale=1.0,
        seed=args.seed,
    )
    t_rollout_parity = time.perf_counter() - t0
    write_cif(dev_coords[0], sf, args.out / f"{args.name}_tt.cif")
    print(f"[bioemu2_wh_parity] {args.steps}-step TT rollout: {t_rollout_parity:.2f}s", flush=True)

    # Full 200-step timed benchmark rollout
    t0 = time.perf_counter()
    dev_coords_200 = sample_edm(
        denoise_fn=lambda x, s: dev_model.denoise(dev_ctx, x, s),
        atom_mask=feats["atom_pad_mask"],
        multiplicity=args.samples,
        num_steps=args.bench_steps,
        step_scale=1.0,
        seed=args.seed,
    )
    t_rollout_bench = time.perf_counter() - t0
    write_cif(dev_coords_200[0], sf, args.out / f"{args.name}_tt_{args.bench_steps}.cif")
    print(
        f"[bioemu2_wh_parity] {args.bench_steps}-step TT rollout: {t_rollout_bench:.2f}s "
        f"(total warm fold={t_trunk_warm + t_rollout_bench:.2f}s)",
        flush=True,
    )

    report["timing"] = {
        "trunk_ctx_cold_s": round(t_trunk_cold, 3),
        "trunk_ctx_warm_s": round(t_trunk_warm, 3),
        "denoise_step_cold_s": round(t_step_cold, 4),
        "denoise_step_warm_s": round(t_step_warm, 4),
        "rollout_parity_s": round(t_rollout_parity, 3),
        "rollout_bench_s": round(t_rollout_bench, 3),
        "total_warm_s": round(t_trunk_warm + t_rollout_bench, 3),
    }

    # --- 2. CPU fp32 reference comparison ---
    if not args.skip_cpu_ref:
        print("[bioemu2_wh_parity] running CPU fp32 reference...", flush=True)
        ref = BioMoaReference(cfg).eval()
        ref.load_state_dict(sd, strict=True)
        with torch.no_grad():
            ref_trunk = ref.compute_trunk_embeddings(feats, num_steps_recycle=args.recycles)
            ref_ctx = ref.compute_static_context(feats, ref_trunk)
            _, ref_step = ref.denoise(ref_ctx, ref_trunk, x_test, sigma_test)
            ref_coords = sample_edm(
                denoise_fn=lambda x, s: ref.denoise(ref_ctx, ref_trunk, x, s)[1],
                atom_mask=feats["atom_pad_mask"],
                multiplicity=args.samples,
                num_steps=args.steps,
                step_scale=1.0,
                seed=args.seed,
            )
        write_cif(ref_coords[0], sf, args.out / f"{args.name}_ref.cif")

        parity = {
            "s_inputs": _diff_stats("s_inputs", dev_ctx.s_inputs[:, :t_real], ref_trunk.s_inputs[:, :t_real]),
            "single": _diff_stats("single", dev_ctx.s_trunk[:, :t_real], ref_trunk.single[:, :t_real]),
            "pair": _diff_stats("pair", dev_ctx.z_trunk[:, :t_real, :t_real], ref_trunk.pair[:, :t_real, :t_real]),
            "denoise_step": _diff_stats("denoise_step", dev_step[:, :a_real], ref_step[:, :a_real]),
            "denoise_step_kabsch_rmsd_A": round(
                _kabsch_rmsd(dev_step, ref_step, feats["atom_pad_mask"]), 5
            ),
            "rollout_kabsch_rmsd_A": round(
                _kabsch_rmsd(dev_coords[:1], ref_coords[:1], feats["atom_pad_mask"]), 5
            ),
        }
        report["parity"] = parity
        print("[bioemu2_wh_parity] PARITY:", json.dumps(parity, indent=2), flush=True)

    dev_model.release_context(dev_ctx)

    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[bioemu2_wh_parity] DONE -> {args.out / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
