"""Upstream OpenDDE v2 driver for golden capture (row opendde-v2-ref). CONFIDENTIAL.

Runs the drop's own InferenceRunner (featurizer, model, dumper) on one feature job at one seed,
fp32 on CPU (or CUDA with --device cuda), upstream defaults (N_cycle 10, N_step 200, N_sample 5)
unless overridden. Search steps (MSA/template/RNA-MSA lookups) are skipped: every job carries its alignments as files.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from runner.batch_inference import build_predict_config
from runner.inference import InferenceRunner

UPSTREAM_SHA = "zip:4f3dca1886f2a153d145b2643d5a56d44e5a79bf8297e5fd87b7cd11af45f5a9"
HOME = Path.home() / "conf/opendde-v2"
CKPT = {"rc": HOME / "drop/opendde_v2_rc_bf16.pt", "co": HOME / "drop/opendde_v2_co_rc_bf16.pt"}
INPUTS = HOME / "ref/inputs"
KALIGN = HOME / "ref/tools/kalign/build/src/kalign"  # v3.4.0, built by build_env.sh

# Module classes the port replaces; per-class sampling keeps the pairformer stacks affordable.
DEFAULT_CLASSES = [
    "InputFeatureEmbedder", "RelativePositionEncoding", "TemplateEmbedder", "ConstraintEmbedder",
    "MSAModule", "MSABlock", "OuterProductMean", "MSAPairWeightedAveraging",
    "PairformerStack", "PairformerBlock", "TriangleMultiplicationOutgoing",
    "TriangleMultiplicationIncoming", "TriangleAttention", "Transition",
    "StructuralTokenExpander", "DiffusionConditioning", "DiffusionModule", "AtomAttentionEncoder",
    "AtomAttentionDecoder", "DiffusionTransformer", "DistogramHead", "ConfidenceHead",
]


def job_and_flags(feature: str) -> tuple[dict, dict]:
    job = json.loads((INPUTS / f"{feature}.json").read_text())[0]
    flags = {"use_msa": False, **json.loads((INPUTS / "flags.json").read_text())[feature]}
    if flags.get("use_template"):
        flags["kalign_binary_path"] = str(KALIGN)
    return job, flags


def build(feature: str, ckpt: str, out_dir: Path, device: str = "cpu", dtype: str = "fp32", **sampler) -> tuple[InferenceRunner, dict]:
    """fp32 with the plain torch triangle kernels and TF32 off on every device, so a CUDA golden runs the same
    computation as the CPU one (on CPU upstream's "auto" already resolves to torch and TF32 does not apply).
    dtype="bf16" is upstream's opt-in CUDA autocast (its CLI default is fp32); nothing else changes."""
    job, flags = job_and_flags(feature)
    configs = build_predict_config(
        out_dir=str(out_dir), dtype=dtype, device=device, model_name="opendde_v2",
        load_checkpoint_path=str(CKPT[ckpt]), trimul_kernel="torch", triatt_kernel="torch", enable_tf32=False,
        **sampler, **flags,
    )
    return InferenceRunner(configs), job


def run(rnr: InferenceRunner, job: dict, seed: int) -> dict:
    """End to end: featurize, predict, dump. Returns the raw prediction dict."""
    from opendde.utils.seed import seed_everything

    held = {}
    predict = rnr.predict

    def keep(data):
        held["features"] = data["input_feature_dict"]
        held["pred"] = predict(data)
        return held["pred"]

    rnr.predict = keep
    seed_everything(seed=seed, deterministic=rnr.configs.deterministic)
    rnr.predict_job(job, seed)
    rnr.predict = predict
    return held
