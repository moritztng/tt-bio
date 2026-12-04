"""Unit tests for inference-only EMA checkpoint export and MetricsLogger cond_grad_norms."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file as save_np
from safetensors.torch import load_file as load_pt

from tt_bio.rfd4.network import apply_training_checkpoint
from tt_bio.train.checkpoint import export_ema_inference_checkpoint
from tt_bio.train.rfd4_data import MetricsLogger


def _write_synthetic_training_ckpt(path: Path, *, with_ema: bool = True, with_cond: bool = False) -> None:
    rng = np.random.default_rng(7)
    tensors = {}
    for name, shape in [
        ("nn.proj.weight", (64, 64)),
        ("glue.bias", (64,)),
    ]:
        master = rng.standard_normal(shape).astype(np.float32)
        tensors[f"master|{name}"] = master
        tensors[f"exp_avg|{name}"] = rng.standard_normal(shape).astype(np.float32)
        tensors[f"exp_avg_sq|{name}"] = np.abs(rng.standard_normal(shape)).astype(np.float32)
        if with_ema:
            tensors[f"ema_shadow|{name}"] = (master * 0.5 + 1.0).astype(np.float32)

    if with_cond:
        tensors["master|cond.charge.weight"] = np.full((16, 1), 0.25, dtype=np.float32)
        tensors["exp_avg|cond.charge.weight"] = np.zeros((16, 1), dtype=np.float32)
        if with_ema:
            tensors["ema_shadow|cond.charge.weight"] = np.full((16, 1), 0.75, dtype=np.float32)

    metadata = {
        "tt_bio_adapter": "1",
        "optimizer": json.dumps({"lr": 1e-4, "host": "sc16-bh-glx-45"}),
        "meta": json.dumps({
            "step": 250,
            "metric": "loss",
            "score": 0.42,
            "provenance": {
                "host": "10.82.97.45",
                "cwd": "/home/ttuser/secret-colleague-dir",
                "user": "ttuser",
            },
        }),
    }
    save_np(tensors, str(path), metadata=metadata)


def _read_header(path: Path) -> dict:
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        return json.loads(fh.read(n))


def test_export_ema_bf16_strips_optimizer_and_sensitive_meta(tmp_path: Path):
    src = tmp_path / "adapter-00000250.safetensors"
    dst = tmp_path / "ema-infer-00000250.safetensors"
    _write_synthetic_training_ckpt(src, with_ema=True)

    info = export_ema_inference_checkpoint(src, dst, dtype="bf16")
    assert dst.is_file()
    assert info["dtype"] == "bf16"
    assert info["n_tensors"] == 2
    assert info["n_ema_tensors"] == 2
    assert info["step"] == 250
    # 4 fp32 tensor families (master, exp_avg, exp_avg_sq, ema_shadow) -> 1 bf16 master => ~8x smaller.
    assert info["dst_bytes"] < info["src_bytes"] / 5.0

    # Header has zero sensitive provenance / optimizer metadata.
    hdr = _read_header(dst)
    md = hdr["__metadata__"]
    md_text = json.dumps(md)
    for forbidden in ("10.82.97.45", "ttuser", "sc16-bh-glx-45", "/home/ttuser", "optimizer", "provenance"):
        assert forbidden not in md_text
    assert md["tt_bio_ema_infer"] == "1"
    assert md["ema_source"] == "ema_shadow"

    # Tensors are EMA values in bf16, and no optimizer keys remain.
    out = load_pt(str(dst))
    assert set(out) == {"master|nn.proj.weight", "master|glue.bias"}
    assert out["master|nn.proj.weight"].dtype == torch.bfloat16
    orig = load_pt(str(src))
    expected_ema = orig["ema_shadow|nn.proj.weight"].to(torch.bfloat16)
    assert torch.equal(out["master|nn.proj.weight"], expected_ema)


def test_export_ema_loadable_by_apply_training_checkpoint(tmp_path: Path):
    src = tmp_path / "adapter-00000250.safetensors"
    dst = tmp_path / "ema-infer-00000250.safetensors"
    _write_synthetic_training_ckpt(src, with_ema=True)
    export_ema_inference_checkpoint(src, dst, dtype="fp32")

    base_state = {
        "nn.proj.weight": torch.zeros((64, 64), dtype=torch.float32),
        "nn.bias": torch.zeros((64,), dtype=torch.float32),
        "autoencoder.keep": torch.ones((4,), dtype=torch.float32),
    }
    config = {"nn": {"token_dim": 64, "pair_repr_dim": 32, "dim_cond": 16}}
    merged, cond_reg = apply_training_checkpoint(base_state, config, dst, use_ema=True)
    assert cond_reg is None
    orig = load_pt(str(src))
    assert torch.allclose(merged["nn.proj.weight"], orig["ema_shadow|nn.proj.weight"])
    assert torch.allclose(merged["nn.bias"], orig["ema_shadow|glue.bias"])
    assert torch.equal(merged["autoencoder.keep"], base_state["autoencoder.keep"])


def test_export_falls_back_to_master_when_no_ema(tmp_path: Path):
    src = tmp_path / "adapter-00000010.safetensors"
    dst = tmp_path / "ema-infer-00000010.safetensors"
    _write_synthetic_training_ckpt(src, with_ema=False)

    info = export_ema_inference_checkpoint(src, dst, dtype="fp32")
    assert info["n_ema_tensors"] == 0
    hdr = _read_header(dst)
    assert hdr["__metadata__"]["ema_source"] == "master"
    orig = load_pt(str(src))
    out = load_pt(str(dst))
    assert torch.allclose(out["master|nn.proj.weight"], orig["master|nn.proj.weight"])


def test_export_rejects_invalid_dtype(tmp_path: Path):
    src = tmp_path / "adapter-00000010.safetensors"
    _write_synthetic_training_ckpt(src, with_ema=True)
    with pytest.raises(ValueError, match="unsupported export dtype"):
        export_ema_inference_checkpoint(src, tmp_path / "out.safetensors", dtype="fp16")


def test_metrics_logger_forwards_cond_grad_norms(tmp_path: Path):
    jsonl = tmp_path / "metrics.jsonl"
    with MetricsLogger(jsonl) as mlog:
        rec = mlog.log({
            "step": 3,
            "loss": 1.5,
            "grad_norm": 0.8,
            "lr": 1e-4,
            "step_s": 2.0,
            "world": 32,
            "cond_grad_norms": {"cond.charge.weight": 0.123, "cond.hydro.weight": 0.456},
        })
    assert rec["cond_grad_norms"] == {"cond.charge.weight": 0.123, "cond.hydro.weight": 0.456}
    parsed = json.loads(jsonl.read_text().strip())
    assert parsed["cond_grad_norms"] == {"cond.charge.weight": 0.123, "cond.hydro.weight": 0.456}
