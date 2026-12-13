"""CPU unit tests for the RFD4 live PyTorch DataLoader bridge and training ergonomics (Gate G1).

Covers:
  1. Standard PyTorch ``DataLoader`` iteration (batch_size=1 and batch_size>1, epoch cycling).
  2. Frozen AE on-the-fly ``encode()`` (cached once, ``torch.no_grad()``, zero redundant reloads)
     vs precomputed latents (``local_latents`` / ``z_latent`` / ``x_1['local_latents']``).
  3. Dynamic noise (``eps``), time (``t``), offsets, and recycle depth (``n_recycle``) seeded
     reproducibility across independent runs and across checkpoint/resume via ``advance_to()``.
  4. Zero silent zero-fills: missing required keys, missing AE keys, wrong shapes, non-finite
     values, and missing encoder/latents all raise actionable ``KeyError`` / ``ValueError``.
  5. LR schedule override (``constant``, ``cosine``, ``linear`` with warmup & min_lr).
  6. EMA update + safetensors checkpoint save/reload bit-exactness on host ``AdamW``.
  7. Structured JSONL ``MetricsLogger`` output fields.
  8. CLI ``--data-loader`` / ``--lr-schedule`` / ``--ema-decay`` / ``--metrics-jsonl`` forwarding
     and ``train_rfd4()`` Python API argv wiring.
  9. Lazy opt-in: importing ``tt_bio.train`` and ``tt_bio.train.rfd4_data`` pulls no ``ttnn``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset


def _make_raw_example(n: int = 32, seed: int = 0, *, with_ae_inputs: bool = True,
                      with_latents: bool = False, latent_dim: int = 32) -> dict:
    """Build one synthetic RFD4 raw structure example (no leading batch dim, for PyTorch Dataset)."""
    rng = np.random.default_rng(seed)
    pad = np.ones((n,), dtype=bool)
    pad[-4:] = False
    ex = {
        "padding_mask": torch.from_numpy(pad),
        "is_in_context_conditioning": torch.zeros((n,), dtype=torch.bool),
        "supports_local_latent": torch.from_numpy(pad.copy()),
        "is_resolved_mask": torch.from_numpy(pad.copy()),
        "coord_cond_mask": torch.zeros((n,), dtype=torch.bool),
        "molecule_iid": torch.ones((n,), dtype=torch.int16),
        "chain_iid": torch.ones((n,), dtype=torch.int16),
        "residue_type": torch.from_numpy(rng.integers(0, 20, size=(n,), dtype=np.int64)),
        "token_type": torch.zeros((n,), dtype=torch.int32),
        "tetrahedral_vertices": torch.full((n, 4), -1, dtype=torch.int64),
        "coords": torch.from_numpy(rng.standard_normal((n, 37, 3)).astype(np.float32) * 5.0),
    }
    if with_ae_inputs:
        ex["atom37_mask"] = torch.ones((n, 37), dtype=torch.bool)
        ex["incident_bond_type_counts"] = torch.zeros((n, 37, 10), dtype=torch.int16)
        ex["ground_truth_element"] = torch.ones((n, 37), dtype=torch.int16) * 6
        ex["charge"] = torch.zeros((n, 37), dtype=torch.int16)
    if with_latents:
        ex["local_latents"] = torch.from_numpy(rng.standard_normal((n, latent_dim)).astype(np.float32))
    return ex


class _SynthRFD4Dataset(Dataset):
    def __init__(self, count: int = 4, n: int = 32, *, with_ae_inputs: bool = True,
                 with_latents: bool = False):
        self.items = [
            _make_raw_example(n=n, seed=100 + i, with_ae_inputs=with_ae_inputs, with_latents=with_latents)
            for i in range(count)
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


class _CountingMockAE:
    """Mock frozen AE encoder verifying torch.no_grad() and counting invocations."""

    def __init__(self, latent_dim: int = 32):
        self.latent_dim = latent_dim
        self.calls = 0
        self.grad_enabled_seen = []

    def __call__(self, batch: dict, noise=None) -> dict:
        self.calls += 1
        self.grad_enabled_seen.append(torch.is_grad_enabled())
        coords_nm = batch["coords_nm"]
        b, n = coords_nm.shape[:2]
        # Deterministic function of CA coordinates so different examples yield distinct latents.
        ca = coords_nm[:, :, 1, :]  # [b, n, 3]
        base = ca.repeat(1, 1, (self.latent_dim + 2) // 3)[..., :self.latent_dim]
        z = base if noise is None else base + 0.01 * noise
        emit = batch["padding_mask"] & ~batch["is_in_context_conditioning"] & batch["supports_local_latent"]
        return {"z_latent": z * emit[..., None], "mean": base, "emit_mask": emit}


def test_pytorch_dataloader_iteration_batch_sizes_and_cycling():
    """RFD4BatchBridge consumes standard PyTorch DataLoader at batch_size=1 and batch_size>1."""
    from tt_bio.train import PyTorchBatchAdapter, RFD4BatchBridge

    assert PyTorchBatchAdapter is RFD4BatchBridge
    ds = _SynthRFD4Dataset(count=3, n=32, with_latents=True)

    # batch_size=2 splits cleanly into per-example [K, N, ...] dicts and cycles across epochs.
    dl = DataLoader(ds, batch_size=2, shuffle=False)
    bridge = RFD4BatchBridge(dl, exploration_k=4, seed=11)
    first = bridge.peek_first()
    assert tuple(first["padding_mask"].shape) == (1, 32)

    seen_ca = []
    for step in range(5):  # 5 > len(ds)=3 -> verifies epoch cycling
        name, bt, meta, _rec, ref = bridge.next_example(step=step, example_idx=step)
        assert name.startswith("live_")
        assert ref == {}
        assert bt["strict_feats"] is True
        assert tuple(bt["padding_mask"].shape) == (4, 32)
        assert tuple(bt["x_1"]["bb_ca"].shape) == (4, 32, 3)
        assert tuple(bt["x_1"]["local_latents"].shape) == (4, 32, 32)
        assert tuple(bt["x_t"]["bb_ca"].shape) == (4, 32, 3)
        assert tuple(bt["x_t"]["local_latents"].shape) == (4, 32, 32)
        assert tuple(bt["t"]["bb_ca"].shape) == (4,)
        assert tuple(bt["t"]["local_latents"].shape) == (4,)
        # Upstream invariant: t is shared across the K candidates of one example.
        assert torch.equal(bt["t"]["bb_ca"], bt["t"]["bb_ca"][:1].expand(4))
        assert torch.equal(bt["t"]["local_latents"], bt["t"]["local_latents"][:1].expand(4))
        # Different candidates get distinct noise draws.
        assert not torch.equal(bt["x_0"]["bb_ca"][0], bt["x_0"]["bb_ca"][1])
        assert 1 <= int(meta["depth"]) <= 9
        seen_ca.append(bt["x_1"]["bb_ca"][0].clone())

    # Epoch 2 example 0 matches epoch 1 example 0 clean coordinates.
    assert torch.allclose(seen_ca[0], seen_ca[3])


def test_frozen_ae_on_the_fly_vs_precomputed_latents():
    """Raw structures call frozen AE under torch.no_grad(); precomputed latents skip AE."""
    from tt_bio.train.rfd4_data import RFD4BatchBridge

    # Case 1: Raw structure inputs -> AE runs under torch.no_grad()
    ds_raw = _SynthRFD4Dataset(count=2, n=32, with_ae_inputs=True, with_latents=False)
    ae = _CountingMockAE(latent_dim=32)
    bridge_raw = RFD4BatchBridge(DataLoader(ds_raw, batch_size=1), ae_encoder=ae, exploration_k=4, seed=5)
    with torch.enable_grad():
        _, bt0, _, _, _ = bridge_raw.next_example(step=0, example_idx=0)
        _, bt1, _, _, _ = bridge_raw.next_example(step=1, example_idx=1)
    assert ae.calls == 2
    assert ae.grad_enabled_seen == [False, False], "AE encode must always run under torch.no_grad()"
    assert not torch.allclose(bt0["x_1"]["local_latents"], bt1["x_1"]["local_latents"])

    # Case 2: Precomputed latents (local_latents or z_latent) -> AE is NOT called
    ds_pre = _SynthRFD4Dataset(count=2, n=32, with_ae_inputs=False, with_latents=True)
    ae_unused = _CountingMockAE(latent_dim=32)
    bridge_pre = RFD4BatchBridge(DataLoader(ds_pre, batch_size=1), ae_encoder=ae_unused, exploration_k=4, seed=5)
    _, bt_pre, _, _, _ = bridge_pre.next_example(step=0, example_idx=0)
    assert ae_unused.calls == 0, "Precomputed latents must bypass AE encode"
    assert torch.allclose(
        bt_pre["x_1"]["local_latents"][0][:28],
        ds_pre[0]["local_latents"][:28],
    )

    # Case 3: z_latent alias also works without AE
    item_z = _make_raw_example(n=32, seed=9, with_ae_inputs=False, with_latents=False)
    item_z["z_latent"] = torch.randn(32, 32)
    bridge_z = RFD4BatchBridge([{"padding_mask": item_z["padding_mask"][None],
                                 **{k: v[None] for k, v in item_z.items() if k != "padding_mask"}}],
                               ae_encoder=ae_unused, exploration_k=2, seed=3)
    _, bt_z, _, _, _ = bridge_z.next_example(step=0, example_idx=0)
    assert ae_unused.calls == 0
    assert tuple(bt_z["x_1"]["local_latents"].shape) == (2, 32, 32)


def test_frozen_ae_encoder_caches_single_load(monkeypatch):
    """FrozenAEEncoder loads/folds weights exactly once across many encode() calls."""
    from tt_bio.rfd4 import ae_fold as AF
    from tt_bio.train.rfd4_data import FrozenAEEncoder

    fold_calls = []

    def fake_fold(sd, part, dtype):
        fold_calls.append((part, dtype))
        return {"fake": True}

    def fake_encode(folded, batch, noise=None):
        b, n = batch["padding_mask"].shape
        return {"z_latent": torch.ones((b, n, 32), dtype=torch.float32)}

    monkeypatch.setattr(AF, "fold", fake_fold)
    monkeypatch.setattr(AF, "encode", fake_encode)

    enc = FrozenAEEncoder({"autoencoder.encoder.dummy": torch.zeros(1)}, backend="torch")
    assert enc.load_count == 0
    ds = _SynthRFD4Dataset(count=2, n=32, with_ae_inputs=True, with_latents=False)
    for raw in DataLoader(ds, batch_size=1):
        out = enc.encode(raw)
        assert tuple(out["z_latent"].shape) == (1, 32, 32)
    assert enc.load_count == 1
    assert len(fold_calls) == 1, "AE weights must be folded once, never reloaded per step"


def test_dynamic_noise_time_recycle_reproducible_across_resume():
    """Unbroken run and resumed run (via advance_to) produce bit-identical t, eps, x_t, and depth."""
    from tt_bio.train.rfd4_data import RFD4BatchBridge

    ds = _SynthRFD4Dataset(count=4, n=32, with_ae_inputs=True, with_latents=False)
    ae_full = _CountingMockAE(latent_dim=32)
    full = RFD4BatchBridge(DataLoader(ds, batch_size=2, shuffle=False), ae_encoder=ae_full, exploration_k=4, seed=42)
    full_steps = [full.next_example(step=s, example_idx=s) for s in range(6)]

    # Resume from step 3 on a fresh bridge + fresh DataLoader
    ae_res = _CountingMockAE(latent_dim=32)
    resumed = RFD4BatchBridge(DataLoader(ds, batch_size=2, shuffle=False), ae_encoder=ae_res, exploration_k=4, seed=42)
    resumed.advance_to(step=3, world=1)
    assert ae_res.calls == 0, "advance_to() must skip earlier examples without running AE encode"

    for s in range(3, 6):
        _, bt_f, meta_f, _, _ = full_steps[s]
        _, bt_r, meta_r, _, _ = resumed.next_example(step=s, example_idx=s)
        assert meta_f["depth"] == meta_r["depth"]
        for m in ("bb_ca", "local_latents"):
            assert torch.equal(bt_f["t"][m], bt_r["t"][m])
            assert torch.equal(bt_f["x_0"][m], bt_r["x_0"][m])
            assert torch.equal(bt_f["x_1"][m], bt_r["x_1"][m])
            assert torch.equal(bt_f["x_t"][m], bt_r["x_t"][m])

    # Different seed produces different noise/times.
    other = RFD4BatchBridge(DataLoader(ds, batch_size=2, shuffle=False), ae_encoder=_CountingMockAE(), exploration_k=4, seed=99)
    _, bt_o, _, _, _ = other.next_example(step=0, example_idx=0)
    assert not torch.equal(full_steps[0][1]["x_t"]["bb_ca"], bt_o["x_t"]["bb_ca"])


def test_zero_silent_zero_fills_actionable_errors():
    """Every missing required key, missing AE input, bad shape, or NaN raises loudly by name."""
    from tt_bio.train.rfd4_data import RFD4BatchBridge, validate_raw_batch

    good = {k: v[None] for k, v in _make_raw_example(n=32, with_ae_inputs=True, with_latents=True).items()}
    assert validate_raw_batch(good, require_ae_inputs=True) == (1, 32)

    # Missing required key
    for missing in ("padding_mask", "molecule_iid", "residue_type", "tetrahedral_vertices"):
        bad = dict(good)
        del bad[missing]
        with pytest.raises(KeyError, match=missing):
            validate_raw_batch(bad)

    # Missing coordinates
    no_coords = dict(good)
    del no_coords["coords"]
    with pytest.raises(KeyError, match="coords"):
        validate_raw_batch(no_coords)

    # Wrong shape
    bad_shape = dict(good)
    bad_shape["residue_type"] = torch.zeros((1, 16), dtype=torch.int64)
    with pytest.raises(ValueError, match="residue_type.*\\(1, 16\\).*\\(1, 32\\)"):
        validate_raw_batch(bad_shape)

    # Wrong latent width
    bad_lat = dict(good)
    bad_lat["local_latents"] = torch.zeros((1, 32, 16), dtype=torch.float32)
    with pytest.raises(ValueError, match="local_latents.*\\(1, 32, 16\\).*\\(1, 32, 32\\)"):
        validate_raw_batch(bad_lat)

    # NaN in coordinates
    nan_coords = dict(good)
    c = good["coords"].clone()
    c[0, 0, 1, 0] = float("nan")
    nan_coords["coords"] = c
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_raw_batch(nan_coords)

    # Raw batch without precomputed latents AND without AE encoder -> KeyError naming AE encoder
    raw_only = {k: v[None] for k, v in _make_raw_example(n=32, with_ae_inputs=True, with_latents=False).items()}
    bridge_no_ae = RFD4BatchBridge([raw_only], ae_encoder=None, exploration_k=2)
    with pytest.raises(KeyError, match="ae_encoder|local_latents"):
        bridge_no_ae.next_example(step=0)

    # Raw batch missing an AE input key (e.g. charge) -> KeyError naming 'charge'
    no_charge = dict(raw_only)
    del no_charge["charge"]
    bridge_ae = RFD4BatchBridge([no_charge], ae_encoder=_CountingMockAE(), exploration_k=2)
    with pytest.raises(KeyError, match="charge"):
        bridge_ae.next_example(step=0)


def test_lr_schedules_constant_cosine_linear_with_warmup():
    """make_lr_schedule supports constant, cosine, and linear decay with linear warmup."""
    from tt_bio.train.optim import make_lr_schedule

    # Constant with warmup
    s_const = make_lr_schedule(1e-3, schedule="constant", warmup_steps=4)
    assert math.isclose(s_const(0), 2.5e-4)
    assert math.isclose(s_const(3), 1e-3)
    assert math.isclose(s_const(100), 1e-3)

    # Cosine with warmup + min_lr
    s_cos = make_lr_schedule(1e-3, schedule="cosine", warmup_steps=2, total_steps=10, min_lr=1e-4)
    assert math.isclose(s_cos(0), 5e-4)
    assert math.isclose(s_cos(1), 1e-3)
    assert math.isclose(s_cos(2), 1e-3)
    assert math.isclose(s_cos(6), 5.5e-4, rel_tol=1e-6)  # midpoint of 8 decay steps
    assert math.isclose(s_cos(10), 1e-4, rel_tol=1e-6)

    # Linear with warmup + min_lr
    s_lin = make_lr_schedule(1e-3, schedule="linear", warmup_steps=0, total_steps=4, min_lr=2e-4)
    assert math.isclose(s_lin(0), 1e-3)
    assert math.isclose(s_lin(2), 6e-4)
    assert math.isclose(s_lin(4), 2e-4)

    # Invalid arguments refuse loudly
    with pytest.raises(ValueError, match="total_steps"):
        make_lr_schedule(1e-3, schedule="cosine", total_steps=None)
    with pytest.raises(ValueError, match="min_lr"):
        make_lr_schedule(1e-3, schedule="cosine", total_steps=10, min_lr=2e-3)


def test_host_adamw_ema_checkpoint_and_resume_bit_exact(tmp_path):
    """Host AdamW tracks EMA shadow, saves it in safetensors, and resumes bit-identically."""
    from tt_bio.train.bridge import HostParam
    from tt_bio.train.checkpoint import load_adapter, save_adapter
    from tt_bio.train.optim import AdamW, make_lr_schedule

    def _run(steps, *, resume_from=None):
        p = torch.nn.Parameter(torch.tensor([[1.0, -0.5], [0.25, 0.75]], dtype=torch.float32))
        hp = HostParam(p)
        params = {"w": hp}
        sched = make_lr_schedule(1e-2, schedule="cosine", warmup_steps=2, total_steps=6, min_lr=1e-3)
        opt = AdamW(params, lr=1e-2, schedule=sched, weight_decay=0.0, clip_norm=1.0, ema_decay=0.9)
        start = 0
        if resume_from is not None:
            meta = load_adapter(resume_from, params, device=None, opt=opt)
            start = int(meta["step"])
        for s in range(start, steps):
            g = torch.tensor([[0.1 * (s + 1), -0.2], [0.05, 0.3 * (s + 1)]], dtype=torch.float32)
            hp.grad = g
            opt.step()
            hp.grad = None
        return opt

    # Unbroken 6-step run
    opt_full = _run(6)
    assert opt_full.ema is not None and opt_full.ema.n_averaged == 6

    # Split: 3 steps -> save -> reload -> 3 more steps
    opt_a = _run(3)
    ckpt = tmp_path / "ema_step3.safetensors"
    save_adapter(ckpt, opt_a, meta={"step": 3})

    opt_b = _run(6, resume_from=ckpt)
    assert opt_b.steps == 6
    assert opt_b.ema.n_averaged == 6
    assert np.array_equal(opt_full.master["w"], opt_b.master["w"])
    assert np.array_equal(opt_full.ema.shadow["w"], opt_b.ema.shadow["w"])


def test_metrics_logger_writes_structured_jsonl(tmp_path):
    """MetricsLogger writes valid JSONL with loss components, grad_norm, lr, throughput, AICLK."""
    from tt_bio.train.rfd4_data import MetricsLogger

    out = tmp_path / "logs" / "metrics.jsonl"
    with MetricsLogger(out) as mlog:
        mlog.log({
            "step": 1, "loss": 2.5, "terms": {"bb_ca": 1.2, "local_latents": 1.3},
            "grad_norm": 0.85, "grad_norm_adam": 0.4, "grad_norm_muon": 0.75,
            "lr": 1e-4, "step_s": 2.0, "world": 4, "rank": 0, "n": 256,
            "aiclk": [1325, 1350], "aiclk_med": 1350, "depth": 3,
            "ema_n_averaged": 1, "master_digest": "abcdef0123456789",
        })
        mlog.log({
            "step": 2, "loss": 2.1, "terms": {"bb_ca": 1.0, "local_latents": 1.1},
            "grad_norm": 0.72, "lr": 9e-5, "step_s": 1.0, "world": 4, "rank": 0, "n": 256,
            "aiclk": [1350, 1350], "aiclk_med": 1350, "depth": 2,
            "ema_n_averaged": 2, "master_digest": "0123456789abcdef",
        })
    lines = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert len(lines) == 2
    assert lines[0]["step"] == 1
    assert lines[0]["loss_components"] == {"bb_ca": 1.2, "local_latents": 1.3}
    assert lines[0]["examples_per_s"] == 2.0
    assert lines[0]["aiclk_med"] == 1350
    assert lines[0]["ema_n_averaged"] == 1
    assert lines[1]["examples_per_s"] == 4.0
    assert lines[1]["lr"] == 9e-5


def test_cli_and_python_api_wire_dataloader_and_ergonomics(tmp_path, monkeypatch):
    """CLI --data-loader and Python train_rfd4(dataloader=...) forward all G1 flags cleanly."""
    from tt_bio.train import rfd4_run, rfd4_tier0, train_rfd4

    seen = {}

    def fake_main(argv, on_step=None, conditioning=None, dataloader=None, ae_encoder=None):
        seen["argv"] = list(argv)
        seen["dataloader"] = dataloader
        seen["ae_encoder"] = ae_encoder
        if on_step is not None:
            on_step({"step": 1, "loss": 1.5, "lr": 5e-5, "grad_norm": 0.4, "step_s": 1.2})
        return 0

    monkeypatch.setattr(rfd4_run, "main", fake_main)

    # 1) Python API: train_rfd4(dataloader=...)
    ds = _SynthRFD4Dataset(count=2, n=32, with_latents=True)
    dl = DataLoader(ds, batch_size=1)
    res = train_rfd4(
        dataloader=dl,
        out_dir=tmp_path / "py_run",
        steps=5,
        lr=5e-5,
        lr_schedule="cosine",
        warmup_steps=2,
        min_lr=1e-5,
        ema_decay=0.995,
        seed=17,
        metrics_jsonl=tmp_path / "py_run" / "metrics.jsonl",
    )
    assert res["exit_code"] == 0
    assert res["last"]["step"] == 1
    assert seen["dataloader"] is dl
    argv = seen["argv"]
    assert argv[argv.index("--lr") + 1] == "5e-05"
    assert argv[argv.index("--lr-schedule") + 1] == "cosine"
    assert argv[argv.index("--warmup-steps") + 1] == "2"
    assert argv[argv.index("--ema-decay") + 1] == "0.995"
    assert argv[argv.index("--seed") + 1] == "17"
    assert argv[argv.index("--metrics-jsonl") + 1].endswith("metrics.jsonl")

    # 2) Tier-0 CLI forwarding with --data-loader (no DATA arg required)
    class _Status:
        rows = []

        def step(self, row):
            self.rows.append(row)

    st = _Status()
    rfd4_tier0.train_rfd4(
        files=None,
        out_dir=tmp_path / "cli_run",
        steps=4,
        chip_ids=(0,),
        checkpoint_every=2,
        tokens=None,
        status=st,
        data_loader="my_pkg.data:make_loader",
        lr=2e-4,
        lr_schedule="cosine",
        warmup_steps=1,
        min_lr=1e-5,
        ema_decay=0.99,
        seed=9,
        metrics_jsonl=str(tmp_path / "cli_run" / "m.jsonl"),
        ae_backend="torch",
        topology=("blackhole", 1),
    )
    argv2 = seen["argv"]
    assert argv2[argv2.index("--data-loader") + 1] == "my_pkg.data:make_loader"
    assert "--batch" not in argv2
    assert argv2[argv2.index("--lr") + 1] == "0.0002"
    assert argv2[argv2.index("--lr-schedule") + 1] == "cosine"
    assert argv2[argv2.index("--ema-decay") + 1] == "0.99"
    assert argv2[argv2.index("--ae-backend") + 1] == "torch"


def test_rfd4_data_and_train_init_do_not_import_ttnn():
    """Importing tt_bio.train and RFD4BatchBridge must never pull in ttnn."""
    import subprocess

    out = subprocess.run(
        [sys.executable, "-c",
         "import sys; import tt_bio.train as T; "
         "_ = (T.RFD4BatchBridge, T.PyTorchBatchAdapter, T.FrozenAEEncoder, T.MetricsLogger, T.make_lr_schedule, T.train_rfd4); "
         "assert 'ttnn' not in sys.modules, 'ttnn leaked!'; print('OK')"],
        capture_output=True, text=True, check=True,
    )
    assert out.stdout.strip() == "OK"


def test_frozen_ae_encoder_auto_detects_mesh_device(monkeypatch):
    """FrozenAEEncoder(backend='auto') selects 'device' on both single-chip and multi-chip MeshDevice."""
    import types
    from tt_bio.train.rfd4_data import FrozenAEEncoder

    dummy_sd = {"encoder.dummy": torch.zeros(1)}
    enc = FrozenAEEncoder(dummy_sd, backend="auto")
    # Without ttnn loaded, resolves to 'torch'
    assert enc.backend == "torch"
    assert not enc.is_device_backend()

    # With a mock MeshDevice on tt_bio.tenstorrent._device, resolves to 'device'
    class _FakeMesh:
        def get_device_ids(self):
            return list(range(32))

    fake_ttnn = types.ModuleType("ttnn")
    fake_T = types.ModuleType("tt_bio.tenstorrent")
    fake_T._device = _FakeMesh()
    fake_T.cleanup = lambda: None
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
    monkeypatch.setitem(sys.modules, "tt_bio.tenstorrent", fake_T)
    assert enc.backend == "device"
    assert enc.is_device_backend()


@pytest.mark.parametrize("sample_ae_noise", [False, True])
def test_adapt_batch_many_matches_adapt_batch_bit_exact(sample_ae_noise):
    """adapt_batch_many batches M examples into ONE AE call and matches sequential adapt_batch bit-for-bit."""
    from tt_bio.train.rfd4_data import RFD4BatchBridge

    class _BatchAE:
        supports_batch = True

        def __init__(self):
            self.calls = []

        def __call__(self, batch, noise=None):
            B, N = batch["padding_mask"].shape
            self.calls.append((B, N))
            mean = batch["coords_nm"][:, :, 1, :].repeat(1, 1, 11)[:, :, :32].float()
            if noise is not None:
                z = mean + 0.1 * noise.float()
            else:
                z = mean
            return {"z_latent": z, "mean": mean}

    def _b1(ex):
        return {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in ex.items()}

    raws = [(_b1(_make_raw_example(n=32, seed=100 + i)), f"ex_{i}") for i in range(4)]

    ae_seq = _BatchAE()
    br_seq = RFD4BatchBridge(
        [r for r, _ in raws], ae_encoder=ae_seq, exploration_k=2, seed=42, sample_ae_noise=sample_ae_noise,
    )
    seq_out = [
        br_seq.adapt_batch(r, step=3, example_idx=12 + i, name=nm)
        for i, (r, nm) in enumerate(raws)
    ]

    ae_bat = _BatchAE()
    br_bat = RFD4BatchBridge(
        [r for r, _ in raws], ae_encoder=ae_bat, exploration_k=2, seed=42, sample_ae_noise=sample_ae_noise,
    )
    bat_out, ae_s = br_bat.adapt_batch_many(
        [(nm, r, 3, 12 + i) for i, (r, nm) in enumerate(raws)]
    )

    assert ae_seq.calls == [(1, 32)] * 4
    assert ae_bat.calls == [(4, 32)]  # Single batched AE call!
    assert ae_s >= 0.0
    assert len(bat_out) == len(seq_out) == 4
    for (n1, b1, m1, _, _), (n2, b2, m2, _, _) in zip(seq_out, bat_out):
        assert n1 == n2
        assert m1["depth"] == m2["depth"]
        for mode in ("bb_ca", "local_latents"):
            assert torch.equal(b1["x_1"][mode], b2["x_1"][mode])
            assert torch.equal(b1["x_t"][mode], b2["x_t"][mode])
            assert torch.equal(b1["t"][mode], b2["t"][mode])


def test_repeat_tree_k1_fast_path():
    """_repeat_tree(..., k=1) returns a fresh dict with identical tensors and zero copy overhead."""
    from tt_bio.train.rfd4_data import _repeat_tree

    orig = {"padding_mask": torch.ones(1, 32, dtype=torch.bool), "x": torch.randn(1, 32, 3), "tag": "ex0"}
    out = _repeat_tree(orig, 1)
    assert out is not orig
    assert out["padding_mask"].data_ptr() == orig["padding_mask"].data_ptr()
    assert out["x"].data_ptr() == orig["x"].data_ptr()
    out["extra"] = 123
    assert "extra" not in orig


def test_spmd_prefetcher_multi_step_ring_order_and_no_aliasing():
    """SPMDPrefetcher with prefetch_depth=4 preserves strict FIFO order and non-aliasing ring slots."""
    import time
    from types import SimpleNamespace
    from tt_bio.train.spmd_trace import SPMDPrefetcher

    class _DummySubFactory:
        total_dim = 4

        def try_build_static_2d(self, b, pad_to):
            k = int(b["padding_mask"].shape[0])
            return torch.full((k, pad_to), float(b["step_val"]), dtype=torch.float32)

        def build_static_template_into(self, b, out):
            out.fill_(float(b["step_val"]))

    dummy_glue = SimpleNamespace(
        cond_factory=SimpleNamespace(linear_out=SimpleNamespace(weight=torch.zeros(4, 32))),
        init_repr_factory=SimpleNamespace(linear_out=SimpleNamespace(weight=torch.zeros(4, 32))),
    )
    dummy_fs = SimpleNamespace(
        glue=dummy_glue,
        cf=_DummySubFactory(),
        ir=_DummySubFactory(),
        ensure_probed=lambda b: None,
    )

    pf = SPMDPrefetcher(dummy_fs, prefetch_depth=4)
    try:
        # 1) submit_raw / get_raw: strict FIFO sequential execution across 6 queued steps
        order = []
        for s in range(6):
            def _make_prep(idx=s):
                def _prep():
                    order.append(idx)
                    if idx == 4:
                        time.sleep(0.02)
                    return {"step": idx}
                return _prep
            pf.submit_raw(s, _make_prep())
            # Duplicate submit for same step_idx is a no-op
            pf.submit_raw(s, _make_prep())

        results = [pf.get_raw(s, lambda: {"step": -1}) for s in range(6)]
        assert [r["step"] for r in results] == [0, 1, 2, 3, 4, 5]
        assert order == [0, 1, 2, 3, 4, 5]

        # 2) submit_live / get_live: 4 steps queued simultaneously must not alias ir_static buffers
        def _make_fetch(idx):
            def _fetch(pool):
                bt = {"padding_mask": torch.ones(1, 32, dtype=torch.bool), "step_val": idx + 1}
                return [(f"ex_{idx}", bt, {"depth": 1}, {}, {})]
            return _fetch

        for s in range(4):
            pf.submit_live(s, _make_fetch(s))
        held = [pf.get_live(s, _make_fetch(s)) for s in range(4)]
        assert len(pf._ir_bufs) == 6  # prefetch_depth + 2
        ptrs = [pref.ir_static.data_ptr() for _, pref in held]
        assert len(set(ptrs)) == 4
        for s, (_, pref) in enumerate(held):
            assert float(pref.ir_static[0, 0, 0]) == float(s + 1)
    finally:
        pf.close()


def test_metrics_logger_examples_per_s_accounts_for_micro_bs_and_serial_accum(tmp_path):
    from tt_bio.train.rfd4_data import MetricsLogger

    p = tmp_path / "metrics.jsonl"
    with MetricsLogger(p) as mlog:
        rec = mlog.log({"step": 1, "world": 32, "micro_bs": 4, "serial_accum": 4, "step_s": 10.0})
    assert rec["examples_per_s"] == 51.2


def test_partial_corrupt_and_finish_many_inplace_bit_exact():
    from tt_bio.train.rfd4_data import RFD4BatchBridge
    from tt_bio.train.spmd_rfd4 import stack_batches

    class _DummyBatchedAE:
        supports_batch = True
        _encoder = object()

        def prepare_encode(self, stacked):
            return {"coords": stacked["coords"].clone()}

        def encode_prepared(self, prepped, noise=None):
            c = prepped["coords"]  # [B, N, 37, 3]
            B, N = c.shape[0], c.shape[1]
            base = c[:, :, 1, :].mean(dim=-1, keepdim=True).expand(B, N, 8)
            if noise is not None:
                base = base + 0.1 * noise
            return {"z_latent": base}

        def __call__(self, batch, noise=None):
            return self.encode_prepared(self.prepare_encode(batch), noise=noise)

    world, mbs, N = 2, 4, 32
    raws = []
    for i in range(world * mbs):
        ex = _make_raw_example(n=N, seed=100 + i, with_ae_inputs=True)
        raw = {k: (v.unsqueeze(0) if torch.is_tensor(v) else v) for k, v in ex.items()}
        raws.append((f"ex_{i}", raw, 3, i))

    ae = _DummyBatchedAE()
    br_ref = RFD4BatchBridge(iter([]), ae_encoder=ae, exploration_k=1, seed=77, latent_dim=8)
    ref_items, _ = br_ref.finish_many(br_ref.prepare_many(raws, partial_corrupt=False))
    ref_bts = [stack_batches([it[1] for it in ref_items[r * mbs : (r + 1) * mbs]]) for r in range(world)]

    br_fast = RFD4BatchBridge(iter([]), ae_encoder=ae, exploration_k=1, seed=77, latent_dim=8)
    prepped = br_fast.prepare_many(raws, partial_corrupt=True)
    fast_items = [e["result"] for e in prepped["entries"]]
    fast_bts = [stack_batches([it[1] for it in fast_items[r * mbs : (r + 1) * mbs]]) for r in range(world)]
    xt_ll_all, _ = br_fast.finish_many_inplace(prepped, fast_bts, world=world, mbs=mbs)

    assert tuple(xt_ll_all.shape) == (world * mbs, N, 8)
    for r in range(world):
        for tree in ("x_0", "x_1", "x_t", "t"):
            for mode in ("bb_ca", "local_latents"):
                assert torch.equal(fast_bts[r][tree][mode], ref_bts[r][tree][mode]), (r, tree, mode)
    assert torch.equal(xt_ll_all, torch.cat([b["x_t"]["local_latents"] for b in ref_bts], dim=0))


def test_rfd4_run_cli_resume_no_skip_data_and_additional_steps():
    """Verify --resume-no-skip-data and --additional-steps parse cleanly in rfd4_run."""
    import dataclasses
    from tt_bio.train import rfd4_run
    from tt_bio.train.optim import Muon, make_lr_schedule

    src = Path(rfd4_run.__file__).read_text(encoding="utf-8")
    assert "--resume-no-skip-data" in src
    assert "--additional-steps" in src
    assert "live_bridge._step_counter = int(start)" in src
    assert "opt.muon = _dc.replace(" in src

    m = Muon(schedule=make_lr_schedule(1e-4, schedule="cosine", warmup_steps=10, total_steps=100))
    m2 = dataclasses.replace(m, schedule=make_lr_schedule(1e-4, schedule="cosine", warmup_steps=10, total_steps=200))
    assert m2.schedule(100) > m.schedule(100)




