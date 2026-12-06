"""Unit tests for synchronized ring-wide NaN-grad step skipping and MetricsLogger forwarding."""

from __future__ import annotations

import json
import math
import socket
import threading
import types
from pathlib import Path

import numpy as np
import pytest

from tt_bio.train.rfd4_data import MetricsLogger
from tt_bio.train.xhost import AsyncRingReducer, TcpRingAllReduce, sync_step_finite


def _free_ports(n: int) -> list[int]:
    socks = []
    ports = []
    for _ in range(n):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        ports.append(s.getsockname()[1])
        socks.append(s)
    for s in socks:
        s.close()
    return ports


@pytest.mark.parametrize("use_async", [False, True])
def test_sync_step_finite_loopback_ring(use_async: bool) -> None:
    """If ANY rank in a 3-host ring reports non-finite, ALL ranks return False."""
    world = 3
    ports = _free_ports(world)
    hosts = [("127.0.0.1", p) for p in ports]
    rings: list[object] = [None] * world
    errs: list[BaseException] = []

    def _connect(rank: int) -> None:
        try:
            r = TcpRingAllReduce(rank, hosts, timeout=10.0)
            rings[rank] = AsyncRingReducer(r) if use_async else r
        except BaseException as exc:
            errs.append(exc)

    threads = [threading.Thread(target=_connect, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
    assert not errs, f"ring connect failed: {errs}"

    try:
        # Case 1: all ranks finite -> all True
        out1 = [None] * world

        def _call(rank: int, local_ok: bool, dst: list) -> None:
            dst[rank] = sync_step_finite(local_ok, rings[rank])

        ts = [threading.Thread(target=_call, args=(r, True, out1)) for r in range(world)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=10.0)
        assert out1 == [True, True, True]

        # Case 2: only rank 1 non-finite -> ALL ranks False
        out2 = [None] * world
        ts = [threading.Thread(target=_call, args=(r, r != 1, out2)) for r in range(world)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=10.0)
        assert out2 == [False, False, False]

        # Case 3: ring remains cleanly synchronized for subsequent finite step
        out3 = [None] * world
        ts = [threading.Thread(target=_call, args=(r, True, out3)) for r in range(world)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=10.0)
        assert out3 == [True, True, True]
    finally:
        for r in rings:
            if r is not None:
                r.close()


def test_sync_step_finite_single_host_and_break_reduce() -> None:
    assert sync_step_finite(True, None) is True
    assert sync_step_finite(False, None) is False

    class _DummyRing:
        world = 2

        def allreduce_sum(self, arr):
            raise AssertionError("must not call ring when break_reduce=True")

    assert sync_step_finite(True, _DummyRing(), break_reduce=True) is True
    assert sync_step_finite(False, _DummyRing(), break_reduce=True) is False


def test_metrics_logger_forwards_consensus_and_skipped_nan(tmp_path: Path) -> None:
    path = tmp_path / "metrics.jsonl"
    with MetricsLogger(path) as ml:
        rec_ok = ml.log(
            {
                "step": 100,
                "loss": 47.4,
                "grad_norm": 5.2,
                "lr": 1e-4,
                "step_s": 2.0,
                "world": 32,
                "micro_bs": 4,
                "consensus_ok": True,
            }
        )
        rec_skip = ml.log(
            {
                "step": 101,
                "loss": float("nan"),
                "grad_norm": float("nan"),
                "lr": 1e-4,
                "step_s": 1.8,
                "world": 32,
                "micro_bs": 4,
                "skipped_nan": True,
                "nan_local": True,
            }
        )
    assert rec_ok["consensus_ok"] is True
    assert "skipped_nan" not in rec_ok
    assert rec_skip["skipped_nan"] is True
    assert rec_skip["nan_local"] is True
    lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["consensus_ok"] is True
    assert lines[1]["skipped_nan"] is True
    assert lines[1]["nan_local"] is True


def test_spmd_zero1_step_skips_nonfinite_grads_without_mutating_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """When any grad norm is NaN/Inf, SPMDZero1Step.step leaves opt.steps/beta_pow untouched and frees temp grads."""
    import sys
    from tt_bio.train.spmd_rfd4 import SPMDZero1Step

    deallocated: list[int] = []

    class _FakeTensor:
        def __init__(self, name: str):
            self.name = name
            self._alloc = True

        def is_allocated(self) -> bool:
            return self._alloc

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.deallocate = lambda t: (setattr(t, "_alloc", False), deallocated.append(id(t)))
    fake_ttnn.synchronize_device = lambda dev: None
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)

    step_obj = object.__new__(SPMDZero1Step)
    step_obj.use_zero1_muon = True
    step_obj.device = object()
    step_obj.mshape = (1, 1)
    step_obj._sh_grad_bufs = {}
    step_obj._gnorm_pack_bufs = {}
    step_obj._rem_grad_bufs = {}

    slot = types.SimpleNamespace(shape=(32, 32), k=1, k_shard=1, names=["w_sh"])
    step_obj.muon_plan = types.SimpleNamespace(
        sharded_names={"w_sh"},
        width_groups=[types.SimpleNamespace(buckets=[slot])],
    )
    step_obj.muon_sharder = object()

    opt = types.SimpleNamespace(
        lr=1e-4,
        schedule=None,
        muon=types.SimpleNamespace(schedule=None, momentum=0.95),
        steps=42,
        beta1=0.9,
        beta2=0.999,
        beta1_pow=0.5,
        beta2_pow=0.7,
        shapes={"w_sh": (32, 32), "w_adam": (32, 32)},
        ema=None,
        last_grad_norm=1.0,
        last_grad_norm_muon=1.0,
        last_dead_grads=frozenset(),
        clip_coef=lambda g: 1.0,
    )
    step_obj.base_opt = opt

    g_sh_persist = _FakeTensor("g_sh_persist")
    g_adam_temp = _FakeTensor("g_adam_temp")
    g_skip_keep = _FakeTensor("g_skip_keep")
    step_obj._sh_grad_bufs[(32, 32)] = g_sh_persist

    adam_bk = types.SimpleNamespace(names=["w_adam"], k=1, canon=(1, 32, 32))
    step_obj._reduce_scatter_and_finish_unified = lambda dg, dis: {(32, 32): g_sh_persist}
    step_obj._reduce_scatter_width_groups_fast = lambda dg, dis, **kw: []
    step_obj._finish_width_groups_fast = lambda wg, **kw: {(32, 32): g_sh_persist}
    step_obj._reduce_remaining_single_buffer = lambda rem, dis, sh: ([], [(adam_bk, g_adam_temp, [True])])
    step_obj._try_traced_gnorm_only = lambda *a, **k: (
        object(),
        object(),
        [("adam", adam_bk, [True])],
    )
    step_obj._read_gnorm_vectors = lambda *a, **k: (
        [np.array([float("nan")], dtype=np.float32)],
        np.array([1.0], dtype=np.float32),
    )

    def _forbid_opt_body(*a, **k):
        raise AssertionError("optimizer body must NOT run on non-finite gradient step")

    step_obj._try_traced_opt_body = _forbid_opt_body

    dev_g_temp = _FakeTensor("dev_w_adam")
    info = step_obj.step(
        {"w_sh": g_skip_keep, "w_adam": dev_g_temp},
        free_grads=True,
        free_skip={"w_sh"},
        skip_nonfinite=True,
    )

    assert info["skipped_nan"] is True
    assert math.isnan(info["grad_norm_muon"])
    assert opt.steps == 42
    assert opt.beta1_pow == 0.5
    assert opt.beta2_pow == 0.7
    # Persistent buffers and free_skip tensors stay allocated; temporary grad buffers freed.
    assert g_sh_persist.is_allocated() is True
    assert g_skip_keep.is_allocated() is True
    assert g_adam_temp.is_allocated() is False
    assert dev_g_temp.is_allocated() is False
