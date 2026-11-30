"""A worker whose chip timed out in a device wait fails that job and leases nothing more.

A chip that stops answering makes tt-metal raise "TIMEOUT: device timeout" once the op timeout passes
(`tt_bio/__init__.py` sets it). The job that met it fails, and before this the worker went on to lease the next job
onto the same dead chip, which would fail too, one timeout later, for as long as jobs kept coming. Now the worker
exits with HUNG_CHIP_EXIT_CODE, so its supervisor sees a chip that was not left clean and resets it.

Host-only. No card: the fold is a stub that raises tt-metal's words.
"""
from __future__ import annotations

import base64
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

T = pytest.importorskip("tt_bio.tenstorrent")

from test_worker_signal_midjob import _controller, _drive_loop  # noqa: E402
from tt_bio import worker as W  # noqa: E402

TIMEOUT = "TT_THROW: TIMEOUT: device timeout in fetch queue wait, potential hang detected"


def _run(client, tmpdir: Path, names) -> str:
    return client.create_run({
        "data": str(tmpdir / "in.yaml"), "out_dir": str(tmpdir / "out"), "result_dir": str(tmpdir / "res"),
        "config": {"model": "esmfold2", "kind": "predict"},
        "jobs": [{"id": n, "name": f"{n}.yaml", "input_b64": base64.b64encode(b"sequences: []\n").decode()}
                 for n in names]})["run_id"]


def test_a_device_timeout_fails_the_job_and_the_worker_exits_before_the_next(monkeypatch):
    monkeypatch.setattr(T, "_DEVICE_HUNG", [False])
    folds = []

    def fold():
        folds.append(1)
        raise RuntimeError(TIMEOUT)

    with tempfile.TemporaryDirectory() as td:
        server, client = _controller(Path(td))
        try:
            _run(client, Path(td), ["a", "b"])
            with pytest.raises(SystemExit) as exit_info:
                _drive_loop(monkeypatch, f"http://127.0.0.1:{server.port}", on_predict=fold)
            assert exit_info.value.code == W.HUNG_CHIP_EXIT_CODE
            assert len(folds) == 1, "the second job was started on the hung chip"
        finally:
            server.shutdown()


def test_an_ordinary_failure_keeps_the_worker(monkeypatch):
    monkeypatch.setattr(T, "_DEVICE_HUNG", [False])
    folds = []

    def fold():
        folds.append(1)
        if len(folds) == 2:
            raise KeyboardInterrupt  # ends the loop from inside the second job
        raise RuntimeError("Out of Memory: Not enough space to allocate")

    with tempfile.TemporaryDirectory() as td:
        server, client = _controller(Path(td))
        try:
            _run(client, Path(td), ["a", "b"])
            with pytest.raises(SystemExit) as exit_info:
                _drive_loop(monkeypatch, f"http://127.0.0.1:{server.port}", on_predict=fold)
            assert len(folds) == 2 and exit_info.value.code != W.HUNG_CHIP_EXIT_CODE
        finally:
            server.shutdown()
