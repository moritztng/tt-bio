"""Unit tests for CellGemma worker.py perturb job kind and multi-card DP fanout."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from tt_bio import worker


class _FakeClient:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.completed: list[dict[str, Any]] = []

    def event(self, run_id: str, worker_id: str, ev: dict[str, Any]) -> None:
        self.events.append({"run_id": run_id, "worker_id": worker_id, **ev})

    def complete(
        self,
        run_id: str,
        worker_id: str,
        row: dict[str, Any],
        ev: dict[str, Any],
        outputs: dict[str, str] | None = None,
    ) -> None:
        self.completed.append({
            "run_id": run_id,
            "worker_id": worker_id,
            "row": row,
            "ev": ev,
            "outputs": outputs,
        })


def test_perturb_worker_job_and_dp_fanout(monkeypatch, tmp_path):
    """worker.py executes kind='perturb' jobs and fans out shards across independent workers."""
    seen_calls: list[dict[str, Any]] = []

    def _fake_run_perturb_batch(requests, **kwargs):
        seen_calls.append({"n": len(requests), "ids": [r.request_id for r in requests], **kwargs})
        out_dir = Path(kwargs["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        results = [
            {
                "id": r.request_id,
                "perturbation_text": r.perturbation_text,
                "raw_text": "+TP53 -MYC",
                "upregulated": ["TP53"],
                "downregulated": ["MYC"],
                "decoder": r.decoder,
            }
            for r in requests
        ]
        (out_dir / "perturb_results.json").write_text(json.dumps(results), encoding="utf-8")
        return results

    monkeypatch.setattr("tt_bio.cellgemma.runner.run_perturb_batch", _fake_run_perturb_batch)

    client = _FakeClient()
    cfg = {
        "kind": "perturb",
        "backend": "ttnn",
        "temperature": 0.0,
        "max_new_tokens": 64,
        "seed": 42,
        "batch_size": 2,
        "use_decoder": False,
    }

    # Simulate 2 independent DP workers (e.g. 2 chips of a 32-chip Galaxy)
    for chip_idx in range(2):
        payload = {
            "requests": [
                {
                    "id": f"chip{chip_idx}_req0",
                    "drug_name": "Imatinib",
                    "smiles": "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
                    "concentration": "1.0 uM",
                },
                {
                    "id": f"chip{chip_idx}_req1",
                    "treatment": "Patient tumor treated with pembrolizumab",
                },
            ]
        }
        job = {
            "id": f"job_{chip_idx}",
            "name": f"shard_{chip_idx}",
            "input_b64": base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii"),
        }
        worker._execute_perturb_job_inprocess(
            client,
            run_id="run_dp_test",
            worker_id=f"bh_chip_{chip_idx}",
            meta={"device": chip_idx},
            job=job,
            cfg=cfg,
        )

    assert len(seen_calls) == 2
    assert seen_calls[0]["ids"] == ["chip0_req0", "chip0_req1"]
    assert seen_calls[1]["ids"] == ["chip1_req0", "chip1_req1"]
    assert len(client.completed) == 2
    for comp in client.completed:
        assert comp["row"]["status"] == "ok"
        assert comp["row"]["results_count"] == 2
        assert comp["outputs"] is not None
        assert "perturb_results.json" in comp["outputs"]


def test_predict_perturb_one_streams_progress(monkeypatch, tmp_path):
    """_predict_perturb_one emits prep/decode/saving progress heartbeats."""
    events: list[tuple] = []

    def _fake_run_perturb_batch(requests, **kwargs):
        cb = kwargs.get("step_cb")
        assert cb is not None
        cb(1, 64)
        cb(32, 64)
        cb(64, 64)
        return [{"id": requests[0].request_id, "perturbation_text": requests[0].perturbation_text}]

    monkeypatch.setattr("tt_bio.cellgemma.runner.run_perturb_batch", _fake_run_perturb_batch)

    inst = object.__new__(worker._WorkerState)
    inst.model = {"model_dir": str(tmp_path), "engine": object(), "tokenizer": object()}
    inst.pfn = lambda stage, step=0, total=0: events.append((stage, step, total))
    req_path = tmp_path / "req.json"
    req_path.write_text(json.dumps({"perturbation_text": "Trametinib 0.05 uM", "request_id": "p0"}))
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    metrics, _, _ = inst._predict_perturb_one(
        req_path, {"job_id": "perturb_0", "struct_dir": str(out_dir), "max_new_tokens": 64}
    )

    assert metrics["n_perturbations"] == 1
    assert ("prep", 0, 0) in events
    assert ("decode", 1, 64) in events
    assert ("decode", 64, 64) in events
    assert ("saving", 0, 0) in events
